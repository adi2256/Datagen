/* Host test: c3a_features.h vs export/feature_test_vectors.csv (computed by esp32det/windows.py).
 * Also exercises ring buffer ordering, boot-median reference, quantisation and alarm logic. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c3a_detector/c3a_features.h"

#define NCOL (8 + C3A_W * 8 + C3A_N_FEAT)
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } } while (0)

static int test_vectors(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { printf("cannot open %s\n", path); return -1; }
    char line[16384];
    int rows = 0;
    double max_err = 0, max_err_grp[4] = {0};
    int worst_row = -1, worst_col = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        double v[NCOL];
        int n = 0;
        char *p = line, *e;
        while (n < NCOL) { v[n] = strtod(p, &e); if (e == p) break; n++; p = (*e == ',') ? e + 1 : e; }
        CHECK(n == NCOL, "row %d has %d columns", rows, n);
        float ref[8], win[C3A_W][8], out[C3A_N_FEAT];
        for (int s = 0; s < 8; s++) ref[s] = (float)v[s];
        for (int t = 0; t < C3A_W; t++) for (int s = 0; s < 8; s++) win[t][s] = (float)v[8 + t * 8 + s];

        /* go through the ring buffer exactly as the device does (push 27 samples, wrap-around) */
        c3a_ring_t r; c3a_ring_init(&r);
        float junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        for (int k = 0; k < 7; k++) c3a_ring_push(&r, junk);
        for (int t = 0; t < C3A_W; t++) c3a_ring_push(&r, win[t]);
        float w2[C3A_W][8];
        c3a_ring_window(&r, w2);
        CHECK(memcmp(w2, win, sizeof win) == 0, "ring order row %d", rows);

        c3a_features((const float (*)[8])w2, ref, out);
        for (int j = 0; j < C3A_N_FEAT; j++) {
            double err = fabs((double)out[j] - v[8 + C3A_W * 8 + j]);
            if (err > max_err_grp[j / 8]) max_err_grp[j / 8] = err;
            if (err > max_err) { max_err = err; worst_row = rows; worst_col = j; }
        }
        rows++;
    }
    fclose(f);
    printf("feature test vectors: %d rows x %d features\n", rows, C3A_N_FEAT);
    printf("  max abs error: %.3e (row %d, feature %d)\n", max_err, worst_row, worst_col);
    printf("  per group  mean %.2e  last %.2e  slope %.2e  fp %.2e\n",
           max_err_grp[0], max_err_grp[1], max_err_grp[2], max_err_grp[3]);
    CHECK(rows == 48, "expected 48 rows, got %d", rows);
    CHECK(max_err < 1e-4, "max abs error %.3e >= 1e-4", max_err);
    return 0;
}

static void test_ref(void)
{
    c3a_ref_t r; c3a_ref_init(&r, 3, 0.002f);
    float x[8];
    int ready = 0;
    for (int i = 0; i < 3; i++) { for (int s = 0; s < 8; s++) x[s] = 100.0f; ready |= c3a_ref_boot_feed(&r, x); }
    CHECK(!ready && r.state == C3A_REF_COLLECT, "warm-up");
    /* values 0..9 shuffled: median (numpy, even n) = 4.5 */
    int seq[10] = {7, 2, 9, 0, 5, 3, 8, 1, 6, 4};
    for (int i = 0; i < 10; i++) { for (int s = 0; s < 8; s++) x[s] = (float)seq[i] + s; ready = c3a_ref_boot_feed(&r, x); }
    CHECK(ready && r.state == C3A_REF_READY, "ref ready");
    for (int s = 0; s < 8; s++) CHECK(fabsf(r.ref[s] - (4.5f + s)) < 1e-6f, "median s%d = %f", s, r.ref[s]);
    for (int s = 0; s < 8; s++) x[s] = r.ref[s] + 1.0f;
    float before = r.ref[0];
    c3a_ref_ema(&r, x);
    CHECK(fabsf(r.ref[0] - before - 0.002f) < 1e-6f, "ema step");
    printf("reference (warm-up, boot median, EMA): ok\n");
}

static void test_quant(void)
{
    CHECK(c3a_quantise_i8(0.0f, 0.1f, -3) == -3, "q zp");
    CHECK(c3a_quantise_i8(1.04f, 0.1f, 0) == 10, "q round");
    CHECK(c3a_quantise_i8(100.0f, 0.1f, 0) == 127, "q clamp hi");
    CHECK(c3a_quantise_i8(-100.0f, 0.1f, 0) == -128, "q clamp lo");
    CHECK(fabsf(c3a_dequantise_i8(127, 1.0f / 256, -128) - 255.0f / 256) < 1e-7f, "dq softmax");
    float mu[32], sd[32], f[32], z[32];
    for (int i = 0; i < 32; i++) { mu[i] = i; sd[i] = 2; f[i] = i + 4; }
    c3a_standardise(f, mu, sd, z);
    CHECK(z[5] == 2.0f, "standardise");
    printf("standardise / quantise: ok\n");
}

static void feed(c3a_alarm_t *a, int k, float p, int *chg)
{
    float v[6] = {0};
    for (int i = 0; i < 6; i++) v[i] = (1.0f - p) / 5;
    v[k] = p;
    *chg = c3a_alarm_update(a, v);
}

static void test_alarm(void)
{
    c3a_alarm_t a; c3a_alarm_init(&a, 3, 5, 0.6f);
    int chg;
    feed(&a, 2, 0.9f, &chg); feed(&a, 2, 0.9f, &chg);
    CHECK(a.active == -1 && !chg, "no alarm after 2");
    feed(&a, 2, 0.5f, &chg);                       /* low confidence breaks the streak */
    feed(&a, 2, 0.9f, &chg); feed(&a, 2, 0.9f, &chg);
    CHECK(a.active == -1, "streak reset by p<0.6");
    feed(&a, 2, 0.9f, &chg);
    CHECK(a.active == 2 && chg, "alarm after 3 consecutive");
    for (int i = 0; i < 4; i++) feed(&a, 0, 0.9f, &chg);
    CHECK(a.active == 2, "still active after 4 clean");
    feed(&a, 3, 0.9f, &chg);                       /* gas result resets clean count */
    for (int i = 0; i < 4; i++) feed(&a, 0, 0.9f, &chg);
    CHECK(a.active == 2, "clean count reset");
    feed(&a, 0, 0.9f, &chg);
    CHECK(a.active == -1 && chg, "cleared after 5 clean");
    printf("alarm hysteresis: ok\n");
}

int main(int argc, char **argv)
{
    const char *csv = argc > 1 ? argv[1] : "../../export/feature_test_vectors.csv";
    if (test_vectors(csv) != 0) return 2;
    test_ref();
    test_quant();
    test_alarm();
    printf(fails ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", fails);
    return fails ? 1 : 0;
}
