/*
 * c3a_features.h - on-device feature pipeline for the C3A 8-sensor MOX gas detector.
 *
 * Dependency-free C99 (also compiles as C++). Header-only: every function is static inline.
 * Reproduces esp32det/windows.py::feats() exactly:
 *
 *     d      = x_window - ref                  (W x 8, log-ratio to clean air)
 *     mean   = mean_t d                        (8)
 *     last   = d[-1]                           (8)
 *     slope  = mean(d[-4:]) - mean(d[:4])      (8)
 *     fp     = mean / (||mean||_2 + 0.05)      (8)
 *     feature vector = [mean, last, slope, fp] (32, in this order)
 *
 * Contents:
 *   - c3a_ring_t   : ring buffer of the last W samples (x = logf(max(adc,1)))
 *   - c3a_ref_t    : clean-air reference (boot median of N samples after warm-up, then slow EMA)
 *   - c3a_features : the 32 features
 *   - c3a_standardise / c3a_quantise_i8 / c3a_dequantise_i8
 *   - c3a_alarm_t  : alarm hysteresis (argmax >= p_min for N_on inferences, clear after N_off clean)
 */
#ifndef C3A_FEATURES_H
#define C3A_FEATURES_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define C3A_N_SENS      8
#define C3A_W           20     /* window length in samples (10 s at 2 Hz) */
#define C3A_N_FEAT      32
#define C3A_N_CLASS     6
#define C3A_FP_EPS      0.05f
#define C3A_SLOPE_N     4      /* samples averaged at each end for the slope */
#define C3A_REF_N       10     /* boot reference: median of the first 10 clean samples (5 s) */

/* ------------------------------------------------------------------ input conversion */

/* x = ln(max(adc, 1)) */
static inline float c3a_log_counts(int adc)
{
    return logf((float)(adc < 1 ? 1 : adc));
}

/* ------------------------------------------------------------------ ring buffer */

typedef struct {
    float buf[C3A_W][C3A_N_SENS];
    int head;   /* index where the next sample will be written */
    int count;  /* number of valid samples, saturates at C3A_W */
} c3a_ring_t;

static inline void c3a_ring_init(c3a_ring_t *r)
{
    memset(r, 0, sizeof(*r));
}

static inline void c3a_ring_push(c3a_ring_t *r, const float x[C3A_N_SENS])
{
    memcpy(r->buf[r->head], x, sizeof(float) * C3A_N_SENS);
    r->head = (r->head + 1) % C3A_W;
    if (r->count < C3A_W) r->count++;
}

static inline int c3a_ring_full(const c3a_ring_t *r)
{
    return r->count >= C3A_W;
}

/* Copy the window oldest-first (time-major) into out[W][8]. Only meaningful when full. */
static inline void c3a_ring_window(const c3a_ring_t *r, float out[C3A_W][C3A_N_SENS])
{
    int start = (r->count < C3A_W) ? 0 : r->head;
    for (int t = 0; t < C3A_W; t++)
        memcpy(out[t], r->buf[(start + t) % C3A_W], sizeof(float) * C3A_N_SENS);
}

/* Most recent sample (requires count > 0). */
static inline const float *c3a_ring_last(const c3a_ring_t *r)
{
    return r->buf[(r->head + C3A_W - 1) % C3A_W];
}

/* ------------------------------------------------------------------ clean-air reference */

typedef enum { C3A_REF_WARMUP = 0, C3A_REF_COLLECT = 1, C3A_REF_READY = 2 } c3a_ref_state_t;

typedef struct {
    float ref[C3A_N_SENS];
    float boot[C3A_REF_N][C3A_N_SENS];
    int n_boot;
    uint32_t warmup_left;   /* samples still to discard before collecting */
    c3a_ref_state_t state;
    float alpha;            /* EMA rate per sample once READY (about 0.002) */
} c3a_ref_t;

static inline void c3a_ref_init(c3a_ref_t *r, uint32_t warmup_samples, float alpha)
{
    memset(r, 0, sizeof(*r));
    r->warmup_left = warmup_samples;
    r->alpha = alpha;
    r->state = warmup_samples ? C3A_REF_WARMUP : C3A_REF_COLLECT;
}

/* Median of n floats (n <= C3A_REF_N); numpy convention: mean of the two middle values for even n. */
static inline float c3a_median(const float *v, int n)
{
    float s[C3A_REF_N];
    for (int i = 0; i < n; i++) s[i] = v[i];
    for (int i = 1; i < n; i++) {           /* insertion sort, n is tiny */
        float k = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > k) { s[j + 1] = s[j]; j--; }
        s[j + 1] = k;
    }
    return (n & 1) ? s[n / 2] : 0.5f * (s[n / 2 - 1] + s[n / 2]);
}

/* Feed one sample during boot. Returns 1 once the reference is ready. */
static inline int c3a_ref_boot_feed(c3a_ref_t *r, const float x[C3A_N_SENS])
{
    if (r->state == C3A_REF_READY) return 1;
    if (r->state == C3A_REF_WARMUP) {
        if (r->warmup_left > 0) r->warmup_left--;
        if (r->warmup_left == 0) r->state = C3A_REF_COLLECT;
        return 0;
    }
    memcpy(r->boot[r->n_boot++], x, sizeof(float) * C3A_N_SENS);
    if (r->n_boot == C3A_REF_N) {
        float col[C3A_REF_N];
        for (int s = 0; s < C3A_N_SENS; s++) {
            for (int i = 0; i < C3A_REF_N; i++) col[i] = r->boot[i][s];
            r->ref[s] = c3a_median(col, C3A_REF_N);
        }
        r->state = C3A_REF_READY;
        return 1;
    }
    return 0;
}

/* Slow drift tracking: call once per new sample, ONLY while the detector has reported clean air
 * for the whole current window (caller decides). ref += alpha * (x - ref). */
static inline void c3a_ref_ema(c3a_ref_t *r, const float x[C3A_N_SENS])
{
    if (r->state != C3A_REF_READY) return;
    for (int s = 0; s < C3A_N_SENS; s++) r->ref[s] += r->alpha * (x[s] - r->ref[s]);
}

/* ------------------------------------------------------------------ features */

/* win: W x 8, oldest first. ref: 8. out: 32 = [mean(8), last(8), slope(8), fp(8)]. */
static inline void c3a_features(const float win[C3A_W][C3A_N_SENS],
                                const float ref[C3A_N_SENS],
                                float out[C3A_N_FEAT])
{
    float *mean = out, *last = out + 8, *slope = out + 16, *fp = out + 24;
    float nrm2 = 0.0f;
    for (int s = 0; s < C3A_N_SENS; s++) {
        float sum = 0.0f, head = 0.0f, tail = 0.0f;
        for (int t = 0; t < C3A_W; t++) {
            float d = win[t][s] - ref[s];
            sum += d;
            if (t < C3A_SLOPE_N) head += d;
            if (t >= C3A_W - C3A_SLOPE_N) tail += d;
        }
        mean[s] = sum / (float)C3A_W;
        last[s] = win[C3A_W - 1][s] - ref[s];
        slope[s] = (tail - head) / (float)C3A_SLOPE_N;
        nrm2 += mean[s] * mean[s];
    }
    float inv = 1.0f / (sqrtf(nrm2) + C3A_FP_EPS);
    for (int s = 0; s < C3A_N_SENS; s++) fp[s] = mean[s] * inv;
}

/* ------------------------------------------------------------------ standardise / quantise */

static inline void c3a_standardise(const float f[C3A_N_FEAT], const float mu[C3A_N_FEAT],
                                   const float sd[C3A_N_FEAT], float out[C3A_N_FEAT])
{
    for (int i = 0; i < C3A_N_FEAT; i++) out[i] = (f[i] - mu[i]) / sd[i];
}

/* q = clamp(round(v / scale) + zp, -128, 127)  (TFLite affine int8 quantisation) */
static inline int8_t c3a_quantise_i8(float v, float scale, int zero_point)
{
    float q = roundf(v / scale) + (float)zero_point;
    if (q < -128.0f) q = -128.0f;
    if (q > 127.0f) q = 127.0f;
    return (int8_t)q;
}

static inline void c3a_quantise_vec(const float *v, int n, float scale, int zp, int8_t *out)
{
    for (int i = 0; i < n; i++) out[i] = c3a_quantise_i8(v[i], scale, zp);
}

static inline float c3a_dequantise_i8(int8_t q, float scale, int zero_point)
{
    return scale * (float)((int)q - zero_point);
}

/* ------------------------------------------------------------------ alarm logic */

typedef struct {
    int active;        /* -1 = no alarm, else class index 1..5 */
    int cand;          /* gas class currently accumulating */
    int cand_count;    /* consecutive confident inferences for cand */
    int clean_count;   /* consecutive clean results */
    int n_on;          /* default 3 */
    int n_off;         /* default 5 */
    float p_min;       /* default 0.6 */
} c3a_alarm_t;

static inline void c3a_alarm_init(c3a_alarm_t *a, int n_on, int n_off, float p_min)
{
    a->active = -1; a->cand = -1; a->cand_count = 0; a->clean_count = 0;
    a->n_on = n_on; a->n_off = n_off; a->p_min = p_min;
}

static inline int c3a_argmax(const float *p, int n)
{
    int k = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[k]) k = i;
    return k;
}

/* Feed one probability vector (6). Returns 1 if the alarm state changed.
 * "Clean result" = argmax is class 0 (clean_air). Uncertain gas results (p < p_min) reset the
 * gas candidate streak but do not count as clean. */
static inline int c3a_alarm_update(c3a_alarm_t *a, const float p[C3A_N_CLASS])
{
    int k = c3a_argmax(p, C3A_N_CLASS);
    int prev = a->active;
    if (k == 0) {
        a->clean_count++;
        a->cand = -1; a->cand_count = 0;
        if (a->active >= 0 && a->clean_count >= a->n_off) a->active = -1;
    } else {
        a->clean_count = 0;
        if (p[k] >= a->p_min) {
            if (k == a->cand) a->cand_count++;
            else { a->cand = k; a->cand_count = 1; }
            if (a->cand_count >= a->n_on) a->active = k;   /* raise, or switch gas */
        } else {
            a->cand = -1; a->cand_count = 0;
        }
    }
    return a->active != prev;
}

#ifdef __cplusplus
}
#endif

#endif /* C3A_FEATURES_H */
