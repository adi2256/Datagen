# ESP32 detector results (all % unless noted)

## MLP (3 seeds; mean over splits in each group, +- = std over seeds of the group mean)


### lolo (6 splits)

| arm | macro-F1 (6 classes) | gas-only F1 | false-alarm rate (clean windows) | runs with a pre-release alarm | first alarm = wrong gas | runs never detected | detection latency median (s) |
|---|---|---|---|---|---|---|---|
| real | 92.9 ± 0.2 | 92.1 ± 0.3 | 1.9 ± 0.3 | 5.4 ± 4.0 | 21.6 ± 0.2 | 0.8 ± 0.1 | 14.3 |
| real + conventional aug | 93.8 ± 0.4 | 93.3 ± 0.5 | 2.3 ± 1.1 | 2.1 ± 1.8 | 20.0 ± 0.8 | 0.7 ± 0.1 | 13.3 |
| real + C3A drift cf | 91.9 ± 0.5 | 91.0 ± 0.5 | 3.1 ± 0.8 | 9.2 ± 1.5 | 22.8 ± 1.3 | 1.1 ± 0.1 | 17.5 |
| real + C3A drift cf + C3A clean air | 89.5 ± 0.3 | 90.5 ± 0.4 | 4.1 ± 1.0 | 1.2 ± 0.3 | 13.6 ± 0.2 | 1.8 ± 0.1 | 17.8 |
| real + conventional aug + C3A clean air | 92.8 ± 0.2 | 93.2 ± 0.3 | 2.0 ± 0.2 | 0.5 ± 0.1 | 17.7 ± 0.1 | 0.8 ± 0.1 | 14.4 |

### misleading (4 splits)

| arm | macro-F1 (6 classes) | gas-only F1 | false-alarm rate (clean windows) | runs with a pre-release alarm | first alarm = wrong gas | runs never detected | detection latency median (s) |
|---|---|---|---|---|---|---|---|
| real | 93.9 ± 0.2 | 93.3 ± 0.2 | 3.5 ± 0.7 | 5.2 ± 2.3 | 31.7 ± 1.4 | 1.4 ± 0.2 | 13.3 |
| real + conventional aug | 94.8 ± 0.0 | 94.1 ± 0.2 | 3.3 ± 0.8 | 2.3 ± 0.4 | 27.4 ± 2.8 | 1.3 ± 0.2 | 11.8 |
| real + C3A drift cf | 91.4 ± 0.1 | 90.8 ± 0.1 | 8.5 ± 0.7 | 11.2 ± 2.0 | 32.9 ± 1.6 | 3.2 ± 0.2 | 17.2 |
| real + C3A drift cf + C3A clean air | 89.9 ± 0.3 | 91.3 ± 0.3 | 9.8 ± 1.2 | 3.1 ± 1.0 | 21.4 ± 1.8 | 2.4 ± 0.1 | 16.8 |
| real + conventional aug + C3A clean air | 93.9 ± 0.1 | 94.1 ± 0.2 | 2.5 ± 0.3 | 0.8 ± 0.0 | 22.3 ± 0.3 | 1.1 ± 0.2 | 13.6 |

### timeblock (1 split)

| arm | macro-F1 (6 classes) | gas-only F1 | false-alarm rate (clean windows) | runs with a pre-release alarm | first alarm = wrong gas | runs never detected | detection latency median (s) |
|---|---|---|---|---|---|---|---|
| real | 96.4 ± 0.4 | 96.6 ± 0.6 | 0.9 ± 0.6 | 8.2 ± 7.1 | 21.7 ± 3.1 | 0.1 ± 0.0 | 14.3 |
| real + conventional aug | 96.4 ± 0.6 | 96.2 ± 0.5 | 0.2 ± 0.1 | 0.7 ± 0.5 | 19.2 ± 3.0 | 0.1 ± 0.1 | 12.0 |
| real + C3A drift cf | 93.8 ± 0.2 | 93.0 ± 0.2 | 1.6 ± 0.9 | 8.6 ± 2.2 | 21.9 ± 2.8 | 0.4 ± 0.2 | 17.0 |
| real + C3A drift cf + C3A clean air | 92.0 ± 1.1 | 93.2 ± 0.9 | 2.9 ± 1.2 | 0.3 ± 0.1 | 19.2 ± 2.3 | 0.5 ± 0.3 | 17.7 |
| real + conventional aug + C3A clean air | 95.3 ± 0.5 | 95.6 ± 0.6 | 1.3 ± 0.6 | 0.2 ± 0.1 | 12.4 ± 1.9 | 0.0 ± 0.0 | 12.3 |

Per split macro-F1 (%), mean over seeds:

| arm                                     |   lolo-L1 |   lolo-L2 |   lolo-L3 |   lolo-L4 |   lolo-L5 |   lolo-L6 |   misleading-1 |   misleading-2 |   misleading-3 |   misleading-4 |   timeblock |
|:----------------------------------------|----------:|----------:|----------:|----------:|----------:|----------:|---------------:|---------------:|---------------:|---------------:|------------:|
| real                                    |      84.4 |      94.9 |      97.7 |      95.5 |      94.9 |      90   |           92.8 |           95.9 |           90.4 |           96.5 |        96.4 |
| real + conventional aug                 |      85.3 |      95.5 |      97.9 |      97.1 |      95.4 |      91.7 |           94.1 |           96.5 |           91   |           97.4 |        96.4 |
| real + C3A drift cf                     |      81.8 |      93.3 |      97.3 |      95.6 |      93.7 |      89.4 |           90.3 |           93.5 |           86.4 |           95.6 |        93.8 |
| real + C3A drift cf + C3A clean air     |      82.4 |      90.6 |      95.1 |      93.1 |      90.9 |      84.7 |           87.9 |           92   |           85.7 |           94.2 |        92   |
| real + conventional aug + C3A clean air |      85.8 |      94.6 |      97.2 |      95.6 |      93.5 |      90.5 |           93.3 |           94.9 |           91.4 |           96.2 |        95.3 |
