# A4 exploratory analyses (ml subset)
All analyses here are EXPLORATORY (protocol amendment A4).

## E1  (hashes {'protocol_sha': 'b1d244efe009', 'code_sha': '85995b5de032', 'data_sha': '53101fad091a'})
Reproduction check vs E1_lofo.csv (200 rows): max |diff| = {'recall_unseen': 0.0, 'recall_unseen_unique': 0.0, 'far': 0.0, 'auroc_unseen': 0.0}

### Overall (mean over 5 families x 5 seeds)

| model            |   recall@thr |   FAR@thr |   recall@FAR1% |   recall@FAR2% |   recall@FAR5% |   AUROC |
|:-----------------|-------------:|----------:|---------------:|---------------:|---------------:|--------:|
| HBOS             |        0.167 |     0.001 |          0.167 |          0.167 |          0.168 |   0.734 |
| IF               |        0.014 |     0.001 |          0.014 |          0.014 |          0.014 |   0.681 |
| LOF              |        0.564 |     0.017 |          0.563 |          0.565 |          0.578 |   0.777 |
| AE               |        0.837 |     0.015 |          0.837 |          0.837 |          0.838 |   0.886 |
| RF               |        0.778 |     0.005 |          0.779 |          0.781 |          0.788 |   0.919 |
| XGB              |        0.786 |     0.005 |          0.787 |          0.789 |          0.796 |   0.923 |
| HBOS+AE (max-z)  |        0.837 |     0.012 |          0.837 |          0.837 |          0.838 |   0.883 |
| XGB+AE (max-z)   |        0.837 |     0.015 |          0.837 |          0.837 |          0.838 |   0.898 |
| HBOS+AE (min-p)  |        0.837 |     0.016 |          0.837 |          0.837 |          0.838 |   0.884 |
| HBOS+AE (Fisher) |        0.838 |     0.017 |          0.832 |          0.838 |          0.839 |   0.885 |
| XGB+AE (min-p)   |        0.841 |     0.016 |          0.841 |          0.841 |          0.842 |   0.914 |
| XGB+AE (Fisher)  |        0.841 |     0.017 |          0.841 |          0.841 |          0.845 |   0.911 |

### recall at 2 % FAR (matched), per family

| family        |   HBOS |    IF |   LOF |    AE |    RF |   XGB |   HBOS+AE (max-z) |   XGB+AE (max-z) |   HBOS+AE (min-p) |   HBOS+AE (Fisher) |   XGB+AE (min-p) |   XGB+AE (Fisher) |
|:--------------|-------:|------:|------:|------:|------:|------:|------------------:|-----------------:|------------------:|-------------------:|-----------------:|------------------:|
| DDoS          |  0.003 | 0.000 | 0.362 | 0.939 | 0.939 | 0.939 |             0.939 |            0.939 |             0.939 |              0.939 |            0.939 |             0.939 |
| InfoGathering |  0.397 | 0.041 | 0.895 | 0.965 | 0.960 | 0.963 |             0.965 |            0.965 |             0.965 |              0.967 |            0.968 |             0.968 |
| MITM          |  0.302 | 0.007 | 0.326 | 1.000 | 0.698 | 0.733 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |
| Injection     |  0.096 | 0.001 | 0.684 | 0.690 | 0.703 | 0.703 |             0.690 |            0.690 |             0.690 |              0.691 |            0.698 |             0.698 |
| Malware       |  0.036 | 0.020 | 0.560 | 0.592 | 0.607 | 0.607 |             0.591 |            0.592 |             0.592 |              0.592 |            0.599 |             0.602 |

### A4.1 AE vs XGB at matched FAR (two-sided Wilcoxon; far2 is the A4 test, far1/far5 are sensitivity)

| comparison   | metric         |   n |   mean_diff |   median_diff |      p |   p_holm |
|:-------------|:---------------|----:|------------:|--------------:|-------:|---------:|
| AE vs XGB    | recall_at_far2 |  25 |     0.04838 |    -6.073e-05 | 0.7161 |   0.7161 |
| AE vs XGB    | recall_at_far1 |  25 |     0.05031 |    -6.073e-05 | 0.7161 |   0.7161 |
| AE vs XGB    | recall_at_far5 |  25 |     0.04246 |    -2.024e-05 | 0.84   |   0.84   |

### A4.2 calibrated fusion vs best component (recall_unseen at conformal threshold; Holm over 4)

| comparison             | metric        |   n |   mean_diff |   median_diff |         p |    p_holm |
|:-----------------------|:--------------|----:|------------:|--------------:|----------:|----------:|
| HBOS+AE (min-p) vs AE  | recall_unseen |  25 |   0.0001448 |       0       | 0.06789   | 0.06789   |
| HBOS+AE (Fisher) vs AE | recall_unseen |  25 |   0.001036  |       0       | 0.007646  | 0.01529   |
| XGB+AE (min-p) vs AE   | recall_unseen |  25 |   0.003309  |       0.00175 | 8.658e-05 | 0.0003463 |
| XGB+AE (Fisher) vs AE  | recall_unseen |  25 |   0.003364  |       0.00175 | 8.671e-05 | 0.0003463 |

Same comparisons at matched 2 % FAR (descriptive):

| comparison             | metric         |   n |   mean_diff |   median_diff |         p |    p_holm |
|:-----------------------|:---------------|----:|------------:|--------------:|----------:|----------:|
| HBOS+AE (min-p) vs AE  | recall_at_far2 |  25 |   6.709e-05 |       0       | 0.6547    | 0.6547    |
| HBOS+AE (Fisher) vs AE | recall_at_far2 |  25 |   0.0006691 |       0       | 0.005742  | 0.01148   |
| XGB+AE (min-p) vs AE   | recall_at_far2 |  25 |   0.003442  |       0.00175 | 8.439e-05 | 0.0003375 |
| XGB+AE (Fisher) vs AE  | recall_at_far2 |  25 |   0.004146  |       0.00175 | 8.475e-05 | 0.0003375 |

## E2  (hashes {'protocol_sha': 'b1d244efe009', 'code_sha': '85995b5de032', 'data_sha': '53101fad091a'})
Reproduction check vs E2_lofo.csv (200 rows): max |diff| = {'recall_unseen': 0.0, 'recall_unseen_unique': 0.0, 'far': 0.0, 'auroc_unseen': 0.0}

### Overall (mean over 5 families x 5 seeds)

| model            |   recall@thr |   FAR@thr |   recall@FAR1% |   recall@FAR2% |   recall@FAR5% |   AUROC |
|:-----------------|-------------:|----------:|---------------:|---------------:|---------------:|--------:|
| HBOS             |        1.000 |     0.001 |          1.000 |          1.000 |          1.000 |   1.000 |
| IF               |        0.074 |     0.001 |          0.074 |          0.074 |          0.141 |   0.843 |
| LOF              |        1.000 |     0.017 |          1.000 |          1.000 |          1.000 |   0.999 |
| AE               |        1.000 |     0.012 |          1.000 |          1.000 |          1.000 |   1.000 |
| RF               |        1.000 |     0.000 |          1.000 |          1.000 |          1.000 |   1.000 |
| XGB              |        0.963 |     0.000 |          0.963 |          0.963 |          0.964 |   0.981 |
| HBOS+AE (max-z)  |        1.000 |     0.008 |          1.000 |          1.000 |          1.000 |   1.000 |
| XGB+AE (max-z)   |        1.000 |     0.012 |          1.000 |          1.000 |          1.000 |   1.000 |
| HBOS+AE (min-p)  |        1.000 |     0.012 |          1.000 |          1.000 |          1.000 |   0.999 |
| HBOS+AE (Fisher) |        1.000 |     0.010 |          1.000 |          1.000 |          1.000 |   1.000 |
| XGB+AE (min-p)   |        1.000 |     0.012 |          1.000 |          1.000 |          1.000 |   1.000 |
| XGB+AE (Fisher)  |        1.000 |     0.012 |          1.000 |          1.000 |          1.000 |   1.000 |

### recall at 2 % FAR (matched), per family

| family        |   HBOS |    IF |   LOF |    AE |    RF |   XGB |   HBOS+AE (max-z) |   XGB+AE (max-z) |   HBOS+AE (min-p) |   HBOS+AE (Fisher) |   XGB+AE (min-p) |   XGB+AE (Fisher) |
|:--------------|-------:|------:|------:|------:|------:|------:|------------------:|-----------------:|------------------:|-------------------:|-----------------:|------------------:|
| DDoS          |  1.000 | 0.049 | 1.000 | 1.000 | 1.000 | 1.000 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |
| InfoGathering |  1.000 | 0.041 | 1.000 | 1.000 | 1.000 | 1.000 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |
| MITM          |  1.000 | 0.258 | 1.000 | 1.000 | 1.000 | 0.817 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |
| Injection     |  1.000 | 0.001 | 1.000 | 1.000 | 1.000 | 1.000 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |
| Malware       |  1.000 | 0.020 | 1.000 | 1.000 | 1.000 | 1.000 |             1.000 |            1.000 |             1.000 |              1.000 |            1.000 |             1.000 |

## Artefact inflation at matched 2 % FAR (E2 - E1)

| model            |    E1 |    E2 |   E2-E1 |
|:-----------------|------:|------:|--------:|
| HBOS             | 0.167 | 1.000 |   0.833 |
| IF               | 0.014 | 0.074 |   0.060 |
| LOF              | 0.565 | 1.000 |   0.435 |
| AE               | 0.837 | 1.000 |   0.163 |
| RF               | 0.781 | 1.000 |   0.219 |
| XGB              | 0.789 | 0.963 |   0.175 |
| HBOS+AE (max-z)  | 0.837 | 1.000 |   0.163 |
| XGB+AE (max-z)   | 0.837 | 1.000 |   0.163 |
| HBOS+AE (min-p)  | 0.837 | 1.000 |   0.163 |
| HBOS+AE (Fisher) | 0.838 | 1.000 |   0.162 |
| XGB+AE (min-p)   | 0.841 | 1.000 |   0.159 |
| XGB+AE (Fisher)  | 0.841 | 1.000 |   0.159 |
