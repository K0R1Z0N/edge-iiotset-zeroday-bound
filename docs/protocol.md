# Pre-registered evaluation protocol (ICAE2S'27 communication)

**Frozen on:** 2026-11-28, before any experiment on real data.
**Rule:** this file is not edited after the first real run. Later changes go in "Amendments"
(date + reason) and are reported in the paper.

This study is separate from the `iot-zeroday-cascade` project: different dataset, different
question, no shared results.

## 1. Research question

On industrial-IoT edge traffic, how well do **heuristic** (rarity rules) and **behavioural**
(normality models) detectors find attack families that are absent from training (zero-day
surrogate), at a fixed false-alarm budget, compared with supervised detectors trained on the
other families? And how much does the known Edge-IIoTset serialisation artefact inflate these
zero-day results?

## 2. Hypotheses

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Detectability of an unseen family depends on the family: volumetric (DoS/DDoS) is high, application-layer (Injection, Malware) is low, for every detector | descriptive, per-family table |
| H2 | Heuristic + behavioural fusion has higher `recall_unseen` than each of its components | Wilcoxon: fusion vs HBOS, fusion vs AE |
| H3 | Adding a normality model to a supervised detector raises `recall_unseen` | Wilcoxon: hybrid vs XGB, hybrid vs AE |
| H4 | Supervised (XGB) vs behavioural (AE) on unseen families (two-sided, no predicted direction) | Wilcoxon: XGB vs AE |
| H5 | The serialisation artefact inflates `recall_unseen` | E2 vs E1, per model |

## 3. Data

- **Edge-IIoTset**, ML subset `ML-EdgeIIoT-dataset.csv` (Ferrag et al., IEEE Access 10, 2022).
  157,800 rows, 63 columns, 15 classes. The copy used was taken from a Hugging Face mirror
  (`Sunayanajagadesh/ML_EdgeIIoT_dataset`), SHA-256
  `53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a`. Its row count and
  per-class counts match the official subset.
- **Known artefact** (Galal, arXiv:2608.15761, 2026): absent fields are written `0` in normal
  rows and `0.0` in attack rows. Verified on this copy on 2026-11-28: `mqtt.conack.flags`,
  `mqtt.msg`, `mqtt.topic`, `mqtt.protoname` and `dns.qry.name.len` each separate normal from
  attack with accuracy 1.0000 when read as strings.
- Also noted: `dns.qry.name` / `dns.qry.name.len` are column-misaligned in the file. In the ML
  subset, `DDoS_HTTP` rows carry no HTTP method.

## 4. Feature pipeline (label-free, identical for every model)

1. Read every column as a string. Collapse all absence spellings (`""`, `0`, `0.0`, `nan`,
   `NaN`, `None`, `null`) to one "absent" value (the artefact fix).
2. Drop identifiers and capture artefacts: `frame.time`, `ip.src_host`, `ip.dst_host`,
   `arp.src.proto_ipv4`, `arp.dst.proto_ipv4`, `tcp.srcport`, `tcp.ack`, `tcp.ack_raw`,
   `tcp.seq`, `tcp.checksum`, `icmp.checksum`, `icmp.seq_le`, `icmp.transmit_timestamp`,
   `udp.stream`, `tcp.options`, `tcp.payload`, `mqtt.msg`, `dns.qry.name`.
3. Free-text HTTP fields (`http.request.full_uri`, `http.request.uri.query`, `http.file_data`,
   `http.referer`, `http.request.version`): four generic structural features each: length,
   Shannon entropy, non-alphanumeric ratio, `%`-encoding ratio. No attack keywords or signatures.
4. `http.request.method`: one-hot GET / POST / other (absent = all zero).
   `mqtt.protoname`, `mqtt.topic`, `mqtt.conack.flags`, `dns.qry.name.len`: presence flags.
5. Ports (`tcp.dstport`, `udp.port`): bucket one-hot (well-known < 1024, registered
   1024–49151, dynamic ≥ 49152). Absent = all zero.
6. All other columns: numeric, absent = 0. Constant columns are dropped.
7. Exact duplicates of (features, `Attack_type`) are removed **before** any split.
8. **Leakage canary (diagnostic only):** best single-feature accuracy (normal vs attack) on the
   final matrix is reported. If any feature exceeds 0.999, the runs stop and an amendment is
   written. Labels never select features.
9. Scaling: signed `log1p`, then standardisation fitted on **benign training rows only**.

## 5. Zero-day protocol: leave-one-family-out (LOFO)

Families (Ferrag et al. 2022 grouping):

| Family | Attack types |
|---|---|
| DDoS | DDoS_UDP, DDoS_ICMP, DDoS_TCP, DDoS_HTTP |
| InfoGathering | Port_Scanning, Fingerprinting, Vulnerability_scanner |
| MITM | MITM |
| Injection | XSS, SQL_injection, Uploading |
| Malware | Backdoor, Password, Ransomware |

- For each family F and seed s: F is excluded from training, validation, scaling and threshold
  setting. Benign rows and each known attack type are split 60 / 15 / 25 (train / val / test)
  with seed s. All rows of F form the unseen test set.
- The benign split depends only on the seed, so one-class models are trained once per seed and
  reused across families (they never see any attack).
- Seeds: 0, 1, 2, 3, 4.

## 6. Models

| Name | Type | Description |
|---|---|---|
| `hbos` | heuristic | Histogram rarity score on benign train (per-feature frequency for ≤ 64 distinct values, else 20 equal-width bins); score = Σ −log p |
| `iforest` | behavioural | Isolation Forest, 200 trees |
| `lof` | behavioural | Local Outlier Factor, k = 20, novelty mode |
| `ae` | behavioural | Autoencoder d-64-32-16-32-64-d, ReLU, Adam 1e-3, 50 epochs, batch 512, GPU; score = MSE |
| `rf` | supervised | Random Forest, 200 trees, benign vs known attacks |
| `xgb` | supervised | XGBoost, 300 trees, depth 8, lr 0.1, GPU |
| `fusion` | heuristic + behavioural | max of robust z-scores of `hbos` and `ae` |
| `hybrid` | supervised + behavioural | max of robust z-scores of `xgb` and `ae` |

Robust z-score: (s − median) / IQR on benign validation scores.
**Same false-alarm budget α = 2 % for all models:** threshold = split-conformal (1 − α)
quantile of benign validation scores. Hyper-parameters are fixed above. No tuning.

## 7. Experiments

- **E1 (primary):** pipeline of section 4.
- **E2 (artefact ablation, H5):** identical, except that step 1 is skipped for the seven
  Readme-recipe columns (`http.request.method`, `http.referer`, `http.request.version`,
  `dns.qry.name.len`, `mqtt.conack.flags`, `mqtt.protoname`, `mqtt.topic`). These are instead
  one-hot encoded on raw tokens, as in the dataset's Readme. E2 uses the same rows as E1 (the
  E1 de-duplication mask).

## 8. Metrics

Primary: `recall_unseen` (detection rate on the excluded family).
Secondary: FAR on benign test, `recall_known` (known-attack test rows), AUROC and AP (unseen vs
benign test).

## 9. Statistics

Mean ± std over seeds, per family and overall. Paired Wilcoxon signed-rank tests on
`recall_unseen`, pairs = (family, seed), n = 25:
- E1, 5 comparisons (H2–H4): fusion–hbos, fusion–ae, hybrid–xgb, hybrid–ae, xgb–ae. Holm
  correction over the 5.
- H5: E2 − E1 for each of the 8 models. Holm correction over the 8.
Every family is reported, including those where a hypothesis fails.

## 10. Integrity rules

- No tuning, early stopping, feature choice or threshold choice on the excluded family, or on
  any test data.
- Every result row carries the SHA-256 of this protocol, of the config and of the code.
- Raw results CSVs are never edited by hand.

## Amendments

**A1 (2026-11-28, after the smoke test reached the split step, before any model was trained
or scored).** Reason: step 7 (exact de-duplication before splitting) leaves 5,132 of 157,800
rows. Normal drops to 402 rows, and DDoS_UDP and DDoS_ICMP drop to 1 row each
(`results/quick_data_report.json`). A 60/15/25 split is then impossible, and normality models
cannot be trained. The decision is based on class counts only; no model output was observed.
Change: step 7 is replaced by **group-aware splitting**. Rows with an identical E1 feature
vector and the same `Attack_type` form one group. Groups are never split across
train/validation/test. Within each attack type, groups are shuffled with the seed and assigned
to train/val/test by cumulative row share (60 / 15 / 25). All rows are kept, so traffic
multiplicity is preserved, and no test row duplicates a training row. E2 uses the same groups
and the same splits as E1.
Added secondary metric: `recall_unseen_unique`, the detection rate over distinct unseen
patterns (one row per group). The collapse to 5,132 distinct records is reported in the paper
as a property of the dataset.

**A2 (2026-11-28, provenance note, no method change).** The official Kaggle archive
(`mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`, `archive.zip`) was
downloaded. Its `ML-EdgeIIoT-dataset.csv` has the same SHA-256
(`53101fad…3c1a`) as the mirror copy used here, so the data are the official subset.
`DNN-EdgeIIoT-dataset.csv` (SHA-256 `1d3ef6c7…9fd7`) is stored in `data/raw/official/` and is
not used in this study.

**A3 (2026-11-28, after the 1-seed smoke test, before any full run).** Reason: the group-aware
split of A1 breaks row-level exchangeability between benign validation and benign test.
Normal has only 402 distinct patterns, some covering thousands of rows. As a result the
split-conformal threshold does not transfer: the benign-test FAR in the smoke test ranged
from 0.003 to 0.67 against a budget of 0.02, for every model. This change is motivated by the
FAR calibration failure only. The smoke-test `recall_unseen` values were displayed, but they
are not used for any decision, and the smoke-test CSVs are not used in the paper.
Change: splits go back to the original section-5 design, a random row-level 60/15/25 split
within each attack type, keeping all rows (no de-duplication). Justification: the excluded
family is never in training, so duplicates cannot inflate the primary metric `recall_unseen`.
Repeated benign patterns are also what a deployed detector sees. Kept from A1: the group ids
(identical E1 feature vector + type), used only for `recall_unseen_unique`. Added caveat:
`recall_known` can be inflated by train/test duplicates and is reported as secondary only.

**A4 (2026-11-29, AFTER the full E1/E2 results were seen; all analyses below are EXPLORATORY,
not confirmatory, and are labelled so in the paper).** The pre-registered results
(`results/E1_lofo.csv`, `results/E2_lofo.csv`, code_sha `24a255b2da4a`) remain the primary
results and are not overwritten.
Reasons: (i) score ties made the realised benign FAR differ between models (XGB 0.54 %, AE
1.54 %, budget 2 %), so recall at the conformal threshold mixes detection quality with the
operating point; (ii) the pre-registered fusion (max of robust z-scores) is dominated by the
component with the larger scale and reduces to the AE; (iii) one 157 k-row subset may not
generalise.
Added (exploratory):
1. **Matched operating point:** `recall_at_far{1,2,5}`, the recall on the unseen family at
   exactly 1 / 2 / 5 % benign-test FAR, read from the ROC curve with linear interpolation
   (a randomised decision rule). This uses test data to set the operating point. It compares
   ranking quality at equal FAR and is not a deployable threshold. Wilcoxon AE vs XGB on
   `recall_at_far2`, plus a sensitivity table at 1 / 2 / 5 %.
2. **Calibrated fusion:** benign validation is split in half (seeded). Each component score
   becomes a conformal p-value against half A: p = (1 + #{s_A ≥ s}) / (n_A + 1). The fused score
   is −log(min p) (`*_minp`, OR rule) or −2 Σ log p (`*_fisher`, Fisher's method). The
   threshold is the split-conformal (1 − α) quantile on half B. Pairs: (hbos, ae) and
   (xgb, ae). Wilcoxon of each fusion vs its best component, Holm over 4.
3. **Scale replication on `DNN-EdgeIIoT-dataset.csv`** (2,219,201 rows; SHA-256 `1d3ef6c7…`),
   same E1/E2 pipeline, LOFO, seeds and models. For compute only, training sets are capped
   (seeded random sample): benign train ≤ 200,000 rows for HBOS / IF / AE, ≤ 20,000 for LOF;
   supervised training ≤ 50,000 rows per known attack type + ≤ 200,000 benign. Validation and
   test sets and the unseen family are NOT capped.
4. Implementation change with no effect on results: scores are computed once per distinct
   feature vector and mapped back to rows (all detectors are deterministic functions of the
   vector at scoring time). The ML subset is rerun with this code into new files
   (`*_a4.csv`). Its pre-registered columns are checked against the original run, and any
   difference is reported.

**A4 addendum (2026-11-29, exploratory, written after the A4 ML results were seen).**
`scripts/ceiling.py` now also reports a *randomised* Neyman–Pearson bound
(`oracle_rand_recall@X%`; the next pattern may be flagged with probability q so the budget is
used exactly) and the bounds at 1 / 5 %. Reason: `recall_at_farX` reads the ROC curve with
linear interpolation, which is a randomised rule. It can exceed the deterministic bound (seen:
XGB on Malware, 0.607 vs 0.599) but not the randomised one. Rule for the paper: compare
`recall_unseen` with `oracle_recall@2%` and `recall_at_far2` with `oracle_rand_recall@2%`. The
deterministic values are unchanged. "Best component" in A4.2 is the component with the higher
mean `recall_unseen` over all (family, seed) pairs (`scripts/analyze_a4.py`).

**Correction to the A4 addendum (2026-11-29).** The deterministic column `oracle_recall@X%`
(the original `ceiling.py` output) stops at the first pattern that exceeds the budget. It is
therefore not an upper bound: a deterministic detector can skip that pattern and flag
lower-ratio patterns that fit (0/1 knapsack). The randomised column `oracle_rand_recall@X%` is
the LP relaxation of that knapsack and bounds every detector. The paper and the figures use
only `oracle_rand_recall@2%`; the deterministic values are kept in the CSV for transparency.

**A4 follow-up (2026-11-29, exploratory, after the DNN results were seen).**
`scripts/dnn_diagnostics.py` re-runs the H2–H5 tests on the DNN replication and measures how
often each family's exact E1 vectors occur in benign traffic (`results/dnn_diagnostics.md`,
`results/dnn_overlap_diagnostics.csv`). Finding: the all-zero (empty) vector holds 58 % / 70 %
of DDoS and 68 % of MITM rows (ML / DNN), and 0.29 % / 0.37 % of benign rows. On DNN the AE
flags it in seeds 0–2 but not in seeds 3–4 (DDoS 0.957 vs 0.253; MITM 1.000 vs 0.324; the drops
equal the empty-vector shares). Paper figures with both subsets: `scripts/figures_paper.py`.

**A5 (2026-12-01, exploratory sensitivity analysis, written after all A4 results were seen and
before the runs below).** While explaining the empty-vector finding, we found rows whose raw
fields do not match the CSV header. Definition: a row is *malformed* when `frame.time` is not a
timestamp (pattern `YYYY hh:mm:ss.fraction`). Counts on the raw files: every DDoS_UDP row is
malformed (ML 14,498, DNN 121,568; the values are shifted against the header, e.g. the source
address sits in `frame.time`), and every MITM row is malformed (1,214 in both subsets, the same
rows: 480 are blank apart from the label, the rest are shifted). No other attack type and no
benign row is malformed. After E1 cleaning, 97.5 % / 99.7 % of malformed rows map to the
all-zero vector and make up 48 % / 49 % of it (ML / DNN); the rest of the all-zero vector is
DDoS_ICMP (well-formed packets whose only fields are identifiers that E1 drops).
Analysis: `run_lofo.py --drop-malformed --tag a5` reruns E1 and E2 on both subsets with the
malformed rows removed. MITM has no row left, so LOFO runs over four families; nothing else
changes (splits, seeds, caps, detectors, thresholds). Reported, as for A4: mean recall_unseen
per model, seed spread, H5 (E2 − E1, Holm over 8), calibrated fusions vs best component (Holm
over 4), AE vs XGB, and the randomised NP bound at 2 % recomputed on the filtered data.
The primary (pre-specified) results are unchanged and remain the main results.
