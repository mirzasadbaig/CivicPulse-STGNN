# CivicPulse accuracy extension: research and study guide

## What was done

On 31 December 2026, two new **fixed** model families were actually trained on the archived, real NYC 311 aggregate counts. This is separate from the original paper and its saved results. It is not a replacement for the manuscript or a claim of crisis detection.

- Summary-based graph-temporal network: 5 seeds (7, 17, 27, 37, 42).
- Learned temporal STGNN: 3 seeds (7, 17, 27), CPU PyTorch.
- Comparators: calibrated 48-hour persistence, weekly seasonal persistence, strong histogram gradient boosting (HistGB), matched identity graph, category-preserving shuffled graph, and geographic network without the persistence skip. The original archived seed-42 GCN–GRU checkpoint was separately evaluated on the new window without retraining.
- All scripts, actual run outputs, per-seed metrics and tests are in this branch. No original research outcomes were overwritten.

**Main finding:** the new temporal representation improves the old Jan–Jul 2026 benchmark substantially, but geographic information gives only a small, uncertain incremental advantage. A graph-enhanced tree baseline has the highest fresh-window AP, so a paper must compare against it, not simply claim that a neural graph model is best.

## Evaluation and provenance

The original 2024–25 and Jan–Sep 2026 CSVs matched their manifest SHA-256 exactly. The 80 frozen nodes represent 20 ZIPs × four complaint types. The original 48-hour label is unchanged: at end of day t, predict whether the sum of counts on t+1 and t+2 **strictly exceeds** the 75th percentile of that node's training-only future 48-hour counts.

| Split | Forecast anchor dates | Anchors | Purpose |
|---|---|---:|---|
| Train | 2024-01-28 – 2025-05-23 | 482 | Fit model, scaler, node cutoffs; 48-hour label embargo |
| Validation | 2025-05-26 – 2025-09-10 | 108 | Choose neural checkpoint and each F1 threshold |
| Historical development test | 2025-09-13 – 2025-12-29 | 108 | Previously inspected; not fresh confirmation |
| Jan–Jul 2026 | 2026-01-01 – 2026-07-29 | 210 | Exploratory only; continuity sensitivity subset |
| Jan–Sep 2026 | 2026-01-01 – 2026-09-28 | 271 | Exploratory only; includes known source break |
| New Oct–Nov 2026 | 2026-10-01 – 2026-11-28 | 59 | Fixed candidate evaluation; 40 stable nodes, 2,360 cases |

**New-window protocol.** Before inspecting Oct–Nov outcomes, candidate code and coverage rule were frozen in commits [ace9b132](https://github.com/mirzasadbaig/CivicPulse-STGNN/commit/ace9b132ad13e69c98045bd3d31c57f250a34920) and [ba4c1445](https://github.com/mirzasadbaig/CivicPulse-STGNN/commit/ba4c144544e887879726bc385b30b054aa4aa0f4). Models were trained only on the earlier training split and checkpoint/threshold choices used only 2025 validation, with one evaluation of each frozen family on the new official snapshot. This was an internal analysis freeze, not a formal public preregistration.

The exact categories **HEAT/HOT WATER** and **Street Condition** were predeclared for the new primary estimand if present citywide in each consecutive seven-day block (including the final partial block). Both passed. The known discontinuity categories **Water System** and **Sewer** were absent in every block; their missing labels do not imply zero underlying demand. We do not relabel their replacements without verification. All-category scores in the JSON/CSV are explicitly source-break diagnostics, not primary evidence. The new scope is narrower than Jan–Jul and compares models only within that same fresh scope. Even with stable-category scoring, messages still use the original 80-node graph and the source-broken channels remain inputs, so distribution shift affects predictions. Future work should predeclare a missing-channel mask or stable-only model on a different holdout. Citywide weekly presence is necessary but not sufficient to establish consistent reporting. The new snapshot was downloaded retrospectively on December 31: this is untouched in this workflow, not prospective real-time forecasting, and later official revisions may change counts.

No training on October or November labels. New snapshot SHA-256: `e27b8382f016df2f082933baea9cad480fa7181e5ee638775d3fa6a57aea2466`. It was extracted from the same official NYC 311 daily aggregate query for 2026-10-01 inclusive to 2026-12-01 exclusive. All three hashes, source coverage, run environment and metrics are recorded in evidence JSON. Exact raw inputs are kept outside Git, consistent with the existing repository.

## Results

Mean of the declared neural seeds; deterministic baseline runs are single fits. **AP is average precision, not classification accuracy.** Fresh prevalence is 29.41%.

| Model | Seeds | 2025 validation AP | Jan–Jul 2026 AP / F1 | Jan–Sep 2026 AP / F1 | New Oct–Nov 2026 stable AP / F1 |
|---|---:|---:|---:|---:|---:|
| Persistence | 1 | 0.6839 | 0.6127 / 0.5761 | 0.5950 / 0.5683 | 0.5365 / 0.5096 |
| Weekly seasonal | 1 | 0.6542 | 0.5401 / 0.5350 | 0.5241 / 0.5284 | 0.4013 / 0.4019 |
| HistGB identity | 1 | 0.7704 | 0.7023 / 0.6074 | 0.6838 / 0.5859 | 0.5790 / 0.5185 |
| HistGB geographic | 1 | 0.7711 | 0.7109 / 0.6308 | 0.6895 / 0.6075 | 0.5914 / 0.5493 |
| Residual graph-temporal identity | 5 | 0.7677 | 0.7094 / 0.6244 | 0.6893 / 0.6054 | 0.5760 / 0.5552 |
| Residual graph-temporal geographic | 5 | 0.7679 | 0.7141 / 0.6368 | 0.6969 / 0.6210 | 0.5755 / 0.5627 |
| Residual graph-temporal category_shuffle | 5 | 0.7663 | 0.7087 / 0.6320 | 0.6953 / 0.6215 | 0.5750 / 0.5524 |
| Graph-temporal geographic, no residual | 5 | 0.7668 | 0.7192 / 0.6407 | 0.7019 / 0.6240 | 0.5691 / 0.5481 |
| Learned temporal residual STGNN identity | 3 | 0.7668 | 0.7088 / 0.6236 | 0.6907 / 0.6067 | 0.5352 / 0.5540 |
| Learned temporal residual STGNN geographic | 3 | 0.7684 | 0.7167 / 0.6369 | 0.7028 / 0.6247 | 0.5572 / 0.5596 |
| Learned temporal residual STGNN category_shuffle | 3 | 0.7692 | 0.7140 / 0.6322 | 0.6989 / 0.6188 | 0.5537 / 0.5629 |
| Learned temporal STGNN geographic, no residual | 3 | 0.7659 | 0.7150 / 0.6381 | 0.7030 / 0.6286 | 0.5645 / 0.5547 |
| Original archived GCN–GRU, seed 42 checkpoint | 1 | — | 0.5858 / 0.4345 | 0.5517 / 0.4112 | 0.5483 / 0.4953 |

Original published five-seed spatial GCN–GRU Jan–Jul AP/F1 was 0.6040/0.4789. The new learned residual spatial model reaches 0.7167/0.6369 in that **previously examined** window, an AP gain of +0.1127 and F1 gain of +0.1580. This is not an isolated architecture ablation: temporal features, graph handling, loss, model capacity, and threshold strategy also differ. The parent benchmark's recorded persistence AP/F1 differs slightly from this extension because its raw-margin threshold/tie rule is different; here we fit a monotone train-only probability map and tune the decision threshold on validation.

**Fresh window:** graph-temporal summary residual AP/F1 = 0.5755/0.5627 versus persistence 0.5365/0.5096. Learned spatial STGNN AP/F1 = 0.5572/0.5596. HistGB geographic has highest AP (0.5914); summary spatial residual achieves F1 0.5627, narrowly behind the learned shuffled variant's 0.5629. The original single-seed checkpoint scores 0.5483/0.4953; this is a useful fixed comparator, not a five-seed original model average.

### Uncertainty and interpretation

For the new window, use seed-averaged probabilities, paired 14-day moving-block bootstrap, 200 replicates, retaining all 40 nodes together. The ensemble difference is not the same as subtracting mean per-seed APs.

| Contrast | AP difference | Conditional 95% percentile interval |
|---|---:|---:|
| Summary geographic residual minus persistence | +0.0459 | [0.0102, 0.1149] |
| Summary geographic residual minus identity residual | +0.0041 | [-0.0161, 0.0135] |
| Learned geographic residual minus persistence | +0.0231 | [-0.0171, 0.1123] |
| Learned geographic residual minus identity residual | +0.0228 | [-0.0198, 0.0340] |

Intervals condition on particular fitted seeds, 40 frozen nodes and this short 59-day window. They do not establish generalizability or causality; the short window provides few independent 14-day blocks. No multiplicity correction or external-city inference. More temporal data and a second city are needed.

The smaller graph effect versus identity/shuffle, and no-skip models sometimes outperforming residual models, are scientifically useful negative findings. One category-preserving permutation is insufficient for a strong geography claim; it preserves category identity but can also disrupt same-ZIP alignment. For follow-up, permute the geographic channel while holding the same-ZIP channel fixed, evaluate multiple predeclared topology seeds and include degree-matched controls.

## How to study the model

1. **Define the forecast.** Let x(t,i) be count at node i and day t. Let q(i) be the training 75th percentile of x(t+1,i)+x(t+2,i). Then y(t,i)=1 if the future sum > q(i). This is elevated *recorded complaint demand*, not confirmed crisis nor underlying service need.
2. **Start with persistence.** Let m(t,i)=log(1+x(t-1,i)+x(t,i))-log(1+q(i)). Fit a logistic model only on training outcomes: p_base = sigmoid(a·m+b). If m is high, the previous 48-hour demand is near or above the future event cutoff.
3. **Temporal representation.** The summary model uses 2-, 4-, 7-, 14-, and 28-day history, slopes, variability, same-day-of-week history, node cutoff, calendar signals and category. The learned model also takes the entire 28-day threshold-relative history vector and encodes it with a two-layer feed-forward network. Both are causal in time: no observations after t enter x(t).
4. **Message passing.** Build two training-derived adjacency matrices: geographic same-category across ZIPs, and cross-category within ZIP. Row-normalize each. For node embedding h(i), the messages are g(i)=Σ_j A_geo(i,j)h(j) and c(i)=Σ_j A_zip(i,j)h(j). The learned STGNN combines h(i), g(i), c(i) in a nonlinear head.
5. **Residual correction.** logit(p)=logit(p_base)+f_theta(h,g,c). Train binary cross-entropy on historical labels. The skip supplies recent momentum and the network learns how to correct it. The no-skip control uses the same nonlinear head without the baseline logit. Identity replaces A by I; shuffle relabels within category. Neither changes targets, seeds or splits.
6. **Metrics.** AP = Σ_k(Recall_k−Recall_(k−1))·Precision_k, measuring positive ranking before thresholding. F1=2PR/(P+R), measuring threshold decisions. Brier = mean((p−y)^2), measuring probability quality. A constant negative classifier can obtain high accuracy with imbalanced events while failing to detect elevated demand; hence AP and F1 are primary. Select thresholds only on validation.

### Hands-on learning tasks

- Week 1: Read `src/data.py`, reproduce one node's target cutoff manually, sketch a timeline showing why the two-day embargo prevents training/validation target overlap. Use one real node's data with no new model.
- Week 2: Run the summary script on historical data using `--seeds 7` for a fast exploratory exercise. Explain the persistence margin, train logistic baseline, and each of the lag/trend features. Reproduce the geographic row normalization and check one message by hand.
- Week 3: Read `learned_temporal_stgnn.py`, inspect the dimensions [N,28] → [N,16] and [N,32] → [N,32] graph messages. Trace sigmoid, binary cross-entropy, gradient descent and AdamW. Compare identity versus geographic in a new development run; do not tune against October–November.
- Week 4: Draft falsifiable hypotheses and design the next locked evaluation. Compare multiple graph controls, calibration stability and a second city/source-consistent future window. Avoid selecting the best test result after seeing all scores. Report unsuccessful hypotheses too.

## Reproduce

From repository root on an environment with NumPy, pandas, SciPy, scikit-learn, threadpoolctl and (for learned model) CPU PyTorch installed:

```bash
python -m pytest -q tests/test_research_protocol.py
# Historical research development only (safe to experiment without reusing new-window outcomes):
python -m research.persistence_graph_summary --past data/nyc_daily_2024_2025.csv --future data/nyc_daily_2026_jan_sep.csv --seeds 7

# Exact frozen recipes below; use only for replication, not tuning.
python -m research.persistence_graph_summary --past data/nyc_daily_2024_2025.csv --future data/nyc_daily_2026_jan_sep.csv --new-snapshot data/nyc_daily_2026_oct_nov_new.csv --output research/results/summary_graph_temporal.json
python -m research.learned_temporal_stgnn --past data/nyc_daily_2024_2025.csv --future data/nyc_daily_2026_jan_sep.csv --new-snapshot data/nyc_daily_2026_oct_nov_new.csv --output research/results/learned_temporal_stgnn.json
python -m research.original_frozen_oct_nov --past data/nyc_daily_2024_2025.csv --future data/nyc_daily_2026_jan_sep.csv --new-snapshot data/nyc_daily_2026_oct_nov_new.csv --checkpoint data/frozen_spatial_seed42.pt --output research/results/original_frozen_oct_nov.json
```

The original seed-42 checkpoint is in the existing project archive under `results/strict_2026_holdout/frozen_spatial_seed42.pt`; its SHA is recorded in the comparator JSON. The original script was run on exact checkpoint/archives, then its paths adapted to CLI options. The CLI-adapted code compiles; the resulting unchanged numerical routine has not been rerun on the new snapshot. The first two script executions used the identical committed code with `src/data.py` byte-matched to main. Two preprocessing tests passed on synthetic inputs; those tests are not performance evidence.

Run environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, CPU PyTorch 2.16.0+cpu. Numeric results can differ by environment. The JSON outputs and `research/results/all_metrics.csv` include all seed runs and thresholds, including no-skip and negative findings. Do not upload new raw datasets to Git just for reproduction; archive them separately with hashes/provenance.

## Publication direction

A defensible paper can ask: **Does persistence-aware temporal representation improve short-horizon municipal complaint-demand forecasting under distribution shift, and how much additional value comes from static geographic graph messages?** The current results support studying the first question, not a universal graph superiority claim. Before submitting:

- Establish consistent category mapping or explicitly limit the estimand; lock a genuinely new test window and/or second city.
- Fit original GCN–GRU, proposed architectures and strong non-graph baselines at matched seeds, splits, label cutoffs and feature sets. Add multiple geography-only randomizations and bootstrap paired differences, with confidence intervals and fresh scopes.
- Document all model variants, exact data hashes, coverage anomalies, temporal cutoffs, thresholds, seed variability and AI assistance. Keep current manuscript's reported evidence untouched until a transparent revision is agreed with the supervisor.
- Read a primary 311 demand-prediction study ([Xu et al., adaptive space-time kernel, 2017](https://doi.org/10.1016/j.apgeog.2017.10.012)), the [STGCN paper](https://ijcai.org/proceedings/2018/505), and [Graph WaveNet](https://ijcai.org/proceedings/2019/264). These are background and comparison directions, not implementations claimed in this branch.
