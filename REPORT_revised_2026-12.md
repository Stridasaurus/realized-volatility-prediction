# Can a Small LSTM Beat HAR? Honest Measurement of a Deep-Learning Edge in Daily Range-Based Volatility Forecasting

**MTH 5320 Deep Learning — Project 2**\
Strider Settgast · course submission 2026-07-06 · **revised December 2026**\
Repository: `realized-volatility-prediction` (code, frozen data snapshot, and all result artifacts)

> **Revised version.** This is a corrected revision of the course report, prepared in December 2026. The original submission is preserved unchanged as `REPORT.md` / `REPORT.pdf` (also frozen on the branch `archive/course-submission-2026-07-06`). No experiment was re-run and no pre-registered result changed. The revision corrects the abstract's p-value range, withdraws claims the experiments did not support (economic significance; "none of the edge comes from the architecture"; 17% as a lower bound), tightens several statements about regimes and scope, and adds one clearly labelled post-hoc check (§4.5). A list of every change is in Appendix A.

---

## Abstract

We test whether a small LSTM can out-forecast the HAR model on daily SPY range-based volatility targets, under a validation protocol designed to make self-deception structurally difficult: a frozen, checksummed data snapshot; chronological walk-forward evaluation with an embargo; hyperparameters tuned once and frozen before any test contact; 10-seed ensembles; and Diebold–Mariano inference pre-specified in committed design documents, with all p-values reported together. Three findings. **(1)** HAR is confirmed as the bar to beat: it tops a pre-specified classical field (persistence, EWMA, AR(1), GARCH(1,1)) on every target/horizon block, with only GARCH statistically indistinguishable on the total-variance target. **(2)** Given only the target's own history, the LSTM shows no detectable edge (p = 0.585 and 0.667 at h=1 and h=5). **(3)** Adding a small set of pre-registered auxiliary features (SPY returns and volume, VIX-derived) to the *same frozen architecture and hyperparameters* produces a large, robust edge over HAR on **every** target and horizon tested: QLIKE reductions of 17–19% (95% intervals roughly 8–28%), DM p-values from 4.9×10⁻⁸ to 1.9×10⁻⁴, with 100% seed agreement. On the TV target the RV+aux model also beats the RV-only model decisively, so the auxiliary information is necessary for the edge in this design. The design did not include a linear benchmark given the same auxiliary information; a post-hoc augmented-HAR check (§4.5, not pre-registered) recovers about 71–91% of the network's improvement linearly, with the network keeping a smaller, significant advantage at h=1 only. The sign of the edge is the same in every calendar sub-period of the test span (COVID 2020, calm 2021, the 2022 bear, 2023–26 recovery), though five of the sixteen sub-period cells are not individually significant. A training-window decay study shows the RV-only network needs nearly all ~12.6 years of available history to match HAR. All results replay from committed artifacts without retraining.

---

## 1. Research questions

Volatility is highly forecastable, and HAR — three OLS terms on daily, weekly, and monthly lagged volatility — is famously hard to beat (Corsi, 2009). That reputation was earned on high-frequency realized variance; this project is constrained to daily OHLC data, so its targets are daily *range-based* variance proxies, a distinct estimator family. "Does HAR's dominance transfer?" is untestable by any single project (dominance is a claim about the whole competitor field of the literature), so the questions were scoped to what this design can actually answer:

1. **Is HAR the strongest classical model here**, against a pre-specified field — persistence, EWMA, AR(1) on log-target, GARCH(1,1)?
2. **Can a small LSTM add signal beyond HAR?**
3. **Where does any edge live?** — pre-registered cuts by *source* (features vs architecture), *horizon*, *target*, and *regime*.

A single model family only ever establishes a **lower bound** on extractable signal; no ceiling claim is made anywhere in this report. A rigorously validated tie would have been a real result; the project pre-committed to reporting wherever the numbers landed.

## 2. Data and targets

**Data.** One asset (SPY), daily OHLCV from Stooq plus daily CBOE VIX OHLC, frozen as a committed, SHA-256-checksummed snapshot with a pinned end date of **2026-06-30**. No module pulls live data at experiment time. (Stooq login-gates CSV export; the SPY leg is a manual export from a logged-in session, canonicalized and checksummed by `scripts/freeze_snapshot.py` — a ratified amendment that leaves the freeze-and-checksum contract unchanged.) Returns and the overnight leg use the adjusted price basis throughout; adjusted and raw prices are never mixed inside one estimator.

**Targets.** Both are daily *variances* (never volatilities), modeled in log space and exponentiated back for scoring:

- **TV (primary), total daily variance:** per-day Rogers–Satchell (Rogers & Satchell, 1991) + squared overnight (close-to-open) return. Approximately conditionally unbiased for *total* daily variance — the Patton (2011) property that licenses QLIKE ranking and DM inference for it. Not adjustment-invariant (the overnight leg crosses ex-dividend boundaries), hence the adjusted basis requirement.
- **OC (secondary), open-to-close variance:** per-day Garman–Klass (Garman & Klass, 1980). Conditionally unbiased for the *trading session* only; every OC claim in this report is scoped to that object and never extended to total daily volatility.

Calibration diagnostics (S8) checked both proxies against squared-return benchmarks on the train span and passed within the pre-set tolerance band [0.8, 1.25].

## 3. Methodology

### 3.1 Splits, retraining, and leakage control

Chronological three-way split: **train 2005–2017, validation 2018–2019, test 2020 → 2026-06-30**, with an embargo gap auto-resolved to the maximum model lookback (66 trading days) so no lookback window straddles a boundary (the embargo is taken from the end of each earlier segment, so training ends 2017-09-26 and validation ends 2019-09-26). Inside the test region, models are re-fit on a **monthly walk-forward** cadence (78 folds) using a **fixed-length rolling window** equal to the initial train span (3,167 trading days) — a finite-memory scheme that keeps re-estimated forecast comparisons within the Giacomini–White framework (Giacomini & White, 2006). Tuning touched train/validation only; the test region was touched exactly once per pre-registered experiment.

Leakage is controlled by construction and by test: every feature at day *t* uses only information known at the close of *t* (verified by a future-perturbation test: perturbing data after *t* must leave the day-*t* feature unchanged); scalers are fit on training indices only; the series is never shuffled. All shared logic — one splitter, one QLIKE/RMSE/DM implementation, both target constructions — lives in a single tested library (`src/`, 116 passing tests), so no two experiments can disagree on definitions.

### 3.2 Models

**Classical field** (research question 1): persistence (today's value; at h=5, the trailing 5-day mean), EWMA on the lagged target (decay fit on train; the RiskMetrics EWMA convention, J.P. Morgan/Reuters, 1996), AR(1) on the log-target, **HAR** fit on the log-target with the lognormal back-transform (pre-registered; Corsi's (2009) level-space HAR is not fielded), and GARCH(1,1) (Bollerslev, 1986) fit on close-to-close returns. GARCH's forecast object is *total* return variance, so it is properly scored against TV; where shown against OC the object mismatch is flagged in the table.

**Network:** a deliberately small LSTM (Hochreiter & Schmidhuber, 1997; frozen family — the enemy at this data scale is overfitting, not lack of capacity), trained on the QLIKE-with-floor loss directly. The MSE-of-log fallback never triggered — all 10 seeds trained on QLIKE in every experiment. Training is CPU-only with full seeding for determinism.

### 3.3 Tuning and frozen controls

Hyperparameters were tuned **once**, with a 50-trial Optuna (Akiba et al., 2019) search on the TV target at h=1, using train/validation data only, and then frozen (best validation QLIKE 0.4027):

| hidden | layers | dropout | lr | weight decay | batch | seq. length |
|---|---|---|---|---|---|---|
| 100 | 1 | 0.096 | 3.6×10⁻⁴ | 4.8×10⁻⁵ | 64 | 28 |

Two reuse decisions are design choices and should be read as such. **First, the h=1-tuned hyperparameters were reused unchanged for h=5 — h=5 was never tuned separately.** **Second, the same frozen set was reused unchanged on the OC target.** Both reuses can only *handicap* the network, never manufacture an edge, and they are what keeps the comparisons controlled: across the RV-only and RV+aux experiments the architecture, hyperparameters, window length, and retrain cadence are identical, so the only varying factor is the feature set — which is exactly what makes "where does the edge live" interpretable. Any gain under frozen HPs is a conservative lower bound. The freeze commit predates all test-region contact and serves as an internal pre-registration (a timestamped commit in the project repository, not an entry in a public registry).

### 3.4 Feature sets

- **RV-only:** lagged log-target (lags 0–21) plus 5-day and 22-day log aggregates — the same information HAR sees, in flexible form.
- **RV+aux:** the RV-only set plus a pre-registered auxiliary menu, frozen before any Stage-2 test contact — **Tier 2:** SPY daily return, |return|, overnight return, volume ratio; **Tier 3:** log VIX, VIX change, VIX-implied daily variance (VIX defined per the Cboe (n.d.) methodology). Each feature is close-of-day-available and never revised.

### 3.5 Evaluation and inference

**QLIKE** in variance space is primary (it penalizes under-forecasting risk, the costly direction, and is ranking-robust to proxy noise under conditional unbiasedness); **RMSE** is reported alongside. Predictions are floored at a pre-specified positive value fixed at data freeze (TV 3.667×10⁻⁶, OC 2.607×10⁻⁶) and the floor bind-rate is logged every run. Headline numbers use **10 seeds**; the pre-specified object of inference is the **seed-ensemble mean** prediction sequence. Significance uses **Diebold–Mariano** (Diebold & Mariano, 1995) **with the Harvey–Leybourne–Newbold small-sample correction** (Harvey, Leybourne, & Newbold, 1997) and HAC (Bartlett) variance with lag 7 ≥ h−1 (the HLN factor was derived for the unweighted long-run variance estimator; applying it with Bartlett weights is a common approximation) (the h=5 target is a 5-day average, so daily loss differentials are serially correlated by construction). A claimed edge requires DM **p < 0.05 on the ensemble mean *and* a same-sign per-seed mean loss differential in ≥ 80% of seeds** (criterion S6). All DM p-values are reported together — never a curated subset.

## 4. Results

The test span is 2020-01 → 2026-06 (n = 1,630 forecasts at h=1; 1,626 at h=5). All tables are out-of-sample, seed-ensemble means over 10 seeds for the LSTMs.

### 4.1 The bar is real: HAR tops the classical field (Q1)

| Model | TV h=1 QLIKE | TV h=5 QLIKE | OC h=1 QLIKE | OC h=5 QLIKE |
|---|---|---|---|---|
| Persistence | 1.0239 † | 0.4275 | 0.6803 † | 0.3904 |
| EWMA | 0.5597 | 0.3654 | 0.4756 | 0.3483 |
| AR(1) log | 0.5728 | 0.3476 | 0.4290 | 0.3048 |
| GARCH(1,1) | 0.4822 | 0.2993 | 0.4731 ‡ | 0.3410 ‡ |
| **HAR (log)** | **0.4766** | **0.2877** | **0.3805** | **0.2677** |

† persistence at h=1 tripped the floor bind-rate flag (0.49% TV / 0.37% OC of predictions floored, above the 0.1% S8 threshold) — its h=1 QLIKE should be read with that caveat. ‡ GARCH forecasts total return variance; scoring it against OC is an object mismatch, flagged per protocol.

DM vs HAR, all sixteen p-values (positive mean loss differential = HAR better):

| vs HAR | TV h=1 | TV h=5 | OC h=1 | OC h=5 |
|---|---|---|---|---|
| Persistence | 2.9×10⁻¹⁴ | 1.6×10⁻⁶ | 1.6×10⁻¹⁵ | 7.4×10⁻⁷ |
| EWMA | 4.0×10⁻⁶ | 1.1×10⁻⁴ | 2.9×10⁻⁷ | 1.8×10⁻⁴ |
| AR(1) log | 1.3×10⁻⁵ | 3.6×10⁻⁵ | 3.8×10⁻⁴ | 1.6×10⁻³ |
| GARCH(1,1) | 0.637 | 0.370 | 7.5×10⁻⁷ ‡ | 4.5×10⁻⁴ ‡ |

HAR beats everything significantly except GARCH on TV, where it leads numerically but the difference is statistically indistinguishable (p = 0.64 and 0.37). "HAR is hard to beat" is therefore a *finding on this target*, not imported folklore — and HAR is the correct benchmark for the network.

### 4.2 No detectable edge from the architecture alone: the RV-only LSTM (Q2, part 1)

With only target history as input, the tuned LSTM neither beats nor loses to HAR:

| TV target | LSTM (RV-only) QLIKE | HAR QLIKE | DM stat | p | seed agreement |
|---|---|---|---|---|---|
| h=1 | 0.4726 | 0.4766 | −0.55 | 0.585 | 60% |
| h=5 | 0.2917 | 0.2877 | +0.43 | 0.667 | 90% (favoring HAR) |

Neither horizon comes near the S6 criterion. RMSE agrees (HAR slightly better on both). This is a non-significant result, not a demonstration of equivalence: the DM test cannot show that the two models are equally accurate, only that no difference was detected. It is consistent with the classical-field result: given the same information HAR uses, a flexible sequence model reached HAR-level performance and no detectable improvement.

### 4.3 The auxiliary features reverse the null decisively (Q2, part 2)

Adding the pre-registered Tier 2+3 auxiliary features to the *identical* frozen architecture and hyperparameters:

![Headline out-of-sample QLIKE](results/report/figures/fig1_headline_qlike.png)

| Block | LSTM (RV+aux) | HAR | ΔQLIKE | DM stat | p vs HAR | seed agreement |
|---|---|---|---|---|---|---|
| TV h=1 | **0.3962** | 0.4766 | −16.9% | −5.48 | 4.9×10⁻⁸ | 100% |
| TV h=5 | **0.2361** | 0.2877 | −17.9% | −3.74 | 1.9×10⁻⁴ | 100% |
| OC h=1 | **0.3160** | 0.3805 | −16.9% | −5.11 | 3.7×10⁻⁷ | 100% |
| OC h=5 | **0.2172** | 0.2677 | −18.9% | −3.91 | 9.7×10⁻⁵ | 100% |

Every block clears the S6 criterion (p < 0.05 and ≥ 80% seed agreement) by a wide margin, with unanimous seed agreement. As interval estimates, the relative QLIKE reductions are TV h=1 16.9% (95% CI 10.8–22.9%), TV h=5 17.9% (8.5–27.3%), OC h=1 16.9% (10.4–23.4%) and OC h=5 18.9% (9.4–28.4%), using the same HLN-scaled HAC standard error as the DM test (`results/posthoc_harx/metrics.json`). RMSE (secondary) also favors the network on TV (h=1: 5.00×10⁻⁴ vs 5.14×10⁻⁴; h=5: 3.76×10⁻⁴ vs 4.02×10⁻⁴) and is essentially tied at OC h=1; at OC h=5 RMSE favors HAR (network 1.64×10⁻⁴ vs HAR 1.54×10⁻⁴) while QLIKE strongly favors the network — consistent with the network winning where QLIKE weights accuracy (avoiding under-forecasts of risk) rather than on symmetric squared error. We report both and rank on the pre-specified primary.

![Forecasts vs realized volatility over the test span](results/report/figures/fig3_test_span_vol.png)

### 4.4 Where the edge lives (Q3, pre-registered cuts)

**Source — the auxiliary information is necessary.** The RV+aux network also beats the RV-only network head-to-head on TV: h=1 p = 7.2×10⁻⁹ (DM −5.82), h=5 p = 4.3×10⁻⁵ (DM −4.10), both 100% seed agreement (this comparison was run on TV only). Combined with §4.2, this shows that, with the architecture held fixed, adding the auxiliary features is what produces the edge over HAR. It does **not** show that the architecture contributes nothing: the pre-registered design never gave a *linear* model the same auxiliary features, so it cannot separate "the information" from "the network's use of the information." No ablation within the auxiliary menu was run either, so nothing is claimed about which auxiliary features matter most. §4.5 reports a post-hoc check of this question.

**Horizon — present at both.** The edge survives the harder h=5 task at nearly the same relative size (−17.9% vs −16.9% QLIKE), despite h=5 reusing hyperparameters tuned at h=1.

**Target — present on both.** The story does not change when overnight variance enters the target (TV) or is excluded (OC); relative improvements are 17–19% everywhere.

**Regime — same sign in every sub-period.** QLIKE by test-span regime, TV h=1 (DM vs HAR, HAC lag 7; sub-period boundaries are calendar years matching the protocol's description of the span — COVID, calm, 2022 bear, recovery — but were not pre-registered as dates, so these p-values are descriptive):

| Regime (TV h=1) | n | HAR | LSTM (RV-only) | LSTM (RV+aux) | aux ΔQLIKE | p (aux vs HAR) | seed agr. |
|---|---|---|---|---|---|---|---|
| COVID 2020 | 253 | 0.6911 | 0.6736 | **0.5161** | −25.3% | 0.009 | 100% |
| Calm 2021 | 252 | 0.4906 | 0.4831 | **0.3976** | −18.9% | 0.002 | 100% |
| Bear 2022 | 251 | 0.3924 | 0.3548 | **0.3202** | −18.4% | 0.037 | 100% |
| Recovery 2023–26 | 874 | 0.4346 | 0.4453 | **0.3828** | −11.9% | 9.8×10⁻⁵ | 100% |

The same pattern holds on the other three blocks: the RV+aux mean loss differential is negative (network better) in **all 16 regime × block cells** with 90–100% seed agreement in every cell; per-regime significance at h=5 and in the 2022 bear is weaker (p between 0.05 and 0.56 in five of the sixteen cells) as expected from ~250-observation sub-samples with overlapping h=5 losses (full table: `results/report/regime_cut.json`). The largest relative gain is in the COVID regime — the network is at its best exactly where HAR is at its worst — but the edge is *not* a single-crisis artifact:

![Cumulative QLIKE differential](results/report/figures/fig4_cum_qlike_diff.png)

The cumulative loss differential rises across the whole six-and-a-half-year span, and each sub-period ends with a net gain, though there are short local reversals. The gain is concentrated: at h=1 the ten largest single-day differentials (0.6% of test days) account for about 45% of the cumulative QLIKE gain on both targets, the largest being the forecast made on 2020-02-21 for the first COVID sell-off. The edge does not rest on those days alone: the network has the lower loss on 55–57% of days, and the mean differential stays in the network's favor after trimming the top and bottom 1% of days.

**Training-window decay — why the frozen window mattered.** Re-running the RV-only comparison (TV h=1, the five development seeds rather than the ten headline seeds) at three rolling-window lengths:

![Training-window decay curve](results/report/figures/fig2_decay_curve.png)

At ~2 years of history HAR beats the network decisively (QLIKE 0.485 vs 0.598, p = 7.6×10⁻⁷); at ~5 years HAR still leads (p = 0.084); only at the full ~12.6-year frozen default does the network reach parity (p = 0.50). The RV-only network needs nearly all available history just to tie a 3-parameter regression on the same information. The decay study was not run for the RV+aux network, so this says nothing directly about how much history the auxiliary-feature model needs.

### 4.5 Post-hoc check (added December 2026, not pre-registered): a linear model with the same auxiliary information

To test the attribution in §4.4, two augmented log-HAR regressions were fit with exactly the HAR machinery of §3.2 (same 78 monthly folds, same rolling window, same OLS on the log label with lognormal back-transform, same floors, same DM-HLN test with HAC lag 7): **HAR-VIX**, adding log VIX (the HAR-with-implied-volatility form studied by Busch, Christensen, & Nielsen, 2011), and **HAR-X**, adding all seven Tier 2+3 auxiliary features the network received, entered linearly. Neither was tuned. The script (`scripts/posthoc_harx.py`) reproduces the committed HAR forecasts exactly before adding features, and it compares against the committed RV+aux network predictions; no network was retrained.

| Block | HAR | HAR-VIX | HAR-X | LSTM (RV+aux) | share of LSTM gain reached by HAR-X | LSTM vs HAR-X: p (seed agr.) |
|---|---|---|---|---|---|---|
| TV h=1 | 0.4766 | 0.4256 | 0.4199 | **0.3962** | 71% | 0.017 (100%) |
| TV h=5 | 0.2877 | 0.2545 | 0.2486 | **0.2361** | 76% | 0.12 (100%) |
| OC h=1 | 0.3805 | 0.3353 | 0.3301 | **0.3160** | 78% | 0.0034 (100%) |
| OC h=5 | 0.2677 | 0.2266 | 0.2218 | **0.2172** | 91% | 0.39 (60%) |

Both augmented regressions beat plain HAR in every block (HAR-X vs HAR p between 1.6×10⁻⁵ and 3.7×10⁻³). Most of the network's improvement over HAR (71–91%) is therefore available to a linear model that sees the same information, and log VIX alone supplies most of that (63–81%). The network keeps a further, statistically significant advantage over HAR-X at h=1 on both targets, but not at h=5. Because this comparison was designed after the results were known, it is exploratory: it qualifies the §4.4 attribution rather than replacing it. The supported reading is that the auxiliary information accounts for most of the edge, and the LSTM adds a smaller increment at the one-day horizon when it has that information.

## 5. Limitations and threats to validity

- **Multiplicity.** Many pairwise DM tests are reported; individual p-values overstate family-wise evidence. Mitigations: *all* p-values are reported together, and the four headline p-values remain below 0.05 under a Bonferroni correction even if every DM test in this report is counted as one family (the largest headline p is 1.9×10⁻⁴). A Model Confidence Set is the named upgrade.
- **DM stationarity.** The loss-differential stationarity assumption is strained by a regime-heavy test span (COVID, 2022). The regime cut is a partial check, not a fix: the loss differential has the same sign within every sub-period, but five of the sixteen sub-period cells are not individually significant. QLIKE differentials are also heavy-tailed (about 45% of the h=1 gain comes from ten days), which makes normal-approximation inference less reliable than the small p-values suggest.
- **Proxy validity.** All claims are scoped to the object each proxy is conditionally unbiased for — TV claims speak to total daily variance, OC claims to the trading session only. Both proxies passed the calibration band on train; the QLIKE floor bound on 0% of network or HAR test predictions (only persistence at h=1 tripped the flag).
- **Regime-cut boundaries** were not pre-registered as dates (the *cut itself* was); calendar years were chosen for transparency, and the per-regime p-values are labeled descriptive.
- **Conservatism of frozen HPs** cuts both ways: the reported edge is a lower bound, but per-horizon or per-target tuning was deliberately not explored, so nothing is claimed about the tuned-per-task ceiling.
- **No linear benchmark with the same information in the pre-registered design.** See §4.4 and §4.5; the attribution of the edge between information and architecture rests partly on a post-hoc check.
- **Statistical, not economic.** No transaction-cost or vol-targeting backtest was run, so no claim of economic significance is made; converting this QLIKE edge into money is a separate, specced follow-on. One asset (SPY); multi-asset robustness is future work. The forecastability *floor* of each proxy (what an ideal forecaster could achieve) was not estimated, so no ceiling claim is made.

## 6. Reproducibility

Everything replays. The repo contains the frozen snapshot (SHA-256 manifest, pinned end date), pinned requirements, the shared `src/` library with 116 passing tests (including the future-perturbation leakage test, splitter overlap/embargo checks, and DM/QLIKE fixtures), thin experiment scripts (`scripts/run_stage0.py`, `run_stage1.py`, `run_stage2.py`), and every run's `config.json` / `preds.parquet` / `metrics.json` committed under `results/`. The headline tables and all four figures in this report are regenerated from those committed artifacts — re-running **no** training — by `scripts/make_report_assets.py`, which also asserts its replayed QLIKE matches the committed values. The §4.5 post-hoc check is `scripts/posthoc_harx.py` (output `results/posthoc_harx/metrics.json`). Seeds are fixed; training is CPU-only to avoid CUDA non-determinism.

## 7. Conclusion

On daily SPY range-based volatility, HAR is confirmed as the bar to beat among classical models, and a small LSTM given only volatility history cannot beat it — a non-significant result this protocol was equally prepared to publish. The same network given a small, pre-registered set of market-state features (VIX level and change, returns, volume) beats HAR on both targets and both horizons, by 17–19% QLIKE (95% intervals roughly 8–28%) with p ≤ 1.9×10⁻⁴ and unanimous seed agreement, with the same sign in every calendar sub-period, and on TV it beats its own RV-only twin just as decisively. The supported claim: **on these targets there is statistically significant predictive information beyond HAR; it enters through the auxiliary market-state features, chiefly VIX; most of it can be captured by a linear model given the same features (a post-hoc finding), and the LSTM adds a smaller further gain at the one-day horizon.** Whether the forecast improvement has economic value was not tested.

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701

Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327. https://doi.org/10.1016/0304-4076(86)90063-1

Busch, T., Christensen, B. J., & Nielsen, M. Ø. (2011). The role of implied volatility in forecasting future realized volatility and jumps in foreign exchange, stock, and bond markets. *Journal of Econometrics*, 160(1), 48–57.

Cboe Global Markets. (n.d.). *Cboe Volatility Index (VIX) mathematics methodology*. https://cdn.cboe.com/resources/indices/Cboe_Volatility_Index_Mathematics_Methodology.pdf

Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196. https://doi.org/10.1093/jjfinec/nbp001

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.

Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545–1578. https://doi.org/10.1111/j.1468-0262.2006.00718.x

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

J.P. Morgan/Reuters. (1996). *RiskMetrics — Technical document* (4th ed.). New York: J.P. Morgan/Reuters. https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. https://doi.org/10.1016/j.jeconom.2010.03.034

Rogers, L. C. G., & Satchell, S. E. (1991). Estimating variance from high, low and closing prices. *Annals of Applied Probability*, 1(4), 504–512. https://doi.org/10.1214/aoap/1177005835

## Appendix A — Changes from the course submission (December 2026)

Confirmed errors corrected:

1. **Abstract p-value range.** The original gave 4.9×10⁻⁸ to 9.7×10⁻⁵; the headline table's largest p-value is 1.9×10⁻⁴ (TV h=5, `results/stage2_aux_compare/…/metrics.json`). Corrected to 4.9×10⁻⁸ to 1.9×10⁻⁴.
2. **"Economically meaningful" (Conclusion).** No economic test was run, and §5 of the original already said "Statistical, not economic." The claim is withdrawn.
3. **"None [of the edge] from the sequence architecture" (Abstract, §4.4, Conclusion).** The design compared the network with and without auxiliary features, but never gave a linear model the same features, so it could not support this. Reworded to what the design shows; a post-hoc check was added as §4.5.
4. **"At least 17% of QLIKE" (Conclusion).** 17% is a point estimate, not a lower bound; 95% intervals are now reported (lower ends 8.5–10.8%).
5. **"Beats its own RV-only twin just as decisively" (Conclusion), stated without scope.** That comparison was run on TV only; now scoped.
6. **"The edge holds within every sub-period" (§5).** The sign holds in all 16 cells; significance does not in 5. Reworded.

Wording tightened (not errors in the numbers): "genuine null" → non-significant result, not equivalence; "chiefly the VIX/return/volume block" (which was the entire auxiliary menu) removed; "rises steadily" qualified with the concentration of the gain in a few days; the decay-curve conclusion scoped to the RV-only network and five development seeds; "pre-registered" explained as an internal, timestamped commit; the HLN-with-Bartlett approximation noted; the RMSE comparison labelled by model; the embargo placement stated.

Added: 95% intervals for the headline QLIKE reductions; §4.5 (post-hoc augmented-HAR check); one reference (Busch, Christensen, & Nielsen, 2011). Nothing in `results/stage*` was changed, and every original number in the tables is unchanged.

