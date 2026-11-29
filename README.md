# realized-volatility-prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Stridasaurus/realized-volatility-prediction/blob/main/notebooks/colab_bootstrap.ipynb)

**Can a small LSTM beat HAR at forecasting SPY realized volatility?**

MTH 5320 Deep Learning, Project 2 — Strider Settgast. Written report dated
2026-07-06.

**Status: experiments complete; named follow-on work not started.**

The targets are daily range-based *variance proxies* for one ETF (SPY). HAR's
reputation was earned on high-frequency realized variance, which this project
does not have. With only the history of the total-variance target, a small
LSTM does not beat HAR. The same network, with the same frozen
hyperparameters, beats HAR on both targets and both horizons once it also
sees returns, volume, and VIX. On total variance that network also beats the
history-only network, with architecture and hyperparameters held fixed: the
gain is carried by the information set. Details, caveats, and every p-value
are in [`REPORT.md`](REPORT.md) ([PDF](REPORT.pdf)). Design rules are in
[`MANIFESTO.md`](MANIFESTO.md). If this page and the report disagree, the
report and the committed `metrics.json` files are the record.

## The problem

Volatility is forecastable, and a very small regression is the usual bar.
HAR (Corsi, 2009) predicts variance from three lags of itself: yesterday, a
trailing week, and a trailing month. It is famously hard to beat. That record
was earned on high-frequency realized variance, the sum of squared intraday
returns.

This project has daily bars only: SPY open, high, low, close, and volume from
Stooq, plus daily CBOE VIX, frozen in a checksummed snapshot that ends
2026-06-30. Experiments read that snapshot. They do not download prices. Two
variance targets are built from it (models fit the log, then scores are
computed in variance units):

- **Total variance (TV), primary.** Rogers–Satchell variance for the session,
  plus the squared overnight (close-to-open) return. The object is variance
  over the whole day.
- **Open-to-close variance (OC), secondary.** Garman–Klass. The object is the
  trading session only. An OC result is not a result about the full day.

Three questions:

1. Is HAR the strongest model on these proxies, against a pre-specified
   classical set: persistence, an exponentially weighted moving average
   (EWMA), an autoregression on the log target, and GARCH(1,1)?
2. Does a small LSTM improve on HAR?
3. If there is a gain, does it come from the network or from extra inputs?

## How the comparison was run

- **Time order is fixed.** Train 2005–2017, validation 2018–2019, test
  January 2020 through June 2026 (1,630 one-day forecasts; 1,626 at the
  five-day horizon). The series is never shuffled. An embargo of 66 trading
  days keeps a lookback window from crossing a split. Inside the test span
  every model, including HAR, is refit each month on a rolling window the
  length of the original training sample (78 folds).
- **The five-day target** is the average variance over the next five trading
  days, forecast in one step. It is not five iterated one-day forecasts.
- **Hyperparameters were chosen once**, in a 50-trial Optuna search on TV at
  the one-day horizon, using train and validation only, and then frozen: one
  LSTM layer, 100 hidden units, sequence length 28, trained on the QLIKE
  loss. That same setting was reused for the five-day horizon and for OC.
  Reuse can only handicap the network. It is what makes "what changed?" a
  single-factor question.
- **Two input sets, one network.** *RV-only* is the log target at lags 0–21,
  plus 5-day and 22-day log aggregates — the same kind of history HAR sees.
  *RV+aux* adds variables known at that day's close and registered before the
  test pass: SPY's daily return, absolute return, overnight return, and a
  volume ratio; log VIX, the change in VIX, and a VIX-implied daily variance.
- **QLIKE ranks the models.** It is a loss for variance forecasts that
  penalizes under-forecasting risk more than over-forecasting it. Lower is
  better. RMSE is reported next to it and is not the ranking rule.
- **A claimed edge has two bars.** Diebold–Mariano tests, with the
  Harvey–Leybourne–Newbold small-sample correction and HAC standard errors,
  on the 10-seed ensemble mean, and the same sign of the loss gap in at least
  80% of seeds. The writeup lists every pairwise p-value.

## Findings

Out-of-sample QLIKE on the test span. Network numbers are 10-seed ensemble
means. Lower is better.

![Out-of-sample QLIKE. HAR in blue, the history-only LSTM in green on the total-variance target, and the LSTM with auxiliary features in orange.](results/report/figures/fig1_headline_qlike.png)

*Test-span QLIKE under frozen hyperparameters. The history-only LSTM is shown
for total variance, where that comparison was run. Source:
[`results/report/figures/fig1_headline_qlike.png`](results/report/figures/fig1_headline_qlike.png).*

**HAR is the strongest classical model here, with one tie.** It has the
lowest QLIKE of the classical set on every target and horizon, and it beats
persistence, EWMA, and the log autoregression at conventional significance.
On total variance it also leads GARCH(1,1) numerically, and that difference
is not distinguishable (p = 0.64 at one day, p = 0.37 at five days). GARCH
forecasts total return variance, so a GARCH-versus-OC comparison mixes two
objects; the report flags those cells.

**Given only volatility history, the LSTM matches HAR and does not beat it.**
On total variance: one-day QLIKE 0.4726 (LSTM) vs 0.4766 (HAR), p = 0.585,
with the LSTM lower in 6 of 10 seeds; five-day QLIKE 0.2917 vs 0.2877,
p = 0.667, with HAR lower in 9 of 10 seeds. That null is a result. It is
also the control for the next comparison. This history-only arm was run on
total variance.

**Adding the other market variables reverses the null, with the network held
fixed.**

| Block | LSTM (RV+aux) | HAR | Change in QLIKE | p vs HAR | Seeds |
|---|---:|---:|---:|---:|---:|
| Total variance, 1 day | 0.3962 | 0.4766 | −16.9% | 4.9×10⁻⁸ | 10/10 |
| Total variance, 5 day | 0.2361 | 0.2877 | −17.9% | 1.9×10⁻⁴ | 10/10 |
| Open-to-close, 1 day | 0.3160 | 0.3805 | −16.9% | 3.7×10⁻⁷ | 10/10 |
| Open-to-close, 5 day | 0.2172 | 0.2677 | −18.9% | 9.7×10⁻⁵ | 10/10 |

On total variance the auxiliary-feature network also beats the history-only
network directly (one-day p = 7.2×10⁻⁹, five-day p = 4.3×10⁻⁵, both 10/10
seeds). Architecture and hyperparameters did not change between those two
runs. The open-to-close blocks compare the auxiliary-feature network with
HAR. They do not include a history-only LSTM.

Two readings the headline percentage does not survive:

- **RMSE, the secondary metric, does not agree in every block.** It favors
  the network on total variance and is essentially tied for open-to-close at
  one day. At open-to-close, five days, RMSE favors HAR (1.54×10⁻⁴ vs the
  network's 1.64×10⁻⁴) while QLIKE favors the network. Ranking stays on
  QLIKE.
- **The QLIKE gap has the same sign in every tabulated slice of the test
  span, and several slices are weak on their own.** For 2020, 2021, 2022, and
  2023–2026, across both targets and both horizons (16 cells), the
  auxiliary-feature network's mean QLIKE is lower than HAR's, with 90–100%
  seed agreement in each cell. In five of the sixteen cells the p-value is
  between 0.05 and 0.56. The slice dates were not pre-registered, so those
  tests are descriptive. The cumulative gap over the full span is in
  [`fig4_cum_qlike_diff.png`](results/report/figures/fig4_cum_qlike_diff.png).
  Forecasts plotted against the realized series:
  [`fig3_test_span_vol.png`](results/report/figures/fig3_test_span_vol.png).

**On volatility history alone, the network needs a long sample to tie HAR.**
A window-length check (total variance, one day, five development seeds,
separate from the 10-seed headline runs) has HAR ahead at about two years of
history (p = 7.6×10⁻⁷). HAR still has the lower QLIKE at about five years
(p = 0.084). The two are indistinguishable at the full window of about 12.6
years used in the main runs (p = 0.50). The check is about the history-only
model. A short-window run of the auxiliary-feature model was not done.
[`fig2_decay_curve.png`](results/report/figures/fig2_decay_curve.png).

## Limits of the claim

- The 17–19% figures are relative reductions in QLIKE. They are not returns.
  No transaction-cost or volatility-targeting backtest was run.
- One network family, one asset, hyperparameters tuned only for total
  variance at the one-day horizon. The result is a lower bound on signal
  beyond HAR for this setup. No forecastability ceiling was estimated, and
  there was no architecture search.
- Many pairwise tests are reported together. The headline p-values are small.
  They are not a family-wise error correction. A model confidence set was
  not computed.
- TV statements refer to the total-variance proxy. OC statements refer to
  the trading session.

## Status

**Experiments complete; named follow-on work not started.**

Stages 0–2 are in the repo: the classical field, the history-only network,
the auxiliary-feature comparison, the written report (2026-07-06), and the
slide deck (2026-07-08). The metrics, predictions, and configs those
documents cite are committed under [`results/`](results/).

Stage 3 in [`MANIFESTO.md`](MANIFESTO.md) has not been run. That list is a
forecastability floor for each proxy, high-frequency realized variance, more
than one asset, a model confidence set, and a separate study of trading
costs. The design treats Stage 2 as a stopping point those extensions can
build on. Nothing here presents them as done.

## Materials

| | |
|---|---|
| Report | [`REPORT.md`](REPORT.md), [`REPORT.pdf`](REPORT.pdf) |
| Slides | [`presentation/slides.html`](presentation/slides.html) — one HTML file, figures embedded. Open it in a browser. GitHub's file view shows the source. Notes: [`presentation/speaker_notes.md`](presentation/speaker_notes.md). |
| Design | [`MANIFESTO.md`](MANIFESTO.md) |
| Figures | [`results/report/figures/`](results/report/figures/) |
| Run records | [`results/`](results/) — `config.json`, `metrics.json`, and `preds.parquet` for each run |
| Specs | [`specs/`](specs/) |

## Running the code

Shared definitions — targets, features, the splitter, QLIKE, the
Diebold–Mariano test, the classical models, and the LSTM — live in
[`src/`](src/). Drivers:
[`scripts/run_stage0.py`](scripts/run_stage0.py),
[`scripts/run_stage1.py`](scripts/run_stage1.py),
[`scripts/run_stage2.py`](scripts/run_stage2.py).
[`scripts/make_report_assets.py`](scripts/make_report_assets.py) rebuilds the
report tables and figures from the committed artifacts, without training.

The Colab badge opens
[`notebooks/colab_bootstrap.ipynb`](notebooks/colab_bootstrap.ipynb). That
notebook clones the repo, installs dependencies, runs the tests, and calls
the Stage 1 driver (the hyperparameter search, and the history-only
comparison against HAR). It does not run the auxiliary-feature experiment.
Local environment notes are in [`CLAUDE.md`](CLAUDE.md). Tests:
`python -m pytest`. License: GPL-3.0 ([`LICENSE`](LICENSE)).
