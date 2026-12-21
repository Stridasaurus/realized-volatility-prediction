"""POST-HOC diagnostic (added 2026-12, after the course submission): augmented-HAR check.

NOT part of the pre-registered protocol. The submitted report attributes the RV+aux
LSTM's edge to the auxiliary information rather than the architecture, but it never
fielded a *linear* model given the same auxiliary information. This script fits two
augmented log-HAR regressions with exactly the same machinery as the frozen HAR
baseline (same folds, same rolling window, same OLS-on-log-label with lognormal
back-transform, same floors, same DM-HLN test with HAC lag 7):

  har_vix : HAR + log VIX close                     (the standard HAR-IV form)
  har_x   : HAR + the full pre-registered Tier 2+3 aux menu used by the LSTM
            (ret_cc, |ret_cc|, overnight return, log volume ratio,
             log VIX, log VIX change, VIX-implied daily variance)

and compares each to HAR and to the committed RV+aux LSTM ensemble-mean predictions.
Reads the frozen snapshot and committed preds; trains no network. Output:
results/posthoc_harx/metrics.json. Nothing in results/stage*/ is touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import io as io_mod  # noqa: E402
from src.baselines import _fit_origins, _har_frame, _ols_log_forecast  # noqa: E402
from src.data import build_targets, load_snapshot  # noqa: E402
from src.features import _tier2, _tier3  # noqa: E402
from src.metrics import dm_test, qlike, qlike_series  # noqa: E402
from src.splits import SplitConfig, retrain_folds  # noqa: E402

PREDS = {
    "rv_tv": REPO / "results/stage2_aux_compare/20260706T072223Z_5ec6ae6d/preds.parquet",
    "rv_oc": REPO / "results/stage2_final_oc/20260706T142051Z_d8c4a176/preds.parquet",
}
HAC_LAG = 7
HAR_COLS = ["log_d", "log_w", "log_m"]


def main() -> None:
    cfg = io_mod.load_config()
    snap = load_snapshot(verify=True)
    targets = build_targets(snap)
    sc = SplitConfig(**{k: cfg["splits"][k] for k in
                        ("train_start", "val_start", "test_start", "test_end", "embargo_days")})
    folds = retrain_folds(targets.index, sc, cfg["splits"]["window_len"])
    out: dict = {"note": __doc__.strip().splitlines()[0], "blocks": {}}

    for target in ("rv_tv", "rv_oc"):
        aux = {**_tier2(targets, snap, target), **_tier3(targets, snap, target)}
        aux = pd.DataFrame(aux)
        committed = pd.read_parquet(PREDS[target])
        floor = cfg["floors"][target]
        for h in (1, 5):
            frame = _har_frame(targets, target, h).join(aux)
            specs = {"har": HAR_COLS, "har_vix": HAR_COLS + ["t3_log_vix"],
                     "har_x": HAR_COLS + list(aux.columns)}
            preds = {}
            for name, cols in specs.items():
                fr = frame[cols + ["y", "y_log"]]
                parts = []
                for fold in folds:
                    fit = _fit_origins(fr, fold.fit_idx, h)
                    origins = fold.test_idx.intersection(fr.dropna().index)
                    p, _ = _ols_log_forecast(fit, cols, fr.loc[origins])
                    parts.append(p)
                preds[name] = pd.concat(parts)
            y = frame["y"]
            c = committed[(committed.horizon == h) & (committed.seed == -1)]
            lstm = c[c.model == "lstm_aux"].set_index("origin_date")["y_pred"]
            har_committed = c[c.model == "har"].set_index("origin_date")["y_pred"]
            lstm.index = pd.DatetimeIndex(lstm.index)
            har_committed.index = pd.DatetimeIndex(har_committed.index)
            common = lstm.index.intersection(preds["har"].index)
            # sanity: our HAR must reproduce the committed HAR exactly
            assert np.allclose(preds["har"].loc[common], har_committed.loc[common], rtol=1e-8)
            preds["lstm_aux"] = lstm
            yt = y.loc[common].to_numpy()
            ql = {k: qlike_series(v.loc[common].to_numpy(), yt, floor) for k, v in preds.items()}
            blk = {"n": int(len(common)),
                   "qlike": {k: float(qlike(v.loc[common].to_numpy(), yt, floor).value)
                             for k, v in preds.items()},
                   "dm": {}}
            for a, b in [("har_vix", "har"), ("har_x", "har"),
                         ("lstm_aux", "har_vix"), ("lstm_aux", "har_x")]:
                r = dm_test(ql[a], ql[b], h=h, hac_lag=HAC_LAG)
                blk["dm"][f"{a}_vs_{b}"] = {"stat": r.stat, "p_value": r.p_value,
                                           "mean_loss_diff": r.mean_loss_diff}
            # S6-style seed agreement for the LSTM-vs-augmented-HAR comparisons
            for b in ("har_vix", "har_x"):
                signs = []
                for seed in range(10):
                    cs = committed[(committed.horizon == h) & (committed.seed == seed)
                                   & (committed.model == "lstm_aux")]
                    ps = pd.Series(cs["y_pred"].to_numpy(), index=pd.DatetimeIndex(cs["origin_date"]))
                    dd = qlike_series(ps.loc[common].to_numpy(), yt, floor) - ql[b]
                    signs.append(float(dd.mean()))
                frac = float(np.mean(np.sign(signs) == np.sign(blk["dm"][f"lstm_aux_vs_{b}"]["mean_loss_diff"])))
                blk["dm"][f"lstm_aux_vs_{b}"]["seed_sign_agreement"] = frac
            # 95% CI for the headline LSTM-vs-HAR mean QLIKE differential, using the same
            # HLN-scaled HAC standard error the DM test uses (se = dbar / stat)
            r = dm_test(ql["lstm_aux"], ql["har"], h=h, hac_lag=HAC_LAG)
            from scipy import stats as _st
            se = abs(r.mean_loss_diff / r.stat)
            tc = float(_st.t.ppf(0.975, df=len(common) - 1))
            lo, hi = r.mean_loss_diff - tc * se, r.mean_loss_diff + tc * se
            qh = blk["qlike"]["har"]
            blk["lstm_aux_vs_har_ci95"] = {
                "mean_loss_diff": r.mean_loss_diff, "ci_low": lo, "ci_high": hi,
                "pct_reduction_point": -r.mean_loss_diff / qh,
                "pct_reduction_ci": [-hi / qh, -lo / qh]}
            print(f"    LSTM vs HAR QLIKE reduction {-r.mean_loss_diff/qh:.1%}, 95% CI [{-hi/qh:.1%}, {-lo/qh:.1%}]")
            gain_total = blk["qlike"]["har"] - blk["qlike"]["lstm_aux"]
            blk["share_of_lstm_gain_reached_by_har_x"] = (blk["qlike"]["har"] - blk["qlike"]["har_x"]) / gain_total
            blk["share_of_lstm_gain_reached_by_har_vix"] = (blk["qlike"]["har"] - blk["qlike"]["har_vix"]) / gain_total
            out["blocks"][f"{target}_h{h}"] = blk
            q = blk["qlike"]
            print(f"{target} h={h}: " + "  ".join(f"{k}={v:.4f}" for k, v in q.items()))
            for k, v in blk["dm"].items():
                print(f"    {k}: DM={v['stat']:+.2f} p={v['p_value']:.2g} seeds={v.get('seed_sign_agreement')}")
            print(f"    share of LSTM gain reached by har_x: {blk['share_of_lstm_gain_reached_by_har_x']:.0%}, har_vix: {blk['share_of_lstm_gain_reached_by_har_vix']:.0%}")

    d = REPO / "results/posthoc_harx"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
