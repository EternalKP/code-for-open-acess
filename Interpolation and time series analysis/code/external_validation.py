from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

from config import (ADMISSION, CACHE_DIR, CLEAN_DATA, DATA_DIR, DYNAMIC, LANDMARK_DAYS,
                    OUTCOME_BY_NAME, OUTCOMES, RESULT_DIR, STATIC, STRATEGIES)
from modeling_core import (calibration_metrics, make_estimator, ordinal_metrics,
                           quantile_scale_apply, quantile_scale_fit, regression_metrics)

warnings.filterwarnings("ignore")
SEED = 42
EXT_CACHE = CACHE_DIR / "external_dynamic_tensor.npz"
SMALL_CACHE = CACHE_DIR / "dynamic_tensor.npz"


def select_items_full_small(outcome: str):
    d = OUTCOME_BY_NAME[outcome]
    master = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    mask = master[d["admission"]].notna() & master[d["discharge"]].notna()
    y = master.loc[mask, d["discharge"]].to_numpy(dtype=float)
    traj = np.load(CLEAN_DATA.parent / "缓存" / "trajectory_tensor.npz", allow_pickle=True)["values"][mask.to_numpy()]
    items = np.load(CLEAN_DATA.parent / "缓存" / "trajectory_tensor.npz", allow_pickle=True)["items"]
    scores, rhos, counts = [], [], []
    for j in range(traj.shape[1]):
        block = traj[:, j, :]
        cnt = np.isfinite(block).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.nansum(block, axis=1) / np.maximum(cnt, 1)
        valid = (cnt > 0) & np.isfinite(avg) & np.isfinite(y)
        counts.append(int(valid.sum()))
        if counts[-1] < 20 or np.nanstd(avg[valid]) == 0:
            rhos.append(np.nan); scores.append(-np.inf); continue
        rho = float(spearmanr(avg[valid], y[valid]).statistic)
        rhos.append(rho); scores.append(abs(rho) if np.isfinite(rho) else -np.inf)
    order = np.argsort(-np.asarray(scores), kind="stable")
    k = int(d["k"])
    sel = order[:k]
    rows = [dict(outcome=outcome, rank=r + 1, item=str(items[j]), item_index=int(j), rho=float(rhos[j]),
                 abs_rho=float(abs(rhos[j])), n_patients=int(counts[j]))
            for r, j in enumerate(sel)]
    return sel, pd.DataFrame(rows)


def sequences(tensor, counts, obs_mean, pidx, sel, refs, strategy):
    x = tensor[:, pidx][:, :, sel, :].astype(np.float32, copy=True)
    c = counts[:, pidx][:, :, sel]
    n0 = c == 0
    if strategy == STATIC:
        mu = obs_mean[:, pidx][:, :, sel].astype(np.float32)
        x = np.where(n0[..., None], np.float32(np.nan), mu[..., None])
    fill = refs.astype(np.float32)[None, None, :, None]
    x = np.where(n0[..., None], fill, x)
    assert np.isfinite(x).all()
    return x


def flatten(seq, admission):
    T, n, K, L = seq.shape
    return np.concatenate([np.broadcast_to(admission[None, :, None], (T, n, 1)).astype(np.float64),
                           seq.reshape(T, n, K * L).astype(np.float64)], axis=2)


def metric_row(y, pred, ordinal_range):
    rmse, mae, r2 = regression_metrics(y, pred)
    intercept, slope = calibration_metrics(y, pred)
    out = dict(n=len(y), rmse=rmse, mae=mae, r2=r2, cal_intercept=intercept, cal_slope=slope)
    if ordinal_range is not None:
        lo, hi = ordinal_range
        out.update(ordinal_metrics(y, pred, lo, hi))
        yp = np.clip(np.rint(pred), lo, hi); e = np.abs(yp - y).astype(int)
        out.update(major_error_n=int((e >= 2).sum()), major_error_pct=100 * float((e >= 2).mean()),
                   error_ge3_n=int((e >= 3).sum()), error_ge4_n=int((e >= 4).sum()))
    return out


def main():
    t0 = time.time()
    master = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    ext_master = pd.read_csv(DATA_DIR / "external_cohort.csv", encoding="utf-8-sig")
    sz = np.load(SMALL_CACHE, allow_pickle=True)
    ez = np.load(EXT_CACHE, allow_pickle=True)
    assert list(sz["landmarks"]) == LANDMARK_DAYS == list(ez["landmarks"])
    assert np.array_equal(ext_master["住院号"].to_numpy(), ez["patient_ids"])
    T = len(LANDMARK_DAYS)

    ref_rows = pd.read_parquet(CACHE_DIR / "reference_fill_rows.parquet")
    item_median_ref = ref_rows.groupby("jidx")["reference_fill"].median().to_dict()
    model_dir = RESULT_DIR / "external_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    fold_rows, ext_pred_rows, sel_rows = [], [], []
    for outcome in OUTCOME_BY_NAME:
        oc0 = time.time()
        d = OUTCOME_BY_NAME[outcome]
        sel, sel_df = select_items_full_small(outcome)
        sel_rows.append(sel_df)
        refs = np.array([float(item_median_ref.get(int(j), 0.0)) for j in sel], dtype=float)
        refs = np.where(np.isfinite(refs), refs, 0.0)

        msmall = master[d["admission"]].notna() & master[d["discharge"]].notna()
        small_pidx = np.flatnonzero(msmall.to_numpy())
        ytr = master.loc[msmall, d["discharge"]].to_numpy(dtype=float)
        adm_tr = master.loc[msmall, d["admission"]].to_numpy(dtype=float)
        mext = ext_master[d["admission"]].notna() & ext_master[d["discharge"]].notna()
        ext_pidx = np.flatnonzero(mext.to_numpy())
        yext = ext_master.loc[mext, d["discharge"]].to_numpy(dtype=float)
        adm_ext = ext_master.loc[mext, d["admission"]].to_numpy(dtype=float)
        learner = d["learner"]
        ordinal_range = None if outcome == "MBI" else ((0, 6) if outcome in {"BLL-L", "BUL-L", "BUL-R", "BH-L", "BH-R", "BLL-R"} else (0, 5))

        base = LinearRegression().fit(adm_tr.reshape(-1, 1), ytr)
        pred_base = base.predict(adm_ext.reshape(-1, 1))
        for ti, t in enumerate(LANDMARK_DAYS):
            fold_rows.append(dict(outcome=outcome, learner=learner, landmark=int(t), strategy=ADMISSION,
                                  cohort="external", **metric_row(yext, pred_base, ordinal_range)))
            for pid, yt, yp in zip(ext_master.loc[mext, "住院号"].to_numpy(), yext, pred_base):
                ext_pred_rows.append(dict(outcome=outcome, strategy=ADMISSION, landmark=int(t),
                                          patient_id=int(pid), y_true=float(yt), y_pred=float(yp)))

        artifact = dict(outcome=outcome, learner=learner, k=int(d["k"]), items=[str(x) for x in sel],
                        item_indices=[int(x) for x in sel], reference_fill=refs.tolist(), models={})
        for strategy in (STATIC, DYNAMIC):
            ts = time.time()
            seq_small = sequences(sz["tensor"], sz["counts"], sz["obs_mean"], small_pidx, sel, refs, strategy)
            Xs = flatten(seq_small, adm_tr)
            params = quantile_scale_fit(Xs.reshape(T * len(small_pidx), -1))
            Xtr_std = quantile_scale_apply(Xs.reshape(T * len(small_pidx), -1), params)
            est = make_estimator(learner, len(small_pidx), SEED)
            est.fit(Xtr_std, np.tile(ytr, T))
            artifact["models"][strategy] = est
            artifact[f"scaler_{strategy}"] = params
            seq_ext = sequences(ez["tensor"], ez["counts"], ez["obs_mean"], ext_pidx, sel, refs, strategy)
            Xe = flatten(seq_ext, adm_ext)
            for ti, t in enumerate(LANDMARK_DAYS):
                pred = np.asarray(est.predict(quantile_scale_apply(Xe[ti], params)), dtype=float)
                assert np.isfinite(pred).all()
                fold_rows.append(dict(outcome=outcome, learner=learner, landmark=int(t), strategy=strategy,
                                      cohort="external", fit_seconds=time.time() - ts,
                                      **metric_row(yext, pred, ordinal_range)))
                for pid, yt, yp in zip(ext_master.loc[mext, "住院号"].to_numpy(), yext, pred):
                    ext_pred_rows.append(dict(outcome=outcome, strategy=strategy, landmark=int(t),
                                              patient_id=int(pid), y_true=float(yt), y_pred=float(yp)))
            print(f"{outcome} {learner} {strategy} fitted+predict in {time.time()-ts:.1f}s", flush=True)
        joblib.dump(artifact, model_dir / f"{outcome}.joblib", compress=3)
        print(f"finished {outcome} ({len(small_pidx)} dev; {len(ext_pidx)} external) in {time.time()-oc0:.1f}s", flush=True)

    metrics = pd.DataFrame(fold_rows)
    metrics.to_csv(RESULT_DIR / "external_test_metrics_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ext_pred_rows).to_parquet(RESULT_DIR / "external_test_predictions.parquet", index=False)
    pd.concat(sel_rows, ignore_index=True).to_csv(RESULT_DIR / "final_selected_items_small.csv", index=False, encoding="utf-8-sig")

    ch = []
    for label, df in [("development_small", master), ("external_large_remainder", ext_master)]:
        ch.append(dict(cohort=label, n=len(df), age_mean=df["age"].mean(), age_sd=df["age"].std(),
                       female_pct=100 * (1 - df["sex_male"].mean()) if "sex_male" in df else np.nan,
                       admission_mbi_mean=df["MBI-入-值"].mean(), admission_mbi_sd=df["MBI-入-值"].std(),
                       discharge_mbi_mean=df["MBI-出-值"].mean(),
                       complication_pct=100 * df["any_complication"].mean() if "any_complication" in df else 100 * df["complication_group"].mean(),
                       los_median=df["los_days"].median()))
    pd.DataFrame(ch).to_csv(RESULT_DIR / "external_vs_development_characteristics.csv", index=False, encoding="utf-8-sig")
    counts_rows = []
    for oc in OUTCOME_BY_NAME:
        d = OUTCOME_BY_NAME[oc]
        for label, df in [("development_small", master), ("external_large_remainder", ext_master)]:
            mm = df[d["admission"]].notna() & df[d["discharge"]].notna()
            counts_rows.append(dict(outcome=oc, cohort=label, n=int(mm.sum()), k=int(d["k"]), learner=d["learner"]))
    pd.DataFrame(counts_rows).to_csv(RESULT_DIR / "external_outcome_counts.csv", index=False, encoding="utf-8-sig")

    manifest = dict(purpose="train on full 1075 small repeated-test cohort; evaluate frozen model on independent large-cohort remainder",
                    large_total=3166, large_model_usable=3138, development=1075, overlap=1075, external=2063,
                    landmarks=LANDMARK_DAYS, seed=SEED, learners={o["name"]: o["learner"] for o in OUTCOMES},
                    selection="one full-development-cohort Spearman ranking per outcome", elapsed=time.time() - t0)
    (RESULT_DIR / "external_validation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE", time.time() - t0)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(metrics[metrics.landmark == 7][["outcome", "learner", "strategy", "n", "rmse", "mae", "r2", "cal_slope", "adjacent_accuracy", "exact_accuracy", "major_error_n"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
