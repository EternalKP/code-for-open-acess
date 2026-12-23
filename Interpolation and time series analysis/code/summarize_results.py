from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (ADMISSION, CACHE_DIR, CLEAN_DATA, DYNAMIC, OUTCOME_BY_NAME,
                    OUTCOMES, RESULT_DIR, STATIC, STRATEGIES, LANDMARK_DAYS,
                    ORDINAL_RANGES, SEQ_LENGTH)
from modeling_core import calibration_metrics, regression_metrics

CV = RESULT_DIR / "cv"
PRIMARY_OUTCOME = "MBI"
PRIMARY_T = 7
B = 2000


def availability_tables():
    z = np.load(CACHE_DIR / "dynamic_tensor.npz", allow_pickle=True)
    counts = z["counts"]
    landmarks = list(map(int, z["landmarks"]))
    T, n_pat, n_item = counts.shape
    rows = []
    for ti, t in enumerate(landmarks):
        c = counts[ti]
        n_series = int((c > 0).sum())
        per_pat_items = (c > 0).sum(axis=1)
        per_pat_entries = c.sum(axis=1)
        per_pat_rep_items = (c >= 2).sum(axis=1)
        rows.append(dict(
            landmark=t, n_patients_with_any=int((per_pat_items > 0).sum()),
            observed_series=n_series,
            series_n1=int((c == 1).sum()), series_n2=int((c == 2).sum()),
            series_n3_6=int(((c >= 3) & (c < 7)).sum()), series_n7plus=int((c >= 7).sum()),
            median_items=float(np.median(per_pat_items)), q1_items=float(np.quantile(per_pat_items, .25)),
            q3_items=float(np.quantile(per_pat_items, .75)),
            median_entries=float(np.median(per_pat_entries)), q1_entries=float(np.quantile(per_pat_entries, .25)),
            q3_entries=float(np.quantile(per_pat_entries, .75)),
            median_rep_items=float(np.median(per_pat_rep_items)), q1_rep_items=float(np.quantile(per_pat_rep_items, .25)),
            q3_rep_items=float(np.quantile(per_pat_rep_items, .75)),
            patients_any_repeated=int((per_pat_rep_items > 0).sum()),
            pct_patients_any_repeated=100.0 * float((per_pat_rep_items > 0).mean()),
            observed_grid_cells=int(c.sum()), total_grid_cells=int(T * 0 + n_pat * n_item),
        ))
    avail = pd.DataFrame(rows)
    avail.to_csv(RESULT_DIR / "data_availability_by_landmark.csv", index=False, encoding="utf-8-sig")
    return avail


def baseline_table():
    m = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    row = dict(n=len(m), age_mean=float(m["age"].mean()), age_sd=float(m["age"].std()),
               female_n=int((m["sex_male"] == 0).sum()), female_pct=100 * float((m["sex_male"] == 0).mean()),
               male_n=int(m["sex_male"].sum()),
               admission_mbi_mean=float(m["MBI-入-值"].mean()), admission_mbi_sd=float(m["MBI-入-值"].std()),
               discharge_mbi_mean=float(m["MBI-出-值"].mean()), discharge_mbi_sd=float(m["MBI-出-值"].std()),
               los_median=float(m["los_days"].median()), los_q1=float(m["los_days"].quantile(.25)),
               los_q3=float(m["los_days"].quantile(.75)),
               complications_n=int(m["any_complication"].sum()),
               complications_pct=100 * float(m["any_complication"].mean()))
    pd.DataFrame([row]).to_csv(RESULT_DIR / "cohort_characteristics.csv", index=False, encoding="utf-8-sig")
    return row


def metric_from_pred(y, yp, ordinal_range):
    rmse, mae, r2 = regression_metrics(y, yp)
    intercept, slope = calibration_metrics(y, yp)
    out = dict(rmse=rmse, mae=mae, r2=r2, cal_intercept=intercept, cal_slope=slope)
    if ordinal_range is not None:
        lo, hi = ordinal_range
        yp_class = np.clip(np.rint(yp), lo, hi)
        d = np.abs(yp_class - y)
        out.update(exact_accuracy=np.mean(d == 0), adjacent_accuracy=np.mean(d <= 1),
                   mean_abs_grade_error=np.mean(d))
    return out


def bootstrap_paired(oof: pd.DataFrame):
    rng = np.random.default_rng(20261219)
    rows = []
    for outcome in OUTCOME_BY_NAME:
        ordinal_range = ORDINAL_RANGES[outcome]
        d = oof[oof["outcome"] == outcome].copy()
        g = d.groupby(["landmark", "strategy", "patient_id"], as_index=False)["y_pred"].mean()
        ymap = d.groupby("patient_id")["y_true"].first()
        for t in sorted(d["landmark"].unique()):
            sub = g[g["landmark"] == t]
            wide = sub.pivot(index="patient_id", columns="strategy", values="y_pred").reset_index()
            wide["y"] = wide["patient_id"].map(ymap)
            wide = wide.dropna(subset=[ADMISSION, STATIC, DYNAMIC]).reset_index(drop=True)
            n = len(wide)
            y = wide["y"].to_numpy(float)
            idx = rng.integers(0, n, size=(B, n))
            yb = y[idx]

            def boot_metrics(pred_b_matrix, y_matrix):
                err = y_matrix - pred_b_matrix
                out = {"rmse": np.sqrt(np.mean(err ** 2, axis=1)),
                       "mae": np.mean(np.abs(err), axis=1)}
                sst = np.sum((y_matrix - y_matrix.mean(axis=1, keepdims=True)) ** 2, axis=1)
                out["r2"] = 1 - np.sum(err ** 2, axis=1) / sst
                if ordinal_range is not None:
                    lo, hi = ordinal_range
                    yp_class = np.clip(np.rint(pred_b_matrix), lo, hi)
                    dif = np.abs(yp_class - y_matrix)
                    out["exact_accuracy"] = np.mean(dif == 0, axis=1)
                    out["adjacent_accuracy"] = np.mean(dif <= 1, axis=1)
                    out["mean_abs_grade_error"] = np.mean(dif, axis=1)
                return out

            mat_dyn = boot_metrics(wide[DYNAMIC].to_numpy(float)[idx], yb)
            mat_comp = {c: boot_metrics(wide[c].to_numpy(float)[idx], yb) for c in (ADMISSION, STATIC)}
            for comp in (ADMISSION, STATIC):
                for metric in (["rmse", "mae", "r2"] if ordinal_range is None
                               else ["rmse", "mae", "r2", "exact_accuracy", "adjacent_accuracy",
                                     "mean_abs_grade_error"]):
                    pdyn = metric_from_pred(y, wide[DYNAMIC].to_numpy(float), ordinal_range)[metric]
                    pcomp = metric_from_pred(y, wide[comp].to_numpy(float), ordinal_range)[metric]
                    diffs = mat_dyn[metric] - mat_comp[comp][metric]
                    rows.append(dict(outcome=outcome, landmark=int(t), comparator=comp, metric=metric,
                                     dynamic_value=float(pdyn), comparator_value=float(pcomp),
                                     diff_dynamic_minus_comparator=float(pdyn - pcomp),
                                     ci_low=float(np.quantile(diffs, .025)),
                                     ci_high=float(np.quantile(diffs, .975)),
                                     n_patients=int(n), n_boot=B, resolution="OOF averaged over 3 repeats"))
    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "bootstrap_paired_differences.csv", index=False, encoding="utf-8-sig")
    return out


def main():
    folds = pd.read_csv(CV / "cv_fold_metrics.csv")
    oof = pd.read_parquet(CV / "cv_oof_predictions.parquet")
    avail = availability_tables()
    base = baseline_table()

    metrics = ["rmse", "mae", "r2", "exact_accuracy", "adjacent_accuracy",
               "mean_abs_grade_error", "cal_intercept", "cal_slope"]
    agg = folds.groupby(["outcome", "learner", "landmark", "strategy"])[metrics].agg(["mean", "std", "min", "max", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(RESULT_DIR / "cv_summary_by_outcome_landmark_strategy.csv", index=False, encoding="utf-8-sig")

    pair_rows = []
    for (outcome, t), grp in folds.groupby(["outcome", "landmark"]):
        w = grp.pivot_table(index=["repeat", "fold"], columns="strategy", values="rmse")
        row = dict(outcome=outcome, landmark=int(t), n_folds=len(w))
        for comp in (ADMISSION, STATIC):
            d = w[DYNAMIC] - w[comp]
            row[f"mean_diff_rmse_dynamic_minus_{comp}"] = float(d.mean())
            row[f"sd_diff_rmse_dynamic_minus_{comp}"] = float(d.std())
            row[f"folds_dynamic_lower_rmse_vs_{comp}"] = int((d < 0).sum())
        pair_rows.append(row)
    pair = pd.DataFrame(pair_rows)
    pair.to_csv(RESULT_DIR / "cv_paired_fold_differences.csv", index=False, encoding="utf-8-sig")

    oof_rows = []
    for outcome in OUTCOME_BY_NAME:
        d = oof[oof["outcome"] == outcome].copy()
        g = d.groupby(["landmark", "strategy", "patient_id"], as_index=False)["y_pred"].mean()
        ymap = d.groupby("patient_id")["y_true"].first()
        for (t, strat), z in g.groupby(["landmark", "strategy"]):
            y = z["patient_id"].map(ymap).to_numpy(float)
            yp = z["y_pred"].to_numpy(float)
            oof_rows.append(dict(outcome=outcome, landmark=int(t), strategy=strat, n=len(z),
                                 **metric_from_pred(y, yp, ORDINAL_RANGES[outcome])))
    oof_sum = pd.DataFrame(oof_rows)
    oof_sum.to_csv(RESULT_DIR / "cv_pooled_oof_metrics.csv", index=False, encoding="utf-8-sig")

    boot = bootstrap_paired(oof)
    print("availability\n", avail.round(2).to_string(index=False))
    print("cohort", base)
    key = oof_sum[oof_sum["landmark"] == PRIMARY_T]
    print("\nPrimary landmark", PRIMARY_T)
    print(key.pivot(index="outcome", columns="strategy", values=["rmse", "r2", "exact_accuracy"]).round(3).to_string())
    print("\nBootstrap key MBI t=7")
    print(boot[(boot.outcome == "MBI") & (boot.landmark == PRIMARY_T)].round(4).to_string(index=False))
    print("\nPaired fold differences MBI")
    print(pair[pair.outcome == "MBI"].round(3).to_string(index=False))
    print("\nSaved summaries to", RESULT_DIR)


if __name__ == "__main__":
    main()
