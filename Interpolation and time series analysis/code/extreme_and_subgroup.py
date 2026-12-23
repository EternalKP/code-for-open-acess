from __future__ import annotations

import numpy as np
import pandas as pd

from config import ADMISSION, CACHE_DIR, CLEAN_DATA, DYNAMIC, OUTCOMES, RESULT_DIR, STATIC

PRIMARY_T = 7
ORDINAL = [o["name"] for o in OUTCOMES if o["name"] != "MBI"]
RANGES = {o["name"]: (0, 6) for o in OUTCOMES if o["name"] in ["BLL-L", "BUL-L", "BUL-R", "BH-L", "BH-R", "BLL-R"]}
RANGES.update({o["name"]: (0, 5) for o in OUTCOMES if o["name"] in ["SeatedB", "StandingB", "Holden"]})


def main():
    master = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    z = np.load(CACHE_DIR / "dynamic_tensor.npz", allow_pickle=True)
    counts = z["counts"]
    landmarks = list(map(int, z["landmarks"]))
    c7 = counts[landmarks.index(PRIMARY_T)]
    risk = pd.DataFrame({
        "patient_id": master["住院号"].to_numpy(),
        "entries_t7": c7.sum(axis=1),
        "observed_items_t7": (c7 > 0).sum(axis=1),
        "repeated_items_t7": (c7 >= 2).sum(axis=1),
        "triple_items_t7": (c7 >= 3).sum(axis=1),
        "age": master["age"].to_numpy(),
        "admission_mbi": master["MBI-入-值"].to_numpy(),
        "complication": master["any_complication"].to_numpy(),
        "los_days": master["los_days"].to_numpy(),
    })
    q75 = float(risk["entries_t7"].quantile(0.75))
    risk["high_volume"] = risk["entries_t7"] > q75
    risk["any_triple"] = risk["triple_items_t7"] > 0

    rows = []
    for definition in ["high_volume", "any_triple"]:
        for flag, g in risk.groupby(definition):
            rows.append(dict(
                definition=definition, high=bool(flag), n=len(g),
                age_mean=g["age"].mean(), admission_mbi_mean=g["admission_mbi"].mean(),
                admission_mbi_sd=g["admission_mbi"].std(),
                complications_n=int(g["complication"].sum()),
                complications_pct=100 * g["complication"].mean(),
                los_median=g["los_days"].median(),
                entries_t7_median=g["entries_t7"].median(),
                entries_t7_q1=g["entries_t7"].quantile(.25),
                entries_t7_q3=g["entries_t7"].quantile(.75),
                observed_items_t7_median=g["observed_items_t7"].median(),
                repeated_items_t7_median=g["repeated_items_t7"].median(),
                triple_items_t7_median=g["triple_items_t7"].median(),
            ))
    chars = pd.DataFrame(rows)
    chars.to_csv(RESULT_DIR / "subgroup_monitoring_characteristics.csv", index=False, encoding="utf-8-sig")

    oof = pd.read_parquet(RESULT_DIR / "cv" / "cv_oof_predictions.parquet")
    oof = oof[oof["landmark"] == PRIMARY_T]
    pred = oof.groupby(["outcome", "strategy", "patient_id"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))

    err_rows = []
    for (outcome, strategy), d in pred[pred["outcome"] != "MBI"].groupby(["outcome", "strategy"]):
        lo, hi = RANGES[outcome]
        yp = np.clip(np.rint(d["y_pred"].to_numpy()), lo, hi)
        e = np.abs(yp - d["y_true"].to_numpy()).astype(int)
        err_rows.append(dict(
            outcome=outcome, strategy=strategy, n=len(d),
            exact_pct=100 * np.mean(e == 0), adjacent_pct=100 * np.mean(e <= 1),
            mean_grade_error=float(np.mean(e)),
            major_error_n=int(np.sum(e >= 2)), major_error_pct=100 * np.mean(e >= 2),
            error_ge3_n=int(np.sum(e >= 3)), error_ge4_n=int(np.sum(e >= 4)),
            max_abs_error=int(e.max()),
        ))
    errors = pd.DataFrame(err_rows)
    errors.to_csv(RESULT_DIR / "extreme_error_by_outcome_day7.csv", index=False, encoding="utf-8-sig")

    agg = errors.groupby("strategy").agg(n=("n", "sum"), major_error_n=("major_error_n", "sum"),
                                         error_ge3_n=("error_ge3_n", "sum"),
                                         error_ge4_n=("error_ge4_n", "sum")).reset_index()
    agg["major_error_pct"] = 100 * agg["major_error_n"] / agg["n"]
    agg["adjacent_weighted_pct"] = 100 * (1 - agg["major_error_n"] / agg["n"])
    agg["mean_grade_error_weighted"] = [np.average(errors.loc[errors.strategy == s, "mean_grade_error"],
                                                   weights=errors.loc[errors.strategy == s, "n"])
                                        for s in agg["strategy"]]
    agg.to_csv(RESULT_DIR / "extreme_error_aggregate_day7.csv", index=False, encoding="utf-8-sig")

    merged = pred.merge(risk, on="patient_id", how="left")
    mbi_rows, sec_rows = [], []
    for definition in ["high_volume", "any_triple"]:
        for high in [False, True]:
            q = merged[merged[definition] == high]
            for strategy in [ADMISSION, STATIC, DYNAMIC]:
                dm = q[(q["outcome"] == "MBI") & (q["strategy"] == strategy)]
                err = dm["y_true"] - dm["y_pred"]
                mbi_rows.append(dict(definition=definition, high=high, strategy=strategy, n=len(dm),
                                     rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
                                     r2=float(1 - np.sum(err ** 2) / np.sum((dm["y_true"] - dm["y_true"].mean()) ** 2))))
                ds = q[(q["outcome"] != "MBI") & (q["strategy"] == strategy)]
                n = len(ds)
                major = 0
                ge3 = 0
                adj_sum = 0.0
                for outcome, g in ds.groupby("outcome"):
                    lo, hi = RANGES[outcome]
                    yp = np.clip(np.rint(g["y_pred"].to_numpy()), lo, hi)
                    e = np.abs(yp - g["y_true"].to_numpy()).astype(int)
                    major += int(np.sum(e >= 2))
                    ge3 += int(np.sum(e >= 3))
                    adj_sum += int(np.sum(e <= 1))
                sec_rows.append(dict(definition=definition, high=high, strategy=strategy,
                                     n_predictions=n, n_major_errors=major, pct_major=100 * major / n,
                                     n_ge3=ge3, adjacent_pct=100 * adj_sum / n))
    pd.DataFrame(mbi_rows).to_csv(RESULT_DIR / "subgroup_mbi_metrics_day7.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sec_rows).to_csv(RESULT_DIR / "subgroup_secondary_error_profile_day7.csv", index=False, encoding="utf-8-sig")

    print("High-volume threshold (entries > Q3):", q75)
    print(chars.round(2).to_string(index=False))
    print("\nExtreme error aggregate:")
    print(agg.round(3).to_string(index=False))
    print("\nExtreme error by outcome:")
    print(errors.pivot(index="outcome", columns="strategy", values=["major_error_n", "adjacent_pct"]).round(2).to_string())
    print("\nSubgroup MBI:")
    print(pd.DataFrame(mbi_rows).round(3).to_string(index=False))
    print("\nSubgroup secondary error profile:")
    print(pd.DataFrame(sec_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
