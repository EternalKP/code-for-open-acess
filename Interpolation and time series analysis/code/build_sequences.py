from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import interpolate

from config import (CACHE_DIR, CLEAN_CV, CLEAN_DATA, DATA_DIR, LANDMARK_DAYS,
                    OUTCOMES, RAW_LAB_CACHE, SEQ_LENGTH, WINDOW_DAYS)
from ref_fill import add_reference_fill

warnings.filterwarnings("ignore")


def interpolate_sequence(values, target_length: int = SEQ_LENGTH) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 1:
        return np.full(target_length, values[0])
    if n == 2:
        x_old = np.arange(n)
        x_new = np.linspace(0, n - 1, target_length)
        f = interpolate.interp1d(x_old, values, kind="linear", fill_value="extrapolate")
        return np.asarray(f(x_new), dtype=float)
    if n >= 3:
        try:
            x_old = np.arange(n)
            x_new = np.linspace(0, n - 1, target_length)
            f = interpolate.interp1d(x_old, values, kind="cubic", fill_value="extrapolate")
            out = np.asarray(f(x_new), dtype=float)
            if not np.isfinite(out).all():
                raise ValueError("non-finite cubic interpolation")
            return out
        except Exception:
            x_old = np.arange(n)
            x_new = np.linspace(0, n - 1, target_length)
            f = interpolate.interp1d(x_old, values, kind="linear", fill_value="extrapolate")
            return np.asarray(f(x_new), dtype=float)
    return np.full(target_length, values[-1])


def seq_from_prefix(values: np.ndarray) -> np.ndarray:
    if len(values) >= SEQ_LENGTH:
        return np.asarray(values[:SEQ_LENGTH], dtype=float)
    return interpolate_sequence(values, SEQ_LENGTH)


def main() -> None:
    t0 = time.time()
    master = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    master["admission_date"] = pd.to_datetime(master["admission_date"])
    master["住院号"] = master["住院号"].astype(int)
    z = np.load(CLEAN_DATA.parent / "缓存" / "trajectory_tensor.npz", allow_pickle=True)
    items = np.asarray(z["items"], dtype=object)
    n_pat, n_item = len(master), len(items)
    pat_idx = {int(v): i for i, v in enumerate(master["住院号"])}
    item_idx = {str(v): j for j, v in enumerate(items)}
    print("master", master.shape, "items", len(items))

    raw = pd.read_parquet(RAW_LAB_CACHE)
    raw["住院号"] = raw["住院号"].astype(int)
    raw["item"] = raw["报告单类别名称__检验名称"].astype(str)
    raw = raw[raw["住院号"].isin(pat_idx) & raw["item"].isin(item_idx)].copy()
    raw["value"] = pd.to_numeric(raw["定量结果_数值"], errors="coerce")
    raw = raw[raw["value"].notna() & np.isfinite(raw["value"])].copy()
    raw["lab_time"] = pd.to_datetime(raw["检验时间"], format="mixed")
    raw = raw.merge(master[["住院号", "admission_date", "los_days"]], on="住院号", how="left",
                    validate="many_to_one")
    raw["day"] = (raw["lab_time"].dt.normalize() - raw["admission_date"].dt.normalize()).dt.days.astype(int)
    raw["pidx"] = raw["住院号"].map(pat_idx).astype(int)
    raw["jidx"] = raw["item"].map(item_idx).astype(int)
    raw["row_order"] = np.arange(len(raw))

    daily = pd.read_parquet(CLEAN_DATA / "lab_daily_within14.parquet")
    win = raw[(raw["day"] >= 0) & (raw["day"] < WINDOW_DAYS) & (raw["day"] < raw["los_days"])].copy()
    win = win.sort_values(["pidx", "jidx", "lab_time", "row_order"], kind="mergesort")
    agg = win.groupby(["pidx", "jidx", "day"], sort=False)["value"].agg(["mean", "size"]).reset_index()
    d = daily.copy()
    d["pidx"] = d["住院号"].map(pat_idx)
    d["jidx"] = d["item"].map(item_idx)
    d = d[d["jidx"].notna()].copy()
    d["jidx"] = d["jidx"].astype(int)
    mm = agg.merge(d[["pidx", "jidx", "day", "value", "n_same_day"]], on=["pidx", "jidx", "day"],
                   how="outer", indicator=True)
    print("raw window rows", len(win), "daily rows", len(d), "merged", mm["_merge"].value_counts().to_dict())
    print("max abs mean diff", float(np.max(np.abs(mm["mean"] - mm["value"]))))
    print("count mismatches", int((mm["size"] != mm["n_same_day"]).sum()))
    assert (mm["_merge"] == "both").all()
    assert np.allclose(mm["mean"], mm["value"], rtol=1e-10, atol=1e-10)
    assert (mm["size"] == mm["n_same_day"]).all()

    print("computing reference-range fills ...")
    raw_ref = add_reference_fill(raw[["住院号", "pidx", "item", "jidx", "参考值范围"]].copy())
    ref_df = raw_ref.groupby(["pidx", "jidx"], as_index=False)["reference_fill"].agg(
        n_ref="size", n_valid_ref=lambda s: int(s.notna().sum()),
        median_ref="median")
    print("reference median coverage", ref_df["median_ref"].notna().mean(), "rows", len(ref_df))
    print("reference fill NaN frac raw", raw_ref["reference_fill"].isna().mean())
    ref_df.to_parquet(CACHE_DIR / "reference_fill_patient_item.parquet", index=False)
    ref_rows = raw_ref.loc[raw_ref["reference_fill"].notna(), ["pidx", "jidx", "reference_fill"]].copy()
    ref_rows.to_parquet(CACHE_DIR / "reference_fill_rows.parquet", index=False)
    item_ref_rows = raw_ref.dropna(subset=["reference_fill"]).groupby("jidx")["reference_fill"].median()
    print("items with reference values", len(item_ref_rows), "of", n_item)
    item_ref_rows.to_csv(CACHE_DIR / "reference_fill_item_overall.csv", encoding="utf-8-sig")

    T = len(LANDMARK_DAYS)
    tensor = np.full((T, n_pat, n_item, SEQ_LENGTH), np.nan, dtype=np.float32)
    counts = np.zeros((T, n_pat, n_item), dtype=np.int16)
    obs_mean = np.full((T, n_pat, n_item), np.nan, dtype=np.float32)
    groups = {k: g for k, g in win.groupby(["pidx", "jidx"], sort=False)}
    print("observed patient-item series in window:", len(groups))
    for (pi, ji), g in groups.items():
        days = g["day"].to_numpy(dtype=int)
        vals = g["value"].to_numpy(dtype=float)
        csum = np.cumsum(vals)
        for ti, t in enumerate(LANDMARK_DAYS):
            n = int(np.searchsorted(days, t, side="right"))
            counts[ti, pi, ji] = n
            if n > 0:
                tensor[ti, pi, ji] = seq_from_prefix(vals[:n]).astype(np.float32)
                obs_mean[ti, pi, ji] = csum[n - 1] / n
    assert np.isfinite(tensor[counts > 0]).all()
    assert np.isnan(tensor[counts == 0]).all()
    print("counts by landmark (series classes):")
    for ti, t in enumerate(LANDMARK_DAYS):
        c = counts[ti].ravel()
        nz = c[c > 0]
        print(f"  t={t:2d}: observed series {len(nz):7d}, n=1 {(nz==1).sum():6d}, n=2 {(nz==2).sum():5d}, "
              f"3<=n<7 {((nz>=3)&(nz<7)).sum():5d}, n>=7 {(nz>=7).sum():5d}; "
              f"patients with >=1 obs {(counts[ti]>0).any(axis=1).sum()}")
    print("tensor range by landmark:")
    for ti, t in enumerate(LANDMARK_DAYS):
        a = tensor[ti][counts[ti] > 0]
        print(f"  t={t:2d}: min {a.min():.4g} max {a.max():.4g} median {np.median(a):.4g}")
    np.savez_compressed(CACHE_DIR / "dynamic_tensor.npz", tensor=tensor, counts=counts,
                        obs_mean=obs_mean, landmarks=np.asarray(LANDMARK_DAYS),
                        patient_ids=master["住院号"].to_numpy(dtype=np.int64),
                        items=items)
    master[["住院号", "age", "sex_male", "los_days", "year"]].to_csv(CACHE_DIR / "patient_index.csv",
                                                                       index=False, encoding="utf-8-sig")
    summary = dict(n_patients=int(n_pat), n_items=int(n_item), landmarks=LANDMARK_DAYS,
                   raw_window_rows=int(len(win)), daily_rows=int(len(d)),
                   ref_rows=int(len(ref_df)), ref_covered=int(ref_df["median_ref"].notna().sum()),
                   raw_window_sha="see source cache", elapsed=round(time.time() - t0, 1))
    (DATA_DIR / "build_sequences_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print("saved", CACHE_DIR / "dynamic_tensor.npz", "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
