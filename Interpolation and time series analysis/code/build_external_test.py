from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from config import CACHE_DIR, DATA_DIR, LANDMARK_DAYS, RAW_LAB_CACHE, SEQ_LENGTH, WINDOW_DAYS
from build_sequences import seq_from_prefix

warnings.filterwarnings("ignore")

ROOT = DATA_DIR.parents[1]
LARGE_READY = ROOT / "复现_2017-2020_14天_分并发症" / "01_数据" / "分析就绪"
SMALL_READY = ROOT / "去药敏_1075例_合并建模" / "01_数据" / "分析就绪"


def main():
    t0 = time.time()
    large = pd.read_csv(LARGE_READY / "cohort_master.csv", encoding="utf-8-sig")
    small = pd.read_csv(SMALL_READY / "cohort_master.csv", encoding="utf-8-sig")
    small_ids = set(small["住院号"].astype(int))
    large["住院号"] = large["住院号"].astype(int)
    assert small_ids.issubset(set(large["住院号"]))
    ext = large[(large["has_lab_within14"] == 1) & (~large["住院号"].isin(small_ids))].copy()
    ext = ext.reset_index(drop=True)
    ext["admission_date"] = pd.to_datetime(ext["admission_date"])
    n_ext = len(ext)
    print("large", len(large), "model-usable", int((large["has_lab_within14"] == 1).sum()),
          "development", len(small), "independent external", n_ext)

    items = np.load(SMALL_READY.parent / "缓存" / "trajectory_tensor.npz", allow_pickle=True)["items"].astype(object)
    n_item = len(items)
    pid_to_pos = {int(v): i for i, v in enumerate(ext["住院号"])}
    item_to_pos = {str(v): j for j, v in enumerate(items)}

    raw = pd.read_parquet(RAW_LAB_CACHE)
    raw["住院号"] = raw["住院号"].astype(int)
    raw["item"] = raw["报告单类别名称__检验名称"].astype(str)
    raw = raw[raw["住院号"].isin(pid_to_pos) & raw["item"].isin(item_to_pos)].copy()
    raw["value"] = pd.to_numeric(raw["定量结果_数值"], errors="coerce")
    raw = raw[raw["value"].notna() & np.isfinite(raw["value"])].copy()
    raw["lab_time"] = pd.to_datetime(raw["检验时间"], format="mixed")
    raw = raw.merge(ext[["住院号", "admission_date", "los_days"]], on="住院号", how="left", validate="many_to_one")
    raw["day"] = (raw["lab_time"].dt.normalize() - raw["admission_date"].dt.normalize()).dt.days.astype(int)
    raw["pidx"] = raw["住院号"].map(pid_to_pos).astype(int)
    raw["jidx"] = raw["item"].map(item_to_pos).astype(int)
    raw["row_order"] = np.arange(len(raw))
    win = raw[(raw["day"] >= 0) & (raw["day"] < WINDOW_DAYS) & (raw["day"] < raw["los_days"])].copy()
    win = win.sort_values(["pidx", "jidx", "lab_time", "row_order"], kind="mergesort")

    daily = pd.read_parquet(LARGE_READY / "lab_daily_within14.parquet")
    d = daily[daily["住院号"].isin(pid_to_pos) & daily["item"].isin(item_to_pos)].copy()
    d["pidx"] = d["住院号"].map(pid_to_pos)
    d["jidx"] = d["item"].map(item_to_pos)
    agg = win.groupby(["pidx", "jidx", "day"], sort=False)["value"].agg(["mean", "size"]).reset_index()
    mm = agg.merge(d[["pidx", "jidx", "day", "value", "n_same_day"]], on=["pidx", "jidx", "day"], how="outer", indicator=True)
    print("rows raw window", len(win), "daily", len(d), "merged", mm["_merge"].value_counts().to_dict())
    print("max abs mean difference", float(np.max(np.abs(mm["mean"] - mm["value"]))))
    print("count mismatches", int((mm["size"] != mm["n_same_day"]).sum()))
    assert (mm["_merge"] == "both").all()
    assert np.allclose(mm["mean"], mm["value"], rtol=1e-10, atol=1e-10)
    assert (mm["size"] == mm["n_same_day"]).all()

    T = len(LANDMARK_DAYS)
    tensor = np.full((T, n_ext, n_item, SEQ_LENGTH), np.nan, dtype=np.float32)
    counts = np.zeros((T, n_ext, n_item), dtype=np.int16)
    obs_mean = np.full((T, n_ext, n_item), np.nan, dtype=np.float32)
    groups = {k: g for k, g in win.groupby(["pidx", "jidx"], sort=False)}
    print("observed external patient-item series", len(groups))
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
    assert np.isfinite(tensor[counts > 0]).all() and np.isnan(tensor[counts == 0]).all()
    np.savez_compressed(CACHE_DIR / "external_dynamic_tensor.npz", tensor=tensor, counts=counts,
                        obs_mean=obs_mean, landmarks=np.asarray(LANDMARK_DAYS),
                        patient_ids=ext["住院号"].to_numpy(dtype=np.int64), items=items)
    ext.to_csv(DATA_DIR / "external_cohort.csv", index=False, encoding="utf-8-sig")
    summary = dict(large_total=int(len(large)), large_model_usable=int((large["has_lab_within14"] == 1).sum()),
                   development=int(len(small)), overlap=int(len(set(large["住院号"]) & small_ids)),
                   external=int(n_ext), landmarks=LANDMARK_DAYS, n_items=int(n_item),
                   observed_series=int(len(groups)), elapsed=round(time.time() - t0, 1))
    (DATA_DIR / "external_build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for ti, t in enumerate(LANDMARK_DAYS):
        c = counts[ti]
        print(f"t={t:2d}: observed series {(c>0).sum():7d}; patients any {(c>0).any(axis=1).sum()}; "
              f"median entries {np.median(c.sum(axis=1)):.0f}; n>=7 {int((c>=7).sum())}")
    print("saved external tensor", tensor.shape, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
