from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from config import (ADMISSION, CACHE_DIR, CLEAN_CV, CLEAN_DATA, CV_SEEDS,
                    DYNAMIC, OUTCOME_BY_NAME, OUTCOMES, RESULT_DIR, STATIC,
                    STRATEGIES, LANDMARK_DAYS, N_SPLITS, ORDINAL_RANGES,
                    SEQ_LENGTH)
from modeling_core import (calibration_metrics, make_estimator, ordinal_metrics,
                           quantile_scale_apply, quantile_scale_fit,
                           regression_metrics)

warnings.filterwarnings("ignore")

_G: dict = {}


def _init_worker(master, tensor, counts, obs_mean, ref_by_item, selections, outcomes):
    _G.clear()
    _G.update(master=master, tensor=tensor, counts=counts, obs_mean=obs_mean,
              ref_by_item=ref_by_item, selections=selections, outcomes=outcomes)


def _get_dataset(outcome: str) -> dict:
    d = OUTCOME_BY_NAME[outcome]
    m = (_G["master"][d["admission"]].notna() & _G["master"][d["discharge"]].notna()).to_numpy()
    rows = np.flatnonzero(m)
    return dict(y=_G["master"][d["discharge"]].to_numpy(dtype=float)[rows],
                admission=_G["master"][d["admission"]].to_numpy(dtype=float)[rows],
                pidx=rows, ids=_G["master"]["住院号"].to_numpy(dtype=np.int64)[rows],
                learner=d["learner"], ordinal_range=ORDINAL_RANGES[outcome], k=d["k"])


def _ref_values_for_fold(sel: np.ndarray, train_pidx: np.ndarray, n_pat: int) -> np.ndarray:
    train_flag = np.zeros(n_pat, dtype=bool)
    train_flag[train_pidx] = True
    refs = np.zeros(len(sel), dtype=float)
    for q, j in enumerate(sel):
        if int(j) not in _G["ref_by_item"]:
            refs[q] = 0.0
            continue
        p, v = _G["ref_by_item"][int(j)]
        val = v[train_flag[p]]
        if len(val) == 0 or not np.isfinite(np.median(val)):
            refs[q] = 0.0
        else:
            refs[q] = float(np.median(val))
    return refs


def _strategy_sequences(strategy: str, sel: np.ndarray, refs: np.ndarray,
                        pidx: np.ndarray) -> np.ndarray:
    tensor = _G["tensor"]
    counts = _G["counts"]
    obs_mean = _G["obs_mean"]
    x = tensor[:, pidx][:, :, sel, :].astype(np.float32, copy=True)
    c = counts[:, pidx][:, :, sel]
    n0 = c == 0
    if strategy == STATIC:
        mu = obs_mean[:, pidx][:, :, sel].astype(np.float32)
        x = np.where(n0[..., None], np.float32(np.nan), mu[..., None])
    fill = refs.astype(np.float32)[None, None, :, None]
    x = np.where(n0[..., None], fill, x)
    assert np.isfinite(x).all(), f"non-finite imputed sequences in {strategy}"
    return x


def _flatten_with_admission(seq: np.ndarray, admission: np.ndarray) -> np.ndarray:
    T, n, K, L = seq.shape
    lab = seq.reshape(T, n, K * L).astype(np.float64)
    adm = np.broadcast_to(admission[None, :, None], (T, n, 1)).astype(np.float64)
    return np.concatenate([adm, lab], axis=2)


def _metric_dict(y_true, pred, ordinal_range):
    rmse, mae, r2 = regression_metrics(y_true, pred)
    out = dict(rmse=rmse, mae=mae, r2=r2)
    intercept, slope = calibration_metrics(y_true, pred)
    out["cal_intercept"] = intercept
    out["cal_slope"] = slope
    if ordinal_range is None:
        out.update(exact_accuracy=np.nan, adjacent_accuracy=np.nan,
                   mean_abs_grade_error=np.nan, predicted_grade_min=np.nan,
                   predicted_grade_max=np.nan)
    else:
        out.update(ordinal_metrics(y_true, pred, *ordinal_range))
    return out


def _run_repeat(outcome: str, seed: int, max_folds: int) -> dict:
    ds = _get_dataset(outcome)
    y = ds["y"]
    n = len(y)
    T = len(LANDMARK_DAYS)
    k = int(ds["k"])
    learner = ds["learner"]
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    splits = list(kf.split(np.arange(n)))
    fold_rows, oof_rows = [], []
    for fold, (tr, te) in enumerate(splits, start=1):
        if fold > max_folds:
            break
        t0 = time.time()
        sel = _G["selections"][(outcome, int(seed), int(fold))]
        if len(sel) != k:
            raise RuntimeError(f"selection length {len(sel)} != k {k}: {outcome} {seed} {fold}")
        k_actual = len(sel)
        refs = _ref_values_for_fold(sel, ds["pidx"][tr], len(_G["master"]))
        ytr, yte = y[tr], y[te]
        ytr_snap = np.tile(ytr, T)
        seed_model = int(seed * 100 + fold)

        common = dict(outcome=outcome, learner=learner, repeat=int(seed), fold=int(fold),
                      n_train_unique=int(len(tr)), n_test=int(len(te)),
                      n_snapshots_train=int(len(ytr_snap)), n_features=int(1 + k_actual * SEQ_LENGTH))

        base = LinearRegression().fit(ds["admission"][tr].reshape(-1, 1), ytr)
        pred_adm = base.predict(ds["admission"][te].reshape(-1, 1))
        for ti, t in enumerate(LANDMARK_DAYS):
            fold_rows.append(dict(**common, landmark=int(t), strategy=ADMISSION,
                                  elapsed_fold=time.time() - t0,
                                  **_metric_dict(yte, pred_adm, ds["ordinal_range"])))
            for pid, yt, yp in zip(ds["ids"][te], yte, pred_adm):
                oof_rows.append(dict(outcome=outcome, repeat=int(seed), fold=int(fold),
                                     landmark=int(t), strategy=ADMISSION,
                                     patient_id=int(pid), y_true=float(yt), y_pred=float(yp)))

        for strategy in (STATIC, DYNAMIC):
            ts = time.time()
            seq = _strategy_sequences(strategy, sel, refs, ds["pidx"])
            X = _flatten_with_admission(seq, ds["admission"])
            del seq
            p = X.shape[2]
            Xtr_raw = X[:, tr, :].reshape(T * len(tr), p)
            params = quantile_scale_fit(Xtr_raw)
            Xtr_std = quantile_scale_apply(Xtr_raw, params)
            est = make_estimator(learner, len(tr), seed_model)
            est.fit(Xtr_std, ytr_snap)
            fit_seconds = time.time() - ts
            for ti, t in enumerate(LANDMARK_DAYS):
                Xte_raw = X[ti, te, :]
                pred = np.asarray(est.predict(quantile_scale_apply(Xte_raw, params)), dtype=float)
                if not np.isfinite(pred).all():
                    raise RuntimeError(f"Non-finite predictions: {outcome} {seed} {fold} {strategy} t={t}")
                fold_rows.append(dict(**common, landmark=int(t), strategy=strategy,
                                      elapsed_fold=time.time() - t0, fit_seconds=fit_seconds,
                                      **_metric_dict(yte, pred, ds["ordinal_range"])))
                for pid, yt, yp in zip(ds["ids"][te], yte, pred):
                    oof_rows.append(dict(outcome=outcome, repeat=int(seed), fold=int(fold),
                                         landmark=int(t), strategy=strategy,
                                         patient_id=int(pid), y_true=float(yt), y_pred=float(yp)))
            del X, Xtr_raw, Xtr_std
        print(f"  {outcome} seed{seed} fold{fold} done in {time.time()-t0:.1f}s", flush=True)
    return dict(fold_rows=fold_rows, oof_rows=oof_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", default="all")
    ap.add_argument("--seeds", default=",".join(map(str, CV_SEEDS)))
    ap.add_argument("--max-folds", type=int, default=N_SPLITS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    outcome_names = list(OUTCOME_BY_NAME) if args.outcomes == "all" else args.outcomes.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    outdir = (RESULT_DIR / "cv" / "_pilot" / args.tag) if args.tag else (RESULT_DIR / "cv")
    outdir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(CLEAN_DATA / "cohort_master.csv", encoding="utf-8-sig")
    z = np.load(CACHE_DIR / "dynamic_tensor.npz", allow_pickle=True)
    tensor, counts, obs_mean = z["tensor"], z["counts"], z["obs_mean"]
    assert list(z["landmarks"]) == LANDMARK_DAYS
    zr = pd.read_parquet(CACHE_DIR / "reference_fill_rows.parquet")
    ref_by_item = {}
    for j, grp in zr.groupby("jidx", sort=False):
        ref_by_item[int(j)] = (grp["pidx"].to_numpy(dtype=int),
                               grp["reference_fill"].to_numpy(dtype=float))
    sel_df = pd.read_csv(CLEAN_CV / "cv_selected_items.csv")
    sel_df = sel_df[sel_df["group"] == 2]
    selections = {}
    for (oc, rp, fd), grp in sel_df.groupby(["outcome", "repeat", "fold"], sort=False):
        selections[(str(oc), int(rp), int(fd))] = np.sort(grp["item_index"].to_numpy(dtype=int))
    print(f"loaded tensor {tensor.shape}; selections {len(selections)}; ref items {len(ref_by_item)}")
    for oc in outcome_names:
        print(" ", oc, OUTCOME_BY_NAME[oc]["learner"], "K=", OUTCOME_BY_NAME[oc]["k"])

    tasks = [(oc, sd) for oc in outcome_names for sd in seeds]
    t0 = time.time()
    fold_rows, oof_rows = [], []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker,
                             initargs=(master, tensor, counts, obs_mean, ref_by_item,
                                       selections, outcome_names)) as pool:
        futs = {pool.submit(_run_repeat, oc, sd, args.max_folds): (oc, sd) for oc, sd in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            oc, sd = futs[fut]
            res = fut.result()
            fold_rows.extend(res["fold_rows"])
            oof_rows.extend(res["oof_rows"])
            print(f"completed {oc} seed{sd} ({i}/{len(tasks)}) elapsed {time.time()-t0:.1f}s", flush=True)
    folds = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(oof_rows)
    folds.to_csv(outdir / "cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
    oof.to_parquet(outdir / "cv_oof_predictions.parquet", index=False)
    elapsed = time.time() - t0
    manifest = dict(script="02_代码/train_dynamic.py", outcomes=outcome_names, seeds=seeds,
                    max_folds=args.max_folds, landmarks=LANDMARK_DAYS,
                    n_splits=N_SPLITS, strategies=STRATEGIES,
                    learners={o: OUTCOME_BY_NAME[o]["learner"] for o in outcome_names},
                    selection="reused fold-specific top-K item_index from preceding pooled analysis (training-fold Spearman on that analysis, training folds only)",
                    training="one model per outcome on snapshots from all landmarks of outer-training patients; equal snapshot weight; frozen for all test landmarks",
                    preprocessing="training-fold [0.5%,99.5%] winsorization and z standardization over pooled training snapshots",
                    mlp_alpha=10.0,
                    n_fold_rows=int(len(folds)), n_oof_rows=int(len(oof)),
                    elapsed_seconds=elapsed, jobs=args.jobs,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  pandas=pd.__version__, sklearn=sklearn.__version__),
                    tag=args.tag or "final")
    (outdir / "cv_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(f"finished {elapsed:.1f}s: fold rows {len(folds)}, oof rows {len(oof)} -> {outdir}")


if __name__ == "__main__":
    main()
