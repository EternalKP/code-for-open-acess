from __future__ import annotations

import json

import pandas as pd

from config import RESULT_DIR, CV_SEEDS, LANDMARK_DAYS

OUT = RESULT_DIR / "动态插补_关键结果.xlsx"


def main():
    cohort = pd.read_csv(RESULT_DIR / "cohort_characteristics.csv")
    avail = pd.read_csv(RESULT_DIR / "data_availability_by_landmark.csv")
    oof = pd.read_csv(RESULT_DIR / "cv_pooled_oof_metrics.csv")
    boot = pd.read_csv(RESULT_DIR / "bootstrap_paired_differences.csv")
    folds = pd.read_csv(RESULT_DIR / "cv_summary_by_outcome_landmark_strategy.csv")
    paired = pd.read_csv(RESULT_DIR / "cv_paired_fold_differences.csv")
    extreme = pd.read_csv(RESULT_DIR / "extreme_error_by_outcome_day7.csv")
    extreme_agg = pd.read_csv(RESULT_DIR / "extreme_error_aggregate_day7.csv")
    risk_chars = pd.read_csv(RESULT_DIR / "subgroup_monitoring_characteristics.csv")
    risk_mbi = pd.read_csv(RESULT_DIR / "subgroup_mbi_metrics_day7.csv")
    risk_sec = pd.read_csv(RESULT_DIR / "subgroup_secondary_error_profile_day7.csv")
    ext = pd.read_csv(RESULT_DIR / "external_test_metrics_long.csv")
    ext_chars = pd.read_csv(RESULT_DIR / "external_vs_development_characteristics.csv")
    ext_counts = pd.read_csv(RESULT_DIR / "external_outcome_counts.csv")
    ext_sel = pd.read_csv(RESULT_DIR / "final_selected_items_small.csv")

    labels = {
        "n": "患者数", "age_mean": "年龄均值（岁）", "age_sd": "年龄标准差",
        "female_n": "女性例数", "female_pct": "女性比例（%）", "male_n": "男性例数",
        "admission_mbi_mean": "入院MBI均值", "admission_mbi_sd": "入院MBI标准差",
        "discharge_mbi_mean": "出院MBI均值", "discharge_mbi_sd": "出院MBI标准差",
        "los_median": "住院天数中位数", "los_q1": "住院天数P25", "los_q3": "住院天数P75",
        "complications_n": "有并发症例数", "complications_pct": "有并发症比例（%）",
    }
    c = cohort.iloc[0].to_dict()
    cohort_long = pd.DataFrame({"指标": [labels.get(k, k) for k in c], "值": list(c.values())})

    mbi = oof[oof.outcome == "MBI"].copy()
    mbi["strategy_zh"] = mbi.strategy.map({"AdmissionOnly": "仅入院评分线性回归", "StaticMean": "静态均值插补", "Dynamic": "动态插补"})
    mbi_boot = boot[(boot.outcome == "MBI") & (boot.metric.isin(["rmse", "mae", "r2"]))].copy()
    mbi_boot["comparator_zh"] = mbi_boot.comparator.map({"AdmissionOnly": "仅入院评分", "StaticMean": "静态均值插补"})
    sec = oof[(oof.outcome != "MBI") & (oof.landmark == 7)].copy()
    sec["strategy_zh"] = sec.strategy.map({"AdmissionOnly": "仅入院评分线性回归", "StaticMean": "静态均值插补", "Dynamic": "动态插补"})
    sec_boot = boot[(boot.outcome != "MBI") & (boot.landmark == 7)].copy()
    sec_wide_cols = ["outcome", "comparator", "metric", "diff_dynamic_minus_comparator", "ci_low", "ci_high"]

    fold_cols = ["outcome", "learner", "landmark", "strategy", "rmse_count",
                 "rmse_mean", "rmse_std", "mae_mean", "r2_mean", "cal_slope_mean"]
    fold_sel = folds[fold_cols].copy().rename(columns={"rmse_count": "n_folds"})

    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        cohort_long.to_excel(xw, sheet_name="01_队列特征", index=False)
        avail.to_excel(xw, sheet_name="02_各时间点数据可得性", index=False)
        mbi.to_excel(xw, sheet_name="03_MBI各时间点", index=False)
        mbi_boot.to_excel(xw, sheet_name="04_MBI配对bootstrap", index=False)
        sec.to_excel(xw, sheet_name="05_次要结局_第7天", index=False)
        sec_boot[sec_wide_cols].to_excel(xw, sheet_name="06_次要结局配对bootstrap", index=False)
        fold_sel.to_excel(xw, sheet_name="07_折均值±SD", index=False)
        paired.to_excel(xw, sheet_name="08_配对折差值", index=False)
        extreme.to_excel(xw, sheet_name="09_第7天大误差_分结局", index=False)
        extreme_agg.to_excel(xw, sheet_name="10_第7天大误差_汇总", index=False)
        risk_chars.to_excel(xw, sheet_name="11_高监测患者特征", index=False)
        risk_mbi.to_excel(xw, sheet_name="12_高监测_MBI", index=False)
        risk_sec.to_excel(xw, sheet_name="13_高监测_次要结局", index=False)
        ext.to_excel(xw, sheet_name="14_大队列外部测试_全部时间点", index=False)
        ext[ext.landmark == 7].to_excel(xw, sheet_name="15_大队列外部测试_第7天", index=False)
        ext_chars.to_excel(xw, sheet_name="16_开发队列与外部测试队列特征", index=False)
        ext_counts.to_excel(xw, sheet_name="17_外部测试各结局样本量", index=False)
        ext_sel.to_excel(xw, sheet_name="18_小队列最终入选项目", index=False)
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = openpyxl.load_workbook(OUT)
    fill = PatternFill("solid", fgColor="D9E2F3")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for j in range(1, ws.max_column + 1):
            letter = openpyxl.utils.get_column_letter(j)
            ws.column_dimensions[letter].width = 20 if j <= 2 else 16
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")
    wb.save(OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
