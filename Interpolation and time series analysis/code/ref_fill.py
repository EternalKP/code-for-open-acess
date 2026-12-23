from __future__ import annotations

import re

import numpy as np
import pandas as pd


def parse_single_ref(ref_value):
    if pd.isna(ref_value):
        return np.nan, np.nan, "unknown"
    ref_str = str(ref_value).strip()
    if ref_str == "" or ref_str == "空值" or ref_str.lower() == "nan":
        return np.nan, np.nan, "unknown"

    if any(k in ref_str for k in ["阴性", "阳性", "弱阳性", "Neg", "NEG", "Pos", "POS",
                                  "正常", "异常", "检出", "未检出"]):
        return np.nan, np.nan, "qual"
    if ref_str in ["S", "I", "R", "SDD", "s"]:
        return np.nan, np.nan, "qual"

    if ":" in ref_str and ref_str.startswith("<"):
        try:
            num_part = ref_str.replace("<", "").split(":")[0].strip()
            num = float(re.sub(r"[^\d.]", "", num_part))
            return np.nan, num, "single"
        except Exception:
            pass

    if "CFU" in ref_str or "cfu" in ref_str:
        try:
            num_match = re.search(r"([\d.]+)", ref_str.replace(">", "").replace("<", ""))
            if num_match:
                num = float(num_match.group(1))
                if "10^" in ref_str:
                    exponent = re.search(r"10\^(\d+)", ref_str)
                    if exponent:
                        num = 10 ** int(exponent.group(1))
                if ref_str.startswith(">"):
                    return num, np.nan, "single"
                elif ref_str.startswith("<"):
                    return np.nan, num, "single"
                return num, num, "single"
        except Exception:
            pass

    match = re.match(r"^([\d.]+)\s*[-~]\s*([\d.]+)$", ref_str)
    if match:
        try:
            low = float(match.group(1))
            high = float(match.group(2))
            return min(low, high), max(low, high), "range"
        except Exception:
            pass

    for prefix in ("<=", "<", ">=", ">"):
        if ref_str.startswith(prefix):
            try:
                num_part = ref_str.replace(prefix, "").strip()
                num_part = re.sub(r"[a-zA-Z/%·\^\s:]+", "", num_part).strip()
                num = float(num_part)
                if prefix.startswith("<"):
                    return np.nan, num, "single"
                return num, np.nan, "single"
            except Exception:
                continue

    numbers = re.findall(r"\d+\.?\d*", ref_str)
    if len(numbers) >= 2:
        try:
            nums = [float(n) for n in numbers]
            return min(nums), max(nums), "range"
        except Exception:
            pass
    elif len(numbers) == 1:
        try:
            v = float(numbers[0])
            return v, v, "single"
        except Exception:
            pass
    return np.nan, np.nan, "unknown"


def ref_to_fill_value(ref_value):
    low, high, ref_type = parse_single_ref(ref_value)
    ref_str = str(ref_value).strip() if not pd.isna(ref_value) else ""
    if ref_type == "range":
        return (low + high) / 2.0
    if ref_type == "single":
        if ref_str.startswith("<=") or ref_str.startswith("<"):
            num = low if not pd.isna(low) else high
            return np.nan if pd.isna(num) else num / 2.0
        if ref_str.startswith(">=") or ref_str.startswith(">"):
            num = low if not pd.isna(low) else high
            return np.nan if pd.isna(num) else num * 1.5
        if not pd.isna(low):
            return low
        if not pd.isna(high):
            return high
        return np.nan
    if ref_type == "qual":
        if ref_str in ("S", "s"):
            return 0.0
        if ref_str == "I":
            return 0.5
        if ref_str == "R":
            return 1.0
        if ref_str == "SDD":
            return 0.5
        if "弱阳性" in ref_str:
            return 0.5
        if "阳性" in ref_str or "Pos" in ref_str or "POS" in ref_str:
            return 1.0
        if "阴性" in ref_str or "Neg" in ref_str or "NEG" in ref_str:
            return 0.0
        if "正常" in ref_str:
            return 0.0
        if "异常" in ref_str:
            return 1.0
        if "未检出" in ref_str:
            return 0.0
        if "检出" in ref_str:
            return 1.0
        return np.nan
    return np.nan


def item_uniform_fill(refs) -> float:
    refs = pd.Series(refs).dropna()
    refs = refs[refs.astype(str).str.strip() != ""]
    if len(refs) == 0:
        return np.nan
    lows, highs, singles, quals = [], [], [], []
    for ref in refs.unique():
        low, high, kind = parse_single_ref(ref)
        if kind == "range":
            lows.append(low)
            highs.append(high)
        elif kind == "single":
            v = ref_to_fill_value(ref)
            if not pd.isna(v):
                singles.append(v)
        elif kind == "qual":
            quals.append(str(ref).strip())
    if lows and highs:
        return (min(lows) + max(highs)) / 2.0
    if singles:
        return float(np.median(singles))
    if quals:
        q = set(quals)
        if any("弱阳性" in x for x in q):
            return 0.5
        if any("阳性" in x or "Pos" in x or "POS" in x for x in q):
            return 1.0
        if any("阴性" in x or "Neg" in x or "NEG" in x for x in q):
            return 0.0
        if any("未检出" in x for x in q):
            return 0.0
        if any("检出" in x for x in q):
            return 1.0
        if any("正常" in x for x in q):
            return 0.0
        if any("异常" in x for x in q):
            return 1.0
        if any(x in ["S", "s"] for x in q):
            return 0.0
        if any(x == "I" for x in q):
            return 0.5
        if any(x == "R" for x in q):
            return 1.0
        if any(x == "SDD" for x in q):
            return 0.5
    return np.nan


def add_reference_fill(raw: pd.DataFrame, item_col: str = "item",
                       ref_col: str = "参考值范围") -> pd.DataFrame:
    raw = raw.copy()
    uniq = raw[[item_col, ref_col]].drop_duplicates().copy()
    uniq["_rf"] = [ref_to_fill_value(v) for v in uniq[ref_col]]
    fallback = {}
    for item, grp in raw.groupby(item_col, sort=False):
        fallback[item] = item_uniform_fill(grp[ref_col])
    raw["reference_fill"] = [ref_to_fill_value(v) for v in raw[ref_col]]
    miss = raw["reference_fill"].isna()
    if miss.any():
        raw.loc[miss, "reference_fill"] = raw.loc[miss, item_col].map(fallback)
    return raw
