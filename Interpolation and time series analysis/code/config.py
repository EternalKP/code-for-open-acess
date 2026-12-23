from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
WORKSPACE = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "01_数据"
CACHE_DIR = DATA_DIR / "缓存"
RESULT_DIR = PROJECT_ROOT / "03_结果"
AUDIT_DIR = PROJECT_ROOT / "04_审计"
for _p in (DATA_DIR, CACHE_DIR, RESULT_DIR, AUDIT_DIR):
    _p.mkdir(parents=True, exist_ok=True)

CLEAN_PROJECT = WORKSPACE / "去药敏_1075例_合并建模"
CLEAN_DATA = CLEAN_PROJECT / "01_数据" / "分析就绪"
CLEAN_CV = CLEAN_PROJECT / "03_结果" / "cv"
RAW_LAB_CACHE = WORKSPACE / "复现_2017-2020_14天_分并发症" / "01_数据" / "缓存" / "lab_df4_converted1.parquet"

SEQ_LENGTH = 7
WINDOW_DAYS = 14
LANDMARK_DAYS = [0, 1, 3, 5, 7, 10, 13]
CV_SEEDS = [42, 43, 44]
N_SPLITS = 10
SCALE_CLIP_QUANTILES = (0.005, 0.995)

OUTCOMES = [
    dict(name="MBI", label="改良Barthel指数", admission="MBI-入-值", discharge="MBI-出-值", k=15,
         primary=True, unit="分", learner="GBR"),
    dict(name="BLL-L", label="左下肢Brunnstrom分期", admission="Brunnstrom下肢-入-左",
         discharge="Brunnstrom下肢-出-左", k=10, primary=False, unit="期", learner="MLP"),
    dict(name="BUL-L", label="左上肢Brunnstrom分期", admission="Brunnstrom上肢-入-左",
         discharge="Brunnstrom上肢-出-左", k=15, primary=False, unit="期", learner="RF"),
    dict(name="BUL-R", label="右上肢Brunnstrom分期", admission="Brunnstrom上肢-入-右",
         discharge="Brunnstrom上肢-出-右", k=15, primary=False, unit="期", learner="GBR"),
    dict(name="BH-L", label="左手Brunnstrom分期", admission="Brunnstrom手-入-左",
         discharge="Brunnstrom手-出-左", k=15, primary=False, unit="期", learner="RF"),
    dict(name="BH-R", label="右手Brunnstrom分期", admission="Brunnstrom手-入-右",
         discharge="Brunnstrom手-出-右", k=15, primary=False, unit="期", learner="RF"),
    dict(name="BLL-R", label="右下肢Brunnstrom分期", admission="Brunnstrom下肢-入-右",
         discharge="Brunnstrom下肢-出-右", k=15, primary=False, unit="期", learner="Ridge"),
    dict(name="SeatedB", label="坐位平衡", admission="坐位平衡-入-值", discharge="坐位平衡-出-值",
         k=15, primary=False, unit="分", learner="MLP"),
    dict(name="StandingB", label="站立平衡", admission="站立平衡-入-值", discharge="站立平衡-出-值",
         k=15, primary=False, unit="分", learner="RF"),
    dict(name="Holden", label="Holden步行分级", admission="Holden-入-值", discharge="Holden-出-值",
         k=15, primary=False, unit="级", learner="RF"),
]
OUTCOME_BY_NAME = {d["name"]: d for d in OUTCOMES}
ORDINAL_RANGES = {
    "MBI": None, "BLL-L": (0, 6), "BUL-L": (0, 6), "BUL-R": (0, 6),
    "BH-L": (0, 6), "BH-R": (0, 6), "BLL-R": (0, 6),
    "SeatedB": (0, 5), "StandingB": (0, 5), "Holden": (0, 5),
}

DYNAMIC = "Dynamic"
STATIC = "StaticMean"
ADMISSION = "AdmissionOnly"
STRATEGIES = [ADMISSION, STATIC, DYNAMIC]
