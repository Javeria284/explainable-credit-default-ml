"""Central configuration: paths, seeds, column names. Every other file imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

RANDOM_SEED = 42
N_EVAL_OBSERVATIONS = 30   # PDF Sec. 3 says 30, Sec. 5 says 50 -> confirm with instructor, change here

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_XLS_NAME = "default of credit card clients.xls"
RAW_CSV = DATA_RAW / "credit_default_raw.csv"

ID_COL = "ID"
TARGET = "default"  # renamed from "default payment next month"

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
PAY_STATUS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # PAY_0 renamed to PAY_1
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
NUMERIC = ["LIMIT_BAL", "AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT
FEATURES = ["LIMIT_BAL"] + CATEGORICAL + ["AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT