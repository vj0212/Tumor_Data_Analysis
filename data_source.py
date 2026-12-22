"""Shared schema for the CSV and optional local MySQL copy."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
CSV = ROOT / "Tumor_Data_Cleaned.csv"
TABLE = "cleaned_biological_data"
FEATURES = ["gene_A_zscore", "gene_B_expr", "gene_C_expr_cleaned", "tumor_size_imputed", "age"]
TARGET = "High_Risk_Flag"


def database():
    from sqlalchemy import URL, create_engine

    if not all(os.getenv(key) for key in ("MYSQL_USER", "MYSQL_PASSWORD")):
        raise ValueError("Set MYSQL_USER and MYSQL_PASSWORD for the optional database path.")
    url = URL.create(
        "mysql+pymysql", username=os.environ["MYSQL_USER"], password=os.environ["MYSQL_PASSWORD"],
        host=os.getenv("MYSQL_HOST", "localhost"), port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DATABASE", "bio_pipeline"),
    )
    return create_engine(url, hide_parameters=True)


def read_csv(path=CSV):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.replace(r"[ -]", "_", regex=True)
    if not frame.columns.is_unique:
        raise ValueError("Duplicate columns after header normalization.")
    return frame


def split_data(frame):
    from sklearn.model_selection import StratifiedGroupKFold

    y = frame[TARGET].map({"High Risk": 1, "Low Risk": 0})
    groups = frame["patient_id"]
    if y.isna().any() or groups.isna().any() or y.nunique() != 2:
        raise ValueError("Expected nonempty IDs and both known labels.")
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, test = next(outer.split(x, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Repeated IDs across partitions")
    return x, y, groups, train, test
