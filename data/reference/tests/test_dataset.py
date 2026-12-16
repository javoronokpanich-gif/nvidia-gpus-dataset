from pathlib import Path
import pandas as pd
from src.build_dataset import build_dataset
from src.validate import REQUIRED_COLUMNS, VALID_FORM_FACTORS, validate_dataset

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "nvidia_gpus.csv"


def test_build_and_file_exists():
    df = build_dataset()
    assert OUT_PATH.exists()
    assert len(df) >= 55


def test_validation_passes():
    assert validate_dataset(OUT_PATH) == []


def test_schema_and_types():
    df = pd.read_csv(OUT_PATH)
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["gpu_id"].is_unique
    assert set(df["form_factor"].unique()).issubset(VALID_FORM_FACTORS)


def test_key_models_present():
    df = pd.read_csv(OUT_PATH)
    ids = set(df["gpu_id"])
    expected = {"gtx-1080-ti", "rtx-2080-ti", "rtx-3080", "rtx-4090", "rtx-5090"}
    assert expected.issubset(ids)
