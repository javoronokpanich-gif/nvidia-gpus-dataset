from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PATH = BASE_DIR / "data" / "processed" / "nvidia_gpus.csv"

REQUIRED_COLUMNS = [
    "gpu_id",
    "model_name",
    "series",
    "architecture",
    "form_factor",
    "release_year",
    "die_codename",
    "vram_gb",
    "memory_type",
    "memory_bus_bit",
    "memory_bandwidth_gbps",
    "cuda_cores",
    "tdp_watts",
    "msrp_usd",
    "rel_perf_index",
    "perf_per_100w",
    "perf_per_100usd",
]

VALID_FORM_FACTORS = {"desktop", "laptop"}


def validate_dataset(path=DEFAULT_PATH):
    df = pd.read_csv(path)
    errors = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")

    if df.empty:
        errors.append("Dataset is empty")

    if df["gpu_id"].duplicated().any():
        errors.append("Duplicate gpu_id values found")

    for col in ["gpu_id", "model_name", "series", "architecture", "form_factor", "release_year", "vram_gb", "cuda_cores", "tdp_watts", "rel_perf_index"]:
        if df[col].isna().any():
            errors.append(f"Null values in required column: {col}")

    bad_ff = set(df["form_factor"].dropna()) - VALID_FORM_FACTORS
    if bad_ff:
        errors.append(f"Unexpected form_factor: {bad_ff}")

    if ((df["release_year"] < 2016) | (df["release_year"] > 2026)).any():
        errors.append("release_year out of range [2016, 2026]")

    if (df["vram_gb"] <= 0).any() or (df["cuda_cores"] <= 0).any() or (df["tdp_watts"] <= 0).any():
        errors.append("Non-positive hardware spec found")

    if ((df["rel_perf_index"] <= 0) | (df["rel_perf_index"] > 200)).any():
        errors.append("rel_perf_index out of range (0, 200]")

    return errors
