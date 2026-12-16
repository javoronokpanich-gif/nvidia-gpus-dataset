from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
REF_PATH = BASE_DIR / "data" / "reference" / "gpus_reference.csv"
OUT_PATH = BASE_DIR / "data" / "processed" / "nvidia_gpus.csv"

FINAL_COLUMNS = [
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


def load_reference(path=REF_PATH):
    return pd.read_csv(path)


def clean_and_enrich(df):
    df = df.drop_duplicates(subset=["gpu_id"], keep="first").copy()
    df["model_name"] = df["model_name"].str.strip()
    df["series"] = df["series"].str.strip()
    df["architecture"] = df["architecture"].str.strip()
    df["form_factor"] = df["form_factor"].str.strip().str.lower()
    df["die_codename"] = df["die_codename"].str.strip()
    df["memory_type"] = df["memory_type"].str.strip()

    for col in ["release_year", "vram_gb", "memory_bus_bit", "cuda_cores", "tdp_watts", "msrp_usd"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")

    for col in ["memory_bandwidth_gbps", "rel_perf_index"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(1)

    df["perf_per_100w"] = (df["rel_perf_index"] / (df["tdp_watts"] / 100.0)).round(2)
    df["perf_per_100usd"] = (df["rel_perf_index"] / (df["msrp_usd"] / 100.0)).round(2)

    df = df.sort_values(by=["release_year", "rel_perf_index", "gpu_id"], ascending=[False, False, True]).reset_index(drop=True)
    return df[FINAL_COLUMNS]


def build_dataset(output_path=OUT_PATH):
    raw_df = load_reference()
    clean_df = clean_and_enrich(raw_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False, encoding="utf-8")
    return clean_df
