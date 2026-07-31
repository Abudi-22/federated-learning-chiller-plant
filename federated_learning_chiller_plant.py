from __future__ import annotations

# ============================================================
# ONE-CELL COMPREHENSIVE DISSERTATION SIMULATION CODE
# Federated learning for predictive maintenance in district cooling systems
# Algorithms: Centralised MLP, FedAvg, FedProx and SCAFFOLD
# Dataset: LBNL Fault Detection and Diagnostics Data Sets – Chiller Plant
# Outputs: CSV, JSON, figures, trained-model artefacts and ZIP bundle
# ============================================================


# ============================================================
# 0. INSTALLATION AND RUNTIME SETUP
# ============================================================
# This cell avoids notebook-breaking shell magic and is safe in Google Colab.

import sys
import subprocess
import importlib.util
from pathlib import Path

REQUIRED_PACKAGES = [
    "numpy", "pandas", "scikit-learn", "matplotlib", "scipy", "torch", "tqdm"
]

def _package_available(package_name: str) -> bool:
    import_name = package_name.replace("scikit-learn", "sklearn")
    return importlib.util.find_spec(import_name) is not None

for package in REQUIRED_PACKAGES:
    if not _package_available(package):
        print(f"Installing missing package: {package}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

print("Runtime setup complete.")



# ============================================================
# 1. IMPORTS, GLOBAL CONFIGURATION AND REPRODUCIBILITY
# ============================================================
import os
import re
import io
import gc
import json
import math
import time
import zipfile
import shutil
import random
import warnings
import datetime as dt
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

try:
    from scipy.stats import friedmanchisquare, wilcoxon
except Exception:
    friedmanchisquare = None
    wilcoxon = None

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from IPython.display import display
except Exception:
    def display(obj):
        try:
            print(obj.to_string())
        except Exception:
            print(obj)



def running_in_colab() -> bool:
    try:
        import google.colab  # type: ignore
        return True
    except Exception:
        return False


@dataclass
class Config:
    # Dataset acquisition
    dataset_page_url: str = "https://faultdetection.lbl.gov/dataset/simulated-chiller-plant/"
    direct_zip_url: str = "https://fdddata.lbl.gov/data/Simulated_LBNL_FDD_Data_Sets_Chiller_Plant/LBNL_FDD_Data_Sets_Chiller_Plant.zip"
    # Optional: set this to a Drive or local path if you already have the ZIP.
    user_supplied_zip_path: str = ""

    # Working directories
    project_dir: str = "/content/lbnl_chiller_federated_dissertation" if running_in_colab() else "./lbnl_chiller_federated_dissertation"
    output_dir_name: str = "csv_outputs"
    figure_dir_name: str = "figures_out"
    model_dir_name: str = "model_outputs"

    # Final dissertation run profile.
    # This version is configured to use the complete LBNL ZIP structure and a much larger
    # analytical sample than the rapid-test version. It reads from every CSV file in the
    # dataset ZIP, preserves all fault/fault-free cases found in the archive, and samples
    # up to 800,000 rows for a richer Chapter Four analysis while remaining practical in
    # Google Colab. Increase to 1_000_000+ only when Colab High-RAM is available.
    max_total_rows: int = 800_000
    rows_per_csv_estimate: int = 525_540  # one-year one-minute LBNL files are approximately this size.
    catalogue_sample_rows_per_file: int = 5_000
    max_base_features: int = 48
    max_engineered_features: int = 24
    rolling_window_rows: int = 12
    random_seed: int = 2026

    # Data split
    train_frac: float = 0.70
    validation_frac: float = 0.15
    test_frac: float = 0.15

    # Federated simulation
    num_clients: int = 5
    scenarios: Tuple[str, ...] = ("low", "medium", "high")
    algorithms: Tuple[str, ...] = ("FedAvg", "FedProx", "SCAFFOLD")
    seeds: Tuple[int, ...] = (13, 37, 73, 101, 2025)
    client_fraction: float = 1.0
    max_rounds: int = 25
    local_epochs: int = 1
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    target_validation_macro_f1: float = 0.96
    fedprox_mu_grid: Tuple[float, ...] = (0.0, 0.001, 0.01, 0.1, 0.5)
    fedprox_tuning_rounds: int = 8

    # Centralised model
    centralised_epochs: int = 50
    patience: int = 8
    hidden_1: int = 128
    hidden_2: int = 64
    dropout: float = 0.10

    # Output download behaviour
    download_results_zip_automatically: bool = True
    download_each_csv_individually: bool = True  # required: automatically download every CSV as well as the ZIP bundle.


CONFIG = Config()

PROJECT_DIR = Path(CONFIG.project_dir)
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = PROJECT_DIR / CONFIG.output_dir_name
FIG_DIR = PROJECT_DIR / CONFIG.figure_dir_name
MODEL_DIR = PROJECT_DIR / CONFIG.model_dir_name
for d in [PROJECT_DIR, DATA_DIR, OUT_DIR, FIG_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_global_seed(CONFIG.random_seed)

print(f"Project directory: {PROJECT_DIR}")
print(f"Output directory:  {OUT_DIR}")
print(f"Figure directory:  {FIG_DIR}")
print(f"Device:            {DEVICE}")
print(json.dumps(asdict(CONFIG), indent=2))



# ============================================================
# 2. DATASET ACQUISITION
# ============================================================

import requests

from urllib.parse import urljoin


def discover_dataset_zip_links(page_url: str) -> List[str]:
    """Discover ZIP links from the official dataset page as a fallback to the direct URL."""
    links: List[str] = []
    try:
        response = requests.get(page_url, timeout=30)
        response.raise_for_status()
        for href in re.findall(r"href=[\"']([^\"']+)[\"']", response.text, flags=re.IGNORECASE):
            absolute = urljoin(page_url, href)
            if absolute.lower().endswith(".zip") and absolute not in links:
                links.append(absolute)
    except Exception as exc:
        print(f"Could not discover ZIP links from dataset page: {exc}")
    return links


def download_file_stream(url: str, destination: Path, min_expected_mb: int = 20, timeout: int = 90) -> bool:
    """Download a large file with progress. Return True only if the result looks valid."""
    try:
        print(f"Attempting dataset download from:\n{url}")
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(destination, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        size_mb = destination.stat().st_size / (1024 ** 2)
        if size_mb < min_expected_mb:
            print(f"Downloaded file is only {size_mb:.2f} MB; it does not look like the dataset ZIP.")
            return False
        print(f"Downloaded ZIP: {destination} ({size_mb:.2f} MB)")
        return True
    except Exception as exc:
        print(f"Direct download did not complete: {exc}")
        return False


def locate_or_acquire_dataset_zip(config: Config) -> Path:
    """Locate an existing ZIP, download it, or request manual upload in Colab."""
    candidates = []
    if config.user_supplied_zip_path.strip():
        candidates.append(Path(config.user_supplied_zip_path).expanduser())
    candidates.extend([
        DATA_DIR / "LBNL_FDD_Data_Sets_Chiller_Plant.zip",
        Path("/content/LBNL_FDD_Data_Sets_Chiller_Plant.zip"),
        Path("/content/drive/MyDrive/LBNL_FDD_Data_Sets_Chiller_Plant.zip"),
    ])

    for path in candidates:
        if path.exists() and path.suffix.lower() == ".zip":
            print(f"Using existing dataset ZIP: {path}")
            return path

    zip_path = DATA_DIR / "LBNL_FDD_Data_Sets_Chiller_Plant.zip"
    if not zip_path.exists():
        # First try the known direct URL, then discover any current ZIP links on the official LBNL page.
        candidate_urls = [config.direct_zip_url] + [u for u in discover_dataset_zip_links(config.dataset_page_url) if u != config.direct_zip_url]
        for url in candidate_urls:
            ok = download_file_stream(url, zip_path)
            if ok:
                return zip_path
            if zip_path.exists():
                try:
                    zip_path.unlink()
                except Exception:
                    pass

    if running_in_colab():
        print("\nManual upload fallback active for the LBNL chiller plant ZIP file.")
        from google.colab import files  # type: ignore
        uploaded = files.upload()
        for name, content in uploaded.items():
            if name.lower().endswith(".zip"):
                manual_path = DATA_DIR / name
                with open(manual_path, "wb") as f:
                    f.write(content)
                print(f"Uploaded ZIP stored at: {manual_path}")
                return manual_path

    raise RuntimeError(
        "Dataset ZIP was not found through the configured paths, direct URL, discovered links, or Colab upload."
    )


DATASET_ZIP = locate_or_acquire_dataset_zip(CONFIG)
print("Dataset ZIP ready:", DATASET_ZIP)



# ============================================================
# 3. UTILITY FUNCTIONS FOR ZIP INSPECTION, LABEL PARSING AND OUTPUTS
# ============================================================


def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = OUT_DIR / name
    df.to_csv(path, index=False)
    return path


def save_json(obj: Any, name: str) -> Path:
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    return path


def clean_column_name(name: str) -> str:
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def list_csv_members(zip_path: Path) -> List[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        all_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and not m.endswith("/")]
    # Prefer actual chiller-plant time-series files and avoid any metadata/inventory CSVs that may be bundled.
    data_members = [
        m for m in all_members
        if re.search(r"chiller[_\- ]*plant|chillerplant", Path(m).name.lower())
        and "inventory" not in Path(m).name.lower()
        and "metadata" not in Path(m).name.lower()
    ]
    members = sorted(data_members if data_members else all_members)
    if not members:
        raise RuntimeError("No CSV files were found inside the dataset ZIP.")
    return members


def infer_time_column(columns: Iterable[str]) -> Optional[str]:
    candidates = []
    for c in columns:
        lc = str(c).lower()
        if lc in {"datetime", "date_time", "timestamp", "time", "date"}:
            candidates.append(c)
        elif "date" in lc or "time" in lc:
            candidates.append(c)
    return candidates[0] if candidates else None


def parse_fault_from_filename(member: str) -> Dict[str, str]:
    """Infer fault family, severity and binary label from a CSV filename.

    Examples handled:
    - ChillerPlant.csv -> fault_free
    - ChillerPlant_bypass_leakage_025.csv -> family=bypass_leakage, severity=025
    - ChillerPlant_chiller_bias_-2.csv -> family=chiller_bias, severity=-2
    """
    stem = Path(member).stem
    s = stem.lower()
    s = re.sub(r"^lbnl[_\- ]*fdd[_\- ]*data[_\- ]*sets[_\- ]*", "", s)
    s = re.sub(r"^chiller[_\- ]*plant[_\- ]*", "", s)
    s = re.sub(r"^chillerplant[_\- ]*", "", s)
    s = s.strip("_-")
    if s in {"", "normal", "faultfree", "fault_free", "nofault", "no_fault", "baseline"}:
        return {
            "fault_condition": "fault_free",
            "fault_family": "fault_free",
            "fault_severity": "0",
            "binary_label": "normal",
        }
    tokens = [t for t in re.split(r"[_\s]+", s) if t]
    severity = "unknown"
    if tokens:
        last = tokens[-1]
        # severity tokens in this dataset often look like 025, 050, 075, -1, -2, 1, 2, etc.
        if re.fullmatch(r"-?\d+(?:\.\d+)?", last):
            severity = last
            tokens = tokens[:-1]
    family = "_".join(tokens) if tokens else s
    condition = f"{family}_{severity}" if severity != "unknown" else family
    return {
        "fault_condition": condition,
        "fault_family": family,
        "fault_severity": severity,
        "binary_label": "faulty",
    }


def domain_score(column: str) -> int:
    c = clean_column_name(column)
    score = 0
    high_value_terms = ["temp", "flow", "load", "pow", "power", "pressure", "dp", "spd", "speed", "ctrl", "status", "sta", "set", "spt"]
    for term in high_value_terms:
        if term in c:
            score += 2
    # Prioritise core district-cooling and chiller-plant variables.
    for term in ["cwl", "chl", "cdwl", "ct", "oa"]:
        if c.startswith(term) or f"_{term}_" in c:
            score += 1
    # Avoid raw time-like or ID-like fields.
    if any(term in c for term in ["datetime", "timestamp", "date", "time"]):
        score -= 10
    return score


def estimate_model_size_mb(model: nn.Module) -> Tuple[int, float]:
    n_params = sum(p.numel() for p in model.parameters())
    mb = n_params * 4 / (1024 ** 2)  # float32
    return int(n_params), float(mb)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


CSV_MEMBERS = list_csv_members(DATASET_ZIP)
print(f"CSV files found: {len(CSV_MEMBERS)}")
for m in CSV_MEMBERS[:10]:
    print(" -", m)
if len(CSV_MEMBERS) > 10:
    print(" ...")



# ============================================================
# 4. DATA INVENTORY AND COLUMN CATALOGUE
# ============================================================


def build_inventory_and_catalogue(zip_path: Path, members: List[str], config: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    inventory_rows = []
    catalogue_rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in tqdm(members, desc="Inspecting CSV files"):
            info = zf.getinfo(member)
            labels = parse_fault_from_filename(member)
            try:
                with zf.open(member) as f:
                    sample = pd.read_csv(f, nrows=config.catalogue_sample_rows_per_file)
            except UnicodeDecodeError:
                with zf.open(member) as f:
                    sample = pd.read_csv(f, nrows=config.catalogue_sample_rows_per_file, encoding="latin1")

            time_col = infer_time_column(sample.columns)
            missing_pct = float(sample.isna().mean().mean() * 100) if len(sample) else np.nan
            inventory_rows.append({
                "source_file": Path(member).name,
                "zip_member": member,
                "rows_estimated": config.rows_per_csv_estimate,
                "columns": int(sample.shape[1]),
                "compressed_size_mb": round(info.compress_size / (1024 ** 2), 4),
                "uncompressed_size_mb": round(info.file_size / (1024 ** 2), 4),
                "time_column_used_if_available": time_col or "not_detected",
                "fault_condition_from_path": labels["fault_condition"],
                "fault_family_from_path": labels["fault_family"],
                "fault_severity_from_path": labels["fault_severity"],
                "binary_label_from_path": labels["binary_label"],
                "sample_missing_cells_pct": round(missing_pct, 4),
            })

            for col in sample.columns:
                series = sample[col]
                numeric = pd.to_numeric(series, errors="coerce")
                numeric_ratio = float(numeric.notna().mean()) if len(series) else 0.0
                missing_ratio = float(series.isna().mean()) if len(series) else 1.0
                nunique_numeric = int(numeric.nunique(dropna=True)) if numeric_ratio > 0 else 0
                catalogue_rows.append({
                    "source_file": Path(member).name,
                    "zip_member": member,
                    "column_name": col,
                    "clean_column_name": clean_column_name(col),
                    "sample_dtype": str(series.dtype),
                    "sample_numeric_ratio": round(numeric_ratio, 4),
                    "sample_missing_ratio": round(missing_ratio, 4),
                    "sample_nunique_numeric": nunique_numeric,
                    "domain_score": domain_score(col),
                    "candidate_numeric_feature": bool(numeric_ratio >= 0.95 and missing_ratio <= 0.30 and nunique_numeric > 2 and domain_score(col) >= 0),
                })

    inventory = pd.DataFrame(inventory_rows)
    catalogue = pd.DataFrame(catalogue_rows)
    return inventory, catalogue


inventory_df, catalogue_df = build_inventory_and_catalogue(DATASET_ZIP, CSV_MEMBERS, CONFIG)
save_csv(inventory_df, "01_data_inventory.csv")
save_csv(catalogue_df, "02_column_catalog.csv")

print("Inventory saved:", OUT_DIR / "01_data_inventory.csv")
print("Column catalogue saved:", OUT_DIR / "02_column_catalog.csv")
display(inventory_df.head())
display(catalogue_df.head())



# ============================================================
# 5. NUMERIC FEATURE SELECTION AND MEMORY-SAFE SAMPLING PLAN
# ============================================================


def select_base_features(catalogue: pd.DataFrame, config: Config) -> pd.DataFrame:
    grouped = (
        catalogue.groupby(["column_name", "clean_column_name"], as_index=False)
        .agg(
            files_seen=("source_file", "nunique"),
            mean_numeric_ratio=("sample_numeric_ratio", "mean"),
            mean_missing_ratio=("sample_missing_ratio", "mean"),
            mean_nunique_numeric=("sample_nunique_numeric", "mean"),
            domain_score=("domain_score", "sum"),
            candidate_numeric_feature=("candidate_numeric_feature", "mean"),
        )
    )
    n_files = catalogue["source_file"].nunique()
    grouped["selected_base_feature"] = (
        (grouped["files_seen"] >= max(1, int(0.80 * n_files))) &
        (grouped["mean_numeric_ratio"] >= 0.95) &
        (grouped["mean_missing_ratio"] <= 0.30) &
        (grouped["mean_nunique_numeric"] > 2) &
        (grouped["domain_score"] >= 0)
    )
    selected = grouped[grouped["selected_base_feature"]].copy()
    selected = selected.sort_values(
        by=["domain_score", "files_seen", "mean_nunique_numeric"],
        ascending=[False, False, False],
    ).head(config.max_base_features)
    grouped["selected_base_feature"] = grouped["column_name"].isin(selected["column_name"])
    return grouped.sort_values(by=["selected_base_feature", "domain_score"], ascending=[False, False])


feature_selection_df = select_base_features(catalogue_df, CONFIG)
save_csv(feature_selection_df, "03_numeric_feature_selection.csv")
BASE_FEATURES = feature_selection_df.loc[feature_selection_df["selected_base_feature"], "column_name"].tolist()
print(f"Selected base numeric features: {len(BASE_FEATURES)}")
print(BASE_FEATURES[:20])


def build_sampling_quotas(members: List[str], config: Config) -> pd.DataFrame:
    n_files = len(members)
    base_quota = max(1, config.max_total_rows // n_files)
    remainder = config.max_total_rows % n_files
    rows = []
    for i, member in enumerate(members):
        quota = base_quota + (1 if i < remainder else 0)
        step = max(1, int(config.rows_per_csv_estimate // max(1, quota)))
        offset = (config.random_seed + i * 17) % step
        labels = parse_fault_from_filename(member)
        rows.append({
            "source_file": Path(member).name,
            "zip_member": member,
            "sample_quota": quota,
            "sampling_step": step,
            "sampling_offset": offset,
            **labels,
        })
    return pd.DataFrame(rows)


sampling_quotas_df = build_sampling_quotas(CSV_MEMBERS, CONFIG)
save_csv(sampling_quotas_df, "04_sampling_quotas_by_file.csv")
display(sampling_quotas_df.head())



# ============================================================
# 6. LOAD MEMORY-SAFE ANALYTICAL SAMPLE FROM ZIP
# ============================================================


def read_sample_from_member(
    zf: zipfile.ZipFile,
    member: str,
    usecols: List[str],
    quota: int,
    step: int,
    offset: int,
) -> pd.DataFrame:
    """Read a uniform systematic sample from a CSV inside a ZIP."""
    def skip_func(i: int) -> bool:
        # i=0 is header and must not be skipped.
        if i == 0:
            return False
        return ((i - 1 - offset) % step) != 0

    with zf.open(member) as f:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in usecols, skiprows=skip_func, nrows=quota, low_memory=False)
        except ValueError:
            # Fallback when usecols mismatch occurs due to whitespace or encoding issues.
            f.seek(0)
            df = pd.read_csv(f, skiprows=skip_func, nrows=quota, low_memory=False)
            existing = [c for c in usecols if c in df.columns]
            df = df[existing]
    return df


def load_analytical_sample(zip_path: Path, quotas: pd.DataFrame, base_features: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    report_rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for _, row in tqdm(quotas.iterrows(), total=len(quotas), desc="Loading sampled rows"):
            member = row["zip_member"]
            with zf.open(member) as f:
                header = pd.read_csv(f, nrows=0).columns.tolist()
            time_col = infer_time_column(header)
            usecols = list(dict.fromkeys(([time_col] if time_col else []) + base_features))
            t0 = time.time()
            try:
                part = read_sample_from_member(
                    zf=zf,
                    member=member,
                    usecols=usecols,
                    quota=int(row["sample_quota"]),
                    step=int(row["sampling_step"]),
                    offset=int(row["sampling_offset"]),
                )
                labels = parse_fault_from_filename(member)
                part["source_file"] = Path(member).name
                part["fault_condition"] = labels["fault_condition"]
                part["fault_family"] = labels["fault_family"]
                part["fault_severity"] = labels["fault_severity"]
                part["binary_label"] = labels["binary_label"]
                if time_col and time_col in part.columns:
                    part["timestamp"] = pd.to_datetime(part[time_col], errors="coerce")
                else:
                    part["timestamp"] = pd.NaT
                frames.append(part)
                report_rows.append({
                    "source_file": Path(member).name,
                    "zip_member": member,
                    "rows_loaded": len(part),
                    "columns_loaded": part.shape[1],
                    "seconds": round(time.time() - t0, 3),
                    "status": "loaded",
                })
            except Exception as exc:
                report_rows.append({
                    "source_file": Path(member).name,
                    "zip_member": member,
                    "rows_loaded": 0,
                    "columns_loaded": 0,
                    "seconds": round(time.time() - t0, 3),
                    "status": f"failed: {exc}",
                })
    if not frames:
        raise RuntimeError("No data could be loaded from the dataset ZIP.")
    df = pd.concat(frames, ignore_index=True)
    return df, pd.DataFrame(report_rows)


raw_df, loading_report_df = load_analytical_sample(DATASET_ZIP, sampling_quotas_df, BASE_FEATURES)
save_csv(loading_report_df, "05_chunk_loading_report.csv")
print(raw_df.shape)
display(loading_report_df.head())
display(raw_df.head())



# ============================================================
# 7. FEATURE ENGINEERING, MISSINGNESS SCREENING AND LABEL DISTRIBUTIONS
# ============================================================


def clean_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {c: clean_column_name(c) for c in df.columns}
    # Avoid duplicate clean names by appending suffixes.
    seen = {}
    final = {}
    for old, new in rename.items():
        if new in seen:
            seen[new] += 1
            final[old] = f"{new}_{seen[new]}"
        else:
            seen[new] = 0
            final[old] = new
    return df.rename(columns=final)


def engineer_features(df: pd.DataFrame, config: Config) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    df = clean_dataframe_columns(df.copy())
    label_cols = ["source_file", "fault_condition", "fault_family", "fault_severity", "binary_label", "timestamp"]
    for col in df.columns:
        if col not in label_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    engineering_log = []

    def add_delta(new_col: str, a: str, b: str, note: str):
        if a in df.columns and b in df.columns:
            df[new_col] = df[a] - df[b]
            engineering_log.append({"engineered_feature": new_col, "formula": f"{a} - {b}", "purpose": note})

    add_delta("delta_secondary_chilled_water_temp", "cwl_sec_rw_temp", "cwl_sec_sw_temp", "secondary loop thermal differential")
    add_delta("delta_primary_chilled_water_temp", "cwl_pri_rw_temp", "cwl_pri_sw_temp", "primary loop thermal differential")
    add_delta("delta_condenser_water_temp", "cdwl_rw_temp", "cdwl_sw_temp", "condenser loop thermal differential")

    if "cwl_sec_load" in df.columns and "cwl_sec_cw_flow" in df.columns:
        df["load_per_secondary_flow"] = df["cwl_sec_load"] / (df["cwl_sec_cw_flow"].replace(0, np.nan))
        engineering_log.append({"engineered_feature": "load_per_secondary_flow", "formula": "cwl_sec_load / cwl_sec_cw_flow", "purpose": "load normalisation"})

    power_cols = [c for c in df.columns if ("pow" in c or "power" in c) and c not in label_cols]
    if power_cols:
        df["total_measured_power"] = df[power_cols].sum(axis=1, min_count=1)
        engineering_log.append({"engineered_feature": "total_measured_power", "formula": "sum(power columns)", "purpose": "plant-level energy proxy"})
    chiller_power_cols = [c for c in power_cols if "chl" in c]
    if chiller_power_cols:
        df["total_chiller_power"] = df[chiller_power_cols].sum(axis=1, min_count=1)
        engineering_log.append({"engineered_feature": "total_chiller_power", "formula": "sum(chiller power columns)", "purpose": "chiller energy proxy"})

    # Add leakage-safe rolling features using only past values within each source file.
    candidate_roll_cols = [c for c in ["cwl_sec_load", "cwl_sec_cw_flow", "cwl_sec_sw_temp", "cwl_sec_rw_temp", "total_measured_power"] if c in df.columns]
    if "timestamp" in df.columns:
        df = df.sort_values(["source_file", "timestamp"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    for col in candidate_roll_cols[:4]:
        mean_col = f"{col}_past_roll_mean"
        std_col = f"{col}_past_roll_std"
        df[mean_col] = df.groupby("source_file")[col].transform(lambda s: s.shift(1).rolling(config.rolling_window_rows, min_periods=1).mean())
        df[std_col] = df.groupby("source_file")[col].transform(lambda s: s.shift(1).rolling(config.rolling_window_rows, min_periods=2).std())
        engineering_log.append({"engineered_feature": mean_col, "formula": f"past rolling mean of {col}", "purpose": "temporal degradation context"})
        engineering_log.append({"engineered_feature": std_col, "formula": f"past rolling standard deviation of {col}", "purpose": "temporal stability context"})

    numeric_cols = [c for c in df.columns if c not in label_cols and pd.api.types.is_numeric_dtype(df[c])]
    # Remove features with too much missingness or near-constant behaviour.
    screen = []
    selected = []
    for c in numeric_cols:
        miss = float(df[c].isna().mean())
        nunique = int(df[c].nunique(dropna=True))
        var = float(np.nanvar(df[c].values)) if df[c].notna().any() else 0.0
        keep = miss <= 0.35 and nunique > 2 and np.isfinite(var) and var > 0
        screen.append({
            "feature": c,
            "missing_ratio": round(miss, 5),
            "nunique": nunique,
            "variance": var,
            "selected_after_screening": bool(keep),
        })
        if keep:
            selected.append(c)

    # Keep a controlled number of engineered/base features.
    selected = sorted(selected, key=lambda x: (domain_score(x), df[x].nunique(dropna=True)), reverse=True)
    selected = selected[: CONFIG.max_base_features + CONFIG.max_engineered_features]
    return df, pd.DataFrame(engineering_log), selected


processed_df, engineering_summary_df, FEATURE_COLUMNS = engineer_features(raw_df, CONFIG)
missingness_screen_df = pd.DataFrame([
    {
        "feature": c,
        "missing_ratio": round(float(processed_df[c].isna().mean()), 5),
        "nunique": int(processed_df[c].nunique(dropna=True)),
        "selected_final_feature": c in FEATURE_COLUMNS,
    }
    for c in [col for col in processed_df.columns if pd.api.types.is_numeric_dtype(processed_df[col])]
])

save_csv(missingness_screen_df, "06_missingness_and_feature_screen.csv")
save_csv(processed_df["fault_family"].value_counts().rename_axis("fault_type").reset_index(name="rows").assign(pct=lambda d: 100*d["rows"]/d["rows"].sum()), "07_global_multiclass_label_distribution.csv")
save_csv(processed_df["binary_label"].value_counts().rename_axis("binary_label").reset_index(name="rows").assign(pct=lambda d: 100*d["rows"]/d["rows"].sum()), "08_global_binary_label_distribution.csv")
save_csv(engineering_summary_df, "09_feature_engineering_summary.csv")

print(f"Rows loaded after sampling: {len(processed_df):,}")
print(f"Selected final features: {len(FEATURE_COLUMNS)}")
print(FEATURE_COLUMNS[:30])
display(pd.read_csv(OUT_DIR / "07_global_multiclass_label_distribution.csv"))
display(engineering_summary_df.head(10))



# ============================================================
# 8. CHRONOLOGICAL TRAIN/VALIDATION/TEST SPLIT AND PREPROCESSING
# ============================================================


def chronological_split_by_source(df: pd.DataFrame, config: Config) -> pd.Series:
    """Split each source-file trajectory chronologically, preserving fault scenarios in each split."""
    split = pd.Series(index=df.index, dtype="object")
    if "timestamp" in df.columns:
        df_sorted = df.sort_values(["source_file", "timestamp"], kind="mergesort")
    else:
        df_sorted = df.copy()
    for src, group in df_sorted.groupby("source_file", sort=False):
        idx = group.index.to_numpy()
        n = len(idx)
        n_train = int(round(n * config.train_frac))
        n_val = int(round(n * config.validation_frac))
        split.loc[idx[:n_train]] = "train"
        split.loc[idx[n_train:n_train+n_val]] = "validation"
        split.loc[idx[n_train+n_val:]] = "test"
    return split


processed_df["split"] = chronological_split_by_source(processed_df, CONFIG)

# Encode labels.
label_encoder = LabelEncoder()
processed_df["y_multiclass"] = label_encoder.fit_transform(processed_df["fault_family"].astype(str))
binary_encoder = LabelEncoder()
processed_df["y_binary"] = binary_encoder.fit_transform(processed_df["binary_label"].astype(str))

class_names = label_encoder.classes_.tolist()
binary_class_names = binary_encoder.classes_.tolist()
if len(class_names) < 2:
    raise RuntimeError("Only one multiclass label was detected. Check filename parsing and dataset contents.")

# Prepare arrays.
train_mask = processed_df["split"].eq("train")
val_mask = processed_df["split"].eq("validation")
test_mask = processed_df["split"].eq("test")

X_train_raw = processed_df.loc[train_mask, FEATURE_COLUMNS].copy()
X_val_raw = processed_df.loc[val_mask, FEATURE_COLUMNS].copy()
X_test_raw = processed_df.loc[test_mask, FEATURE_COLUMNS].copy()

y_train = processed_df.loc[train_mask, "y_multiclass"].to_numpy(dtype=np.int64)
y_val = processed_df.loc[val_mask, "y_multiclass"].to_numpy(dtype=np.int64)
y_test = processed_df.loc[test_mask, "y_multiclass"].to_numpy(dtype=np.int64)

# Training-only imputation and scaling prevent leakage.
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw)).astype(np.float32)
X_val = scaler.transform(imputer.transform(X_val_raw)).astype(np.float32)
X_test = scaler.transform(imputer.transform(X_test_raw)).astype(np.float32)

split_dist = (
    processed_df.groupby(["split", "fault_family"]).size()
    .rename("rows").reset_index()
)
split_dist["pct_within_split"] = split_dist.groupby("split")["rows"].transform(lambda s: 100 * s / s.sum())
save_csv(split_dist, "10_chronological_split_label_distribution.csv")

load_proxy_col = None
for candidate in ["cwl_sec_cw_flow", "cwl_sec_load", "total_measured_power", "oa_temp"]:
    if candidate in FEATURE_COLUMNS:
        load_proxy_col = candidate
        break

artifacts = {
    "rows_loaded_after_sampling": int(len(processed_df)),
    "train_rows": int(train_mask.sum()),
    "validation_rows": int(val_mask.sum()),
    "test_rows": int(test_mask.sum()),
    "n_features": int(len(FEATURE_COLUMNS)),
    "n_multiclass_classes": int(len(class_names)),
    "class_names": class_names,
    "binary_class_names": binary_class_names,
    "load_proxy_col": load_proxy_col,
    "ram_safe_mode": True,
    "max_total_rows": CONFIG.max_total_rows,
    "features": FEATURE_COLUMNS,
}
save_json(artifacts, "11_preprocessing_artifacts.json")

print(json.dumps(artifacts, indent=2)[:2000])
display(split_dist.head(20))



# ============================================================
# 9. MODEL, TRAINING AND EVALUATION FUNCTIONS
# ============================================================

class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_1: int = 64, hidden_2: int = 32, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_model(seed: int) -> MLPClassifier:
    set_global_seed(seed)
    return MLPClassifier(
        input_dim=X_train.shape[1],
        num_classes=len(class_names),
        hidden_1=CONFIG.hidden_1,
        hidden_2=CONFIG.hidden_2,
        dropout=CONFIG.dropout,
    ).to(DEVICE)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def predict_model(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start:start+batch_size].astype(np.float32)).to(DEVICE)
            logits = model(xb)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=int)


def classification_metric_dict(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        f"{prefix}_accuracy": float(acc),
        f"{prefix}_macro_precision": float(p_macro),
        f"{prefix}_macro_recall": float(r_macro),
        f"{prefix}_macro_f1": float(f_macro),
        f"{prefix}_weighted_precision": float(p_weighted),
        f"{prefix}_weighted_recall": float(r_weighted),
        f"{prefix}_weighted_f1": float(f_weighted),
    }


def binary_early_warning_metrics(y_true_multi: np.ndarray, y_pred_multi: np.ndarray, class_names: List[str], prefix: str = "test") -> Dict[str, float]:
    fault_free_id = class_names.index("fault_free") if "fault_free" in class_names else None
    if fault_free_id is None:
        # If no explicit normal class is present, every class is faulted and binary warning is not meaningful.
        y_true_bin = np.ones_like(y_true_multi)
        y_pred_bin = np.ones_like(y_pred_multi)
    else:
        y_true_bin = (y_true_multi != fault_free_id).astype(int)
        y_pred_bin = (y_pred_multi != fault_free_id).astype(int)
    return classification_metric_dict(y_true_bin, y_pred_bin, prefix)


def train_centralised_mlp(seed: int = 2026) -> Tuple[nn.Module, pd.DataFrame, Dict[str, float]]:
    model = make_model(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(X_train, y_train, CONFIG.batch_size, shuffle=True)
    best_state = None
    best_val_f1 = -1.0
    bad_epochs = 0
    curve = []
    for epoch in range(1, CONFIG.centralised_epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)
        val_pred = predict_model(model, X_val)
        val_metrics = classification_metric_dict(y_val, val_pred, "validation")
        row = {"epoch": epoch, "training_loss": total_loss / max(1, total_n), **val_metrics}
        curve.append(row)
        if val_metrics["validation_macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["validation_macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= CONFIG.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    val_pred = predict_model(model, X_val)
    test_pred = predict_model(model, X_test)
    metrics = {
        "algorithm": "Centralised_MLP",
        "scenario": "centralised_pooled",
        "seed": seed,
        "task": "multiclass",
        **classification_metric_dict(y_val, val_pred, "validation"),
        **classification_metric_dict(y_test, test_pred, "test"),
    }
    n_params, model_mb = estimate_model_size_mb(model)
    metrics.update({"model_parameter_count": n_params, "model_size_mb_fp32": model_mb, "raw_data_centralised": True})
    return model, pd.DataFrame(curve), metrics



# ============================================================
# 10. CENTRALISED SCREENING AND BASELINE
# ============================================================

# Lightweight model screening for methodological transparency.
SCREEN_N = min(30_000, len(X_train))
rng = np.random.default_rng(CONFIG.random_seed)
screen_idx = rng.choice(len(X_train), size=SCREEN_N, replace=False) if len(X_train) > SCREEN_N else np.arange(len(X_train))

screen_rows = []

# Dummy baseline.
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train[screen_idx], y_train[screen_idx])
dummy_pred = dummy.predict(X_val)
screen_rows.append({
    "candidate_model": "Dummy_most_frequent",
    "training_rows_used": int(len(screen_idx)),
    **classification_metric_dict(y_val, dummy_pred, "validation"),
})

# Gradient boosting candidate: strong centralised tabular benchmark but not used for federated aggregation.
try:
    hgb = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, random_state=CONFIG.random_seed)
    hgb.fit(X_train[screen_idx], y_train[screen_idx])
    hgb_pred = hgb.predict(X_val)
    screen_rows.append({
        "candidate_model": "HistGradientBoosting_tabular_candidate",
        "training_rows_used": int(len(screen_idx)),
        **classification_metric_dict(y_val, hgb_pred, "validation"),
    })
except Exception as exc:
    screen_rows.append({"candidate_model": "HistGradientBoosting_tabular_candidate", "training_rows_used": int(len(screen_idx)), "note": f"failed: {exc}"})

screen_rows.append({
    "candidate_model": "Federated-compatible_MLP_selected_for_final_tests",
    "training_rows_used": int(len(X_train)),
    "note": "Selected for final experiments because neural parameters can be aggregated consistently by FedAvg, FedProx and SCAFFOLD.",
})

screening_df = pd.DataFrame(screen_rows)
save_csv(screening_df, "12_model_screening_centralised_candidates.csv")
display(screening_df)

central_model, central_curve_df, central_metrics = train_centralised_mlp(seed=CONFIG.random_seed)
save_csv(central_curve_df, "13_centralised_training_curve_multiclass.csv")
save_csv(pd.DataFrame([central_metrics]), "14_centralised_final_metrics_multiclass.csv")

central_test_pred = predict_model(central_model, X_test)
per_class = precision_recall_fscore_support(y_test, central_test_pred, labels=np.arange(len(class_names)), zero_division=0)
class_metrics_df = pd.DataFrame({
    "class_id": np.arange(len(class_names)),
    "class_name": class_names,
    "precision": per_class[0],
    "recall": per_class[1],
    "f1": per_class[2],
    "support": per_class[3],
})
save_csv(class_metrics_df, "15_centralised_class_metrics_multiclass.csv")

cm = confusion_matrix(y_test, central_test_pred, labels=np.arange(len(class_names)))
cm_df = pd.DataFrame(cm, index=class_names, columns=class_names).reset_index().rename(columns={"index": "actual_class"})
save_csv(cm_df, "16_centralised_confusion_matrix_multiclass.csv")

central_binary = {"algorithm": "Centralised_MLP", "scenario": "centralised_pooled", "seed": CONFIG.random_seed, **binary_early_warning_metrics(y_test, central_test_pred, class_names, "test")}
save_csv(pd.DataFrame([central_binary]), "17_centralised_binary_early_warning_metrics.csv")

torch.save(central_model.state_dict(), MODEL_DIR / "centralised_mlp_best.pt")
print("Centralised final metrics:")
display(pd.DataFrame([central_metrics]))



# ============================================================
# 11. SIMULATED FEDERATED CLIENT PARTITIONING
# ============================================================

# Use training-set indices relative to X_train/y_train.
train_source_files = processed_df.loc[train_mask, "source_file"].to_numpy()
train_fault_names = processed_df.loc[train_mask, "fault_family"].to_numpy()
if load_proxy_col and load_proxy_col in FEATURE_COLUMNS:
    load_proxy_train = X_train[:, FEATURE_COLUMNS.index(load_proxy_col)]
else:
    load_proxy_train = X_train[:, 0]


def split_indices_by_counts(indices: np.ndarray, counts: np.ndarray) -> List[np.ndarray]:
    splits = []
    start = 0
    for c in counts:
        splits.append(indices[start:start+int(c)])
        start += int(c)
    return splits


def repair_empty_clients(client_indices: List[List[int]], rng: np.random.Generator) -> List[List[int]]:
    for k, inds in enumerate(client_indices):
        if len(inds) == 0:
            donor = int(np.argmax([len(x) for x in client_indices]))
            move_pos = rng.integers(0, len(client_indices[donor]))
            client_indices[k].append(client_indices[donor].pop(int(move_pos)))
    return client_indices


def create_client_partition(scenario: str, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    y = y_train
    classes = np.unique(y)
    clients: List[List[int]] = [[] for _ in range(CONFIG.num_clients)]

    if scenario == "low":
        # Stratified near-equal partitioning.
        for cls in classes:
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            for client_id, part in enumerate(np.array_split(idx, CONFIG.num_clients)):
                clients[client_id].extend(part.tolist())
    else:
        alpha = 0.8 if scenario == "medium" else 0.20
        for cls in classes:
            idx = np.where(y == cls)[0]
            # Sorting by load proxy increases feature skew under high heterogeneity.
            if scenario == "high":
                idx = idx[np.argsort(load_proxy_train[idx])]
                if rng.random() < 0.5:
                    idx = idx[::-1]
            else:
                rng.shuffle(idx)
            proportions = rng.dirichlet(np.ones(CONFIG.num_clients) * alpha)
            counts = rng.multinomial(len(idx), proportions)
            parts = split_indices_by_counts(idx, counts)
            for client_id, part in enumerate(parts):
                clients[client_id].extend(part.tolist())

    clients = repair_empty_clients(clients, rng)
    out = []
    for inds in clients:
        arr = np.array(inds, dtype=int)
        rng.shuffle(arr)
        out.append(arr)
    return out


def partition_summary(partitions: Dict[Tuple[str, int], List[np.ndarray]]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    dist_rows = []
    hetero_rows = []
    global_counts = np.bincount(y_train, minlength=len(class_names)).astype(float)
    global_dist = global_counts / global_counts.sum()

    for (scenario, seed), clients in partitions.items():
        js_values = []
        sizes = []
        load_means = []
        for client_id, idx in enumerate(clients, start=1):
            sizes.append(len(idx))
            counts = np.bincount(y_train[idx], minlength=len(class_names)).astype(float)
            dist = counts / max(1, counts.sum())
            js_values.append(js_divergence(dist, global_dist))
            load_means.append(float(np.nanmean(load_proxy_train[idx])) if len(idx) else np.nan)
            summary_rows.append({
                "scenario": scenario,
                "seed": seed,
                "client_id": client_id,
                "rows": len(idx),
                "load_proxy_mean": load_means[-1],
                "load_proxy_std": float(np.nanstd(load_proxy_train[idx])) if len(idx) else np.nan,
                "n_classes_present": int((counts > 0).sum()),
            })
            for class_id, class_name in enumerate(class_names):
                dist_rows.append({
                    "scenario": scenario,
                    "seed": seed,
                    "client_id": client_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "rows": int(counts[class_id]),
                    "pct_within_client": float(100 * counts[class_id] / max(1, counts.sum())),
                })
        hetero_rows.append({
            "scenario": scenario,
            "seed": seed,
            "mean_js_label_divergence": float(np.mean(js_values)),
            "max_js_label_divergence": float(np.max(js_values)),
            "quantity_skew_cv": float(np.std(sizes) / max(1, np.mean(sizes))),
            "feature_skew_load_mean_range": float(np.nanmax(load_means) - np.nanmin(load_means)),
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(dist_rows), pd.DataFrame(hetero_rows)


PARTITIONS: Dict[Tuple[str, int], List[np.ndarray]] = {}
for scenario in CONFIG.scenarios:
    for seed in CONFIG.seeds:
        PARTITIONS[(scenario, seed)] = create_client_partition(scenario, seed)

client_summary_df, client_label_dist_df, hetero_indices_df = partition_summary(PARTITIONS)
save_csv(client_summary_df, "18_client_partition_summary.csv")
save_csv(client_label_dist_df, "19_client_partition_label_distribution.csv")
save_csv(hetero_indices_df, "20_heterogeneity_indices_by_scenario.csv")

display(hetero_indices_df.groupby("scenario").mean(numeric_only=True).reset_index())
display(client_summary_df.head(10))



# ============================================================
# 12. FEDERATED LEARNING CORE: FedAvg, FedProx and SCAFFOLD
# ============================================================


def clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state_dict_to_model(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()})


def weighted_average_states(states: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    total = float(np.sum(weights))
    out = {}
    for key in states[0].keys():
        acc = sum(state[key].float() * (w / total) for state, w in zip(states, weights))
        out[key] = acc.detach().cpu()
    return out


def get_param_tensors(model: nn.Module) -> List[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


def zero_like_params(model: nn.Module) -> List[torch.Tensor]:
    return [torch.zeros_like(p.detach().cpu()) for p in get_param_tensors(model)]


def train_local_fedavg_or_fedprox(
    global_state: Dict[str, torch.Tensor],
    client_idx: np.ndarray,
    seed: int,
    mu: float = 0.0,
) -> Dict[str, torch.Tensor]:
    model = make_model(seed)
    load_state_dict_to_model(model, global_state)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    loader = make_loader(X_train[client_idx], y_train[client_idx], CONFIG.batch_size, shuffle=True)
    global_params = [v.detach().clone().to(DEVICE) for v in model.parameters()]
    for _ in range(CONFIG.local_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if mu > 0:
                prox = torch.tensor(0.0, device=DEVICE)
                for p, gp in zip(model.parameters(), global_params):
                    prox = prox + torch.sum((p - gp) ** 2)
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            optimiser.step()
    return clone_state_dict(model)


def train_local_scaffold(
    global_state: Dict[str, torch.Tensor],
    client_idx: np.ndarray,
    seed: int,
    c_server: List[torch.Tensor],
    c_client: List[torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor], List[torch.Tensor], int]:
    """One local SCAFFOLD update.

    Uses the standard gradient correction term grad + c_server - c_client.
    Returns new local model, updated client control variate, delta control and local step count.
    """
    model = make_model(seed)
    load_state_dict_to_model(model, global_state)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.SGD(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    loader = make_loader(X_train[client_idx], y_train[client_idx], CONFIG.batch_size, shuffle=True)
    initial_params = [p.detach().clone() for p in get_param_tensors(model)]
    c_server_d = [c.to(DEVICE) for c in c_server]
    c_client_d = [c.to(DEVICE) for c in c_client]
    local_steps = 0
    for _ in range(CONFIG.local_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            with torch.no_grad():
                for p, cs, cc in zip(get_param_tensors(model), c_server_d, c_client_d):
                    if p.grad is not None:
                        p.grad.add_(cs - cc)
            optimiser.step()
            local_steps += 1

    eta_steps = max(1e-12, CONFIG.learning_rate * max(1, local_steps))
    new_params = [p.detach().clone() for p in get_param_tensors(model)]
    c_client_new = []
    delta_c = []
    for cc_old, cs, x0, x_new in zip(c_client_d, c_server_d, initial_params, new_params):
        cc_new = cc_old - cs + (x0 - x_new) / eta_steps
        c_client_new.append(cc_new.detach().cpu())
        delta_c.append((cc_new - cc_old).detach().cpu())
    return clone_state_dict(model), c_client_new, delta_c, local_steps


def evaluate_global_model(model: nn.Module, scenario: str, algorithm: str, seed: int, round_no: int, communication_mb: float) -> Dict[str, Any]:
    val_pred = predict_model(model, X_val)
    row = {
        "scenario": scenario,
        "algorithm": algorithm,
        "seed": seed,
        "round": round_no,
        "cumulative_communication_mb": communication_mb,
        **classification_metric_dict(y_val, val_pred, "validation"),
    }
    return row


def run_federated_experiment(
    scenario: str,
    algorithm: str,
    seed: int,
    fedprox_mu: float = 0.0,
    max_rounds: Optional[int] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_global_seed(seed)
    max_rounds = max_rounds or CONFIG.max_rounds
    global_model = make_model(seed)
    global_state = clone_state_dict(global_model)
    n_params, model_size_mb = estimate_model_size_mb(global_model)
    clients = PARTITIONS[(scenario, seed)]

    c_server = zero_like_params(global_model)
    c_clients = [zero_like_params(global_model) for _ in range(CONFIG.num_clients)]

    round_logs = []
    total_comm_mb = 0.0
    best_val_f1 = -1.0
    best_state = clone_state_dict(global_model)

    for rnd in range(1, max_rounds + 1):
        rng = np.random.default_rng(seed + rnd * 100)
        n_participating = max(1, int(math.ceil(CONFIG.num_clients * CONFIG.client_fraction)))
        selected_clients = sorted(rng.choice(CONFIG.num_clients, size=n_participating, replace=False).tolist())

        local_states = []
        local_weights = []
        if algorithm in {"FedAvg", "FedProx"}:
            for client_id in selected_clients:
                idx = clients[client_id]
                local_state = train_local_fedavg_or_fedprox(
                    global_state=global_state,
                    client_idx=idx,
                    seed=seed + rnd + client_id,
                    mu=fedprox_mu if algorithm == "FedProx" else 0.0,
                )
                local_states.append(local_state)
                local_weights.append(len(idx))
            global_state = weighted_average_states(local_states, local_weights)
            load_state_dict_to_model(global_model, global_state)
            # uplink + downlink model parameters
            total_comm_mb += model_size_mb * len(selected_clients) * 2
        elif algorithm == "SCAFFOLD":
            delta_cs = []
            for client_id in selected_clients:
                idx = clients[client_id]
                local_state, c_new, delta_c, local_steps = train_local_scaffold(
                    global_state=global_state,
                    client_idx=idx,
                    seed=seed + rnd + client_id,
                    c_server=c_server,
                    c_client=c_clients[client_id],
                )
                c_clients[client_id] = c_new
                delta_cs.append(delta_c)
                local_states.append(local_state)
                local_weights.append(len(idx))
            global_state = weighted_average_states(local_states, local_weights)
            # Server control variate update; full-participation approximation scaled by number of clients.
            for j in range(len(c_server)):
                mean_delta = sum(dc[j] for dc in delta_cs) / max(1, CONFIG.num_clients)
                c_server[j] = c_server[j] + mean_delta
            load_state_dict_to_model(global_model, global_state)
            # SCAFFOLD communicates model plus control-variate state; this is deliberately counted as higher overhead.
            total_comm_mb += model_size_mb * len(selected_clients) * 4
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        row = evaluate_global_model(global_model, scenario, algorithm, seed, rnd, total_comm_mb)
        row["fedprox_mu"] = fedprox_mu if algorithm == "FedProx" else 0.0
        row["clients_participated"] = len(selected_clients)
        round_logs.append(row)
        if row["validation_macro_f1"] > best_val_f1:
            best_val_f1 = row["validation_macro_f1"]
            best_state = clone_state_dict(global_model)

    load_state_dict_to_model(global_model, best_state)
    val_pred = predict_model(global_model, X_val)
    test_pred = predict_model(global_model, X_test)
    final_metrics = {
        "scenario": scenario,
        "algorithm": algorithm,
        "seed": seed,
        "task": "multiclass",
        "rounds_completed": max_rounds,
        "best_validation_macro_f1": float(best_val_f1),
        "total_communication_mb": float(total_comm_mb),
        "model_parameter_count": int(n_params),
        "model_size_mb_fp32": float(model_size_mb),
        "raw_data_centralised": False,
        "raw_data_remained_local": True,
        "fedprox_mu": fedprox_mu if algorithm == "FedProx" else 0.0,
        **classification_metric_dict(y_val, val_pred, "validation"),
        **classification_metric_dict(y_test, test_pred, "test"),
    }

    # Per-class test metrics.
    p, r, f1, sup = precision_recall_fscore_support(y_test, test_pred, labels=np.arange(len(class_names)), zero_division=0)
    class_df = pd.DataFrame({
        "scenario": scenario,
        "algorithm": algorithm,
        "seed": seed,
        "class_id": np.arange(len(class_names)),
        "class_name": class_names,
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": sup,
    })

    cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(class_names)))
    cm_rows = []
    for i, actual in enumerate(class_names):
        for j, pred in enumerate(class_names):
            cm_rows.append({
                "scenario": scenario,
                "algorithm": algorithm,
                "seed": seed,
                "actual_class": actual,
                "predicted_class": pred,
                "count": int(cm[i, j]),
            })
    cm_df = pd.DataFrame(cm_rows)

    binary_df = pd.DataFrame([{
        "scenario": scenario,
        "algorithm": algorithm,
        "seed": seed,
        **binary_early_warning_metrics(y_test, test_pred, class_names, "test")
    }])

    return final_metrics, pd.DataFrame(round_logs), class_df, cm_df, binary_df



# ============================================================
# 13. FEDPROX MU TUNING
# ============================================================

# Tune FedProx on one representative medium-heterogeneity split to avoid test-set overfitting.
# The selected mu is then fixed for all final FedProx simulations.

def tune_fedprox_mu() -> Tuple[float, pd.DataFrame]:
    rows = []
    tuning_scenario = "medium" if "medium" in CONFIG.scenarios else CONFIG.scenarios[0]
    tuning_seed = CONFIG.seeds[0]
    for mu in CONFIG.fedprox_mu_grid:
        final, logs, _, _, _ = run_federated_experiment(
            scenario=tuning_scenario,
            algorithm="FedProx",
            seed=tuning_seed,
            fedprox_mu=float(mu),
            max_rounds=CONFIG.fedprox_tuning_rounds,
        )
        rows.append({
            "scenario": tuning_scenario,
            "seed": tuning_seed,
            "fedprox_mu": float(mu),
            "tuning_rounds": CONFIG.fedprox_tuning_rounds,
            "best_validation_macro_f1": final["best_validation_macro_f1"],
            "final_validation_macro_f1": final["validation_macro_f1"],
            "total_communication_mb": final["total_communication_mb"],
        })
    df = pd.DataFrame(rows)
    # Select highest validation macro F1; tie-breaker chooses lower communication then smaller mu.
    best_row = df.sort_values(["best_validation_macro_f1", "total_communication_mb", "fedprox_mu"], ascending=[False, True, True]).iloc[0]
    return float(best_row["fedprox_mu"]), df


SELECTED_FEDPROX_MU, fedprox_tuning_df = tune_fedprox_mu()
save_csv(fedprox_tuning_df, "21_fedprox_mu_tuning_results.csv")
print("Selected FedProx mu:", SELECTED_FEDPROX_MU)
display(fedprox_tuning_df)



# ============================================================
# 14. RUN FINAL FEDERATED SIMULATION TESTS
# ============================================================

final_rows = []
round_log_frames = []
class_metric_frames = []
confusion_frames = []
binary_frames = []

for scenario in CONFIG.scenarios:
    for algorithm in CONFIG.algorithms:
        for seed in CONFIG.seeds:
            print(f"Running {algorithm} | scenario={scenario} | seed={seed}")
            mu = SELECTED_FEDPROX_MU if algorithm == "FedProx" else 0.0
            final, logs, class_df, cm_df, binary_df = run_federated_experiment(
                scenario=scenario,
                algorithm=algorithm,
                seed=seed,
                fedprox_mu=mu,
                max_rounds=CONFIG.max_rounds,
            )
            final_rows.append(final)
            round_log_frames.append(logs)
            class_metric_frames.append(class_df)
            confusion_frames.append(cm_df)
            binary_frames.append(binary_df)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

federated_final_df = pd.DataFrame(final_rows)
federated_round_logs_df = pd.concat(round_log_frames, ignore_index=True)
federated_class_metrics_df = pd.concat(class_metric_frames, ignore_index=True)
federated_confusion_matrices_df = pd.concat(confusion_frames, ignore_index=True)
federated_binary_metrics_df = pd.concat(binary_frames, ignore_index=True)

save_csv(federated_final_df, "22_federated_final_metrics_partial.csv")
save_csv(federated_round_logs_df, "22_federated_round_logs.csv")
save_csv(federated_final_df, "23_federated_final_metrics_multiclass.csv")
save_csv(federated_binary_metrics_df, "24_federated_binary_early_warning_metrics.csv")
save_csv(federated_confusion_matrices_df, "25_federated_confusion_matrices_multiclass.csv")
save_csv(federated_class_metrics_df, "26_federated_class_metrics_multiclass.csv")

summary = federated_final_df.groupby(["scenario", "algorithm"]).agg(
    mean_test_macro_f1=("test_macro_f1", "mean"),
    std_test_macro_f1=("test_macro_f1", "std"),
    mean_test_macro_recall=("test_macro_recall", "mean"),
    mean_total_communication_mb=("total_communication_mb", "mean"),
    mean_best_validation_macro_f1=("best_validation_macro_f1", "mean"),
).reset_index()
display(summary)



# ============================================================
# 15. COMMUNICATION EFFICIENCY AND CONVERGENCE STABILITY
# ============================================================

# Rounds to target validation macro F1.
rounds_to_target_rows = []
for (scenario, algorithm, seed), group in federated_round_logs_df.groupby(["scenario", "algorithm", "seed"]):
    group = group.sort_values("round")
    target_hits = group[group["validation_macro_f1"] >= CONFIG.target_validation_macro_f1]
    rounds_to_target = float(target_hits["round"].iloc[0]) if len(target_hits) else np.nan
    rounds_to_target_rows.append({
        "scenario": scenario,
        "algorithm": algorithm,
        "seed": seed,
        "target_validation_macro_f1": CONFIG.target_validation_macro_f1,
        "rounds_to_target": rounds_to_target,
        "target_reached": bool(len(target_hits) > 0),
        "rounds_completed": int(group["round"].max()),
        "final_validation_macro_f1_logged": float(group["validation_macro_f1"].iloc[-1]),
        "total_logged_communication_mb": float(group["cumulative_communication_mb"].iloc[-1]),
    })
rounds_to_target_df = pd.DataFrame(rounds_to_target_rows)
save_csv(rounds_to_target_df, "27_rounds_to_target_communication_efficiency.csv")

# Convergence curves by round: mean and standard deviation over seeds.
convergence_curves_df = federated_round_logs_df.groupby(["scenario", "algorithm", "round"], as_index=False).agg(
    mean_validation_macro_f1=("validation_macro_f1", "mean"),
    std_validation_macro_f1=("validation_macro_f1", "std"),
    mean_validation_accuracy=("validation_accuracy", "mean"),
    mean_cumulative_communication_mb=("cumulative_communication_mb", "mean"),
)
save_csv(convergence_curves_df, "28_convergence_curves_by_round.csv")

stability_df = federated_final_df.groupby(["scenario", "algorithm"], as_index=False).agg(
    runs=("seed", "count"),
    mean_test_macro_f1=("test_macro_f1", "mean"),
    std_test_macro_f1=("test_macro_f1", "std"),
    mean_validation_macro_f1=("validation_macro_f1", "mean"),
    std_validation_macro_f1=("validation_macro_f1", "std"),
    mean_total_communication_mb=("total_communication_mb", "mean"),
)
stability_df["ci95_test_macro_f1"] = 1.96 * stability_df["std_test_macro_f1"].fillna(0) / np.sqrt(stability_df["runs"].clip(lower=1))
save_csv(stability_df, "29_convergence_stability_summary.csv")

display(rounds_to_target_df.head())
display(stability_df)



# ============================================================
# 16. STATISTICAL TESTS ACROSS REPEATED SEEDS
# ============================================================

stat_rows = []

for scenario in CONFIG.scenarios:
    pivot = federated_final_df[federated_final_df["scenario"] == scenario].pivot(index="seed", columns="algorithm", values="test_macro_f1")
    available_algs = [a for a in CONFIG.algorithms if a in pivot.columns]
    if len(available_algs) >= 3 and friedmanchisquare is not None:
        arrays = [pivot[a].dropna().to_numpy() for a in available_algs]
        try:
            if all(len(arr) == len(arrays[0]) for arr in arrays) and len(arrays[0]) >= 2:
                if np.allclose(np.vstack(arrays), arrays[0]):
                    statistic, p_value = np.nan, 1.0
                else:
                    statistic, p_value = friedmanchisquare(*arrays)
            else:
                statistic, p_value = np.nan, np.nan
        except Exception:
            statistic, p_value = np.nan, np.nan
        stat_rows.append({
            "scenario": scenario,
            "test": "Friedman_repeated_seed_test_macro_f1",
            "algorithms": ",".join(available_algs),
            "n_seed_blocks": int(pivot.dropna().shape[0]),
            "statistic": statistic,
            "p_value": p_value,
            "algorithm_a": np.nan,
            "algorithm_b": np.nan,
            "mean_a": np.nan,
            "mean_b": np.nan,
        })

    # Pairwise Wilcoxon signed-rank tests.
    for i in range(len(available_algs)):
        for j in range(i + 1, len(available_algs)):
            a, b = available_algs[i], available_algs[j]
            pair = pivot[[a, b]].dropna()
            if len(pair) < 2 or wilcoxon is None:
                stat, p = np.nan, np.nan
            else:
                diff = pair[a].to_numpy() - pair[b].to_numpy()
                if np.allclose(diff, 0):
                    stat, p = 0.0, 1.0
                else:
                    try:
                        stat, p = wilcoxon(pair[a], pair[b], zero_method="zsplit")
                    except Exception:
                        stat, p = np.nan, np.nan
            stat_rows.append({
                "scenario": scenario,
                "test": "Pairwise_Wilcoxon_test_macro_f1",
                "algorithms": np.nan,
                "n_seed_blocks": int(len(pair)),
                "statistic": stat,
                "p_value": p,
                "algorithm_a": a,
                "algorithm_b": b,
                "mean_a": float(pair[a].mean()) if len(pair) else np.nan,
                "mean_b": float(pair[b].mean()) if len(pair) else np.nan,
            })

statistical_tests_df = pd.DataFrame(stat_rows)
save_csv(statistical_tests_df, "30_statistical_tests.csv")
display(statistical_tests_df)



# ============================================================
# 17. PRIVACY ARCHITECTURE, ALIGNMENT EVIDENCE AND DECISION MATRIX
# ============================================================

privacy_df = pd.DataFrame([
    {
        "learning_strategy": "Centralised_MLP",
        "raw_data_location": "Pooled centrally for training",
        "information_exchanged": "Raw operational records are centralised",
        "privacy_interpretation": "Benchmark only; not privacy-preserving because raw plant records are pooled.",
        "formal_privacy_guarantee": "No",
    },
    {
        "learning_strategy": "FedAvg",
        "raw_data_location": "Retained within simulated plant clients",
        "information_exchanged": "Model weights/updates",
        "privacy_interpretation": "Privacy-aware architecture because raw records remain local; update leakage risks remain.",
        "formal_privacy_guarantee": "No secure aggregation or differential privacy implemented",
    },
    {
        "learning_strategy": "FedProx",
        "raw_data_location": "Retained within simulated plant clients",
        "information_exchanged": "Model weights/updates after proximal local training",
        "privacy_interpretation": "Same raw-data locality as FedAvg with a regularisation mechanism for non-IID data.",
        "formal_privacy_guarantee": "No secure aggregation or differential privacy implemented",
    },
    {
        "learning_strategy": "SCAFFOLD",
        "raw_data_location": "Retained within simulated plant clients",
        "information_exchanged": "Model weights/updates plus control-variate state",
        "privacy_interpretation": "Raw records remain local, but communication state is larger and residual update-level privacy risks remain.",
        "formal_privacy_guarantee": "No secure aggregation or differential privacy implemented",
    },
])
save_csv(privacy_df, "31_privacy_architecture_assessment.csv")

alignment_df = pd.DataFrame([
    {
        "dissertation_component": "Aim",
        "requirement": "Compare performance, privacy-efficiency trade-offs and scalability of federated algorithms for predictive maintenance.",
        "implemented_test_or_output": "Centralised baseline, FedAvg, FedProx and SCAFFOLD evaluated across predictive metrics, communication volume, convergence curves and privacy architecture.",
        "evidence_files": "14_centralised_final_metrics_multiclass.csv; 23_federated_final_metrics_multiclass.csv; 27_rounds_to_target_communication_efficiency.csv; 29_convergence_stability_summary.csv; 31_privacy_architecture_assessment.csv",
    },
    {
        "dissertation_component": "Objective 1",
        "requirement": "Develop and validate a structured time-series dataset and simulated distributed environment.",
        "implemented_test_or_output": "Dataset inventory, feature catalogue, leakage-safe chronological split, feature engineering and client partitions under controlled heterogeneity.",
        "evidence_files": "01_data_inventory.csv; 02_column_catalog.csv; 09_feature_engineering_summary.csv; 10_chronological_split_label_distribution.csv; 18_client_partition_summary.csv; 20_heterogeneity_indices_by_scenario.csv",
    },
    {
        "dissertation_component": "Objective 2",
        "requirement": "Establish centralised benchmark performance.",
        "implemented_test_or_output": "Pooled-data MLP benchmark with final validation/test metrics, learning curve, confusion matrix and binary early-warning metrics.",
        "evidence_files": "13_centralised_training_curve_multiclass.csv; 14_centralised_final_metrics_multiclass.csv; 16_centralised_confusion_matrix_multiclass.csv; 17_centralised_binary_early_warning_metrics.csv",
    },
    {
        "dissertation_component": "Objective 3",
        "requirement": "Adapt, configure and evaluate FedAvg, FedProx and SCAFFOLD for accuracy, communication efficiency and convergence stability.",
        "implemented_test_or_output": "Repeated-seed experiments across low, medium and high heterogeneity with round logs, final metrics, class metrics and statistical tests.",
        "evidence_files": "21_fedprox_mu_tuning_results.csv; 22_federated_round_logs.csv; 23_federated_final_metrics_multiclass.csv; 26_federated_class_metrics_multiclass.csv; 30_statistical_tests.csv",
    },
    {
        "dissertation_component": "Objective 4 and Research Question",
        "requirement": "Identify the best algorithm considering predictive performance, communication efficiency and privacy preservation under non-identical plant data.",
        "implemented_test_or_output": "Weighted decision matrix and overall algorithm recommendation integrating predictive, recall, stability, communication and target-hit criteria.",
        "evidence_files": "33_algorithm_selection_decision_matrix.csv; 34_overall_algorithm_recommendation.csv",
    },
    {
        "dissertation_component": "Problem statement and gap",
        "requirement": "Resolve limited domain-specific evidence for selecting federated algorithms in distributed district cooling predictive maintenance.",
        "implemented_test_or_output": "Simulation creates plant-like clients, tests non-IID label/feature skew and produces reproducible comparative evidence rather than relying on generic benchmark datasets.",
        "evidence_files": "18_client_partition_summary.csv; 20_heterogeneity_indices_by_scenario.csv; 23_federated_final_metrics_multiclass.csv; 31_privacy_architecture_assessment.csv",
    },
])
save_csv(alignment_df, "32_objective_question_problem_gap_alignment.csv")


def minmax_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = series.astype(float)
    if s.isna().all() or np.isclose(s.max(), s.min(), equal_nan=True):
        return pd.Series(np.ones(len(s)), index=s.index)
    out = (s - s.min()) / (s.max() - s.min())
    if not higher_is_better:
        out = 1 - out
    return out.fillna(0)

# Aggregate metrics and join communication target efficiency.
agg = federated_final_df.groupby(["scenario", "algorithm"], as_index=False).agg(
    mean_test_macro_f1=("test_macro_f1", "mean"),
    std_test_macro_f1=("test_macro_f1", "std"),
    mean_test_macro_recall=("test_macro_recall", "mean"),
    mean_test_accuracy=("test_accuracy", "mean"),
    mean_validation_macro_f1=("validation_macro_f1", "mean"),
    std_validation_macro_f1=("validation_macro_f1", "std"),
    mean_total_communication_mb=("total_communication_mb", "mean"),
    std_total_communication_mb=("total_communication_mb", "std"),
    mean_rounds_completed=("rounds_completed", "mean"),
    runs=("seed", "count"),
)
agg["ci95_test_macro_f1"] = 1.96 * agg["std_test_macro_f1"].fillna(0) / np.sqrt(agg["runs"].clip(lower=1))

target_agg = rounds_to_target_df.groupby(["scenario", "algorithm"], as_index=False).agg(
    mean_rounds_to_target=("rounds_to_target", "mean"),
    target_hit_rate=("target_reached", "mean"),
)
decision_df = agg.merge(target_agg, on=["scenario", "algorithm"], how="left")

# Weighted score inside each scenario.
score_frames = []
for scenario, group in decision_df.groupby("scenario"):
    g = group.copy()
    g["score_predictive_macro_f1"] = minmax_score(g["mean_test_macro_f1"], True)
    g["score_fault_recall"] = minmax_score(g["mean_test_macro_recall"], True)
    g["score_stability"] = minmax_score(g["std_test_macro_f1"].fillna(0), False)
    g["score_communication"] = minmax_score(g["mean_total_communication_mb"], False)
    g["score_target_hit_rate"] = minmax_score(g["target_hit_rate"].fillna(0), True)
    g["weighted_decision_score"] = (
        0.35 * g["score_predictive_macro_f1"] +
        0.20 * g["score_fault_recall"] +
        0.15 * g["score_stability"] +
        0.15 * g["score_communication"] +
        0.15 * g["score_target_hit_rate"]
    )
    g["rank_within_scenario"] = g["weighted_decision_score"].rank(method="min", ascending=False).astype(int)
    score_frames.append(g)

decision_matrix_df = pd.concat(score_frames, ignore_index=True).sort_values(["scenario", "rank_within_scenario", "algorithm"])
save_csv(decision_matrix_df, "33_algorithm_selection_decision_matrix.csv")

overall_recommendation_df = decision_matrix_df.groupby("algorithm", as_index=False).agg(
    overall_mean_decision_score=("weighted_decision_score", "mean"),
    mean_test_macro_f1=("mean_test_macro_f1", "mean"),
    mean_test_macro_recall=("mean_test_macro_recall", "mean"),
    mean_total_communication_mb=("mean_total_communication_mb", "mean"),
    mean_rank=("rank_within_scenario", "mean"),
)
overall_recommendation_df["overall_rank"] = overall_recommendation_df["overall_mean_decision_score"].rank(method="min", ascending=False).astype(int)
overall_recommendation_df = overall_recommendation_df.sort_values(["overall_rank", "mean_total_communication_mb", "algorithm"])
save_csv(overall_recommendation_df, "34_overall_algorithm_recommendation.csv")

display(decision_matrix_df)
display(overall_recommendation_df)



# ============================================================
# 18. FIGURES FOR CHAPTER FOUR RESULTS
# ============================================================

figure_rows = []

# Figure 1: macro F1 by scenario and algorithm.
fig, ax = plt.subplots(figsize=(10, 6))
pivot = decision_matrix_df.pivot(index="scenario", columns="algorithm", values="mean_test_macro_f1").reindex(CONFIG.scenarios)
pivot.plot(kind="bar", ax=ax)
ax.set_title("Mean test macro F1 by heterogeneity scenario and algorithm")
ax.set_xlabel("Heterogeneity scenario")
ax.set_ylabel("Mean test macro F1")
ax.set_ylim(0, 1.05)
ax.legend(title="Algorithm")
fig.tight_layout()
path1 = FIG_DIR / "figure_01_macro_f1_by_scenario_algorithm.png"
fig.savefig(path1, dpi=200)
plt.show()
figure_rows.append({"figure_file": path1.name, "description": "Mean test macro F1 by heterogeneity scenario and algorithm", "source_csv": "33_algorithm_selection_decision_matrix.csv"})

# Figure 2: communication volume.
fig, ax = plt.subplots(figsize=(10, 6))
pivot_comm = decision_matrix_df.pivot(index="scenario", columns="algorithm", values="mean_total_communication_mb").reindex(CONFIG.scenarios)
pivot_comm.plot(kind="bar", ax=ax)
ax.set_title("Mean total communication volume by scenario and algorithm")
ax.set_xlabel("Heterogeneity scenario")
ax.set_ylabel("Communication volume (MB, estimated float32 parameter exchange)")
ax.legend(title="Algorithm")
fig.tight_layout()
path2 = FIG_DIR / "figure_02_communication_volume.png"
fig.savefig(path2, dpi=200)
plt.show()
figure_rows.append({"figure_file": path2.name, "description": "Estimated communication volume by heterogeneity scenario and algorithm", "source_csv": "33_algorithm_selection_decision_matrix.csv"})

# Figure 3: high heterogeneity convergence curves.
scenario_for_curve = "high" if "high" in CONFIG.scenarios else CONFIG.scenarios[-1]
fig, ax = plt.subplots(figsize=(10, 6))
curve = convergence_curves_df[convergence_curves_df["scenario"] == scenario_for_curve]
for algorithm, group in curve.groupby("algorithm"):
    group = group.sort_values("round")
    ax.plot(group["round"], group["mean_validation_macro_f1"], marker="o", label=algorithm)
ax.set_title(f"Validation macro F1 convergence under {scenario_for_curve} heterogeneity")
ax.set_xlabel("Communication round")
ax.set_ylabel("Mean validation macro F1")
ax.set_ylim(0, 1.05)
ax.legend(title="Algorithm")
fig.tight_layout()
path3 = FIG_DIR / "figure_03_high_heterogeneity_convergence.png"
fig.savefig(path3, dpi=200)
plt.show()
figure_rows.append({"figure_file": path3.name, "description": f"Validation macro F1 convergence under {scenario_for_curve} heterogeneity", "source_csv": "28_convergence_curves_by_round.csv"})

figure_index_df = pd.DataFrame(figure_rows)
save_csv(figure_index_df, "35_figure_index.csv")
display(figure_index_df)



# ============================================================
# 19. RESULTS FILE INDEX, ZIP BUNDLE AND AUTOMATIC DOWNLOAD
# ============================================================

# Create a complete index of results files for dissertation traceability.
result_rows = []
for p in sorted(OUT_DIR.glob("*.csv")):
    result_rows.append({
        "file_name": p.name,
        "relative_path": str(p.relative_to(PROJECT_DIR)),
        "size_kb": round(p.stat().st_size / 1024, 3),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    })
for p in sorted(OUT_DIR.glob("*.json")):
    result_rows.append({
        "file_name": p.name,
        "relative_path": str(p.relative_to(PROJECT_DIR)),
        "size_kb": round(p.stat().st_size / 1024, 3),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    })
for p in sorted(FIG_DIR.glob("*.png")):
    result_rows.append({
        "file_name": p.name,
        "relative_path": str(p.relative_to(PROJECT_DIR)),
        "size_kb": round(p.stat().st_size / 1024, 3),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    })

results_file_index_df = pd.DataFrame(result_rows)
save_csv(results_file_index_df, "36_results_file_index.csv")

# Save configuration and class/feature metadata.
save_json({
    "config": asdict(CONFIG),
    "class_names": class_names,
    "feature_columns": FEATURE_COLUMNS,
    "selected_fedprox_mu": SELECTED_FEDPROX_MU,
    "device": str(DEVICE),
}, "37_run_configuration_and_metadata.json")

# Build a ZIP bundle containing all CSV, JSON and figure files.
timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
zip_bundle = PROJECT_DIR / f"dissertation_federated_chiller_results_{timestamp}.zip"
with zipfile.ZipFile(zip_bundle, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in [OUT_DIR, FIG_DIR, MODEL_DIR]:
        if folder.exists():
            for file in folder.rglob("*"):
                if file.is_file():
                    zf.write(file, arcname=str(file.relative_to(PROJECT_DIR)))

print(f"Created results bundle: {zip_bundle}")
print(f"Bundle size: {zip_bundle.stat().st_size / (1024**2):.2f} MB")
display(results_file_index_df)

if running_in_colab() and CONFIG.download_results_zip_automatically:
    from google.colab import files  # type: ignore
    files.download(str(zip_bundle))
    if CONFIG.download_each_csv_individually:
        print("Downloading each output CSV individually. If the browser blocks multiple downloads, the ZIP bundle above contains all CSV files.")
        for csv_file in sorted(OUT_DIR.glob("*.csv")):
            try:
                files.download(str(csv_file))
                time.sleep(0.5)
            except Exception as exc:
                print(f"Could not auto-download {csv_file.name}: {exc}")
else:
    print("Automatic browser download is available only in Google Colab.")
    print("Results bundle path:", zip_bundle)
