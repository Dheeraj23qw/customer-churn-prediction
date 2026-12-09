"""Data loading and initial cleaning for Customer Churn dataset."""

import hashlib
import os
import urllib.request

import pandas as pd

from .config import PROCESSED_DATA_PATH, RAW_DATA_PATH, RAW_DATA_SHA256

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
FALLBACK_DATA_URL = "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"

SERVICE_COLUMNS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(target_path: str | None = None) -> str:
    """Downloads Telco Customer Churn dataset if not present locally."""
    save_path = target_path or RAW_DATA_PATH
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if not os.path.exists(save_path):
        print(f"Downloading dataset to {save_path}...")
        try:
            urllib.request.urlretrieve(DEFAULT_DATA_URL, save_path)
        except Exception as e:
            print(f"Primary URL failed ({e}). Trying fallback URL...")
            urllib.request.urlretrieve(FALLBACK_DATA_URL, save_path)
        digest = sha256_file(save_path)
        if digest != RAW_DATA_SHA256:
            os.remove(save_path)
            raise ValueError(f"Downloaded dataset checksum {digest} does not match the expected {RAW_DATA_SHA256}")
        print("Dataset download complete (checksum verified).")
    else:
        print(f"Dataset already exists at {save_path}.")
    return save_path


def load_raw_data(data_path: str | None = None) -> pd.DataFrame:
    """Loads raw dataset from disk, downloading if missing."""
    file_path = data_path or RAW_DATA_PATH
    if not os.path.exists(file_path):
        download_dataset(file_path)
    df = pd.read_csv(file_path)
    return df


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizations shared by training and inference, so both see identical inputs:
    numeric TotalCharges (blank for tenure 0) and "No internet/phone service" folded into "No"."""
    out = df.copy()
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].astype(str).str.strip(), errors="coerce")
        out["TotalCharges"] = out["TotalCharges"].fillna(out["MonthlyCharges"] * out["tenure"])
    for col in SERVICE_COLUMNS:
        if col in out.columns:
            out[col] = out[col].replace({"No internet service": "No", "No phone service": "No"})
    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans data: converts TotalCharges to numeric, handles missing values,
    maps target variable to binary (0/1), and drops customerID.
    """
    df_clean = df.copy()

    # Drop customerID identifier if present
    if "customerID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["customerID"])

    df_clean = normalize_features(df_clean)

    # Map target column Churn to integer (1 / 0)
    if "Churn" in df_clean.columns:
        df_clean["Churn"] = df_clean["Churn"].apply(lambda x: 1 if str(x).strip().lower() in ["yes", "1", "true"] else 0).astype(int)

    return df_clean


def get_feature_target_split(df: pd.DataFrame, target_col: str = "Churn") -> tuple[pd.DataFrame, pd.Series]:
    """Splits dataframe into feature matrix X and target series y."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    download_dataset()
    df = load_raw_data()
    print(f"Raw shape: {df.shape}")
    cleaned = clean_data(df)
    print(f"Cleaned shape: {cleaned.shape}")
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed data to {PROCESSED_DATA_PATH}")
