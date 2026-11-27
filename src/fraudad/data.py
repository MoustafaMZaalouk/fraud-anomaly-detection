"""Download, verify and load the ULB credit-card fraud data (September 2013, European cardholders) from OpenML."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://www.openml.org/data/get_csv/1673544/phpKo8OWT.csv"
SHA256 = "a57f43b36bd695c8e984f481d9309c08a635e726068007f8d1751933e6866d86"
CSV = "creditcard.csv"
DATA_DIR = Path("data")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    path = data_dir / CSV
    if path.exists():
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir / (CSV + ".part")
    urllib.request.urlretrieve(URL, tmp)
    got = sha256_of(tmp)
    if got != SHA256:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch: expected {SHA256}, got {got}")
    tmp.rename(path)
    return data_dir


def load(data_dir=DATA_DIR):
    df = pd.read_csv(Path(data_dir) / CSV, dtype={"Class": str})
    num = [c for c in df.columns if c != "Class"]
    df[num] = df[num].astype("float32")
    df["Class"] = df["Class"].str.strip("'").astype("int8")  # OpenML stores the label as the quoted string '0'/'1'
    return df.sort_values("Time", kind="stable").reset_index(drop=True)
