import io
import urllib.request
import zipfile

import pandas as pd

from src.config import (DATA_RAW, FEATURES, ID_COL, RAW_CSV, RAW_XLS_NAME,
                        TARGET, UCI_ZIP_URL)


def download_raw(force: bool = False) -> None:
    """Download the official ZIP from UCI, keep the original .xls, and save a CSV copy."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    xls_path = DATA_RAW / RAW_XLS_NAME
    if xls_path.exists() and RAW_CSV.exists() and not force:
        print(f"Raw data already present: {xls_path}")
        return
    print(f"Downloading {UCI_ZIP_URL} ...")
    with urllib.request.urlopen(UCI_ZIP_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".xls"))
        xls_path.write_bytes(zf.read(member))
    # Row 0 of the sheet is X1..X23/Y, row 1 holds the real column names
    df = pd.read_excel(xls_path, header=1)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved original: {xls_path}\nSaved CSV copy: {RAW_CSV}  shape={df.shape}")


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to consistent names. Values are NOT changed here."""
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    missing = set(FEATURES + [ID_COL, TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")
    return df[[ID_COL] + FEATURES + [TARGET]]


def load_data() -> pd.DataFrame:
    if not RAW_CSV.exists():
        download_raw()
    return clean_columns(pd.read_csv(RAW_CSV))


if __name__ == "__main__":
    download_raw()
    df = load_data()
    print(df.shape)
    print(df.head())