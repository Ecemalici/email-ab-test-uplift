import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "hillstrom.csv"
# Copy of the original file from https://blog.minethatdata.com (2008)
URL = (
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/"
    "0b9b1787a33a0f67bd66dda6910b08fa67c1564d/data/hillstrom/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SHA256 = "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2"
ARMS = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}


def load() -> pd.DataFrame:
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, RAW)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{RAW} has an unexpected checksum: {digest}")
    df = pd.read_csv(RAW)
    df["arm"] = df.segment.map(ARMS)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Columns known before the email went out."""
    x = df[["recency", "history", "mens", "womens", "newbie"]].astype(float)
    dummies = pd.get_dummies(df[["zip_code", "channel"]], drop_first=True, dtype=float)
    return x.join(dummies)
