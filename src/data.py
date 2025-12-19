from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
from datasets import load_dataset, Dataset


@dataclass(frozen=True)
class GDPValRow:
    task_id: str
    sector: str
    occupation: str
    prompt: str
    reference_files: list


def load_gdpval(split: str = "train") -> Dataset:
    """
    Load the Hugging Face dataset: openai/gdpval
    """
    ds = load_dataset("openai/gdpval", split=split)
    return ds


def dataset_to_frame(ds: Dataset, limit: int = 220) -> pd.DataFrame:
    """
    Convert dataset to a pandas DataFrame for browsing.
    Keep a small limit to remain lightweight in Streamlit.
    """
    n = min(len(ds), max(1, int(limit)))
    sub = ds.select(range(n))
    df = sub.to_pandas()

    # Normalize expected columns if present
    for col in ["task_id", "sector", "occupation", "prompt", "reference_files"]:
        if col not in df.columns:
            df[col] = None

    return df


def unique_sorted(values: pd.Series) -> List[str]:
    vals = [v for v in values.dropna().unique().tolist() if str(v).strip() != ""]
    vals = sorted([str(v) for v in vals])
    return vals


def filter_frame(
    df: pd.DataFrame,
    sector: Optional[str] = None,
    occupation: Optional[str] = None,
    keyword: Optional[str] = None,
) -> pd.DataFrame:
    out = df.copy()

    if sector and sector != "All":
        out = out[out["sector"].astype(str) == str(sector)]

    if occupation and occupation != "All":
        out = out[out["occupation"].astype(str) == str(occupation)]

    if keyword and keyword.strip():
        kw = keyword.strip().lower()
        text_cols = ["prompt", "occupation", "sector", "task_id"]
        mask = False
        for c in text_cols:
            mask = mask | out[c].astype(str).str.lower().str.contains(kw, na=False)
        out = out[mask]

    out = out.reset_index(drop=True)
    return out
