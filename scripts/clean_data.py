import csv
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.geography import flag_coordinate_mismatches


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "apartments_for_rent_classified_100K" / "apartments_for_rent_classified_100K.csv"
CLEAN_DIR = ROOT / "data" / "clean"
EXPECTED_ROWS = 100_000
FLAG_COLUMNS = [
    "flag_bedroom_conflict",
    "flag_placeholder_coords",
    "flag_coord_mismatch",
    "flag_suspect_price",
    "flag_suspect_size",
]
SLIM_COLUMNS = [
    "id",
    "price",
    "bedrooms",
    "bathrooms",
    "square_feet",
    "cityname",
    "state",
    "latitude",
    "longitude",
    "pets_allowed",
    "amenities",
    "has_photo",
    "source",
    *FLAG_COLUMNS,
]
US_CENTER = (39.8333, -98.5855)
PRICE_FLOOR = 200
PRICE_CEILING = 20_000
PRICE_BOUNDS = {
    0: (250, 6_000),
    1: (300, 7_500),
    2: (400, 10_000),
    3: (500, 14_000),
    4: (600, 18_000),
}
SKIP_CONTEXT_PATTERN = re.compile(
    r"\b(?:pets?|cats?|dogs?|deposits?|fees?|trash|storage|parking|utility|utilities|commissions?|"
    r"application|income|one.time|security|service)\b"
)
DUPLICATE_IGNORED_COLUMNS = ["id", "time"]
WEEKS_PER_MONTH = 52 / 12
UNIT_COLUMNS = ["price", "bedrooms", "bathrooms", "square_feet", "latitude", "longitude"]
SIZE_BOUNDS = {
    0: (120, 3_000),
    1: (180, 4_000),
    2: (300, 6_000),
    3: (450, 8_000),
    4: (600, 10_000),
}


def read_raw_data(path=RAW_FILE):
    frame = pd.read_csv(
        path,
        sep=";",
        encoding="cp1252",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )
    expected_columns = {"price_type", "square_feet", "cityname", "pets_allowed"}
    if not expected_columns.issubset(frame.columns):
        raise ValueError(f"Wrong dataset schema; required columns: {sorted(expected_columns)}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} raw rows, found {len(frame):,}")
    return frame


def numeric_column(frame, name):
    frame[name] = pd.to_numeric(frame[name], errors="coerce")


def body_price_contradicts(price, body):
    if pd.isna(price) or pd.isna(body):
        return False
    body_text = str(body)
    body_text = re.split(r"\bmore units available\s*:", body_text, maxsplit=1, flags=re.IGNORECASE)[0]
    patterns = (
        r"\b(?:monthly\s+)?rent\s*(?:is\s*|[:=]\s*)?\$\s*([\d,]+(?:\.\d{1,2})?)",
        r"\$\s*([\d,]+(?:\.\d{1,2})?)\s*(?:/\s*mo\b|per\s+month\b|monthly\b)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, body_text, flags=re.IGNORECASE):
            normalized_amount = match.group(1).replace(",", "")
            if not normalized_amount:
                continue
            context_before = body_text[max(0, match.start() - 45):match.start()].casefold()
            context = body_text[max(0, match.start() - 45):match.end() + 45].casefold()
            if pattern == patterns[1] and not re.search(r"\brent\b", context):
                continue
            if SKIP_CONTEXT_PATTERN.search(context_before):
                continue
            amount = float(normalized_amount)
            if amount > 0 and (amount > price * 10 or amount * 10 < price):
                return True
    return False


def monthly_prices(frame):
    prices = pd.to_numeric(frame["price"], errors="coerce")
    weekly = frame["price_type"].astype("string").str.strip().str.casefold().eq("weekly").fillna(False)
    return prices.where(~weekly, prices * WEEKS_PER_MONTH), weekly


def repost_duplicates(frame):
    prices, _ = monthly_prices(frame)
    units = frame[UNIT_COLUMNS].apply(pd.to_numeric, errors="coerce").assign(price=prices)
    units["title"] = frame["title"]
    units["body"] = frame["body"]
    unit_complete = units[UNIT_COLUMNS].notna().all(axis=1)
    same_title = units.duplicated(UNIT_COLUMNS + ["title"], keep="first")
    same_body = units.duplicated(UNIT_COLUMNS + ["body"], keep="first")
    return unit_complete & (same_title | same_body)


def exact_duplicates(frame):
    compared = [column for column in frame.columns if column not in DUPLICATE_IGNORED_COLUMNS]
    return frame.duplicated(compared, keep="first")


def mark_rejections(frame):
    rejected_reason = pd.Series(pd.NA, index=frame.index, dtype="string")

    def mark(mask, reason):
        active = rejected_reason.isna()
        rejected_reason.loc[active & mask.fillna(False)] = reason

    mark(exact_duplicates(frame), "exact_duplicate")
    mark(repost_duplicates(frame), "repost_duplicate")
    price_type = frame["price_type"].astype("string").str.strip().str.casefold()
    mark(price_type.notna() & ~price_type.isin(["monthly", "weekly"]), "ambiguous_price_period")
    prices, _ = monthly_prices(frame)
    mark(prices.isna(), "missing_price")
    contradicted = pd.Series(
        [body_price_contradicts(price, body) for price, body in zip(prices, frame["body"])],
        index=frame.index,
    )
    mark(contradicted, "body_price_contradiction")
    mark(prices.lt(PRICE_FLOOR) | prices.gt(PRICE_CEILING), "implausible_price")
    return rejected_reason


def clean_data(frame):
    frame = frame.copy()
    if "pets_allowed" not in frame.columns:
        raise ValueError("Wrong dataset schema; pets_allowed column is missing")
    frame["pets_allowed"] = frame["pets_allowed"].replace("None", "none_allowed")
    frame = frame.replace(to_replace=r"^\s*null\s*$", value=pd.NA, regex=True)

    rejection_reasons = mark_rejections(frame)
    rejected = frame.loc[rejection_reasons.notna()].copy()
    rejected["reject_reason"] = rejection_reasons.loc[rejection_reasons.notna()]
    kept = frame.loc[rejection_reasons.isna()].copy()

    monthly, weekly = monthly_prices(kept)
    kept["price"] = monthly.round(0)
    kept["price_converted_from_weekly"] = weekly.astype(bool)
    kept.loc[weekly, "price_type"] = "Monthly"
    for column in ("price", "bedrooms", "bathrooms", "square_feet", "latitude", "longitude", "id"):
        numeric_column(kept, column)

    if "time" in kept.columns:
        times = pd.to_numeric(kept["time"], errors="coerce")
        if times.notna().any():
            kept["time"] = pd.to_datetime(times, unit="s", errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            kept["time"] = pd.to_datetime(kept["time"], errors="coerce").dt.strftime("%Y-%m-%d")

    if "address" in kept.columns:
        kept["address"] = kept["address"].map(
            lambda value: html.unescape(str(value)) if pd.notna(value) else value
        )
        kept["address"] = (
            kept["address"]
            .astype("string")
            .str.replace(r"<[^>]*>", " ", regex=True)
            .str.replace(r"^[\"']+", "", regex=True)
            .str.strip()
        )

    placeholder = np.isclose(kept["latitude"], US_CENTER[0], atol=0.05) & np.isclose(
        kept["longitude"], US_CENTER[1], atol=0.05
    )
    placeholder = pd.Series(placeholder, index=kept.index).fillna(False)
    kept["flag_placeholder_coords"] = placeholder.astype(bool)
    kept.loc[placeholder, ["latitude", "longitude"]] = np.nan
    mismatch = flag_coordinate_mismatches(kept)
    kept["flag_coord_mismatch"] = mismatch.astype(bool)
    kept.loc[mismatch, ["latitude", "longitude"]] = np.nan

    title = kept["title"].fillna("").astype("string")
    kept["flag_bedroom_conflict"] = (
        title.str.contains(r"\bstudio\b", case=False, regex=True, na=False)
        & kept["bedrooms"].ge(1).fillna(False)
    ).astype(bool)

    bedroom_group = kept["bedrooms"].round().astype("Int64")
    price_low = bedroom_group.map({key: value[0] for key, value in PRICE_BOUNDS.items()})
    price_high = bedroom_group.map({key: value[1] for key, value in PRICE_BOUNDS.items()})
    size_low = bedroom_group.map({key: value[0] for key, value in SIZE_BOUNDS.items()})
    size_high = bedroom_group.map({key: value[1] for key, value in SIZE_BOUNDS.items()})
    kept["flag_suspect_price"] = (
        kept["price"].lt(price_low) | kept["price"].gt(price_high)
    ).fillna(False).astype(bool)
    kept["flag_suspect_size"] = (
        kept["square_feet"].lt(size_low) | kept["square_feet"].gt(size_high)
    ).fillna(False).astype(bool)
    return kept, rejected


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    raw = read_raw_data()
    cleaned, rejected = clean_data(raw)
    if len(cleaned) + len(rejected) != len(raw):
        raise RuntimeError("Row accounting failed during cleaning")
    cleaned.to_csv(CLEAN_DIR / "apartments_clean.csv", index=False)
    cleaned[SLIM_COLUMNS].to_csv(CLEAN_DIR / "apartments_slim.csv", index=False)
    rejected.to_csv(CLEAN_DIR / "rejected_rows.csv", index=False)
    print(f"Raw rows: {len(raw):,}")
    print(f"Kept rows: {len(cleaned):,}")
    print(f"Rejected rows: {len(rejected):,}")
    print(rejected["reject_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()