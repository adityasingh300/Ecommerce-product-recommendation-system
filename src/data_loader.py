"""Dataset loader and realistic synthetic Amazon Electronics ratings generator."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ELECTRONICS_CATALOG = [
    ("B001ELEC01", "Sony WH-1000XM5 Wireless Headphones", "Audio"),
    ("B001ELEC02", "Bose QuietComfort Ultra Earbuds", "Audio"),
    ("B001ELEC03", "Anker Soundcore Motion+ Speaker", "Audio"),
    ("B001ELEC04", "JBL Flip 6 Portable Bluetooth Speaker", "Audio"),
    ("B001ELEC05", "Audio-Technica ATH-M50x Studio Monitor", "Audio"),
    ("B001ELEC06", "Apple AirPods Pro (2nd Gen)", "Audio"),
    ("B001ELEC07", "Sennheiser HD 600 Open-Back Headphones", "Audio"),
    ("B001ELEC08", "Logitech MX Master 3S Wireless Mouse", "Peripherals"),
    ("B001ELEC09", "Keychron K2 Pro Mechanical Keyboard", "Peripherals"),
    ("B001ELEC10", "Logitech C920x HD Pro Webcam", "Peripherals"),
    ("B001ELEC11", "Anker 7-in-1 USB-C Hub Adapter", "Peripherals"),
    ("B001ELEC12", "Elgato Stream Deck MK.2", "Peripherals"),
    ("B001ELEC13", "Razer DeathAdder V3 Gaming Mouse", "Peripherals"),
    ("B001ELEC14", "Dell UltraSharp 27 4K USB-C Monitor", "Monitors"),
    ("B001ELEC15", "LG 27GL850-B QHD 144Hz Gaming Monitor", "Monitors"),
    ("B001ELEC16", "ASUS ProArt 27-inch IPS Display", "Monitors"),
    ("B001ELEC17", "Samsung T7 Shield 2TB Portable SSD", "Storage"),
    ("B001ELEC18", "Crucial P5 Plus 1TB NVMe M.2 SSD", "Storage"),
    ("B001ELEC19", "SanDisk Extreme 256GB microSDXC", "Storage"),
    ("B001ELEC20", "WD My Passport 4TB External HDD", "Storage"),
    ("B001ELEC21", "Anker 737 140W GaN Prime Power Bank", "Power & Charging"),
    ("B001ELEC22", "UGREEN Nexode 100W 4-Port GaN Charger", "Power & Charging"),
    ("B001ELEC23", "Belkin BoostCharge Pro MagSafe Stand", "Power & Charging"),
    ("B001ELEC24", "APC Back-UPS 600VA Surge Protector", "Power & Charging"),
    ("B001ELEC25", "TP-Link Deco XE75 Wi-Fi 6E Mesh", "Networking"),
    ("B001ELEC26", "ASUS RT-AX86U Pro Wi-Fi 6 Router", "Networking"),
    ("B001ELEC27", "NETGEAR 8-Port Gigabit Ethernet Switch", "Networking"),
    ("B001ELEC28", "Canon EOS R50 Mirrorless Camera Kit", "Cameras"),
    ("B001ELEC29", "GoPro HERO12 Black Action Camera", "Cameras"),
    ("B001ELEC30", "DJI Osmo Mobile 6 Gimbal Stabilizer", "Cameras"),
    ("B001ELEC31", "Rode VideoMic NTG Shotgun Microphone", "Cameras"),
    ("B001ELEC32", "Kindle Paperwhite 16GB E-Reader", "Tablets & Wearables"),
    ("B001ELEC33", "Apple Watch Series 9 GPS 45mm", "Tablets & Wearables"),
    ("B001ELEC34", "Garmin Forerunner 265 Running Watch", "Tablets & Wearables"),
    ("B001ELEC35", "Samsung Galaxy Tab S9 FE 128GB", "Tablets & Wearables"),
    ("B001ELEC36", "Raspberry Pi 5 8GB Single-Board Kit", "Components"),
    ("B001ELEC37", "NVIDIA Shield TV Pro 4K HDR", "Smart Home"),
    ("B001ELEC38", "Echo Dot (5th Gen) Smart Speaker", "Smart Home"),
    ("B001ELEC39", "Ring Video Doorbell Pro 2", "Smart Home"),
    ("B001ELEC40", "Philips Hue White & Color Starter Kit", "Smart Home"),
]


@dataclass(frozen=True)
class DatasetSummary:
    """High-level diagnostics for an interactions dataset."""

    num_ratings: int
    num_users: int
    num_products: int
    avg_rating: float
    sparsity_pct: float


def get_catalog_dataframe() -> pd.DataFrame:
    """Return metadata for known electronics product IDs."""
    return pd.DataFrame(
        ELECTRONICS_CATALOG,
        columns=["prod_id", "product_name", "category"],
    )


def generate_electronics_dataset(
    num_users: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic Amazon Electronics ratings DataFrame with category preferences."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    catalog = get_catalog_dataframe()
    categories = catalog["category"].unique().tolist()
    popular_ids = catalog["prod_id"].tolist()[:10]

    rows: list[dict[str, object]] = []
    base_ts = 1_700_000_000

    for u_idx in range(1, num_users + 1):
        user_id = f"U{u_idx:04d}"
        # Assign 2 preferred categories per user so collaborative & SVD signals are meaningful
        fav_cats = rng.sample(categories, k=2)
        fav_prods = catalog[catalog["category"].isin(fav_cats)]["prod_id"].tolist()

        # Interaction count follows realistic varied user activity (5..18 ratings)
        n_items = rng.randint(6, 18)
        chosen: set[str] = set()

        # Bias 65% toward favorite categories, 20% toward popular items, 15% exploration
        for _ in range(n_items * 2):
            if len(chosen) >= n_items:
                break
            roll = rng.random()
            if roll < 0.65 and fav_prods:
                chosen.add(rng.choice(fav_prods))
            elif roll < 0.85:
                chosen.add(rng.choice(popular_ids))
            else:
                chosen.add(rng.choice(catalog["prod_id"].tolist()))

        for pid in chosen:
            is_fav = pid in fav_prods
            rating_probs = [0.02, 0.04, 0.12, 0.34, 0.48] if is_fav else [0.08, 0.12, 0.25, 0.32, 0.23]
            rating = float(np_rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], p=rating_probs))
            rows.append(
                {
                    "user_id": user_id,
                    "prod_id": pid,
                    "rating": rating,
                    "timestamp": base_ts + rng.randint(0, 30_000_000),
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset=["user_id", "prod_id"]).reset_index(drop=True)
    return df


def load_ratings_csv(source: str | Path | bytes) -> pd.DataFrame:
    """Load an Amazon Electronics CSV (with or without headers) into canonical columns."""
    if isinstance(source, bytes):
        raw_df = pd.read_csv(io.BytesIO(source), header=None)
    else:
        raw_df = pd.read_csv(source, header=None)

    if raw_df.empty or raw_df.shape[1] < 3:
        raise ValueError("CSV must contain at least 3 columns: user_id, prod_id, rating.")

    # Detect if first row is a header
    first_rating = pd.to_numeric(raw_df.iloc[0, 2], errors="coerce")
    if pd.isna(first_rating):
        raw_df = raw_df.iloc[1:].reset_index(drop=True)

    cols = ["user_id", "prod_id", "rating", "timestamp"][: min(4, raw_df.shape[1])]
    df = raw_df.iloc[:, : len(cols)].copy()
    df.columns = cols
    if "timestamp" not in df.columns:
        df["timestamp"] = 0

    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["prod_id"] = df["prod_id"].astype(str).str.strip()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["user_id", "prod_id", "rating"]).copy()
    df["rating"] = df["rating"].clip(1.0, 5.0)
    df = df.drop_duplicates(subset=["user_id", "prod_id"], keep="last").reset_index(drop=True)
    return df


def load_or_create_default_dataset(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load cached synthetic ratings CSV or generate it under data/."""
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "electronics_ratings.csv"
    if csv_path.exists():
        return load_ratings_csv(csv_path)

    df = generate_electronics_dataset()
    df.to_csv(csv_path, index=False)
    return df


def filter_active_interactions(
    df: pd.DataFrame,
    min_user_ratings: int = 1,
    min_product_ratings: int = 1,
) -> pd.DataFrame:
    """Filter dataset to users and products meeting minimum interaction counts."""
    filtered = df.copy()
    if min_user_ratings > 1:
        user_counts = filtered["user_id"].value_counts()
        keep_users = user_counts[user_counts >= min_user_ratings].index
        filtered = filtered[filtered["user_id"].isin(keep_users)]
    if min_product_ratings > 1:
        prod_counts = filtered["prod_id"].value_counts()
        keep_prods = prod_counts[prod_counts >= min_product_ratings].index
        filtered = filtered[filtered["prod_id"].isin(keep_prods)]
    return filtered.reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Compute matrix size, mean rating, and sparsity percentage."""
    n_ratings = len(df)
    n_users = int(df["user_id"].nunique()) if n_ratings else 0
    n_products = int(df["prod_id"].nunique()) if n_ratings else 0
    avg_rating = float(df["rating"].mean()) if n_ratings else 0.0
    possible = max(n_users * n_products, 1)
    sparsity_pct = (1.0 - (n_ratings / possible)) * 100.0 if n_ratings else 100.0
    return DatasetSummary(
        num_ratings=n_ratings,
        num_users=n_users,
        num_products=n_products,
        avg_rating=round(avg_rating, 3),
        sparsity_pct=round(sparsity_pct, 2),
    )
