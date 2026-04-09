import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
RAW_PATH   = "data/amazon_delivery.csv"
CLEAN_PATH = "data/clean_delivery.csv"

# ── 1. Load ──────────────────────────────────────────────────────────────────
print("📦 Loading data...")
df = pd.read_csv(RAW_PATH)
print(f"   Raw shape : {df.shape}")

# ── 2. Normalise column names ─────────────────────────────────────────────────
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace(r"[^\w]", "_", regex=True)
)
print(f"   Columns   : {df.columns.tolist()}\n")

# ── 3. Drop duplicates ────────────────────────────────────────────────────────
before = len(df)
df.drop_duplicates(inplace=True)
df.dropna(how="all", inplace=True)
print(f"🧹 Removed {before - len(df)} duplicate / empty rows")

# ── 4. Parse datetime columns ─────────────────────────────────────────────────
df["order_date"]    = pd.to_datetime(df["order_date"], errors="coerce")
df["order_time"]    = pd.to_datetime(df["order_time"],   format="%H:%M:%S", errors="coerce")
df["pickup_time"]   = pd.to_datetime(df["pickup_time"],  format="%H:%M:%S", errors="coerce")

# ── 5. Delivery duration & delay flag ─────────────────────────────────────────
# delivery_time column = actual minutes taken (numeric in this dataset)
df["delivery_time"] = pd.to_numeric(df["delivery_time"], errors="coerce")
df.rename(columns={"delivery_time": "delivery_duration_min"}, inplace=True)

# Delay = delivery took more than 40 minutes
DELAY_THRESHOLD = 40
df["delay_flag"] = (df["delivery_duration_min"] > DELAY_THRESHOLD).astype(int)
print(f"⏱️  Delay threshold : {DELAY_THRESHOLD} mins")
print(f"📊 Delay rate       : {df['delay_flag'].mean():.1%}")

# ── 6. Time features ──────────────────────────────────────────────────────────
df["order_hour"] = df["order_time"].dt.hour
df["order_day"]  = df["order_date"].dt.day_name()
df["time_slot"]  = pd.cut(
    df["order_hour"],
    bins=[0, 6, 12, 17, 21, 24],
    labels=["Night", "Morning", "Afternoon", "Evening", "Late Night"],
    right=False
)

# Pickup delay = time between order placed and pickup (in minutes)
df["pickup_delay_min"] = (
    (df["pickup_time"] - df["order_time"])
    .dt.total_seconds() / 60
).abs()

# ── 7. Distance (Haversine) ───────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

df["distance_km"] = haversine(
    df["store_latitude"], df["store_longitude"],
    df["drop_latitude"],  df["drop_longitude"]
).round(3)
print(f"📍 Avg distance     : {df['distance_km'].mean():.2f} km")

# ── 8. Agent Fatigue Score ────────────────────────────────────────────────────
print("\n😴 Engineering agent fatigue score...")

df.sort_values(["agent_rating", "order_date", "order_time"], inplace=True)

# Deliveries completed so far on the same date
df["deliveries_today"] = df.groupby(
    df["order_date"].dt.date
).cumcount()

# Hours since first order of that day
df["first_order_time"] = df.groupby(
    df["order_date"].dt.date
)["order_time"].transform("min")

df["hours_on_shift"] = (
    (df["order_time"] - df["first_order_time"])
    .dt.total_seconds() / 3600
).clip(lower=0).fillna(0)

# Recent delay rate (rolling 3 orders)
df["recent_delay_rate"] = (
    df["delay_flag"]
    .shift(1)
    .rolling(3, min_periods=1)
    .mean()
    .fillna(0)
)

# Normalise to 0-1
def minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0

df["fatigue_score"] = (
    0.35 * minmax(df["deliveries_today"])
    + 0.35 * minmax(df["hours_on_shift"])
    + 0.30 * df["recent_delay_rate"]
).round(4)

df["fatigue_level"] = pd.cut(
    df["fatigue_score"],
    bins=[-0.001, 0.33, 0.66, 1.01],
    labels=["Low", "Medium", "High"]
)

print(f"   Avg fatigue score : {df['fatigue_score'].mean():.3f}")
print(f"   Fatigue breakdown :\n{df['fatigue_level'].value_counts()}")

# ── 9. Drop rows missing critical values ──────────────────────────────────────
before = len(df)
df.dropna(subset=["delivery_duration_min", "delay_flag", "distance_km"], inplace=True)
print(f"\n🗑️  Dropped {before - len(df)} rows with missing critical values")

# ── 10. Save ──────────────────────────────────────────────────────────────────
df.to_csv(CLEAN_PATH, index=False)
print(f"\n✅ Clean dataset saved → {CLEAN_PATH}")
print(f"   Final shape : {df.shape}")
