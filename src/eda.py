import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import os

# ── Setup ─────────────────────────────────────────────────────────────────────
CLEAN_PATH  = "data/clean_delivery.csv"
CHARTS_DIR  = "reports/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

print("📊 Loading clean data...")
df = pd.read_csv(CLEAN_PATH)
print(f"   Shape : {df.shape}\n")

# Style
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2a2a2a",
    "grid.linestyle":   "--",
    "font.family":      "sans-serif",
})
COLORS = ["#00d4ff", "#ff6b6b", "#ffd93d", "#6bcb77", "#c77dff", "#ff9f43"]

def save(fig, name):
    path = f"{CHARTS_DIR}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close(fig)
    print(f"   ✅ Saved → {path}")

# ── Adjust delay threshold based on data ─────────────────────────────────────
# Use median as a smarter threshold
median_time = df["delivery_duration_min"].median()
DELAY_THRESHOLD = round(median_time * 1.25)   # 25% above median = delayed
df["delay_flag"] = (df["delivery_duration_min"] > DELAY_THRESHOLD).astype(int)
print(f"⏱️  Adjusted delay threshold : {DELAY_THRESHOLD} mins")
print(f"📊 Adjusted delay rate       : {df['delay_flag'].mean():.1%}\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 1 — Delivery Duration Distribution
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 1 — Delivery Duration Distribution")
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["delivery_duration_min"].clip(upper=120), bins=40,
        color=COLORS[0], edgecolor="#0f1117", alpha=0.85)
ax.axvline(DELAY_THRESHOLD, color=COLORS[1], linewidth=2,
           linestyle="--", label=f"Delay threshold ({DELAY_THRESHOLD} min)")
ax.axvline(df["delivery_duration_min"].median(), color=COLORS[2],
           linewidth=2, linestyle="--", label=f"Median ({median_time:.0f} min)")
ax.set_title("Delivery Duration Distribution", fontsize=14, pad=12)
ax.set_xlabel("Delivery Time (minutes)")
ax.set_ylabel("Number of Orders")
ax.legend()
ax.grid(True, axis="y")
save(fig, "01_duration_distribution")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 2 — Delay Rate by Weather Condition
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 2 — Delay Rate by Weather")
weather_delay = (df.groupby("weather")["delay_flag"]
                   .mean()
                   .sort_values(ascending=False)
                   .reset_index())
weather_delay.columns = ["weather", "delay_rate"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(weather_delay["weather"], weather_delay["delay_rate"] * 100,
              color=COLORS[:len(weather_delay)], edgecolor="#0f1117")
for bar, val in zip(bars, weather_delay["delay_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1%}", ha="center", va="bottom", fontsize=10)
ax.set_title("Delay Rate by Weather Condition", fontsize=14, pad=12)
ax.set_xlabel("Weather")
ax.set_ylabel("Delay Rate (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.grid(True, axis="y")
save(fig, "02_delay_by_weather")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 3 — Delay Rate by Traffic Density
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 3 — Delay Rate by Traffic")
traffic_order = ["Low", "Medium", "High", "Jam"] if "Jam" in df["traffic"].unique() else None
traffic_delay = (df.groupby("traffic")["delay_flag"]
                   .mean()
                   .reindex(traffic_order)
                   .dropna()
                   .reset_index())
traffic_delay.columns = ["traffic", "delay_rate"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(traffic_delay["traffic"], traffic_delay["delay_rate"] * 100,
              color=COLORS[:len(traffic_delay)], edgecolor="#0f1117")
for bar, val in zip(bars, traffic_delay["delay_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1%}", ha="center", va="bottom", fontsize=10)
ax.set_title("Delay Rate by Traffic Density", fontsize=14, pad=12)
ax.set_xlabel("Traffic Level")
ax.set_ylabel("Delay Rate (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.grid(True, axis="y")
save(fig, "03_delay_by_traffic")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 4 — Delay Rate by Time Slot
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 4 — Delay Rate by Time Slot")
slot_order = ["Morning", "Afternoon", "Evening", "Late Night", "Night"]
slot_delay = (df.groupby("time_slot", observed=True)["delay_flag"]
                .mean()
                .reindex(slot_order)
                .dropna()
                .reset_index())
slot_delay.columns = ["time_slot", "delay_rate"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(slot_delay["time_slot"], slot_delay["delay_rate"] * 100,
              color=COLORS[:len(slot_delay)], edgecolor="#0f1117")
for bar, val in zip(bars, slot_delay["delay_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1%}", ha="center", va="bottom", fontsize=10)
ax.set_title("Delay Rate by Time Slot", fontsize=14, pad=12)
ax.set_xlabel("Time of Day")
ax.set_ylabel("Delay Rate (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.grid(True, axis="y")
save(fig, "04_delay_by_timeslot")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 5 — Distance vs Delivery Time (Scatter)
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 5 — Distance vs Delivery Time")
sample = df.sample(min(3000, len(df)), random_state=42)
colors_map = sample["delay_flag"].map({0: COLORS[3], 1: COLORS[1]})

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(sample["distance_km"], sample["delivery_duration_min"],
           c=colors_map, alpha=0.4, s=15)
ax.set_title("Distance vs Delivery Time", fontsize=14, pad=12)
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Delivery Time (mins)")
ax.set_ylim(0, 130)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=COLORS[3], label="On Time"),
                   Patch(facecolor=COLORS[1], label="Delayed")]
ax.legend(handles=legend_elements)
ax.grid(True)
save(fig, "05_distance_vs_time")

# ═══════════════════════════════════════════════════════════════════════════════
# Chart 6 — Agent Fatigue vs Delay Rate
# ═══════════════════════════════════════════════════════════════════════════════
print("📈 Chart 6 — Fatigue Level vs Delay Rate")
fatigue_delay = (df.groupby("fatigue_level", observed=True)["delay_flag"]
                   .mean()
                   .reset_index())
fatigue_delay.columns = ["fatigue_level", "delay_rate"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(fatigue_delay["fatigue_level"], fatigue_delay["delay_rate"] * 100,
              color=[COLORS[3], COLORS[2], COLORS[1]], edgecolor="#0f1117")
for bar, val in zip(bars, fatigue_delay["delay_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1%}", ha="center", va="bottom", fontsize=10)
ax.set_title("Agent Fatigue Level vs Delay Rate", fontsize=14, pad=12)
ax.set_xlabel("Fatigue Level")
ax.set_ylabel("Delay Rate (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.grid(True, axis="y")
save(fig, "06_fatigue_vs_delay")

# ═══════════════════════════════════════════════════════════════════════════════
# Summary Insights
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("📋 KEY BUSINESS INSIGHTS")
print("="*55)
print(f"  Total orders analysed  : {len(df):,}")
print(f"  Overall delay rate     : {df['delay_flag'].mean():.1%}")
print(f"  Avg delivery time      : {df['delivery_duration_min'].mean():.1f} mins")
print(f"  Avg distance           : {df['distance_km'].mean():.1f} km")
print(f"  Worst weather          : {weather_delay.iloc[0]['weather']} ({weather_delay.iloc[0]['delay_rate']:.1%} delay rate)")
print(f"  Worst traffic          : {traffic_delay.iloc[-1]['traffic']} ({traffic_delay.iloc[-1]['delay_rate']:.1%} delay rate)")
print(f"  High fatigue agents    : {(df['fatigue_level']=='High').sum():,} orders")
print("="*55)
print(f"\n✅ All 6 charts saved to → {CHARTS_DIR}/")
