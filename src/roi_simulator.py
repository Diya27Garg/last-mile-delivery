import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import json
import os

# ── Setup ─────────────────────────────────────────────────────────────────────
CLEAN_PATH = "data/clean_delivery.csv"
CHARTS_DIR = "reports/charts"
REPORTS_DIR = "reports"
os.makedirs(CHARTS_DIR, exist_ok=True)

print("💰 Loading data for ROI simulation...")
df = pd.read_csv(CLEAN_PATH)

# Recompute delay flag
DELAY_THRESHOLD = round(df["delivery_duration_min"].median() * 1.25)
df["delay_flag"] = (df["delivery_duration_min"] > DELAY_THRESHOLD).astype(int)

# ── Style ─────────────────────────────────────────────────────────────────────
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
})

# ═══════════════════════════════════════════════════════════════════════════════
# ROI SIMULATION — Blinkit scenario
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("📊 ROI SIMULATION — Blinkit Delhi NCR")
print("="*60)

# --- Assumptions (all adjustable) ---
MONTHLY_DELIVERIES    = 500_000      # Blinkit scale in Delhi NCR
CURRENT_DELAY_RATE    = df["delay_flag"].mean()   # from your actual data
MODEL_RECALL          = 0.899        # your model's recall
PRECISION             = 0.724        # your model's precision

# Cost per delayed order (₹)
REFUND_COST           = 50           # partial refund / discount coupon
AGENT_OVERTIME_COST   = 20           # extra pay for delayed trips
BRAND_DAMAGE_COST     = 15           # customer churn / lost LTV proxy
TOTAL_COST_PER_DELAY  = REFUND_COST + AGENT_OVERTIME_COST + BRAND_DAMAGE_COST

# Model intervention: proactive rerouting reduces delay by this %
INTERVENTION_SUCCESS  = 0.65         # 65% of flagged delays are prevented

# --- Calculations ---
delayed_orders_monthly     = int(MONTHLY_DELIVERIES * CURRENT_DELAY_RATE)
detected_delays            = int(delayed_orders_monthly * MODEL_RECALL)
prevented_delays           = int(detected_delays * INTERVENTION_SUCCESS)
false_alarms               = int(detected_delays / PRECISION * (1 - PRECISION))

monthly_savings_inr        = prevented_delays * TOTAL_COST_PER_DELAY
annual_savings_inr         = monthly_savings_inr * 12
monthly_savings_lakh       = monthly_savings_inr / 100_000
annual_savings_lakh        = annual_savings_inr / 100_000
annual_savings_crore       = annual_savings_inr / 10_000_000

new_delay_rate             = (delayed_orders_monthly - prevented_delays) / MONTHLY_DELIVERIES

print(f"\n  📦 Monthly deliveries        : {MONTHLY_DELIVERIES:>12,}")
print(f"  ⚠️  Current delayed orders    : {delayed_orders_monthly:>12,}  ({CURRENT_DELAY_RATE:.1%})")
print(f"  🤖 Model detects             : {detected_delays:>12,}  delays")
print(f"  ✅ Delays prevented          : {prevented_delays:>12,}")
print(f"  ❌ False alarms              : {false_alarms:>12,}")
print(f"\n  💸 Cost per delayed order    : ₹{TOTAL_COST_PER_DELAY:>10,}")
print(f"     └─ Refund / coupon        : ₹{REFUND_COST}")
print(f"     └─ Agent overtime         : ₹{AGENT_OVERTIME_COST}")
print(f"     └─ Brand damage proxy     : ₹{BRAND_DAMAGE_COST}")
print(f"\n  💰 Monthly savings           : ₹{monthly_savings_inr:>12,}  ({monthly_savings_lakh:.1f} Lakh)")
print(f"  💰 Annual savings            : ₹{annual_savings_inr:>12,}  ({annual_savings_crore:.2f} Crore)")
print(f"\n  📉 New delay rate            : {new_delay_rate:.1%}  (was {CURRENT_DELAY_RATE:.1%})")
print(f"  📈 Delay reduction           : {((CURRENT_DELAY_RATE - new_delay_rate)/CURRENT_DELAY_RATE):.1%}")
print("="*60)

# ═══════════════════════════════════════════════════════════════════════════════
# Sensitivity Analysis — savings across different scales
# ═══════════════════════════════════════════════════════════════════════════════
scales = {
    "Startup\n(10K/mo)":    10_000,
    "Mid-size\n(50K/mo)":   50_000,
    "Zomato\n(200K/mo)":   200_000,
    "Blinkit\n(500K/mo)":  500_000,
    "Amazon\n(2M/mo)":   2_000_000,
}

savings = {}
for label, volume in scales.items():
    delayed = volume * CURRENT_DELAY_RATE
    prevented = delayed * MODEL_RECALL * INTERVENTION_SUCCESS
    savings[label] = prevented * TOTAL_COST_PER_DELAY / 100_000  # in lakhs

# ── Chart 10 — Monthly Savings by Company Scale ───────────────────────────────
print("\n📈 Chart 10 — ROI by Company Scale")
fig, ax = plt.subplots(figsize=(12, 6))
colors = ["#00d4ff", "#6bcb77", "#ffd93d", "#ff9f43", "#c77dff"]
bars = ax.bar(savings.keys(), savings.values(), color=colors, edgecolor="#0f1117", width=0.5)
for bar, val in zip(bars, savings.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"₹{val:.1f}L", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Monthly Cost Savings by Company Scale\n(Using Delay Prediction Model)",
             fontsize=14, pad=12)
ax.set_xlabel("Company / Delivery Volume")
ax.set_ylabel("Monthly Savings (₹ Lakh)")
ax.grid(True, axis="y")
fig.savefig(f"{CHARTS_DIR}/10_roi_by_scale.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/10_roi_by_scale.png")

# ── Chart 11 — Cost Breakdown Pie ─────────────────────────────────────────────
print("📈 Chart 11 — Delay Cost Breakdown")
fig, ax = plt.subplots(figsize=(7, 7))
sizes  = [REFUND_COST, AGENT_OVERTIME_COST, BRAND_DAMAGE_COST]
labels = [f"Refund/Coupon\n₹{REFUND_COST}",
          f"Agent Overtime\n₹{AGENT_OVERTIME_COST}",
          f"Brand Damage\n₹{BRAND_DAMAGE_COST}"]
colors = ["#ff6b6b", "#ffd93d", "#c77dff"]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=colors,
    autopct="%1.1f%%", startangle=140,
    textprops={"color": "white", "fontsize": 11}
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(12)
ax.set_title(f"Cost per Delayed Order (Total ₹{TOTAL_COST_PER_DELAY})",
             fontsize=14, pad=12)
fig.savefig(f"{CHARTS_DIR}/11_cost_breakdown.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/11_cost_breakdown.png")

# ── Chart 12 — Before vs After Delay Rate ─────────────────────────────────────
print("📈 Chart 12 — Before vs After Delay Rate")
fig, ax = plt.subplots(figsize=(8, 5))
categories = ["Before Model", "After Model"]
values     = [CURRENT_DELAY_RATE * 100, new_delay_rate * 100]
bar_colors = ["#ff6b6b", "#6bcb77"]
bars = ax.bar(categories, values, color=bar_colors, width=0.4, edgecolor="#0f1117")
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")
ax.set_title("Delay Rate: Before vs After Model Deployment", fontsize=14, pad=12)
ax.set_ylabel("Delay Rate (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_ylim(0, max(values) * 1.3)
ax.grid(True, axis="y")
fig.savefig(f"{CHARTS_DIR}/12_before_after.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/12_before_after.png")

# ── Save ROI Summary ──────────────────────────────────────────────────────────
roi_summary = {
    "monthly_deliveries":       MONTHLY_DELIVERIES,
    "current_delay_rate":       round(CURRENT_DELAY_RATE, 4),
    "new_delay_rate":           round(new_delay_rate, 4),
    "delays_prevented_monthly": prevented_delays,
    "monthly_savings_inr":      monthly_savings_inr,
    "monthly_savings_lakh":     round(monthly_savings_lakh, 2),
    "annual_savings_lakh":      round(annual_savings_lakh, 2),
    "annual_savings_crore":     round(annual_savings_crore, 3),
    "cost_per_delay_inr":       TOTAL_COST_PER_DELAY,
}
with open(f"{REPORTS_DIR}/roi_summary.json", "w") as f:
    json.dump(roi_summary, f, indent=2)
print(f"\n💾 ROI summary saved → {REPORTS_DIR}/roi_summary.json")

print(f"\n✅ Week 4 — ROI Simulation complete!")
print(f"\n🏆 Headline Number for Your Resume:")
print(f"   ₹{monthly_savings_lakh:.1f} Lakh/month saved for a Blinkit-scale operation")
print(f"   = ₹{annual_savings_crore:.2f} Crore/year")
