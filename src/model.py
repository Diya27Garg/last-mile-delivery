import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

# ── Setup ─────────────────────────────────────────────────────────────────────
CLEAN_PATH  = "data/clean_delivery.csv"
MODEL_DIR   = "models"
CHARTS_DIR  = "reports/charts"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

print("🤖 Loading clean data...")
df = pd.read_csv(CLEAN_PATH)
print(f"   Shape : {df.shape}\n")

# ── Recompute delay flag with consistent threshold ────────────────────────────
DELAY_THRESHOLD = round(df["delivery_duration_min"].median() * 1.25)
df["delay_flag"] = (df["delivery_duration_min"] > DELAY_THRESHOLD).astype(int)
print(f"⏱️  Delay threshold : {DELAY_THRESHOLD} mins")
print(f"📊 Delay rate       : {df['delay_flag'].mean():.1%}\n")

# ── Feature Selection ─────────────────────────────────────────────────────────
FEATURES = [
    "agent_age",
    "agent_rating",
    "distance_km",
    "pickup_delay_min",
    "fatigue_score",
    "order_hour",
    "weather",
    "traffic",
    "vehicle",
    "area",
]

# Keep only features that exist in the dataframe
FEATURES = [f for f in FEATURES if f in df.columns]
print(f"🔧 Features used : {FEATURES}\n")

df_model = df[FEATURES + ["delay_flag"]].copy()

# ── Encode Categorical Columns ────────────────────────────────────────────────
cat_cols = df_model.select_dtypes(include=["object", "category"]).columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = df_model[col].astype(str).fillna("Unknown")
    df_model[col] = le.fit_transform(df_model[col])
    encoders[col] = le
    print(f"   Encoded : {col} → {list(le.classes_)}")

# ── Handle Missing Values ─────────────────────────────────────────────────────
df_model.fillna(df_model.median(numeric_only=True), inplace=True)

# ── Train / Test Split ────────────────────────────────────────────────────────
X = df_model[FEATURES]
y = df_model["delay_flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📦 Train size : {len(X_train):,}")
print(f"📦 Test size  : {len(X_test):,}\n")

# ── Train XGBoost Model ───────────────────────────────────────────────────────
print("🚀 Training XGBoost model...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y == 0).sum() / (y == 1).sum(),  # handle class imbalance
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0,
)
model.fit(X_train, y_train)
print("   ✅ Training complete\n")

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)

print("=" * 45)
print("📊 MODEL PERFORMANCE")
print("=" * 45)
print(f"  Accuracy  : {acc:.4f}  ({acc:.1%})")
print(f"  Precision : {prec:.4f}  ({prec:.1%})")
print(f"  Recall    : {rec:.4f}  ({rec:.1%})")
print(f"  F1 Score  : {f1:.4f}  ({f1:.1%})")
print("=" * 45)
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["On Time", "Delayed"]))

# ── Cross Validation ──────────────────────────────────────────────────────────
print("🔄 Running 5-fold cross validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
print(f"   CV F1 scores : {[f'{s:.3f}' for s in cv_scores]}")
print(f"   Mean CV F1   : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}\n")

# ── Chart 7 — Feature Importance ─────────────────────────────────────────────
print("📈 Chart 7 — Feature Importance")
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

importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(importance.index, importance.values,
               color="#00d4ff", edgecolor="#0f1117")
for bar, val in zip(bars, importance.values):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
ax.set_title("Feature Importance — XGBoost Delay Predictor", fontsize=14, pad=12)
ax.set_xlabel("Importance Score")
ax.grid(True, axis="x")
fig.savefig(f"{CHARTS_DIR}/07_feature_importance.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/07_feature_importance.png")

# ── Chart 8 — Confusion Matrix ────────────────────────────────────────────────
print("📈 Chart 8 — Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["On Time", "Delayed"])
ax.set_yticklabels(["On Time", "Delayed"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix", fontsize=14, pad=12)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                fontsize=14, color="white" if cm[i,j] > cm.max()/2 else "black")
fig.colorbar(im, ax=ax)
fig.savefig(f"{CHARTS_DIR}/08_confusion_matrix.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/08_confusion_matrix.png")

# ── Chart 9 — Delay Risk Score Distribution ───────────────────────────────────
print("📈 Chart 9 — Risk Score Distribution")
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(y_proba[y_test == 0], bins=40, alpha=0.7, color="#6bcb77", label="On Time")
ax.hist(y_proba[y_test == 1], bins=40, alpha=0.7, color="#ff6b6b", label="Delayed")
ax.axvline(0.5, color="white", linestyle="--", linewidth=1.5, label="Decision boundary")
ax.set_title("Delay Risk Score Distribution", fontsize=14, pad=12)
ax.set_xlabel("Predicted Delay Probability")
ax.set_ylabel("Number of Orders")
ax.legend()
ax.grid(True, axis="y")
fig.savefig(f"{CHARTS_DIR}/09_risk_score_distribution.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close(fig)
print(f"   ✅ Saved → {CHARTS_DIR}/09_risk_score_distribution.png")

# ── Save Model & Encoders ─────────────────────────────────────────────────────
joblib.dump(model,    f"{MODEL_DIR}/delay_model.pkl")
joblib.dump(encoders, f"{MODEL_DIR}/encoders.pkl")
joblib.dump(FEATURES, f"{MODEL_DIR}/features.pkl")
print(f"\n💾 Model saved    → {MODEL_DIR}/delay_model.pkl")
print(f"💾 Encoders saved → {MODEL_DIR}/encoders.pkl")

# ── Save Metrics ──────────────────────────────────────────────────────────────
metrics = {
    "accuracy":  round(acc,  4),
    "precision": round(prec, 4),
    "recall":    round(rec,  4),
    "f1":        round(f1,   4),
    "cv_f1_mean": round(cv_scores.mean(), 4),
    "cv_f1_std":  round(cv_scores.std(),  4),
    "delay_threshold_mins": DELAY_THRESHOLD,
    "train_size": len(X_train),
    "test_size":  len(X_test),
}
pd.Series(metrics).to_json(f"{MODEL_DIR}/metrics.json")
print(f"💾 Metrics saved  → {MODEL_DIR}/metrics.json")

print("\n✅ Week 3 complete — XGBoost model trained and saved!")
print(f"\n🏆 Final Score Card:")
print(f"   Accuracy  : {acc:.1%}")
print(f"   Precision : {prec:.1%}")
print(f"   Recall    : {rec:.1%}")
print(f"   F1 Score  : {f1:.1%}")
