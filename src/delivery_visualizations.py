import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from load_data import load_data

# Locate the outputs folder
output_dir = Path(__file__).resolve().parent.parent / "outputs"

# Load saved results
models = pd.read_csv(output_dir / "model_comparison.csv")
buffers = pd.read_csv(output_dir / "buffer_comparison.csv")
states = pd.read_csv(output_dir / "geographic_analysis.csv")
months = pd.read_csv(output_dir / "seasonal_analysis.csv")
final = pd.read_csv(output_dir / "final_delivery_performance.csv")

# Graph 1: Model comparison
plt.figure(figsize=(8, 5))
bars = plt.bar(models["Model"], models["MAE"])
plt.bar_label(bars, fmt="%.2f", padding=3)
plt.ylim(0, 6)
plt.title("Model Accuracy Comparison - Validation Data")
plt.ylabel("Mean Absolute Error (Days)")
plt.tight_layout()
plt.savefig(output_dir / "model_comparison.png", dpi=300)
plt.close()

# Graph 2: Buffer comparison
fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.plot(buffers["Buffer Days"], buffers["RF Ratio"],
         color="blue", label="Delivery Ratio")
ax1.set_xlabel("Buffer Days")
ax1.set_ylabel("Median Delivery Ratio", color="blue")

ax1.axhspan(1.00, 1.25, color="blue", alpha=0.10,
            label="Target Ratio: 1.00-1.25")
ax1.set_ylim(0.9, 3.5)

ax2 = ax1.twinx()
ax2.plot(buffers["Buffer Days"], buffers["RF Late (%)"],
         color="red", label="Late Delivery Rate")
ax2.set_ylabel("Late Deliveries (%)", color="red")
ax2.axhline(6.9, color="red", linestyle="--",
            label="6.9% Late Threshold")

ax1.axvline(10, color="gray", linestyle="--",
            label="Selected 10-Day Buffer")

ax1.legend(loc="upper center", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)

plt.title("Random Forest Buffer Trade-Off - Validation Data")
fig.tight_layout()
plt.savefig(output_dir / "buffer_comparison.png", dpi=300)
plt.close()

# Graph 3: Geographic analysis
top_states = states.head(10).copy()
top_states["route"] = (
    top_states["seller_state"] + " to " +
    top_states["customer_state"]
)

plt.figure(figsize=(10, 6))
bars = plt.barh(top_states["route"], top_states["mae"])
plt.bar_label(bars, fmt="%.2f", padding=3)
plt.gca().invert_yaxis()
plt.xlim(0, 23)
plt.title("Top 10 Routes with Highest Original Delivery Errors\n"
          "Routes with at Least 100 Orders")
plt.xlabel("Mean Absolute Error (Days)")
plt.ylabel("Seller to Customer State")
plt.tight_layout()
plt.savefig(output_dir / "geographic_analysis.png", dpi=300)
plt.close()

# Graph 4: Seasonal analysis
month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(10, 5))
plt.plot(months["order_month"], months["late_rate"], marker="o")

for x, y in zip(months["order_month"], months["late_rate"]):
    plt.text(x, y + 0.4, f"{y:.2f}%", ha="center", fontsize=9)

plt.axhline(6.9, color="red", linestyle="--",
            label="6.9% Late Threshold")
plt.xticks(range(1, 13), month_names)
plt.ylim(0, 18)
plt.title("Olist's Original Late Delivery Rate by Month")
plt.ylabel("Late Deliveries (%)")
plt.xlabel("Month")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "seasonal_analysis.png", dpi=300)
plt.close()

# Graph 5: Final delivery performance
plt.figure(figsize=(10, 5))
bars = plt.bar(final["Model"], final["Late Deliveries (%)"])
plt.bar_label(bars, fmt="%.2f%%", padding=3)
plt.axhline(6.9, color="red", linestyle="--",
            label="6.9% Late Threshold")
plt.ylim(0, 8.5)
plt.title("Late Delivery Performance - Testing Data")
plt.ylabel("Late Deliveries (%)")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "final_delivery_performance.png", dpi=300)
plt.close()

# Graph 6: Buffer trade-off (two-panel version, reformatted with help from Claude)
FINAL_BUFFER = 10                      # must match final_buffer in the regression script
OLIST_RATIO, OLIST_LATE = 2.30, 6.75    # Olist's current estimate on the test orders
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
x = buffers["Buffer Days"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)

# Top panel: median ratio
ax1.axhspan(1.0, 1.25, color=BLUE, alpha=0.10, lw=0)
ax1.text(20.3, 1.125, "Target\n1.00–1.25", va="center", fontsize=8, color=GRAY)
ax1.axhline(OLIST_RATIO, ls="--", lw=1.2, color=GRAY)
ax1.text(20.3, OLIST_RATIO + 0.05, f"Olist, test orders\n{OLIST_RATIO:.2f}", va="bottom", fontsize=8, color=GRAY)
ax1.plot(x, buffers["RF Ratio"], marker="o", ms=4, lw=2, color=BLUE)
r = buffers.loc[x == FINAL_BUFFER, "RF Ratio"].item()
ax1.plot(FINAL_BUFFER, r, "o", ms=9, color=BLUE, mec="white", mew=2)
ax1.annotate(f"{r:.2f}", (FINAL_BUFFER, r), xytext=(-8, 10), textcoords="offset points", ha="right")
ax1.set_ylabel("Median ratio\n(estimate ÷ actual)")
ax1.set_title("Random forest: buffer days vs. delivery promise (validation)", loc="left")

# Bottom panel: late rate
ax2.axhline(OLIST_LATE, ls="--", lw=1.2, color=GRAY)
ax2.text(20.3, OLIST_LATE + 0.5, f"Olist, test orders\n{OLIST_LATE}%", va="bottom", fontsize=8, color=GRAY)
ax2.plot(x, buffers["RF Late (%)"], marker="o", ms=4, lw=2, color=ORANGE)
l = buffers.loc[x == FINAL_BUFFER, "RF Late (%)"].item()
ax2.plot(FINAL_BUFFER, l, "o", ms=9, color=ORANGE, mec="white", mew=2)
ax2.annotate(f"{l:.1f}%", (FINAL_BUFFER, l), xytext=(8, 10), textcoords="offset points")
ax2.set_ylabel("Late deliveries (%)")
ax2.set_xlabel("Buffer days added to model prediction")
ax2.set_xticks(range(0, 21, 2))

for ax in (ax1, ax2):
    ax.axvline(FINAL_BUFFER, color=GRAY, lw=1, alpha=0.5)
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.5, 24)

fig.tight_layout()
plt.savefig(output_dir / "rf_buffer_tradeoff.png", dpi=300)
plt.close()

# Graph 7: Linear regression predicted vs. actual
preds = pd.read_csv(output_dir / "val_predictions.csv")

plt.figure(figsize=(7, 6))
plt.scatter(preds["actual_days"], preds["linear_pred"], alpha=0.2, s=8)
lims = [0, 60]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlim(lims); plt.ylim(lims)
plt.xlabel("Actual delivery days")
plt.ylabel("Predicted delivery days")
plt.title("Linear regression: predicted vs. actual (validation)")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "linear_pred_vs_actual.png", dpi=300)
plt.close()

# Graph 8: Olist days-from-estimate distribution (made with help from Claude)
df = load_data()
counts = df["days_from_est"].value_counts().sort_index()

# Save the full distribution
dist_df = pd.DataFrame({
    "days_from_est": counts.index,
    "orders": counts.values,
})
dist_df["pct_of_orders"] = dist_df["orders"] / dist_df["orders"].sum() * 100
dist_df["pct_at_or_later"] = dist_df["orders"][::-1].cumsum()[::-1] / dist_df["orders"].sum() * 100
dist_df.to_csv(output_dir / "olist_days_from_estimate.csv", index=False)

counts = counts.loc[-40:20]                      # trim extreme tails for the chart only
counts = counts.loc[-40:20]                      # trim extreme tails for readability
days, n = counts.index, counts.values

LIGHT_BLUE = "#8ab8f0"
cols = [ORANGE if d > 0 else (LIGHT_BLUE if d >= -5 else BLUE) for d in days]
cushion_share = df["days_from_est"].between(-5, 0).mean() * 100

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(days, n, color=cols, width=0.8)
ax.axvline(0.5, color=GRAY, ls="--", lw=1)
ax.text(1.2, n.max() * 0.85, "Late →\n(arrived after\nthe estimate)", fontsize=9, color=ORANGE)
ax.text(-5.3, n.max() * 0.72, f"0–5 days\nof cushion\n(~{cushion_share:.0f}% of orders)",
        fontsize=9, color="#3f7fcf", ha="center")
ax.set_xlabel("Days from estimate (actual − estimated; negative = early)")
ax.set_ylabel("Orders")
ax.set_title("Most Olist orders arrive 1–3 weeks early, but about 1 in 9 arrive within 5 days of the estimate",
             loc="left", fontsize=11.5)
ax.set_xticks(range(-40, 21, 5))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
fig.text(0.01, 0.01, f"{len(df):,} delivered single-item orders; chart shows −40 to +20 days.",
         fontsize=8, color=GRAY)
fig.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(output_dir / "olist_days_from_estimate.png", dpi=300)
plt.close()

print("All five visualizations saved.")