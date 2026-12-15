import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

# 1. LOAD YOUR WORKBOOK & EMPIRICAL VALIDATION DATA
wb_path = "Master_Risk_Workbook.xlsx"
val_path = "Empirical_Validation_33_Districts.xlsx"

norm_df = pd.read_excel(wb_path, sheet_name="Normal matrix").iloc[:33].copy()
ent_raw = pd.read_excel(wb_path, sheet_name="Entropy weights", header=None)
map_df = pd.read_excel(wb_path, sheet_name="Map export").iloc[:33].copy()
val_df = pd.read_excel(val_path)

# Clean district names for exact merge
def clean_dist(s):
    name_map = {
        "Chittaurgarh": "Chittorgarh", "Dhaulpur": "Dholpur",
        "Ganganagar": "Sri Ganganagar", "Jalor": "Jalore", "Jhunjhunun": "Jhunjhunu"
    }
    s = " ".join(str(s).strip().split()).title()
    return name_map.get(s, s)

norm_df["District"] = norm_df.iloc[:, 0].apply(clean_dist)
map_df["District"] = map_df.iloc[:, 0].apply(clean_dist)
val_df["District"] = val_df["District"].apply(clean_dist)

# Extract normalized matrix (Cols B to AO -> indices 1 to 40) and Row 73 weights (index 72)
R = norm_df.iloc[:, 1:41].apply(pd.to_numeric, errors="coerce").fillna(0).values
w_ar6 = pd.to_numeric(ent_raw.iloc[72, 1:41], errors="coerce").fillna(0).values
w_ar6 = w_ar6 / np.sum(w_ar6)

# Risk-reducing columns: L (index 11 -> H11) and AG:AO (indices 31 to 39 -> A01..R05)
neg_idx = [11] + list(range(31, 40))

def compute_topsis(R_mat, weights, negative_cols):
    V = R_mat * weights
    A_plus = np.max(V, axis=0)
    A_minus = np.min(V, axis=0)
    for idx in negative_cols:
        if idx < V.shape[1]:
            A_plus[idx] = np.min(V[:, idx])
            A_minus[idx] = np.max(V[:, idx])
    S_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
    S_minus = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))
    return S_minus / (S_plus + S_minus)

# 2. COMPUTE 4-BLADE AR6 (ALL 40 COLS) vs. 3-BLADE AR5 (FIRST 35 COLS, EXCLUDING R01-R05)
ari_ar6 = compute_topsis(R, w_ar6, neg_idx)

w_ar5 = w_ar6[:35] / np.sum(w_ar6[:35])
neg_idx_ar5 = [11] + list(range(31, 35))
ari_ar5 = compute_topsis(R[:, :35], w_ar5, neg_idx_ar5)

res_df = pd.DataFrame({
    "District": norm_df["District"],
    "ARI_AR6_4Blade": ari_ar6,
    "ARI_AR5_3Blade": ari_ar5
}).merge(map_df[["District", "HI", "EI", "VI", "RI"]], on="District").merge(val_df, on="District")

# 3. EXTERNAL EMPIRICAL VALIDATION & AR5 vs AR6 ABLATION TEST
print("\n=== 1. EMPIRICAL OUTCOME CORRELATIONS (AR6 ARI vs REAL-WORLD LOSSES) ===")
loss_cols = ["Prod_Detrended_CV", "Severe_Crop_Loss_Freq_Pct", "Mean_Negative_Prod_Shock_Pct",
             "PMFBY_Loss_Ratio_Pct", "PMFBY_Claim_Per_Ha_Lac", "Combined_Claim_Paid_Lac"]

for col in loss_cols:
    r6, p6 = stats.pearsonr(res_df["ARI_AR6_4Blade"], res_df[col])
    rho6, sp6 = stats.spearmanr(res_df["ARI_AR6_4Blade"], res_df[col])
    r5, _ = stats.pearsonr(res_df["ARI_AR5_3Blade"], res_df[col])
    print(f"{col:30s} | AR6 r={r6:+.3f} (p={p6:.4f}), rho={rho6:+.3f} | AR5 r={r5:+.3f}")

# OLS Regression Comparison (AR5 vs AR6 predicting Detrended Production Volatility)
y_target = res_df["Prod_Detrended_CV"]
m_ar5 = sm.OLS(y_target, sm.add_constant(res_df["ARI_AR5_3Blade"])).fit()
m_ar6 = sm.OLS(y_target, sm.add_constant(res_df["ARI_AR6_4Blade"])).fit()
print(f"\n=== 2. ABLATION TEST (PREDICTING CROP PRODUCTION VOLATILITY) ===")
print(f"3-Blade AR5 Model: R2 = {m_ar5.rsquared:.4f}, AIC = {m_ar5.aic:.2f}, p = {m_ar5.f_pvalue:.4f}")
print(f"4-Blade AR6 Model: R2 = {m_ar6.rsquared:.4f}, AIC = {m_ar6.aic:.2f}, p = {m_ar6.f_pvalue:.4f}")

# Interaction Regression (Hazard x Response Buffering / Maladaptation Test)
res_df["HI_x_RI"] = res_df["HI"] * res_df["RI"]
X_inter = sm.add_constant(res_df[["HI", "VI", "RI", "HI_x_RI"]])
m_inter = sm.OLS(y_target, X_inter).fit()
print("\n=== 3. HAZARD x RESPONSE INTERACTION REGRESSION ===")
print(m_inter.summary().tables[1])

# 4. 1,000-ITERATION MONTE CARLO WEIGHT SENSITIVITY (+/- 15% PERTURBATION)
np.random.seed(42)
n_sim = 1000
mc_ranks = np.zeros((33, n_sim))
base_ranks = stats.rankdata(-ari_ar6, method="min")

for s in range(n_sim):
    noise = np.random.uniform(0.85, 1.15, size=40)
    w_sim = (w_ar6 * noise)
    w_sim = w_sim / np.sum(w_sim)
    ari_sim = compute_topsis(R, w_sim, neg_idx)
    mc_ranks[:, s] = stats.rankdata(-ari_sim, method="min")

mc_summary = pd.DataFrame({
    "District": norm_df["District"],
    "Baseline_Rank": base_ranks,
    "MC_Mean_Rank": np.round(np.mean(mc_ranks, axis=1), 2),
    "MC_SD_Rank": np.round(np.std(mc_ranks, axis=1), 2),
    "MC_95CI_Low": np.percentile(mc_ranks, 2.5, axis=1).astype(int),
    "MC_95CI_High": np.percentile(mc_ranks, 97.5, axis=1).astype(int),
    "Pct_Within_2_Ranks": np.round(np.mean(np.abs(mc_ranks - base_ranks[:, None]) <= 2, axis=1) * 100, 1)
}).sort_values("Baseline_Rank")

print("\n=== 4. MONTE CARLO RANK STABILITY SUMMARY ===")
print(f"Overall Mean Rank Stability (within +/- 2 ranks): {mc_summary['Pct_Within_2_Ranks'].mean():.1f}%")

# Save complete results to Excel
with pd.ExcelWriter("One_Earth_Validation_Outputs.xlsx") as writer:
    res_df.to_excel(writer, sheet_name="Empirical_Validation", index=False)
    mc_summary.to_excel(writer, sheet_name="Monte_Carlo_1000_Runs", index=False)

print("\nSUCCESS! Saved One_Earth_Validation_Outputs.xlsx")
