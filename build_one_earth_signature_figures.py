import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
from matplotlib.path import Path
from scipy import stats
import statsmodels.api as sm

# Cell Press / One Earth uses crisp sans-serif (Arial / Helvetica) with clean thin spines
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#222222"
plt.rcParams["axes.linewidth"] = 0.8

# ==============================================================================
# 1. LOAD ALL DATASETS
# ==============================================================================
gdf = gpd.read_file("Rajasthan_Risk_Joined.shp").to_crs("EPSG:4326")
wb_path = "Master_Risk_Workbook.xlsx"

master_raw = pd.read_excel(wb_path, sheet_name="Master sheet", header=None)
ent_raw = pd.read_excel(wb_path, sheet_name="Entropy weights", header=None)
crit_raw = pd.read_excel(wb_path, sheet_name="CRITIC Weights", header=None)
map_df = pd.read_excel(wb_path, sheet_name="Map export").iloc[:33].copy()

val_df = pd.read_excel("One_Earth_Validation_Outputs.xlsx", sheet_name="Empirical_Validation")
mc_df = pd.read_excel("One_Earth_Validation_Outputs.xlsx", sheet_name="Monte_Carlo_1000_Runs")
cmip_df = pd.read_excel("CMIP6_2050_Scenario_Results.xlsx")

name_map = {
    "Chittaurgarh": "Chittorgarh", "Dhaulpur": "Dholpur",
    "Ganganagar": "Sri Ganganagar", "Jalor": "Jalore", "Jhunjhunun": "Jhunjhunu"
}
def clean_dist(s):
    s = " ".join(str(s).strip().split()).title()
    return name_map.get(s, s)

dist_col = [c for c in gdf.columns if gdf[c].astype(str).str.contains("Ajmer", case=False, na=False).any()][0]
gdf["District_Clean"] = gdf[dist_col].apply(clean_dist)
map_df["District_Clean"] = map_df.iloc[:, 0].apply(clean_dist)

keep_cols = ["District_Clean", "ARI", "ARI_Rank", "Risk_Level", "HI", "H_Rank", "H_Level",
             "EI", "E_Rank", "E_Level", "VI", "V_Rank", "V_Level", "RI", "R_Rank", "R_Level",
             "VIKOR_Rank", "CRITIC_TOPSIS_Rank"]
avail_cols = [c for c in keep_cols if c in map_df.columns]
gdf_m = gdf[["District_Clean", "geometry"]].merge(map_df[avail_cols], on="District_Clean", how="left")

# Extract 40 indicators & weights
ajmer_r, ajmer_c = 6, 1
for r in range(15):
    for c in range(5):
        if str(master_raw.iloc[r, c]).strip().lower() == "ajmer":
            ajmer_r, ajmer_c = r, c
            break

codes = master_raw.iloc[ajmer_r - 4, ajmer_c + 1 : ajmer_c + 41].astype(str).str.strip().values
names = master_raw.iloc[ajmer_r - 3, ajmer_c + 1 : ajmer_c + 41].astype(str).str.strip().values
X = master_raw.iloc[ajmer_r : ajmer_r + 33, ajmer_c + 1 : ajmer_c + 41].apply(pd.to_numeric, errors="coerce").fillna(0).values
w_ent = pd.to_numeric(ent_raw.iloc[72, 1:41], errors="coerce").values
w_crit = pd.to_numeric(crit_raw.iloc[48, 1:41], errors="coerce").values

# ==============================================================================
# FIGURE 1: ONE EARTH-STYLE 3-PANEL FRAMEWORK & 40-INDICATOR DOMAIN MATRIX
# (Inspired by Fig. 1 of S259033222600182X)
# ==============================================================================
fig = plt.figure(figsize=(15.5, 9.2), dpi=300, facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.35, 0.75], wspace=0.14, hspace=0.22)

ax1_a = fig.add_subplot(gs[0, 0])   # Study Area Agro-Climatic Context Map
ax1_b = fig.add_subplot(gs[:, 1])   # 40-Indicator x 5-Domain Matrix Grid (Circles + Weight Bars)
ax1_c = fig.add_subplot(gs[1, 0])   # 4-Step Methodological Architecture

# --- Panel A: Study Area Map (Rajasthan 33 Districts colored by Baseline Hazard Gradient) ---
ax1_a.set_facecolor("#f7f8fa")
gdf_m.dissolve().translate(xoff=0.05, yoff=-0.05).plot(ax=ax1_a, color="#d0d0d0", alpha=0.6)
gdf_m.plot(column="HI", cmap="YlOrBr", edgecolor="#2b2b2b", linewidth=0.5, legend=True, ax=ax1_a,
           legend_kwds={"shrink": 0.55, "label": "Baseline Hazard Gradient (HI)", "orientation": "vertical"})

for _, row in gdf_m.iterrows():
    pt = row["geometry"].representative_point()
    lbl = "Ganganagar" if row["District_Clean"] == "Sri Ganganagar" else ("S. Madhopur" if row["District_Clean"] == "Sawai Madhopur" else row["District_Clean"])
    txt = ax1_a.text(pt.x, pt.y, lbl, fontsize=5.2, ha="center", va="center", color="#111111")
    txt.set_path_effects([patheffects.withStroke(linewidth=1.1, foreground="white")])

ax1_a.set_xlabel("Longitude (°E)", fontsize=9.5, fontweight="bold")
ax1_a.set_ylabel("Latitude (°N)", fontsize=9.5, fontweight="bold")
ax1_a.set_title("A   Study area: Rajasthan dryland agro-ecosystems (n = 33 districts)", fontsize=11, fontweight="bold", loc="left", pad=8)
ax1_a.grid(True, linestyle=":", alpha=0.4)

# --- Panel B: 40-Indicator x 5-Domain Matrix Grid + Entropy Weight Bars ---
ax1_b.set_xlim(-0.5, 6.8)
ax1_b.set_ylim(-0.8, 40.5)
ax1_b.invert_yaxis()
ax1_b.axis("off")
ax1_b.set_title("B   Agricultural risk indicators categorized into four IPCC AR6 determinants", fontsize=11, fontweight="bold", loc="left", pad=8)

domain_headers = ["Hazard\n(HI)", "Exposure\n(EI)", "Sensitivity\n(VI-S)", "Adaptive\nCap. (VI-A)", "Response\n(RI)"]
domain_cols = ["#d7301f", "#fc8d59", "#756bb1", "#3182bd", "#238b45"]

for d_i, (dh, dc) in enumerate(zip(domain_headers, domain_cols)):
    ax1_b.text(d_i + 1.4, -0.4, dh, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=dc)

ax1_b.text(6.0, -0.4, "Entropy\nWeight (%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

# Legend for + / - orientation at top
ax1_b.scatter([1.4], [-1.35], s=55, color="#cb181d", edgecolors="black", linewidth=0.5, clip_on=False)
ax1_b.text(1.65, -1.35, "Risk-increasing (+)", va="center", fontsize=7.8)
ax1_b.scatter([3.7], [-1.35], s=55, color="#2171b5", edgecolors="black", linewidth=0.5, clip_on=False)
ax1_b.text(3.95, -1.35, "Risk-reducing (−)", va="center", fontsize=7.8)

for i in range(40):
    c_code = codes[i]
    short_name = f"{c_code}: {names[i][:32]}"
    ax1_b.text(0.85, i, short_name, ha="right", va="center", fontsize=6.7, color="#111111")
    ax1_b.axhline(i + 0.5, xmin=0.02, xmax=0.98, color="#e5e5e5", linewidth=0.5)

    # Determine domain index (0..4) and sign
    if c_code.startswith("H"):
        dom_idx = 0
        is_pos = (c_code != "H11")
    elif c_code.startswith("E"):
        dom_idx = 1
        is_pos = True
    elif c_code.startswith("S"):
        dom_idx = 2
        is_pos = True
    elif c_code.startswith("A"):
        dom_idx = 3
        is_pos = False
    else:
        dom_idx = 4
        is_pos = False

    # Plot grid dots (filled colored dot in active domain, faint gray dot in others)
    for d_i in range(5):
        if d_i == dom_idx:
            dot_col = "#cb181d" if is_pos else "#2171b5"
            ax1_b.scatter(d_i + 1.4, i, s=48, color=dot_col, edgecolors="#111111", linewidth=0.5, zorder=3)
        else:
            ax1_b.scatter(d_i + 1.4, i, s=14, color="#d9d9d9", zorder=2)

    # Horizontal mini-bar for Entropy weight %
    w_pct = w_ent[i] * 100
    bar_len = (w_pct / (np.max(w_ent) * 100)) * 1.15
    ax1_b.barh(i, bar_len, left=5.45, height=0.55, color=domain_cols[dom_idx], alpha=0.85)
    ax1_b.text(5.48 + bar_len, i, f"{w_pct:.1f}%", va="center", ha="left", fontsize=6.0, color="#222222")

# --- Panel C: 4-Step Methodological Workflow Boxes ---
ax1_c.set_xlim(0, 10)
ax1_c.set_ylim(0, 10)
ax1_c.axis("off")
ax1_c.set_title("C   Four-determinant IPCC AR6 agricultural risk assessment steps", fontsize=11, fontweight="bold", loc="left", pad=6)

step_boxes = [
    (0.2, 5.4, 4.5, 3.8, "#fff5f0", "#cb181d", "Step 1: Standardization & Weighting",
     "• Vector normalization (33 districts × 40 vars)\n• Shannon Entropy (wj) & CRITIC weights\n• Orientation: Risk (+) vs. Buffering (−)"),
    (5.2, 5.4, 4.6, 3.8, "#f7fbff", "#2171b5", "Step 2: Multi-Pillar TOPSIS & VIKOR",
     "• Sub-indices: HI, EI, VI, RI & Composite ARI\n• Cross-model check: VIKOR (ρ = +0.943)\n• 1,000-run Monte Carlo (±15% weights)"),
    (0.2, 0.6, 4.5, 3.8, "#f7fcf5", "#238b45", "Step 3: Empirical & Spatial Validation",
     "• 21-yr crop volatility & PMFBY/WBCIS claims\n• AR5 (3-blade) vs. AR6 (4-blade) ablation\n• Univariate & Bivariate LISA (ARI × RI)"),
    (5.2, 0.6, 4.6, 3.8, "#fcfbfd", "#6a51a3", "Step 4: CMIP6 2050 Policy Counterfactuals",
     "• BCC-CSM2-MR SSP2-4.5 & SSP5-8.5 (2041–60)\n• Static policy vs. closing response deficits\n• Archetype-specific adaptation governance")
]

for bx, by, bw, bh, bg, ec, hdr, body in step_boxes:
    rect = patches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.15", facecolor=bg, edgecolor=ec, linewidth=1.3)
    ax1_c.add_patch(rect)
    ax1_c.text(bx + 0.2, by + bh - 0.55, hdr, fontsize=8.8, fontweight="bold", color=ec, va="top")
    ax1_c.text(bx + 0.2, by + bh - 1.35, body, fontsize=7.6, color="#222222", va="top", linespacing=1.35)

plt.savefig("Figure_1_OneEarth_Framework.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Figure_1_OneEarth_Framework.png")

# ==============================================================================
# FIGURE 3 (REVISED ONE EARTH SIGNATURE): CIRCULAR NETWORK + EFFECT FOREST PLOT
# (Inspired by Fig. 3 & Fig. 4 of S259033222600182X)
# ==============================================================================
fig = plt.figure(figsize=(15.5, 7.2), dpi=300, facecolor="white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

ax_circ = fig.add_subplot(gs[0, 0])
ax_forest = fig.add_subplot(gs[0, 1])

# --- Panel A: Circular Bipartite Correlation Network (40 Indicators -> 5 AR6 Indices) ---
ax_circ.set_xlim(-1.32, 1.32)
ax_circ.set_ylim(-1.32, 1.32)
ax_circ.set_aspect("equal")
ax_circ.axis("off")
ax_circ.set_title("A   Bipartite correlation network linking 40 indicators to IPCC AR6 indices", fontsize=11, fontweight="bold", loc="left", pad=8)

# Outer circle positions for 40 indicators (top arc: angles 15° to 165° and 195° to 345° split cleanly)
# Top semicircular arc: 40 indicators from 172° down to 8°
angles_ind = np.linspace(np.deg2rad(174), np.deg2rad(6), 40)
r_outer = 1.02

# Bottom semicircular arc: 5 Indices (HI, EI, VI, RI, ARI) from 205° to 335°
index_names = ["Hazard (HI)", "Exposure (EI)", "Vulnerability (VI)", "Response (RI)", "Composite ARI"]
index_cols = ["#d7301f", "#fc8d59", "#756bb1", "#238b45", "#99000d"]
angles_idx = np.linspace(np.deg2rad(205), np.deg2rad(335), 5)
r_inner = 0.96

idx_matrix = map_df[["HI", "EI", "VI", "RI", "ARI"]].astype(float).values

# Draw curved Bezier chords for statistically significant correlations (|rho| >= 0.344, p < 0.05)
for j in range(40):
    x1, y1 = r_outer * np.cos(angles_ind[j]), r_outer * np.sin(angles_ind[j])
    for k in range(5):
        rho, p_v = stats.spearmanr(X[:, j], idx_matrix[:, k])
        if p_v < 0.05:
            x2, y2 = r_inner * np.cos(angles_idx[k]), r_inner * np.sin(angles_idx[k])
            chord_col = "#cb181d" if rho > 0 else "#2171b5"
            lw = 0.6 + (abs(rho) * 2.6)
            alpha_v = min(0.75, 0.25 + abs(rho) * 0.65)
            verts = [(x1, y1), (0.0, 0.0), (x2, y2)]
            codes_p = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
            path = Path(verts, codes_p)
            patch = patches.PathPatch(path, facecolor="none", edgecolor=chord_col, lw=lw, alpha=alpha_v, zorder=1)
            ax_circ.add_patch(patch)

# Plot outer 40 indicator nodes & radial labels
for j in range(40):
    ang = angles_ind[j]
    x1, y1 = r_outer * np.cos(ang), r_outer * np.sin(ang)
    c_code = codes[j]
    n_col = "#d7301f" if c_code.startswith("H") else ("#fc8d59" if c_code.startswith("E") else ("#756bb1" if c_code.startswith("S") else ("#3182bd" if c_code.startswith("A") else "#238b45")))
    ax_circ.scatter(x1, y1, s=38, color=n_col, edgecolors="black", linewidth=0.5, zorder=4)
    rot_deg = np.rad2deg(ang)
    ax_circ.text(1.07 * np.cos(ang), 1.07 * np.sin(ang), c_code, fontsize=6.8, fontweight="bold",
                 rotation=rot_deg if rot_deg <= 90 else rot_deg - 180,
                 ha="left" if rot_deg <= 90 else "right", va="center", color="#111111")

# Plot bottom 5 index nodes
for k in range(5):
    ang = angles_idx[k]
    x2, y2 = r_inner * np.cos(ang), r_inner * np.sin(ang)
    ax_circ.scatter(x2, y2, s=130, color=index_cols[k], edgecolors="black", linewidth=1.0, zorder=5)
    ax_circ.text(1.08 * np.cos(ang), 1.08 * np.sin(ang) - 0.04, index_names[k], fontsize=8.8, fontweight="bold",
                 ha="center", va="top", color=index_cols[k])

# Chord legend
ax_circ.plot([-1.25, -1.08], [-1.18, -1.18], color="#cb181d", lw=2.2)
ax_circ.text(-1.04, -1.18, "Positive link (ρ > 0, p < 0.05)", fontsize=7.8, va="center")
ax_circ.plot([-1.25, -1.08], [-1.27, -1.27], color="#2171b5", lw=2.2)
ax_circ.text(-1.04, -1.27, "Negative link (ρ < 0, p < 0.05)", fontsize=7.8, va="center")

# --- Panel B: Standardized Effect-Size Forest Plot (Predicting Realized Crop Instability) ---
# Standardize predictors to compute standardized regression slopes (beta +/- SE)
y_std = (val_df["Prod_Detrended_CV"] - val_df["Prod_Detrended_CV"].mean()) / val_df["Prod_Detrended_CV"].std()
predictors = ["HI", "EI", "VI", "RI", "ARI_AR6_4Blade", "ARI_AR5_3Blade"]
pred_labels = [
    "Hazard Index (HI)",
    "Exposure Index (EI)",
    "Vulnerability Index (VI)",
    "Institutional Response (RI)",
    "Four-Blade AR6 Risk (ARI)",
    "Three-Blade AR5 Risk (Unbuffered)"
]
pred_colors = ["#d7301f", "#fc8d59", "#756bb1", "#238b45", "#bd0026", "#54278f"]

betas, ses, pvals = [], [], []
for p_col in predictors:
    x_s = (val_df[p_col] - val_df[p_col].mean()) / val_df[p_col].std()
    mod = sm.OLS(y_std, sm.add_constant(x_s)).fit()
    betas.append(mod.params.iloc[1])
    ses.append(mod.bse.iloc[1])
    pvals.append(mod.pvalues.iloc[1])

y_f = np.arange(len(predictors))[::-1]
ax_forest.axvline(0, color="#333333", linestyle="--", linewidth=1.1, zorder=1)

for idx_f in range(len(predictors)):
    b_val, se_val, pv = betas[idx_f], ses[idx_f], pvals[idx_f]
    col_f = pred_colors[idx_f]
    is_sig = pv < 0.05
    ax_forest.errorbar(b_val, y_f[idx_f], xerr=1.96 * se_val, fmt="o" if is_sig else "o",
                       color=col_f, ecolor=col_f, elinewidth=2.2, capsize=4, markersize=8,
                       markerfacecolor=col_f if is_sig else "white", markeredgewidth=1.5, zorder=4)
    sig_txt = f"β = {b_val:+.2f} (p = {pv:.3f}) *" if is_sig else f"β = {b_val:+.2f} (ns)"
    ax_forest.text(b_val, y_f[idx_f] + 0.22, sig_txt, ha="center", va="bottom", fontsize=8.3,
                   fontweight="bold" if is_sig else "normal", color="#111111")

ax_forest.set_yticks(y_f)
ax_forest.set_yticklabels(pred_labels, fontsize=9.5, fontweight="bold")
ax_forest.set_xlim(-0.55, 0.95)
ax_forest.set_xlabel("Standardized Effect Size on 21-Yr Production Volatility (β ± 95% CI)", fontsize=10, fontweight="bold")
ax_forest.set_title("B   Standardized effect sizes of AR6 determinants on realized crop volatility", fontsize=11, fontweight="bold", loc="left", pad=8)
ax_forest.grid(True, axis="x", linestyle=":", alpha=0.5)

# Note box
ax_forest.text(0.97, 0.05, "Filled circles: p < 0.05 (Significant)\nOpen circles: p ≥ 0.05 (Non-significant)",
               transform=ax_forest.transAxes, ha="right", va="bottom", fontsize=8.0,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#888888"))

plt.savefig("Figure_4B_Circular_Network_and_Effect_Forest.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Figure_4B_Circular_Network_and_Effect_Forest.png")

# ==============================================================================
# FIGURE S1 (ONE EARTH SIGNATURE): SIZED-CIRCLE CORRELATION MATRIX
# (Exact style of Supplemental Page 17 in S259033222600182X)
# ==============================================================================
rho_mat, _ = stats.spearmanr(X, axis=0)
fig, ax = plt.subplots(figsize=(11.5, 10.2), dpi=300, facecolor="white")

# Draw crisp white grid cells
ax.set_xlim(-0.5, 39.5)
ax.set_ylim(-0.5, 39.5)
ax.invert_yaxis()
ax.set_aspect("equal")

for i in range(40):
    ax.axhline(i - 0.5, color="#e0e0e0", linewidth=0.4, zorder=1)
    ax.axvline(i - 0.5, color="#e0e0e0", linewidth=0.4, zorder=1)

# Plot sized & colored circles proportional to |rho|
cmap = plt.get_cmap("RdBu")
norm = plt.Normalize(vmin=-1, vmax=1)

xs, ys, sizes, cols = [], [], [], []
for i in range(40):
    for j in range(40):
        val = rho_mat[i, j]
        xs.append(j)
        ys.append(i)
        sizes.append(12 + (abs(val) ** 1.35) * 145)
        cols.append(cmap(norm(val)))

ax.scatter(xs, ys, s=sizes, c=cols, edgecolors="#444444", linewidths=0.25, zorder=3)

# Domain divider lines
for b in [13.5, 20.5, 30.5, 34.5]:
    ax.axhline(b, color="#111111", linewidth=1.1, zorder=4)
    ax.axvline(b, color="#111111", linewidth=1.1, zorder=4)

ax.set_xticks(np.arange(40))
ax.set_yticks(np.arange(40))
ax.set_xticklabels(codes, rotation=90, fontsize=8, fontweight="bold")
ax.set_yticklabels(codes, fontsize=8, fontweight="bold")
ax.xaxis.tick_top()

sm_cbar = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm_cbar.set_array([])
cbar = plt.colorbar(sm_cbar, ax=ax, fraction=0.042, pad=0.03)
cbar.set_label("Spearman Rank Correlation (ρ) — Circle Size & Color Scaled by |ρ|", fontsize=9.5, fontweight="bold")

ax.set_title("Figure S1. Sized-Circle Inter-Indicator Correlation Matrix Across 40 IPCC AR6 Indicators",
             fontsize=11.5, fontweight="bold", pad=28)
plt.tight_layout()
plt.savefig("Figure_S1_Sized_Circle_Heatmap.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Figure_S1_Sized_Circle_Heatmap.png")
