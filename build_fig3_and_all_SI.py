import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
from scipy import stats
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local, Moran_BV, Moran_Local_BV

plt.rcParams["font.family"] = "Times New Roman"

# 1. LOAD ALL WORKBOOKS & SHAPEFILE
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

# Merge fresh attributes onto GeoDataFrame
keep_cols = ["District_Clean", "ARI", "ARI_Rank", "Risk_Level", "HI", "H_Rank", "H_Level",
             "EI", "E_Rank", "E_Level", "VI", "V_Rank", "V_Level", "RI", "R_Rank", "R_Level",
             "VIKOR_Rank", "CRITIC_TOPSIS_Rank"]
avail_cols = [c for c in keep_cols if c in map_df.columns]
gdf_m = gdf[["District_Clean", "geometry"]].merge(map_df[avail_cols], on="District_Clean", how="left")
gdf_m = gdf_m.merge(cmip_df[["District", "Tmax_Shift_C_2050", "Tmin_Shift_C_2050", "Prec_Shift_Pct_2050"]],
                    left_on="District_Clean", right_on="District", how="left")

# 2. COMPUTE EXACT UNIVARIATE & BIVARIATE MORAN'S I + LISA (QUEEN CONTIGUITY, 999 PERMUTATIONS)
np.random.seed(42)
w = Queen.from_dataframe(gdf_m, use_index=False)
w.transform = "r"

y_ari = gdf_m["ARI"].astype(float).values
y_ri = gdf_m["RI"].astype(float).values

moran_univ = Moran(y_ari, w, permutations=999)
lisa_univ = Moran_Local(y_ari, w, permutations=999)

moran_biv = Moran_BV(y_ari, y_ri, w, permutations=999)
lisa_biv = Moran_Local_BV(y_ari, y_ri, w, permutations=999)

print(f"Global Univariate Moran's I (ARI): I = {moran_univ.I:.4f}, Z = {moran_univ.z_sim:.3f}, p = {moran_univ.p_sim:.4f}")
print(f"Global Bivariate Moran's I (ARI x RI): I = {moran_biv.I:.4f}, Z = {moran_biv.z_sim:.3f}, p = {moran_biv.p_sim:.4f}")

# LISA quadrant codes: 1=HH, 2=LH, 3=LL, 4=HL
def classify_lisa(q_arr, p_arr, alpha=0.05):
    labels = []
    for q, p in zip(q_arr, p_arr):
        if p > alpha:
            labels.append("Not Significant")
        elif q == 1:
            labels.append("High-High (HH)")
        elif q == 2:
            labels.append("Low-High (LH)")
        elif q == 3:
            labels.append("Low-Low (LL)")
        else:
            labels.append("High-Low (HL)")
    return labels

gdf_m["LISA_Univ"] = classify_lisa(lisa_univ.q, lisa_univ.p_sim, alpha=0.05)
gdf_m["LISA_Univ_p"] = lisa_univ.p_sim
gdf_m["LISA_Biv"] = classify_lisa(lisa_biv.q, lisa_biv.p_sim, alpha=0.05)

# 3. BUILD FIGURE 3A-D (2x2 SPATIAL CLUSTERING & QUADRANT DIAGNOSTICS)
fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.5), dpi=300, facecolor="white")
plt.subplots_adjust(wspace=0.16, hspace=0.22)
minx, miny, maxx, maxy = gdf_m.total_bounds

lisa_palette = {
    "High-High (HH)": "#cb181d",
    "High-Low (HL)": "#fcae91",
    "Low-High (LH)": "#bdd7e7",
    "Low-Low (LL)": "#2171b5",
    "Not Significant": "#e5e7eb"
}

def plot_lisa_panel(ax, col_name, title, legend_labels_map, moran_txt):
    ax.set_facecolor("#f4f5f7")
    gdf_m.dissolve().translate(xoff=0.05, yoff=-0.05).plot(ax=ax, color="#cccccc", alpha=0.6, zorder=1)
    for cat, hex_col in lisa_palette.items():
        sub = gdf_m[gdf_m[col_name] == cat]
        if not sub.empty:
            sub.plot(ax=ax, color=hex_col, edgecolor="#2b2b2b", linewidth=0.45, zorder=2)

    for _, row in gdf_m.iterrows():
        pt = row["geometry"].representative_point()
        lbl = "Ganganagar" if row["District_Clean"] == "Sri Ganganagar" else ("S. Madhopur" if row["District_Clean"] == "Sawai Madhopur" else row["District_Clean"])
        is_sig = row[col_name] != "Not Significant"
        txt = ax.text(pt.x, pt.y, lbl, fontsize=5.3 if is_sig else 4.6, ha="center", va="center",
                      color="#111111", fontweight="bold" if is_sig else "normal", zorder=4)
        txt.set_path_effects([patheffects.withStroke(linewidth=1.2, foreground="white")])

    handles = [patches.Patch(facecolor=lisa_palette[k], edgecolor="#333333", linewidth=0.5, label=v)
               for k, v in legend_labels_map.items()]
    leg = ax.legend(handles=handles, loc="lower right", fontsize=6.5, frameon=True, facecolor="white",
                    edgecolor="#555555", framealpha=0.95, title="LISA Clusters (p < 0.05)", title_fontsize=7.0)
    leg.get_title().set_fontweight("bold")

    ax.text(0.03, 0.96, moran_txt, transform=ax.transAxes, fontsize=7.8, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#666666", alpha=0.92))
    ax.set_xlim(minx - 0.35, maxx + 0.35)
    ax.set_ylim(miny - 0.35, maxy + 0.35)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])

# Panel A: Univariate LISA
univ_labels = {
    "High-High (HH)": "High-High (HH) Risk Hotspot",
    "High-Low (HL)": "High-Low (HL) Outlier",
    "Low-High (LH)": "Low-High (LH) Outlier",
    "Low-Low (LL)": "Low-Low (LL) Risk Coldspot",
    "Not Significant": "Not Significant (p > 0.05)"
}
plot_lisa_panel(axes[0, 0], "LISA_Univ", "A. Univariate LISA Spatial Clusters of Composite Risk (ARI)",
                univ_labels, f"Global Moran's I = {moran_univ.I:.3f} (p = {moran_univ.p_sim:.3f})")

# Panel B: Bivariate LISA (ARI x RI)
biv_labels = {
    "High-High (HH)": "High-High (HH): High Risk / High Response",
    "High-Low (HL)": "High-Low (HL): Adaptation Deficit Hotspot",
    "Low-High (LH)": "Low-High (LH): Buffered Low-Risk Outlier",
    "Low-Low (LL)": "Low-Low (LL): Low Risk / Low Response",
    "Not Significant": "Not Significant (p > 0.05)"
}
plot_lisa_panel(axes[0, 1], "LISA_Biv", "B. Bivariate LISA Clusters: Risk (ARI) vs. Institutional Response (RI)",
                biv_labels, f"Bivariate Moran's I = {moran_biv.I:.3f} (p = {moran_biv.p_sim:.3f})")

# Panel C: Quadrant Matrix (HI vs. VI)
ax_c = axes[1, 0]
hi_vals = map_df["HI"].astype(float).values
vi_vals = map_df["VI"].astype(float).values
hi_med, vi_med = np.median(hi_vals), np.median(vi_vals)

ax_c.axvspan(hi_med, 0.56, ymin=(vi_med - 0.14) / (0.68 - 0.14), ymax=1.0, color="#fee0d2", alpha=0.35)
ax_c.axvspan(0.08, hi_med, ymin=(vi_med - 0.14) / (0.68 - 0.14), ymax=1.0, color="#efedf5", alpha=0.45)
ax_c.axvspan(hi_med, 0.56, ymin=0.0, ymax=(vi_med - 0.14) / (0.68 - 0.14), color="#fee6ce", alpha=0.35)
ax_c.axvspan(0.08, hi_med, ymin=0.0, ymax=(vi_med - 0.14) / (0.68 - 0.14), color="#e5f5e0", alpha=0.40)

ax_c.axvline(hi_med, color="#222222", linestyle="--", linewidth=1.1)
ax_c.axhline(vi_med, color="#222222", linestyle="--", linewidth=1.1)
ax_c.scatter(hi_vals, vi_vals, color="#08519c", s=48, edgecolors="black", linewidth=0.6, zorder=4)

for _, r in map_df.iterrows():
    ax_c.annotate(r["District_Clean"], (r["HI"], r["VI"]), fontsize=6.5, xytext=(3, 2.5), textcoords="offset points")

ax_c.text(0.545, 0.655, "Q1: Multi-Stress Hotspots\n(High HI + High VI)", fontsize=7.5, fontweight="bold", ha="right", color="#99000d")
ax_c.text(0.092, 0.655, "Q3: Vulnerability-Driven Risk\n(Low HI + High VI)", fontsize=7.5, fontweight="bold", ha="left", color="#54278f")
ax_c.text(0.545, 0.155, "Q2: Hazard-Driven Risk\n(High HI + Low VI)", fontsize=7.5, fontweight="bold", ha="right", color="#a63603")
ax_c.text(0.092, 0.155, "Q4: Resilient Zones\n(Low HI + Low VI)", fontsize=7.5, fontweight="bold", ha="left", color="#006d2c")

ax_c.set_xlim(0.08, 0.56)
ax_c.set_ylim(0.14, 0.68)
ax_c.set_xlabel("Agricultural Hazard Index (HI)", fontsize=10, fontweight="bold")
ax_c.set_ylabel("Agricultural Vulnerability Index (VI)", fontsize=10, fontweight="bold")
ax_c.set_title("C. District Risk Typology Matrix (Hazard vs. Vulnerability)", fontsize=11, fontweight="bold", loc="left", pad=6)
ax_c.grid(True, linestyle=":", alpha=0.45)

# Panel D: Policy Response Gap Matrix (ARI vs. RI)
ax_d = axes[1, 1]
ari_vals = map_df["ARI"].astype(float).values
ri_vals = map_df["RI"].astype(float).values
ari_med, ri_med = np.median(ari_vals), np.median(ri_vals)

ax_d.axvspan(ari_med, 0.56, ymin=0.0, ymax=(ri_med - 0.04) / (0.60 - 0.04), color="#fee0d2", alpha=0.45)
ax_d.axvline(ari_med, color="#222222", linestyle="--", linewidth=1.1)
ax_d.axhline(ri_med, color="#222222", linestyle="--", linewidth=1.1)
ax_d.scatter(ari_vals, ri_vals, color="#238b45", s=48, edgecolors="black", linewidth=0.6, zorder=4)

sl, ic, rv, pv, _ = stats.linregress(ari_vals, ri_vals)
xl = np.linspace(0.28, 0.55, 100)
ax_d.plot(xl, sl * xl + ic, color="#b30000", linestyle="-.", linewidth=1.2, label=f"Adaptation Gradient (r = {rv:+.2f})")

for _, r in map_df.iterrows():
    ax_d.annotate(r["District_Clean"], (r["ARI"], r["RI"]), fontsize=6.5, xytext=(3, 2.5), textcoords="offset points")

ax_d.text(0.55, 0.055, "CRITICAL ADAPTATION DEFICIT\n(High Risk + Low Institutional Response)", fontsize=7.5, fontweight="bold", ha="right", color="#99000d")
ax_d.text(0.55, 0.565, "Actively Supported High-Risk", fontsize=7.5, fontweight="bold", ha="right", color="#006d2c")
ax_d.text(0.285, 0.565, "High Institutional Buffer", fontsize=7.5, fontweight="bold", ha="left", color="#08519c")

ax_d.set_xlim(0.275, 0.56)
ax_d.set_ylim(0.04, 0.60)
ax_d.set_xlabel("Composite Agricultural Risk Index (ARI)", fontsize=10, fontweight="bold")
ax_d.set_ylabel("Institutional Response Index (RI)", fontsize=10, fontweight="bold")
ax_d.set_title("D. Institutional Response Gap Matrix (Risk vs. Policy Support)", fontsize=11, fontweight="bold", loc="left", pad=6)
ax_d.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white")
ax_d.grid(True, linestyle=":", alpha=0.45)

plt.savefig("Figure_3_Spatial_Clustering_and_Quadrants.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Figure_3_Spatial_Clustering_and_Quadrants.png (300 DPI)")

# 4. BUILD FIGURE S2 (LISA SIGNIFICANCE MAP + MORAN SCATTERPLOT)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300, facecolor="white")

# Left: LISA Significance Map
ax1.set_facecolor("#f4f5f7")
p_cats = pd.cut(gdf_m["LISA_Univ_p"], bins=[0, 0.01, 0.05, 1.0], labels=["p < 0.01 (99% Conf.)", "p < 0.05 (95% Conf.)", "Not Significant (p > 0.05)"])
p_cols = {"p < 0.01 (99% Conf.)": "#005a32", "p < 0.05 (95% Conf.)": "#41ab5d", "Not Significant (p > 0.05)": "#e5e7eb"}
for k, c in p_cols.items():
    sub = gdf_m[p_cats == k]
    if not sub.empty:
        sub.plot(ax=ax1, color=c, edgecolor="#222222", linewidth=0.45)

for _, row in gdf_m.iterrows():
    pt = row["geometry"].representative_point()
    txt = ax1.text(pt.x, pt.y, row["District_Clean"], fontsize=4.8, ha="center", va="center")
    txt.set_path_effects([patheffects.withStroke(linewidth=1.1, foreground="white")])

p_handles = [patches.Patch(facecolor=v, edgecolor="#333333", label=k) for k, v in p_cols.items()]
ax1.legend(handles=p_handles, loc="lower right", fontsize=7.5, frameon=True, facecolor="white", title="Permutation Significance")
ax1.set_title("A. Univariate LISA Significance Map (999 Permutations)", fontsize=11, fontweight="bold", loc="left")
ax1.set_xticks([]); ax1.set_yticks([])

# Right: Moran Scatterplot
z_ari = (y_ari - np.mean(y_ari)) / np.std(y_ari)
wz_ari = w.sparse.dot(z_ari)
ax2.axhline(0, color="#444444", linestyle="--", linewidth=0.9)
ax2.axvline(0, color="#444444", linestyle="--", linewidth=0.9)
ax2.scatter(z_ari, wz_ari, color="#cb181d", s=50, edgecolors="black", linewidth=0.6)
x_m = np.linspace(z_ari.min() - 0.2, z_ari.max() + 0.2, 100)
ax2.plot(x_m, moran_univ.I * x_m, color="#08519c", linewidth=1.6, label=f"Moran's I = {moran_univ.I:.4f} (p = {moran_univ.p_sim:.4f})")

for i, d_lbl in enumerate(gdf_m["District_Clean"]):
    if abs(z_ari[i]) > 1.1 or abs(wz_ari[i]) > 0.9:
        ax2.annotate(d_lbl, (z_ari[i], wz_ari[i]), fontsize=7, xytext=(3, 3), textcoords="offset points")

ax2.set_xlabel("Standardized Agricultural Risk Index (z-ARI)", fontsize=10, fontweight="bold")
ax2.set_ylabel("Spatial Lag of Standardized ARI (Wz-ARI)", fontsize=10, fontweight="bold")
ax2.set_title("B. Global Moran's I Scatterplot (Queen Contiguity)", fontsize=11, fontweight="bold", loc="left")
ax2.legend(loc="upper left", fontsize=9, frameon=True)
ax2.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("Figure_S2_LISA_Significance_and_Moran.png", dpi=300)
plt.close()
print("Saved Figure_S2_LISA_Significance_and_Moran.png")

# 5. BUILD FIGURE S3 (CMIP6 2041-2060 CLIMATE ANOMALY MAPS)
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300, facecolor="white")
cmip_panels = [
    (axes[0], "Tmax_Shift_C_2050", "A. Projected Max Temp Shift (ΔTmax, °C)", "Reds"),
    (axes[1], "Tmin_Shift_C_2050", "B. Projected Min Temp Shift (ΔTmin, °C)", "YlOrBr"),
    (axes[2], "Prec_Shift_Pct_2050", "C. Projected Precipitation Shift (ΔPrecip, %)", "PuBuGn")
]
for ax, col, title, cmap_name in cmip_panels:
    ax.set_facecolor("#f4f5f7")
    gdf_m.plot(column=col, cmap=cmap_name, legend=True, ax=ax, edgecolor="#2b2b2b", linewidth=0.45,
               legend_kwds={"shrink": 0.65, "label": title.split("(")[1].replace(")", "")})
    for _, row in gdf_m.iterrows():
        pt = row["geometry"].representative_point()
        txt = ax.text(pt.x, pt.y, row["District_Clean"], fontsize=4.5, ha="center", va="center")
        txt.set_path_effects([patheffects.withStroke(linewidth=1.0, foreground="white")])
    ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("Figure S3. Mid-Century (2041–2060) CMIP6 (BCC-CSM2-MR, SSP5-8.5) Climate Anomaly Projections Across Rajasthan",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("Figure_S3_CMIP6_Climate_Anomalies.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Figure_S3_CMIP6_Climate_Anomalies.png")

# 6. CONSOLIDATE ALL 6 SUPPLEMENTAL TABLES INTO ONE MASTER EXCEL FILE
ajmer_r, ajmer_c = 6, 1
for r in range(15):
    for c in range(5):
        if str(master_raw.iloc[r, c]).strip().lower() == "ajmer":
            ajmer_r, ajmer_c = r, c
            break

codes = master_raw.iloc[ajmer_r - 4, ajmer_c + 1 : ajmer_c + 41].astype(str).str.strip().values
names = master_raw.iloc[ajmer_r - 3, ajmer_c + 1 : ajmer_c + 41].astype(str).str.strip().values
units = master_raw.iloc[ajmer_r - 2, ajmer_c + 1 : ajmer_c + 41].astype(str).str.strip().values
X = master_raw.iloc[ajmer_r : ajmer_r + 33, ajmer_c + 1 : ajmer_c + 41].apply(pd.to_numeric, errors="coerce").fillna(0).values

e_j = pd.to_numeric(ent_raw.iloc[70, 1:41], errors="coerce").values
d_j = pd.to_numeric(ent_raw.iloc[71, 1:41], errors="coerce").values
w_ent = pd.to_numeric(ent_raw.iloc[72, 1:41], errors="coerce").values
w_crit = pd.to_numeric(crit_raw.iloc[48, 1:41], errors="coerce").values

# Table S1
table_s1 = pd.DataFrame({
    "Code": codes, "Indicator_Name": names, "Unit": units,
    "Entropy_ej": np.round(e_j, 4), "Divergence_dj": np.round(d_j, 4),
    "Entropy_Weight_wj": np.round(w_ent, 4), "CRITIC_Weight_wj": np.round(w_crit, 4)
})

# Table S2
table_s2 = pd.DataFrame({
    "Code": codes, "Indicator_Name": names,
    "Mean": np.round(np.mean(X, axis=0), 3), "SD": np.round(np.std(X, axis=0, ddof=1), 3),
    "Median": np.round(np.median(X, axis=0), 3), "Min": np.round(np.min(X, axis=0), 3),
    "Max": np.round(np.max(X, axis=0), 3), "Skewness": np.round(stats.skew(X, axis=0), 3),
    "Kurtosis": np.round(stats.kurtosis(X, axis=0), 3)
})

# Table S3
table_s3 = map_df[avail_cols].copy().rename(columns={"District_Clean": "District"}).sort_values("ARI_Rank")

# Table S4 (Spearman Driver Correlations vs ARI)
ari_vec = map_df["ARI"].astype(float).values
s4_rows = []
for j in range(40):
    rho, p_val = stats.spearmanr(X[:, j], ari_vec)
    t_stat = rho * np.sqrt(31 / (1 - rho**2)) if abs(rho) < 1 else np.inf
    sig = "p < 0.01 (**)" if p_val < 0.01 else ("p < 0.05 (*)" if p_val < 0.05 else "ns")
    s4_rows.append({"Code": codes[j], "Indicator_Name": names[j], "Spearman_rho": round(rho, 4),
                    "t_statistic_df31": round(t_stat, 3), "Two_Tailed_p": round(p_val, 4), "Significance": sig})
table_s4 = pd.DataFrame(s4_rows)

# Table S5 (Empirical Validation + Monte Carlo)
table_s5 = val_df.merge(mc_df, on="District", how="left")

# Table S6 (CMIP6 2050 Scenarios)
table_s6 = cmip_df.copy()

with pd.ExcelWriter("Complete_Supplemental_Tables_S1_to_S6.xlsx") as writer:
    table_s1.to_excel(writer, sheet_name="Table_S1_Weights", index=False)
    table_s2.to_excel(writer, sheet_name="Table_S2_Summary_Stats", index=False)
    table_s3.to_excel(writer, sheet_name="Table_S3_District_Rankings", index=False)
    table_s4.to_excel(writer, sheet_name="Table_S4_Spearman_Drivers", index=False)
    table_s5.to_excel(writer, sheet_name="Table_S5_Validation_MC", index=False)
    table_s6.to_excel(writer, sheet_name="Table_S6_CMIP6_2050", index=False)

print("ALL DONE! Saved Complete_Supplemental_Tables_S1_to_S6.xlsx and all Figures.")
