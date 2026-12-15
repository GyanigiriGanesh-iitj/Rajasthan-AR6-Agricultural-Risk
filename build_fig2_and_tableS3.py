import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects

plt.rcParams["font.family"] = "Times New Roman"

# 1. LOAD SHAPEFILE & MASTER WORKBOOK
gdf = gpd.read_file("Rajasthan_Risk_Joined.shp").to_crs("EPSG:4326")
wb_path = "Master_Risk_Workbook.xlsx"
map_df = pd.read_excel(wb_path, sheet_name="Map export").iloc[:33].copy()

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

cols_to_keep = ["District_Clean", "ARI", "ARI_Rank", "Risk_Level", "HI", "H_Rank", "H_Level",
                "EI", "E_Rank", "E_Level", "VI", "V_Rank", "V_Level", "RI", "R_Rank", "R_Level",
                "VIKOR_Rank", "CRITIC_TOPSIS_Rank"]
available_cols = [c for c in cols_to_keep if c in map_df.columns]
gdf_merged = gdf[["District_Clean", "geometry"]].merge(map_df[available_cols], on="District_Clean", how="left")

# 2. SAVE TABLE S3
table_s3 = map_df[available_cols].copy().rename(columns={"District_Clean": "District"})
table_s3 = table_s3.sort_values("ARI_Rank").reset_index(drop=True)
table_s3.to_excel("Table_S3_District_Rankings.xlsx", index=False)
print("Saved Table_S3_District_Rankings.xlsx")

# Helper for true 1D Fisher-Jenks Natural Breaks (zero NaNs guaranteed)
def jenks_breaks(vals, k=5):
    vals = np.sort(np.asarray(vals, dtype=float))
    n = len(vals)
    mat1 = np.zeros((n + 1, k + 1), dtype=int)
    mat2 = np.full((n + 1, k + 1), np.inf)
    for i in range(1, k + 1):
        mat1[1, i] = 1
        mat2[1, i] = 0.0
    for l in range(2, n + 1):
        s1 = s2 = w = 0.0
        for m in range(1, l + 1):
            i3 = l - m + 1
            val = vals[i3 - 1]
            s2 += val * val
            s1 += val
            w += 1.0
            v = s2 - (s1 * s1) / w
            i4 = i3 - 1
            if i4 != 0:
                for j in range(2, k + 1):
                    if mat2[l, j] >= (v + mat2[i4, j - 1]):
                        mat1[l, j] = i3
                        mat2[l, j] = v + mat2[i4, j - 1]
        mat1[l, 1] = 1
        mat2[l, 1] = v
    breaks = np.zeros(k + 1)
    breaks[k] = vals[-1]
    breaks[0] = vals[0]
    kclass = k
    idx = n
    while kclass > 1:
        id_val = mat1[idx, kclass] - 1
        breaks[kclass - 1] = vals[id_val]
        idx = mat1[idx, kclass] - 1
        kclass -= 1
    return breaks

# 3. BUILD HUMANIZED CARTOGRAPHIC ATLAS (FIGURE 2A-E)
fig = plt.figure(figsize=(16, 10.5), dpi=300, facecolor="white")
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1, 1], wspace=0.10, hspace=0.16)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])
ax_e = fig.add_subplot(gs[:, 2])

panels = [
    (ax_a, "HI", "A. Agricultural Hazard Index (HI)",
     ["#fee0d2", "#fc9272", "#fb6a4a", "#de2d26", "#a50f15"], False),
    (ax_b, "EI", "B. Agricultural Exposure Index (EI)",
     ["#fee6ce", "#fdd0a2", "#fdae6b", "#e6550d", "#a63603"], False),
    (ax_c, "VI", "C. Agricultural Vulnerability Index (VI)",
     ["#efedf5", "#bcbddc", "#9e9ac8", "#756bb1", "#54278f"], False),
    (ax_d, "RI", "D. Institutional Response Index (RI)",
     ["#e5f5f9", "#99d8c9", "#66c2a4", "#2ca25f", "#006d2c"], False),
    (ax_e, "ARI", "E. Composite Agricultural Risk Index (ARI)",
     ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"], True)
]

tier_names = ["Very Low", "Low", "Moderate", "High", "Very High"]
minx, miny, maxx, maxy = gdf_merged.total_bounds

for ax, col, title, colors, is_focal in panels:
    ax.set_facecolor("#f4f5f7")  # Soft neutral cartographic background
    vals = gdf_merged[col].astype(float).values
    bins = jenks_breaks(vals, k=5)

    # Safe digitize assignment (0..4)
    cats = np.digitize(vals, bins[1:-1], right=True)
    gdf_merged["cat"] = cats

    # Subtle state boundary shadow for cartographic depth
    gdf_merged.dissolve().translate(xoff=0.05, yoff=-0.05).plot(ax=ax, color="#cccccc", alpha=0.6, zorder=1)

    for idx_c, hex_col in enumerate(colors):
        subset = gdf_merged[gdf_merged["cat"] == idx_c]
        if not subset.empty:
            subset.plot(ax=ax, color=hex_col, edgecolor="#2b2b2b",
                        linewidth=0.55 if is_focal else 0.40, zorder=2)

    # District labels with crisp white halo
    for _, row in gdf_merged.iterrows():
        pt = row["geometry"].representative_point()
        lbl = row["District_Clean"]
        if lbl == "Sri Ganganagar":
            lbl = "Ganganagar"
        elif lbl == "Sawai Madhopur":
            lbl = "S. Madhopur"
        fsize = 6.8 if is_focal else 4.7
        txt = ax.text(pt.x, pt.y, lbl, fontsize=fsize, ha="center", va="center",
                      color="#111111", fontweight="bold" if is_focal else "normal", zorder=4)
        txt.set_path_effects([patheffects.withStroke(linewidth=1.6 if is_focal else 1.1, foreground="white")])

    # Legend box
    legend_handles = [
        patches.Patch(facecolor=colors[i], edgecolor="#333333", linewidth=0.5,
                      label=f"{tier_names[i]} ({bins[i]:.3f}–{bins[i+1]:.3f})")
        for i in range(5)
    ]
    leg = ax.legend(handles=legend_handles, loc="lower right", fontsize=6.6 if is_focal else 5.0,
                    frameon=True, facecolor="white", edgecolor="#555555", framealpha=0.95,
                    title="Natural Breaks (Jenks)", title_fontsize=7.0 if is_focal else 5.3)
    leg.get_title().set_fontweight("bold")

    ax.set_xlim(minx - 0.35, maxx + 0.35)
    ax.set_ylim(miny - 0.35, maxy + 0.35)
    ax.set_title(title, fontsize=11.5 if is_focal else 9.8, fontweight="bold", loc="left", pad=6)

    # Clean lat/lon ticks on outer edges only
    if is_focal:
        ax.set_xticks([70, 73, 76])
        ax.set_xticklabels(["70°E", "73°E", "76°E"], fontsize=8)
        ax.set_yticks([24, 27, 30])
        ax.set_yticklabels(["24°N", "27°N", "30°N"], fontsize=8)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#999999", alpha=0.5, zorder=0)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(0.8)

# Compass Rose & Scale Bar on Focal Panel E
ax_e.annotate("N", xy=(0.93, 0.94), xytext=(0.93, 0.86),
              arrowprops=dict(facecolor="#111111", width=2.5, headwidth=8),
              ha="center", va="center", fontsize=11, fontweight="bold", xycoords="axes fraction", zorder=5)

ax_e.plot([69.8, 71.6], [23.35, 23.35], color="#111111", linewidth=2.2, zorder=5)
ax_e.text(70.7, 23.12, "0        100        200 km", ha="center", va="top", fontsize=7.5, fontweight="bold", zorder=5)

plt.savefig("Figure_2_AR6_Spatial_Atlas.png", dpi=300, bbox_inches="tight")
plt.close()
print("SUCCESS! Saved Figure_2_AR6_Spatial_Atlas.png (300 DPI)")
