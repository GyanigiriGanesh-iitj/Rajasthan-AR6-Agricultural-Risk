import os
import zipfile
import geopandas as gpd
import pandas as pd
import numpy as np
from rasterstats import zonal_stats

# 1. STANDARDIZE DISTRICT NAMES
name_map = {
    "Chittaurgarh": "Chittorgarh",
    "Dhaulpur": "Dholpur",
    "Ganganagar": "Sri Ganganagar",
    "Jalor": "Jalore",
    "Jhunjhunun": "Jhunjhunu"
}

def clean_dist(s):
    s = " ".join(str(s).strip().split()).title()
    return name_map.get(s, s)

# 2. LOAD RAJASTHAN 33-DISTRICT SHAPEFILE
shp_path = "Rajasthan_Risk_Joined.shp"
gdf = gpd.read_file(shp_path).to_crs("EPSG:4326")

# Find the column containing "Ajmer" in the shapefile
dist_col = None
for c in gdf.columns:
    if gdf[c].astype(str).str.contains("Ajmer", case=False, na=False).any():
        dist_col = c
        break
gdf["District"] = gdf[dist_col].apply(clean_dist)

# 3. EXTRACT HISTORICAL BASELINE RASTERS (bio_5 = Max Temp, bio_6 = Min Temp, bio_12 = Annual Precip)
hist_dir = "wc2.1_2.5m_bio_extracted"
if not os.path.exists(hist_dir):
    with zipfile.ZipFile("wc2.1_2.5m_bio.zip", "r") as z:
        z.extractall(hist_dir)

def get_zonal_mean(tif_path, band=1):
    zs = zonal_stats(gdf, tif_path, band=band, stats="mean", nodata=-9999)
    return np.array([x["mean"] if x["mean"] is not None else np.nan for x in zs], dtype=float)

bio5_hist = [os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.endswith("_bio_5.tif")][0]
bio6_hist = [os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.endswith("_bio_6.tif")][0]
bio12_hist = [os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.endswith("_bio_12.tif")][0]

tmax_hist = get_zonal_mean(bio5_hist, band=1)
tmin_hist = get_zonal_mean(bio6_hist, band=1)
prec_hist = get_zonal_mean(bio12_hist, band=1)

# 4. EXTRACT CMIP6 2041-2060 SSP2-4.5 & SSP5-8.5 (Band 5=Tmax, Band 6=Tmin, Band 12=Precip)
tif_245 = "wc2.1_2.5m_bioc_BCC-CSM2-MR_ssp245_2041-2060.tif"
tif_585 = "wc2.1_2.5m_bioc_BCC-CSM2-MR_ssp585_2041-2060.tif"

tmax_245, tmin_245, prec_245 = get_zonal_mean(tif_245, 5), get_zonal_mean(tif_245, 6), get_zonal_mean(tif_245, 12)
tmax_585, tmin_585, prec_585 = get_zonal_mean(tif_585, 5), get_zonal_mean(tif_585, 6), get_zonal_mean(tif_585, 12)

dtmax_245_pct = np.abs((tmax_245 - tmax_hist) / tmax_hist) * 100
dtmin_245_pct = np.abs((tmin_245 - tmin_hist) / tmin_hist) * 100
dprec_245_pct = np.abs((prec_245 - prec_hist) / prec_hist) * 100

dtmax_585_pct = np.abs((tmax_585 - tmax_hist) / tmax_hist) * 100
dtmin_585_pct = np.abs((tmin_585 - tmin_hist) / tmin_hist) * 100
dprec_585_pct = np.abs((prec_585 - prec_hist) / prec_hist) * 100

# 5. AUTO-LOCATE DISTRICTS & 40 INDICATORS IN MASTER WORKBOOK
wb_path = "Master_Risk_Workbook.xlsx"
raw_df = pd.read_excel(wb_path, sheet_name="Master sheet", header=None)

# Find row and column of "Ajmer"
ajmer_r, ajmer_c = None, None
for r in range(15):
    for c in range(5):
        if str(raw_df.iloc[r, c]).strip().lower() == "ajmer":
            ajmer_r, ajmer_c = r, c
            break
    if ajmer_r is not None:
        break

dist_names = raw_df.iloc[ajmer_r:ajmer_r+33, ajmer_c].apply(clean_dist).values
X_base = raw_df.iloc[ajmer_r:ajmer_r+33, ajmer_c+1:ajmer_c+41].apply(pd.to_numeric, errors="coerce").fillna(0).values

ent_raw = pd.read_excel(wb_path, sheet_name="Entropy weights", header=None)
w_ar6 = pd.to_numeric(ent_raw.iloc[72, 1:41], errors="coerce").fillna(0).values
w_ar6 = w_ar6 / np.sum(w_ar6)

# Align CMIP6 deltas to exact row order of Master sheet
cmip_df = pd.DataFrame({
    "District": gdf["District"],
    "dPrec_245": dprec_245_pct, "dTmin_245": dtmin_245_pct, "dTmax_245": dtmax_245_pct,
    "dPrec_585": dprec_585_pct, "dTmin_585": dtmin_585_pct, "dTmax_585": dtmax_585_pct,
    "Tmax_Shift_C_585": tmax_585 - tmax_hist,
    "Tmin_Shift_C_585": tmin_585 - tmin_hist,
    "Prec_Shift_Pct_585": ((prec_585 - prec_hist) / prec_hist) * 100
})
cmip_aligned = pd.DataFrame({"District": dist_names}).merge(cmip_df, on="District", how="left")

assert cmip_aligned["dPrec_245"].isna().sum() == 0, "District mismatch detected!"

# 6. SIMULATE 2050 RISK TRAJECTORIES
denom_base = np.sqrt(np.sum(X_base ** 2, axis=0))
R_base = X_base / denom_base
V_base = R_base * w_ar6
neg_idx = [11] + list(range(31, 40))

A_plus = np.max(V_base, axis=0)
A_minus = np.min(V_base, axis=0)
for idx in neg_idx:
    A_plus[idx] = np.min(V_base[:, idx])
    A_minus[idx] = np.max(V_base[:, idx])

def score_scenario(X_scen):
    R_s = X_scen / denom_base
    V_s = R_s * w_ar6
    S_p = np.sqrt(np.sum((V_s - A_plus) ** 2, axis=1))
    S_m = np.sqrt(np.sum((V_s - A_minus) ** 2, axis=1))
    return S_m / (S_p + S_m)

ari_hist = score_scenario(X_base)

# Scenario 1: SSP2-4.5 Static Response (Update H09=idx 8, H10=idx 9, H11=idx 10)
X_245_static = X_base.copy()
X_245_static[:, 8] += cmip_aligned["dPrec_245"].values
X_245_static[:, 9] += cmip_aligned["dTmin_245"].values
X_245_static[:, 10] += cmip_aligned["dTmax_245"].values
ari_245_static = score_scenario(X_245_static)

# Scenario 2: SSP5-8.5 Static Response (Worst-Case Warming + Frozen Policy)
X_585_static = X_base.copy()
X_585_static[:, 8] += cmip_aligned["dPrec_585"].values
X_585_static[:, 9] += cmip_aligned["dTmin_585"].values
X_585_static[:, 10] += cmip_aligned["dTmax_585"].values
ari_585_static = score_scenario(X_585_static)

# Scenario 3: SSP5-8.5 + Closing the Adaptation Deficit (Raise Response cols 35..39 below median to state median)
X_585_adapted = X_585_static.copy()
for col_i in range(35, 40):
    med_val = np.median(X_base[:, col_i])
    X_585_adapted[:, col_i] = np.maximum(X_585_adapted[:, col_i], med_val)
ari_585_adapted = score_scenario(X_585_adapted)

# 7. SUMMARIZE & EXPORT RESULTS
very_high_cutoff = np.percentile(ari_hist, 80)

out_df = pd.DataFrame({
    "District": dist_names,
    "ARI_Historical": np.round(ari_hist, 4),
    "ARI_2050_SSP245_Static": np.round(ari_245_static, 4),
    "ARI_2050_SSP585_Static": np.round(ari_585_static, 4),
    "ARI_2050_SSP585_Adapted": np.round(ari_585_adapted, 4),
    "Risk_Reduction_By_Adaptation_Pct": np.round(((ari_585_static - ari_585_adapted) / ari_585_static) * 100, 2),
    "Tmax_Shift_C_2050": np.round(cmip_aligned["Tmax_Shift_C_585"], 2),
    "Tmin_Shift_C_2050": np.round(cmip_aligned["Tmin_Shift_C_585"], 2),
    "Prec_Shift_Pct_2050": np.round(cmip_aligned["Prec_Shift_Pct_585"], 2)
}).sort_values("ARI_2050_SSP585_Static", ascending=False)

print("\n=== CMIP6 MID-CENTURY (2041-2060) SUMMARY ===")
print(f"Historical Very High Risk Cutoff (80th pct): {very_high_cutoff:.4f}")
print(f"Districts in Very High Risk (Historical):      {np.sum(ari_hist >= very_high_cutoff)} / 33")
print(f"Districts in Very High Risk (2050 SSP2-4.5):   {np.sum(ari_245_static >= very_high_cutoff)} / 33")
print(f"Districts in Very High Risk (2050 SSP5-8.5):   {np.sum(ari_585_static >= very_high_cutoff)} / 33")
print(f"Districts in Very High Risk (2050 Adapted):    {np.sum(ari_585_adapted >= very_high_cutoff)} / 33")
print(f"Mean Risk Reduction from Closing Adaptation Deficit: {out_df['Risk_Reduction_By_Adaptation_Pct'].mean():.2f}%")

out_df.to_excel("CMIP6_2050_Scenario_Results.xlsx", index=False)
print("\nSUCCESS! Saved CMIP6_2050_Scenario_Results.xlsx")
