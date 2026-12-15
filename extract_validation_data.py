import os
import glob
import zipfile
import pandas as pd
import numpy as np

# 1. STANDARDIZE DISTRICT NAMES TO MATCH YOUR MASTER SHEET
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

# 2. EXTRACT 21-YEAR CROP PRODUCTION VOLATILITY (2002-2023)
crop_dfs = []
zip_path = "Rajasthan_District_Crop_Production_2002-2023.zip"
folder_path = "Rajasthan_District_Crop_Production_2002-2023"

if os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist():
            if name.lower().endswith(".csv") and not name.startswith("__MACOSX"):
                with z.open(name) as f:
                    df = pd.read_csv(f)
                    df.columns = [c.strip() for c in df.columns]
                    crop_dfs.append(df)
elif os.path.exists(folder_path):
    for f in glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True):
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        crop_dfs.append(df)

crop_all = pd.concat(crop_dfs, ignore_index=True)
crop_all["District"] = crop_all["District"].apply(clean_dist)
crop_all["Production"] = pd.to_numeric(crop_all["Production (Lakh Tonnes)"], errors="coerce").fillna(0)

annual_prod = crop_all.groupby(["District", "Year"], as_index=False)["Production"].sum()

prod_metrics = []
for dist, grp in annual_prod.groupby("District"):
    grp = grp.sort_values("Year").reset_index(drop=True)
    y = grp["Production"].values
    x = np.arange(len(y))
    if np.mean(y) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        trend = slope * x + intercept
        trend = np.where(trend <= 0, np.mean(y), trend)
        pct_dev = (y - trend) / trend
        cv_detrended = np.std(pct_dev)
        severe_loss_freq = np.mean(pct_dev < -0.15) * 100
        mean_neg_shock = np.abs(np.mean(pct_dev[pct_dev < 0])) * 100 if np.any(pct_dev < 0) else 0
    else:
        cv_detrended, severe_loss_freq, mean_neg_shock = 0, 0, 0
    prod_metrics.append({
        "District": dist,
        "Prod_Detrended_CV": round(cv_detrended, 4),
        "Severe_Crop_Loss_Freq_Pct": round(severe_loss_freq, 2),
        "Mean_Negative_Prod_Shock_Pct": round(mean_neg_shock, 2)
    })

df_prod_summary = pd.DataFrame(prod_metrics)

# 3. EXTRACT MULTI-YEAR PMFBY & WBCIS CLAIMS USING FIXED COLUMN POSITIONS (B=1, G=6, K=10, AB=27, AC=28)
def extract_insurance_excel(keyword, prefix):
    matches = [f for f in os.listdir(".") if keyword.lower() in f.lower() and f.lower().endswith((".xlsx", ".xls"))]
    if not matches:
        print(f"Warning: No Excel file matching '{keyword}' found.")
        return pd.DataFrame(columns=["District"])
    filepath = matches[0]
    print(f"Reading {filepath}...")
    xl = pd.ExcelFile(filepath)
    sheet_list = []

    for sheet in xl.sheet_names:
        raw = pd.read_excel(filepath, sheet_name=sheet, header=None)
        if raw.shape[1] < 29:
            continue
        # Data rows start at row index 2 (Row 3 in Excel)
        sub = raw.iloc[2:, [1, 6, 10, 27, 28]].copy()
        sub.columns = ["District", "Area_Insured", "Sum_Insured", "Claim_Paid", "Farmers_Benefited"]
        sub = sub[sub["District"].notna()]
        sub = sub[~sub["District"].astype(str).str.contains("Total|Grand|District|nan", case=False, na=False)]
        sub["District"] = sub["District"].apply(clean_dist)

        for col in ["Area_Insured", "Sum_Insured", "Claim_Paid", "Farmers_Benefited"]:
            sub[col] = pd.to_numeric(sub[col].astype(str).str.replace(",", ""), errors="coerce").fillna(0)
        sheet_list.append(sub)
        print(f"  Extracted {len(sub)} rows from '{sheet}'")

    comb = pd.concat(sheet_list, ignore_index=True)
    agg = comb.groupby("District", as_index=False).sum()
    agg[f"{prefix}_Loss_Ratio_Pct"] = np.where(agg["Sum_Insured"] > 0, (agg["Claim_Paid"] / agg["Sum_Insured"]) * 100, 0)
    agg[f"{prefix}_Claim_Per_Ha_Lac"] = np.where(agg["Area_Insured"] > 0, agg["Claim_Paid"] / agg["Area_Insured"], 0)
    agg.rename(columns={
        "Claim_Paid": f"{prefix}_Total_Claim_Lac",
        "Farmers_Benefited": f"{prefix}_Total_Farmers_Benefited"
    }, inplace=True)
    return agg[["District", f"{prefix}_Total_Claim_Lac", f"{prefix}_Loss_Ratio_Pct", f"{prefix}_Claim_Per_Ha_Lac", f"{prefix}_Total_Farmers_Benefited"]]

df_pmfby = extract_insurance_excel("PMFBY", "PMFBY")
df_wbcis = extract_insurance_excel("WBCIS", "WBCIS")

# 4. MERGE ALL EMPIRICAL VALIDATION METRICS FOR ALL 33 DISTRICTS
final_val = df_prod_summary.merge(df_pmfby, on="District", how="left").merge(df_wbcis, on="District", how="left").fillna(0)
if "PMFBY_Total_Claim_Lac" in final_val.columns and "WBCIS_Total_Claim_Lac" in final_val.columns:
    final_val["Combined_Claim_Paid_Lac"] = final_val["PMFBY_Total_Claim_Lac"] + final_val["WBCIS_Total_Claim_Lac"]

final_val = final_val.sort_values("District").reset_index(drop=True)
final_val.to_excel("Empirical_Validation_33_Districts.xlsx", index=False)
print("SUCCESS! Saved Empirical_Validation_33_Districts.xlsx with", len(final_val), "districts.")
