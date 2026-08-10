from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent / 'tables'
OUT = Path(__file__).resolve().parent / 'restored_tables'
OUT.mkdir(exist_ok=True)

src = pd.read_csv(BASE / 'analysis_dataset.csv')

# Keep only restoration comparisons and relevant columns
keep = [
    'site_id', 'SOC_r', 'SOCD_r', 'SOC_n', 'SOCD_n', 'n_SOC_r', 'n_SOCD_r', 'n_SOC_n', 'n_SOCD_n',
    'YAR', 'longitude', 'latitude', 'MAT', 'MSR', 'MTR', 'wetland_type', 'mean_r', 'mean_n',
    'n_r', 'n_n', 'metric', 'rest_type', 'climate_zone', 'lnRR', 'n_r_safe', 'n_n_safe',
    'var_lnRR', 'se_lnRR'
]
df = src[[c for c in keep if c in src.columns]].copy()

# Normalize numeric columns
for c in ['SOC_r','SOCD_r','SOC_n','SOCD_n','n_SOC_r','n_SOCD_r','n_SOC_n','n_SOCD_n','YAR','longitude','latitude','MAT','MSR','MTR','mean_r','mean_n','n_r','n_n','lnRR','n_r_safe','n_n_safe','var_lnRR','se_lnRR']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# Create standardized indicator columns and flags
if 'metric' in df.columns:
    df['metric_std'] = df['metric'].str.upper().str.strip()
else:
    df['metric_std'] = pd.NA

df['has_soc_pair'] = df[['SOC_r','SOC_n']].notna().all(axis=1) if {'SOC_r','SOC_n'}.issubset(df.columns) else False
df['has_socd_pair'] = df[['SOCD_r','SOCD_n']].notna().all(axis=1) if {'SOCD_r','SOCD_n'}.issubset(df.columns) else False

def choose_effect_indicator(row):
    if row.get('metric_std') == 'SOCD' and pd.notna(row.get('SOCD_r')) and pd.notna(row.get('SOCD_n')):
        return 'SOCD'
    if row.get('metric_std') == 'SOC' and pd.notna(row.get('SOC_r')) and pd.notna(row.get('SOC_n')):
        return 'SOC'
    if row.get('has_socd_pair'):
        return 'SOCD'
    if row.get('has_soc_pair'):
        return 'SOC'
    return pd.NA

df['analysis_indicator'] = df.apply(choose_effect_indicator, axis=1)

# Standardize group values into restored/reference columns for clarity
# Keep original values too.
for col in ['SOC_r','SOCD_r','SOC_n','SOCD_n']:
    if col in df.columns:
        df[col.replace('_r','_restored').replace('_n','_reference')] = df[col]

# A cleaner meta table for plotting and synthesis
meta = df[[c for c in [
    'site_id','analysis_indicator','metric_std','rest_type','wetland_type','climate_zone','YAR',
    'latitude','longitude','MAT','MSR','MTR',
    'SOC_restored','SOCD_restored','SOC_reference','SOCD_reference',
    'n_SOC_r','n_SOCD_r','n_SOC_n','n_SOCD_n','mean_r','mean_n','n_r','n_n',
    'lnRR','var_lnRR','se_lnRR','has_soc_pair','has_socd_pair'
] if c in df.columns]].copy()

# Derive a simple completeness label for later filtering

def completeness(row):
    if row['analysis_indicator'] == 'SOCD' and pd.notna(row.get('SOCD_restored')) and pd.notna(row.get('SOCD_reference')):
        return 'complete_socd'
    if row['analysis_indicator'] == 'SOC' and pd.notna(row.get('SOC_restored')) and pd.notna(row.get('SOC_reference')):
        return 'complete_soc'
    if pd.notna(row.get('lnRR')):
        return 'effect_only'
    return 'incomplete'

meta['completeness_flag'] = meta.apply(completeness, axis=1)

# Convenience subsets
complete = meta[meta['completeness_flag'].isin(['complete_socd', 'complete_soc'])].copy()
complete_socd = complete[complete['analysis_indicator'] == 'SOCD'].copy()
complete_soc = complete[complete['analysis_indicator'] == 'SOC'].copy()

# Save outputs
meta.to_csv(OUT / 'restoration_meta_restored.csv', index=False)
complete.to_csv(OUT / 'restoration_meta_complete.csv', index=False)
complete_socd.to_csv(OUT / 'restoration_meta_complete_socd.csv', index=False)
complete_soc.to_csv(OUT / 'restoration_meta_complete_soc.csv', index=False)

# Also write a quick summary
summary = {
    'all_rows': int(meta.shape[0]),
    'complete_rows': int(complete.shape[0]),
    'complete_socd_rows': int(complete_socd.shape[0]),
    'complete_soc_rows': int(complete_soc.shape[0]),
    'by_rest_type': meta['rest_type'].value_counts(dropna=False).to_dict(),
    'by_wetland_type': meta['wetland_type'].value_counts(dropna=False).to_dict(),
    'by_climate_zone': meta['climate_zone'].value_counts(dropna=False).to_dict(),
}
(Path(OUT / 'restoration_meta_summary.txt')).write_text(str(summary), encoding='utf-8')
print(summary)
