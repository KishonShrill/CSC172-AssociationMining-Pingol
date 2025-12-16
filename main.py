import pandas as pd
import re
import os
import gc
import psutil

# --- HARDWARE DETECTION ---
# Get total physical RAM in GB
total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
print(f"System RAM Detected: {total_ram_gb:.2f} GB")

# --- CONFIGURATION ---
INPUT_FILE = os.path.join('assets', 'philgeps.parquet')
OUTPUT_FILE = os.path.join('data', 'processed_baskets.pkl') # We use pickle for faster loading later

# STRICT DATE FILTERS
TARGET_YEAR_START = 2020
TARGET_YEAR_END = 2025  # Hard cap to exclude errors

if total_ram_gb >= 12:
    print(f"🚀 High-Spec Mode: Processing {TARGET_YEAR_START}-{TARGET_YEAR_END}")
else:
    print(f"🛡️ Safe Mode: Processing {2023}-{TARGET_YEAR_END}")
    TARGET_YEAR_START = 2023 

# --- LOAD DATA ---
print("Loading dataset...")
try:
    df = pd.read_parquet(INPUT_FILE, engine='pyarrow')
    print(f"Initial Row Count: {len(df):,}")
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

# --- STEP 1: STRICT FILTERING ---
print(f"Filtering for Active Awards ({TARGET_YEAR_START} - {TARGET_YEAR_END})...")
df['award_date'] = pd.to_datetime(df['award_date'])

mask = (
    (df['award_status'] == 'active') & 
    (df['award_date'].dt.year >= TARGET_YEAR_START) &
    (df['award_date'].dt.year <= TARGET_YEAR_END)
)
df_clean = df[mask].copy()

# Drop rows with missing critical info
df_clean.dropna(subset=['organization_name', 'awardee_name', 'contract_amount'], inplace=True)
print(f"Row Count after Filtering: {len(df_clean):,}")

# Free up memory from original df
del df
gc.collect()

# --- STEP 2: TEXT NORMALIZATION ---
print("Normalizing text...")

if total_ram_gb >= 12:
    # VECTORIZED (Fast)
    def clean_text_vectorized(series):
        return (series.astype(str)
                .str.upper()
                .str.strip()
                .str.replace(r'[.,\-]', ' ', regex=True)
                .str.replace(r'\bINCORPORATED\b', 'INC', regex=True)
                .str.replace(r'\bCORPORATION\b', 'CORP', regex=True)
                .str.replace(r'\bLIMITED\b', 'LTD', regex=True)
                .str.replace(r'\s+', ' ', regex=True))

    df_clean['clean_org'] = clean_text_vectorized(df_clean['organization_name'])
    df_clean['clean_supplier'] = clean_text_vectorized(df_clean['awardee_name'])
    df_clean['clean_loc'] = clean_text_vectorized(df_clean['area_of_delivery'])
    df_clean['clean_cat'] = clean_text_vectorized(df_clean['business_category'])
else:
    # ITERATIVE (Safe)
    def clean_text_single(text):
        if not isinstance(text, str): return "UNKNOWN"
        text = text.upper().strip()
        text = re.sub(r'[.,\-]', ' ', text)
        text = re.sub(r'\bINCORPORATED\b', 'INC', text)
        text = re.sub(r'\bCORPORATION\b', 'CORP', text)
        text = re.sub(r'\bLIMITED\b', 'LTD', text)
        return re.sub(r'\s+', ' ', text).strip()

    print("Using .apply() for Safe Mode...")
    df_clean['clean_org'] = df_clean['organization_name'].apply(clean_text_single)
    df_clean['clean_supplier'] = df_clean['awardee_name'].apply(clean_text_single)
    df_clean['clean_loc'] = df_clean['area_of_delivery'].apply(clean_text_single)
    df_clean['clean_cat'] = df_clean['business_category'].apply(clean_text_single)

# --- STEP 3: BINNING ---
print("Binning contract amounts...")
bins = [-1, 50000, 1000000, 10000000, 50000000, float('inf')]
labels = ['Amt: Micro (<50k)', 'Amt: Small (50k-1M)', 'Amt: Medium (1M-10M)', 'Amt: Large (10M-50M)', 'Amt: Mega (>50M)']
df_clean['amount_category'] = pd.cut(df_clean['contract_amount'], bins=bins, labels=labels)

# --- STEP 4: BASKET CREATION ---
print("Creating Transaction Baskets...")
baskets = [
    [
        f"Org: {org}",
        f"Loc: {loc}",
        f"Cat: {cat}",
        str(amt),
        f"Supplier: {sup}"
    ]
    for org, loc, cat, amt, sup in zip(
        df_clean['clean_org'], 
        df_clean['clean_loc'], 
        df_clean['clean_cat'], 
        df_clean['amount_category'], 
        df_clean['clean_supplier']
    )
]

# --- STEP 5: SAVE SEPARATE FILES PER YEAR ---
print("Splitting and saving data by year...")

# Create temporary DF to help with splitting
df_final = pd.DataFrame({
    'year': df_clean['award_date'].dt.year,
    'basket': baskets
})

# Free up df_clean memory
del df_clean
gc.collect()

os.makedirs(DATA_DIR, exist_ok=True)
unique_years = sorted(df_final['year'].unique())

for year in unique_years:
    # Filter for the specific year
    df_year = df_final[df_final['year'] == year].copy()
    
    # Define filename e.g., data/processed_baskets_2021.pkl
    output_filename = os.path.join(DATA_DIR, f'processed_baskets_{year}.pkl')
    
    # Save just the year's data
    df_year.to_pickle(output_filename)
    
    print(f"   ✅ Saved {len(df_year):,} transactions to {output_filename}")

print(f"\nSUCCESS! All data processed and split into {len(unique_years)} files.")
