import pandas as pd
import numpy as np
import re
import os
import psutil

# --- HARDWARE DETECTION ---
# Get total physical RAM in GB
total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
print(f"System RAM Detected: {total_ram_gb:.2f} GB")

# --- CONFIGURATION ---
INPUT_FILE = os.path.join('assets', 'philgeps.parquet')
OUTPUT_FILE = os.path.join('data', 'processed_baskets.pkl') # We use pickle for faster loading later

if total_ram_gb >= 12:
    # High-Spec Mode (For your Ryzen Desktop)
    # 16GB RAM can comfortably handle ~3-4 years of this specific text data.
    # We go back to 2020 to capture the "Pandemic Era" vs "Post-Pandemic" patterns.
    print("🚀 High-Spec Mode Activated: Processing data from 2020 onwards.")
    TARGET_YEAR_START = 2018
else:
    # Safe Mode (For the MacBook)
    # 8GB RAM struggles with more than 1 year of high-dimensional text data.
    print("🛡️ Safe Mode Activated: Restricting data to 2023 onwards to prevent crash.")
    TARGET_YEAR_START = 2023

# Load the data
print("Loading dataset...")
try:
    df = pd.read_parquet(INPUT_FILE, engine='pyarrow')
    print(f"Initial Row Count: {len(df):,}")
except Exception as e:
    print(f"Error loading file: {e}")
    exit()



# --- STEP 1: FILTERING ---
print(f"Filtering for Active Awards from {TARGET_YEAR_START} onwards...")

# Ensure date is datetime format
df['award_date'] = pd.to_datetime(df['award_date'])

# Filter logic
mask = (
    (df['award_status'] == 'active') & 
    (df['award_date'].dt.year >= TARGET_YEAR_START)
)
df_clean = df[mask].copy()

# Drop rows where critical info is missing
df_clean.dropna(subset=['organization_name', 'awardee_name', 'contract_amount'], inplace=True)

print(f"Row Count after Filtering: {len(df_clean):,}")



# --- STEP 2: TEXT NORMALIZATION ---
print("Normalizing text (this may take a moment)...")

def clean_text(text):
    if total_ram_gb >= 12:
        # Vectorized string operations are MUCH faster on your Ryzen CPU
        return (text.astype(str)
            .str.upper()
            .str.strip()
            .str.replace(r'[.,\-]', ' ', regex=True)
            .str.replace(r'\bINCORPORATED\b', 'INC', regex=True)
            .str.replace(r'\bCORPORATION\b', 'CORP', regex=True)
            .str.replace(r'\bLIMITED\b', 'LTD', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
           )

    else:
        if not isinstance(text, str):
            return "UNKNOWN"
    
        # Uppercase and strip spaces
        text = text.upper().strip()
    
        # Remove common punctuation causing duplicates (.,-)
        text = re.sub(r'[.,\-]', ' ', text)
    
        # Standardize Corp/Inc
        text = re.sub(r'\bINCORPORATED\b', 'INC', text)
        text = re.sub(r'\bCORPORATION\b', 'CORP', text)
        text = re.sub(r'\bLIMITED\b', 'LTD', text)
    
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
    
        return text

# Apply cleaning to relevant columns
df_clean['clean_org'] = clean_text(df_clean['organization_name'])
df_clean['clean_supplier'] = clean_text(df_clean['awardee_name'])
df_clean['clean_loc'] = clean_text(df_clean['area_of_delivery'])
df_clean['clean_cat'] = clean_text(df_clean['business_category'])



# --- STEP 3: BINNING CONTRACT AMOUNTS ---
# print("Binning contract amounts...")
# 
# def bin_amount(amount):
#     # Thresholds in PHP
#     if amount < 50000:
#         return 'Amt: Micro (<50k)'
#     elif amount < 1000000:
#         return 'Amt: Small (50k-1M)'
#     elif amount < 10000000:
#         return 'Amt: Medium (1M-10M)'
#     elif amount < 50000000:
#         return 'Amt: Large (10M-50M)'
#     else:
#         return 'Amt: Mega (>50M)'
# 
# df_clean['amount_category'] = df_clean['contract_amount'].apply(bin_amount)
print("Binning contract amounts...")
# Use pd.cut for faster binning on large datasets
bins = [-1, 50000, 1000000, 10000000, 50000000, float('inf')]
labels = [
    'Amt: Micro (<50k)', 
    'Amt: Small (50k-1M)', 
    'Amt: Medium (1M-10M)', 
    'Amt: Large (10M-50M)', 
    'Amt: Mega (>50M)'
]
df_clean['amount_category'] = pd.cut(df_clean['contract_amount'], bins=bins, labels=labels)


# --- STEP 4: BASKET CREATION ---
# print("Creating Transaction Baskets...")
# 
# def create_basket(row):
#     # We prefix items to distinguish them (e.g., "Org:" vs "Supplier:")
#     # We exclude Location if it's too generic, but keep it for now
#     return [
#         f"Org: {row['clean_org']}",
#         f"Loc: {row['clean_loc']}",
#         f"Cat: {row['clean_cat']}",
#         row['amount_category'],
#         f"Supplier: {row['clean_supplier']}"
#     ]
# 
# df_clean['basket'] = df_clean.apply(create_basket, axis=1)
print("Creating Transaction Baskets...")

# List comprehension is often faster than apply() for simple string formatting
# We iterate over numpy arrays for raw speed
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

# Create final DataFrame for export
df_final = pd.DataFrame({'basket': baskets})


# --- STEP 5: SAVING ---
# Save the baskets to a pickle file (preserves list structure better than CSV)
os.makedirs('data', exist_ok=True)
df_final.to_pickle(OUTPUT_FILE)

print("SUCCESS!")
print(f"Processed {len(df_final):,} transactions saved to: {OUTPUT_FILE}")

