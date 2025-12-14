import pandas as pd
import numpy as np
import re
import os

# --- CONFIGURATION ---
INPUT_FILE = os.path.join('assets', 'philgeps.parquet')
OUTPUT_FILE = os.path.join('data', 'processed_baskets.pkl') # We use pickle for faster loading later
TARGET_YEAR_START = 2023

print("Loading dataset...")
# Load the data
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
df_clean['clean_org'] = df_clean['organization_name'].apply(clean_text)
df_clean['clean_supplier'] = df_clean['awardee_name'].apply(clean_text)
df_clean['clean_loc'] = df_clean['area_of_delivery'].apply(clean_text)
df_clean['clean_cat'] = df_clean['business_category'].apply(clean_text)



# --- STEP 3: BINNING CONTRACT AMOUNTS ---
print("Binning contract amounts...")

def bin_amount(amount):
    # Thresholds in PHP
    if amount < 50000:
        return 'Amt: Micro (<50k)'
    elif amount < 1000000:
        return 'Amt: Small (50k-1M)'
    elif amount < 10000000:
        return 'Amt: Medium (1M-10M)'
    elif amount < 50000000:
        return 'Amt: Large (10M-50M)'
    else:
        return 'Amt: Mega (>50M)'

df_clean['amount_category'] = df_clean['contract_amount'].apply(bin_amount)



# --- STEP 4: BASKET CREATION ---
print("Creating Transaction Baskets...")

def create_basket(row):
    # We prefix items to distinguish them (e.g., "Org:" vs "Supplier:")
    # We exclude Location if it's too generic, but keep it for now
    return [
        f"Org: {row['clean_org']}",
        f"Loc: {row['clean_loc']}",
        f"Cat: {row['clean_cat']}",
        row['amount_category'],
        f"Supplier: {row['clean_supplier']}"
    ]

df_clean['basket'] = df_clean.apply(create_basket, axis=1)



# --- STEP 5: SAVING ---
# Save the baskets to a pickle file (preserves list structure better than CSV)
os.makedirs('data', exist_ok=True)
df_clean.to_pickle(OUTPUT_FILE)

print("SUCCESS!")
print(f"Processed data saved to: {OUTPUT_FILE}")
print("\n--- Sample Basket ---")
print(df_clean['basket'].iloc[0])
