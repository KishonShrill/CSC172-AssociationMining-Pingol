import pandas as pd
import os

# --- CONFIGURATION ---
INPUT_FILE = os.path.join('assets', 'philgeps.parquet')

print(f"--- 🕵️ INSPECTING: {INPUT_FILE} ---")

if not os.path.exists(INPUT_FILE):
    print("❌ Error: File not found. Please check the 'assets' folder.")
    exit()

try:
    # Load the dataset
    df = pd.read_parquet(INPUT_FILE)
    
    # 1. BASIC STATS
    print(f"\n📊 Total Rows: {len(df):,}")
    print(f"📊 Total Columns: {len(df.columns)}")
    
    # 2. COLUMN DETAILS
    print("\n📋 COLUMN STRUCTURE:")
    print(df.dtypes)
    
    # 3. SAMPLE DATA
    print("\n👀 FIRST 3 ROWS PREVIEW:")
    pd.set_option('display.max_columns', None) # Force pandas to show all columns
    pd.set_option('display.width', 1000)       # Prevent wrapping
    print(df.head(3))

    # 4. CHECK FOR MISSING VALUES
    print("\n⚠️ MISSING VALUES PER COLUMN:")
    print(df.isnull().sum())

except Exception as e:
    print(f"❌ Error reading Parquet file: {e}")
