import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import gc
from collections import Counter

# --- SETUP ---
DATA_DIR = os.path.join('data')
RESULTS_DIR = os.path.join('results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Find all yearly files
files = sorted(glob.glob(os.path.join(DATA_DIR, 'processed_baskets_*.pkl')))

if not files:
    print("❌ No data files found! Run main.py first.")
    exit()

print(f"Found {len(files)} datasets: {[os.path.basename(f) for f in files]}")

# --- GLOBAL ACCUMULATORS ---
global_supplier_counts = Counter()
global_agency_counts = Counter()
global_amount_counts = Counter()
total_transactions_global = 0

# --- HELPER: PLOTTING FUNCTION ---
def plot_charts(agency_counts, supplier_counts, amount_counts, year, output_folder):
    """Generates and saves 3 charts for a specific year (or global)."""
    
    # 1. TOP AGENCIES
    plt.figure(figsize=(10, 6))
    top_agencies = pd.DataFrame(agency_counts.most_common(15), columns=['Agency', 'Count'])
    sns.barplot(data=top_agencies, y='Agency', x='Count', palette='viridis')
    plt.title(f'Top 15 Agencies ({year})')
    plt.xlabel('Number of Contracts')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'top_agencies_{year}.png'))
    plt.close() # Close to save RAM

    # 2. TOP SUPPLIERS
    plt.figure(figsize=(10, 6))
    top_suppliers = pd.DataFrame(supplier_counts.most_common(15), columns=['Supplier', 'Count'])
    sns.barplot(data=top_suppliers, y='Supplier', x='Count', palette='magma')
    plt.title(f'Top 15 Suppliers ({year})')
    plt.xlabel('Number of Contracts')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'top_suppliers_{year}.png'))
    plt.close()

    # 3. AMOUNT DISTRIBUTION
    plt.figure(figsize=(8, 5))
    order = ['Amt: Micro (<50k)', 'Amt: Small (50k-1M)', 'Amt: Medium (1M-10M)', 'Amt: Large (10M-50M)', 'Amt: Mega (>50M)']
    amt_df = pd.DataFrame.from_dict(amount_counts, orient='index', columns=['Count']).reset_index()
    amt_df.columns = ['Category', 'Count']
    sns.barplot(data=amt_df, y='Category', x='Count', order=order, palette='coolwarm')
    plt.title(f'Contract Amount Distribution ({year})')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'amount_distribution_{year}.png'))
    plt.close()

# --- MAIN LOOP ---
for file_path in files:
    year = os.path.basename(file_path).split('_')[-1].replace('.pkl', '')
    print(f"\n📊 Processing Year: {year}...")
    
    # Create a subfolder for this year to keep things organized
    year_dir = os.path.join(RESULTS_DIR, year)
    os.makedirs(year_dir, exist_ok=True)
    
    try:
        df = pd.read_pickle(file_path)
        total_transactions_global += len(df)
        
        # Extract lists
        baskets = df['basket'].tolist()
        
        # Local (Yearly) Counters
        local_agency = Counter([b[0].replace("Org: ", "") for b in baskets])
        local_amount = Counter([b[3] for b in baskets])
        local_supplier = Counter([b[4].replace("Supplier: ", "") for b in baskets])
        
        # 1. Update Global Counters
        global_agency_counts.update(local_agency)
        global_amount_counts.update(local_amount)
        global_supplier_counts.update(local_supplier)
        
        # 2. Generate Yearly Stats
        print(f"   - Transactions: {len(df):,}")
        print(f"   - Unique Suppliers: {len(local_supplier):,}")
        
        # 3. Generate Yearly Charts
        plot_charts(local_agency, local_supplier, local_amount, year, year_dir)
        print(f"   ✅ Charts saved to results/{year}/")
        
        del df, baskets, local_agency, local_amount, local_supplier
        gc.collect()
        
    except Exception as e:
        print(f"⚠️ Error reading {file_path}: {e}")

# --- GLOBAL SUMMARY ---
print(f"\n🌍 Generating GLOBAL Summary (All Years)...")
global_dir = os.path.join(RESULTS_DIR, 'global')
os.makedirs(global_dir, exist_ok=True)

# Generate Global Charts
plot_charts(global_agency_counts, global_supplier_counts, global_amount_counts, "All-Time", global_dir)

# Global Stats Printout
num_suppliers = len(global_supplier_counts)
one_hit_wonders = sum(1 for count in global_supplier_counts.values() if count == 1)

print(f"--- FINAL STATS ---")
print(f"Total Transactions: {total_transactions_global:,}")
print(f"Total Unique Suppliers: {num_suppliers:,}")
print(f"One-Hit Wonders: {one_hit_wonders:,} ({one_hit_wonders/num_suppliers:.1%})")
print(f"✅ Global charts saved to results/global/")
