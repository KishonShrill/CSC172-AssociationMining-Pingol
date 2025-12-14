import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

INPUT_FILE = os.path.join(project_root, 'data', 'processed_baskets.pkl')
FIGURES_DIR = os.path.join(project_root, 'results')
os.makedirs(FIGURES_DIR, exist_ok=True)

print("Loading processed data...")
try:
    df = pd.read_pickle(INPUT_FILE)
    print(f"Data Loaded. Rows: {len(df):,}")
except FileNotFoundError:
    print("Error: processed_baskets.pkl not found.")
    exit()

# --- RECONSTRUCTION STEP (The Fix) ---
# Since we only saved the 'basket' column, we need to unpack it to get the stats back.
# Basket Structure from main.py: [Org, Loc, Cat, Amt, Supplier]

if 'clean_supplier' not in df.columns:
    print("Reconstructing columns from basket data (this works with the new optimized file)...")
    
    # Extract lists using fast list comprehensions
    # We strip the prefixes ("Org: ", "Supplier: ") to get clean names for the charts
    baskets = df['basket'].tolist()
    
    df['clean_org'] = [item[0].replace("Org: ", "") for item in baskets]
    # item[1] is Location (we skip it for now)
    # item[2] is Category (we skip it for now)
    df['amount_category'] = [item[3] for item in baskets] # Amount already has the label we want
    df['clean_supplier'] = [item[4].replace("Supplier: ", "") for item in baskets]

    # Free up memory
    del baskets

# --- STATS CHECK ---
print(f"Total Transactions: {len(df):,}")
num_suppliers = df['clean_supplier'].nunique()
num_agencies = df['clean_org'].nunique()

print(f"Unique Suppliers: {num_suppliers:,}")
print(f"Unique Agencies: {num_agencies:,}")

# Check "Sparsity": How many suppliers only appear ONCE?
supplier_counts = df['clean_supplier'].value_counts()
one_hit_wonders = supplier_counts[supplier_counts == 1].count()
print(f"Suppliers with only 1 contract: {one_hit_wonders:,} ({one_hit_wonders/num_suppliers:.1%} of total)")

# --- VISUALIZATION 1: TOP 15 AGENCIES (Who is spending?) ---
print("Generating Agency Chart...")
plt.figure(figsize=(10, 6))
top_agencies = df['clean_org'].value_counts().head(15)
sns.barplot(y=top_agencies.index, x=top_agencies.values, palette='viridis')
plt.title('Top 15 Agencies by Number of Contracts')
plt.xlabel('Number of Contracts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'top_agencies.png'))
# plt.show() # Commented out for non-interactive environments

# --- VISUALIZATION 2: TOP 15 SUPPLIERS (Who is winning?) ---
print("Generating Supplier Chart...")
plt.figure(figsize=(10, 6))
top_suppliers = df['clean_supplier'].value_counts().head(15)
sns.barplot(y=top_suppliers.index, x=top_suppliers.values, palette='magma')
plt.title('Top 15 Suppliers by Number of Contracts')
plt.xlabel('Number of Contracts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'top_suppliers.png'))
# plt.show()

# --- VISUALIZATION 3: CONTRACT AMOUNT DISTRIBUTION ---
print("Generating Amount Distribution Chart...")
plt.figure(figsize=(8, 5))
# Sort by order of magnitude for better reading
order = ['Amt: Micro (<50k)', 'Amt: Small (50k-1M)', 'Amt: Medium (1M-10M)', 'Amt: Large (10M-50M)', 'Amt: Mega (>50M)']
sns.countplot(y=df['amount_category'], order=order, palette='coolwarm')
plt.title('Distribution of Contract Amounts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'amount_distribution.png'))
# plt.show()

print("\nEDA Completed. Charts saved to 'results/' folder.")
