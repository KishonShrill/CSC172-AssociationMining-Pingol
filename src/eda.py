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
df = pd.read_pickle(INPUT_FILE)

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
plt.figure(figsize=(10, 6))
top_agencies = df['clean_org'].value_counts().head(15)
sns.barplot(y=top_agencies.index, x=top_agencies.values, palette='viridis')
plt.title('Top 15 Agencies by Number of Contracts (2023-Present)')
plt.xlabel('Number of Contracts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'top_agencies.png'))
plt.show()

# --- VISUALIZATION 2: TOP 15 SUPPLIERS (Who is winning?) ---
plt.figure(figsize=(10, 6))
top_suppliers = df['clean_supplier'].value_counts().head(15)
sns.barplot(y=top_suppliers.index, x=top_suppliers.values, palette='magma')
plt.title('Top 15 Suppliers by Number of Contracts')
plt.xlabel('Number of Contracts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'top_suppliers.png'))
plt.show()

# --- VISUALIZATION 3: CONTRACT AMOUNT DISTRIBUTION ---
# We use the categorical bin to see the breakdown
plt.figure(figsize=(8, 5))
amount_counts = df['amount_category'].value_counts()
# Sort by order of magnitude for better reading
order = ['Amt: Micro (<50k)', 'Amt: Small (50k-1M)', 'Amt: Medium (1M-10M)', 'Amt: Large (10M-50M)', 'Amt: Mega (>50M)']
sns.countplot(y=df['amount_category'], order=order, palette='coolwarm')
plt.title('Distribution of Contract Amounts')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'amount_distribution.png'))
plt.show()

print("\nEDA Completed. Charts saved to 'results/' folder.")
