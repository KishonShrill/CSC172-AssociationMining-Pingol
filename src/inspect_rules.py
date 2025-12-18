import pandas as pd
import os

# --- SETUP ---
INPUT_FILE = os.path.join('results', 'all_years_rules_apriori.pkl')

print(f"--- INSPECTING {INPUT_FILE} ---")

if not os.path.exists(INPUT_FILE):
    print("❌ File not found. Run mining_yearly.py first.")
    exit()

df = pd.read_pickle(INPUT_FILE)

# 1. BASIC INFO
print(f"\n📊 Total Rules Found: {len(df):,}")
print(f"Columns: {list(df.columns)}")
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 2. SANITY CHECK: Are they all Suppliers?
# We check if every single rule in 'consequents' has the word "Supplier"
non_suppliers = df[~df['consequents'].astype(str).str.contains("Supplier")]
if non_suppliers.empty:
    print("\n✅ FILTER CHECK PASSED: All targets are Suppliers.")
else:
    print(f"\n⚠️ WARNING: Found {len(non_suppliers)} rules that are NOT suppliers!")
    print(non_suppliers[['antecedents', 'consequents']].head())

# 3. SAMPLE DATA (Top 5 Highest Lift)
print("\n--- TOP 5 SUSPICIOUS RULES (Highest Lift) ---")
# We clean the frozenset format for display
display_df = df.copy()
display_df['antecedents'] = display_df['antecedents'].apply(lambda x: list(x)[0])
display_df['consequents'] = display_df['consequents'].apply(lambda x: list(x)[0])
display_df = display_df.sort_values(by='lift', ascending=False)

print(display_df[['year', 'antecedents', 'consequents', 'lift', 'support']].head(10).to_string(index=False))

# 4. YEARLY DISTRIBUTION
print("\n--- RULES PER YEAR ---")
print(df['year'].value_counts().sort_index())
