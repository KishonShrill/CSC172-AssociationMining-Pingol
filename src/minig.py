import pandas as pd
import os
import gc
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
INPUT_FILE = os.path.join(project_root, 'data', 'processed_baskets.pkl')
OUTPUT_RULES = os.path.join(project_root, 'results', 'association_rules.csv')

# --- SAFE CONFIGURATION (For 8GB RAM) ---
SAMPLE_SIZE = 50000       # Limit to 50k random transactions (Safe for your i5)
MIN_ITEM_FREQUENCY = 50   # Item must appear 50 times in this sample
MIN_SUPPORT = 0.001       # 0.5% support
MIN_LIFT = 3.0            # Higher lift to find only strong links

print(f"--- STARTING SAFE MODE MINING (Limit: {SAMPLE_SIZE} rows) ---")

# 1. Load Data
print("Loading data...")
df = pd.read_pickle(INPUT_FILE)
total_rows = len(df)
print(f"Total available rows: {total_rows:,}")

# 2. SAMPLING (The Fix)
if total_rows > SAMPLE_SIZE:
    print(f"⚠️ Dataset too large for 8GB RAM. Sampling down to {SAMPLE_SIZE:,} rows...")
    df = df.sample(n=SAMPLE_SIZE, random_state=42) # random_state ensures reproducibility
else:
    print("Dataset fits within safety limit.")

baskets = df['basket'].tolist()
del df
gc.collect()

# 3. Pruning
print(f"Pruning items appearing < {MIN_ITEM_FREQUENCY} times...")
from collections import Counter
all_items = [item for sublist in baskets for item in sublist]
item_counts = Counter(all_items)
valid_items = {item for item, count in item_counts.items() if count >= MIN_ITEM_FREQUENCY}

print(f"Unique items reduced from {len(item_counts):,} to {len(valid_items):,}")

filtered_baskets = []
for transaction in baskets:
    new_basket = [item for item in transaction if item in valid_items]
    if len(new_basket) > 1:
        filtered_baskets.append(new_basket)

print(f"Transactions for mining: {len(filtered_baskets):,}")
del baskets
del all_items
del item_counts
gc.collect()

# 4. Encoding
print("Encoding matrix...")
te = TransactionEncoder()
te_ary = te.fit(filtered_baskets).transform(filtered_baskets)
df_trans = pd.DataFrame(te_ary, columns=te.columns_)
print(f"Matrix shape: {df_trans.shape}")

# 5. Mining
print("Running FP-Growth...")
frequent_itemsets = fpgrowth(df_trans, min_support=MIN_SUPPORT, use_colnames=True)
print(f"Found {len(frequent_itemsets)} itemsets.")

# 6. Rules
if not frequent_itemsets.empty:
    print("Generating rules...")
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=MIN_LIFT)
    rules = rules.sort_values(by='lift', ascending=False)
    
    rules.to_csv(OUTPUT_RULES, index=False)
    print(f"✅ SUCCESS! Saved {len(rules)} rules to {OUTPUT_RULES}")
    print("\n--- TOP RULES PREVIEW ---")
    print(rules[['antecedents', 'consequents', 'lift', 'confidence']].head(10))
else:
    print("No rules found. Try lowering MIN_SUPPORT or MIN_LIFT.")
