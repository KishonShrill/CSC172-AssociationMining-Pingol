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

# --- CONFIGURATION ---
SAMPLE_SIZE = 50000       
MIN_ITEM_FREQUENCY = 50   
MIN_SUPPORT = 0.001       
MIN_LIFT = 3.0            

print(f"--- STARTING MINING (Limit: {SAMPLE_SIZE} rows) ---")

# 1. LOAD DATA WITH DEBUGGING
print("Loading data...")
if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: File not found at {INPUT_FILE}")
    print("👉 Run 'python main.py' first to generate the data.")
    exit()

df = pd.read_pickle(INPUT_FILE)

# 2. INTELLIGENT BASKET EXTRACTION (The Fix)
# This block handles DataFrame vs List vs Series automatically
baskets = []

if isinstance(df, list):
    print("✅ Detected data format: List")
    baskets = df

elif isinstance(df, pd.DataFrame):
    print(f"✅ Detected data format: DataFrame with columns {list(df.columns)}")
    
    if 'basket' in df.columns:
        baskets = df['basket'].tolist()
    elif len(df.columns) == 1:
        # If there's only one column, assume it's the basket regardless of name
        col_name = df.columns[0]
        print(f"⚠️ Column 'basket' missing, using single column '{col_name}' instead.")
        baskets = df[col_name].tolist()
    else:
        print("❌ Error: DataFrame found but no 'basket' column.")
        print("👉 Your main.py likely saved 'df_clean' instead of 'df_final'.")
        print("👉 Please check the last few lines of main.py.")
        exit()

else:
    print(f"❌ Unknown data format: {type(df)}")
    exit()

# 3. SAMPLING
total_rows = len(baskets)
print(f"Total available baskets: {total_rows:,}")

if total_rows > SAMPLE_SIZE:
    print(f"⚠️ Sampling down to {SAMPLE_SIZE:,} rows...")
    import random
    random.seed(42)
    baskets = random.sample(baskets, SAMPLE_SIZE)

# Clean up memory
del df
gc.collect()

# 4. PRUNING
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

# 5. ENCODING
print("Encoding matrix...")
te = TransactionEncoder()
te_ary = te.fit(filtered_baskets).transform(filtered_baskets)
df_trans = pd.DataFrame(te_ary, columns=te.columns_)
print(f"Matrix shape: {df_trans.shape}")

# 6. MINING
print("Running FP-Growth...")
frequent_itemsets = fpgrowth(df_trans, min_support=MIN_SUPPORT, use_colnames=True)
print(f"Found {len(frequent_itemsets)} itemsets.")

# 7. RULES
if not frequent_itemsets.empty:
    print("Generating rules...")
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=MIN_LIFT)
    rules = rules.sort_values(by='lift', ascending=False)
    
    rules.to_csv(OUTPUT_RULES, index=False)
    print(f"✅ SUCCESS! Saved {len(rules)} rules to {OUTPUT_RULES}")
    print("\n--- TOP RULES PREVIEW ---")
    print(rules[['antecedents', 'consequents', 'lift', 'confidence']].head(10))
else:
    print("No rules found. Try lowering MIN_SUPPORT.")
