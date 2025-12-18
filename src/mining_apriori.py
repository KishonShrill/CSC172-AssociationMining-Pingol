import pandas as pd
import os
import glob
import gc
import random
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --- CONFIGURATION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
DATA_DIR = os.path.join(project_root, 'data')
RESULTS_DIR = os.path.join(project_root, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Apriori is slower, so we use a safe sample size
SAMPLE_SIZE_PER_YEAR = 30000 
MIN_ITEM_FREQUENCY = 50 
MIN_SUPPORT = 0.002 
MIN_LIFT = 3.0      

print("--- STARTING SUPPLIER-CENTRIC MINING (APRIORI ENGINE) ---")

files = sorted(glob.glob(os.path.join(DATA_DIR, 'processed_baskets_*.pkl')))
if not files:
    print("❌ No data files found. Run main.py first.")
    exit()

rule_tracker = [] 

for file_path in files:
    year = os.path.basename(file_path).split('_')[-1].replace('.pkl', '')
    print(f"\n⛏️  Mining Year: {year}")

    try:
        df = pd.read_pickle(file_path)
        baskets = df['basket'].tolist()
    except Exception as e:
        print(f"   ❌ Error loading {year}: {e}")
        continue

    # Sampling
    if len(baskets) > SAMPLE_SIZE_PER_YEAR:
        print(f"   ⚠️ Sampling down to {SAMPLE_SIZE_PER_YEAR:,} (Apriori limit)...")
        random.seed(42)
        baskets = random.sample(baskets, SAMPLE_SIZE_PER_YEAR)

    # Pruning (Critical for speed)
    from collections import Counter
    flat_items = [item for sublist in baskets for item in sublist]
    valid_items = {k for k, v in Counter(flat_items).items() if v >= MIN_ITEM_FREQUENCY}
    
    filtered_baskets = []
    for t in baskets:
        clean_t = [x for x in t if x in valid_items]
        if len(clean_t) > 1:
            filtered_baskets.append(clean_t)

    # Encoding
    print("   Encoding matrix...")
    te = TransactionEncoder()
    te_ary = te.fit(filtered_baskets).transform(filtered_baskets)
    df_trans = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Run Apriori
    print("   Running Apriori Algorithm (this may take a while)...")
    # low_memory=True helps on older machines
    frequent = apriori(df_trans, min_support=MIN_SUPPORT, use_colnames=True, low_memory=True)
    
    if not frequent.empty:
        rules = association_rules(frequent, metric="lift", min_threshold=MIN_LIFT)
        
        if not rules.empty:
            # --- 1. Define Filter Helper ---
            def is_valid_supplier_rule(row):
                consequents = list(row['consequents'])
                antecedents = list(row['antecedents'])
                
                # A: Result must be exactly ONE item
                if len(consequents) != 1:
                    return False
                
                # B: That item must be a Supplier
                if not str(consequents[0]).startswith("Supplier:"):
                    return False
                
                # C: Antecedent must have context (Org, Category, or Amount)
                # This removes "Location -> Supplier" rules which are too broad
                ant_str = str(antecedents)
                if not any(x in ant_str for x in ['Org:', 'Cat:', 'Amt:']):
                    return False

                return True

            # --- 2. Apply Filter ---
            mask = rules.apply(is_valid_supplier_rule, axis=1)
            supplier_rules = rules[mask].copy()

            if not supplier_rules.empty:
                # Save Individual Year CSV
                out_file = os.path.join(RESULTS_DIR, f'rules_{year}_apriori.csv')
                supplier_rules.sort_values(by='lift', ascending=False).to_csv(out_file, index=False)
                print(f"   ✅ Saved {len(supplier_rules)} rules to {out_file}")
                
                # Add to Tracker
                supplier_rules['year'] = year
                rule_tracker.append(supplier_rules[['antecedents', 'consequents', 'support', 'lift', 'confidence', 'year']])
            else:
                print("   ⚠️ No supplier rules found.")
        else:
            print("   ⚠️ No strong rules found.")
    else:
        print("   ⚠️ No frequent itemsets found.")

    del df, baskets, filtered_baskets, df_trans, frequent
    gc.collect()

# --- FINAL CONSOLIDATION ---
if rule_tracker:
    print("\n📦 Consolidating Apriori rules...")
    all_rules = pd.concat(rule_tracker)
    
    # 1. Save as Pickle (For Python/Visualization)
    output_pkl = os.path.join(RESULTS_DIR, 'all_years_rules_apriori.pkl')
    all_rules.to_pickle(output_pkl)
    print(f"✅ Saved Pickle: '{output_pkl}'")
    
    # 2. Save as CSV (For Excel/Reporting) <--- THIS IS WHAT YOU WANTED
    output_csv = os.path.join(RESULTS_DIR, 'rules_all_apriori.csv')
    all_rules.to_csv(output_csv, index=False)
    print(f"✅ Saved CSV:    '{output_csv}'")
    
else:
    print("\n⚠️ No patterns found.")
