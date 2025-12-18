import warnings
# Silence the annoying Jupyter warning
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re

# --- SETUP ---
RESULTS_DIR = os.path.join('results')
INPUT_FILE = os.path.join(RESULTS_DIR, 'all_years_rules_apriori.pkl')
OUTPUT_BAR = os.path.join(RESULTS_DIR, 'top_10_red_flags.png')
OUTPUT_HEATMAP = os.path.join(RESULTS_DIR, 'corruption_timeline_heatmap.png')

# --- CONFIGURATION ---
sns.set_theme(style="whitegrid") # Clean style

print("--- STARTING VISUALIZATION ANALYSIS ---")

# 1. LOAD DATA
if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: {INPUT_FILE} not found.")
    print("👉 You must run 'src/mining_yearly.py' first to generate the rules.")
    exit()

df = pd.read_pickle(INPUT_FILE)
print(f"Loaded {len(df):,} rules from {df['year'].min()} to {df['year'].max()}.")

# 2. CLEAN LABELS (Make them readable)
# 2. BETTER LABEL CREATION
def make_readable_label(row):
    # Get all conditions (not just the first one)
    antecedents = list(row['antecedents'])
    
    # Helper to sort and clean the items
    # Priority: Org (0), Loc (1), Amt (2), Cat (3)
    def clean_item(item):
        s = str(item)
        if s.startswith("Org:"): 
            return (0, s.replace("Org: ", "🏛️ ")) # Institution Icon
        if s.startswith("Loc:"): 
            return (1, s.replace("Loc: ", "📍 ")) # Location Icon
        if s.startswith("Amt:"): 
            return (2, s.replace("Amt: ", "💰 ")) # Money Icon
        if s.startswith("Cat:"): 
            return (3, s.replace("Cat: ", "📦 ")) # Package Icon
        return (4, s) # Fallback

    # Sort so the label is always consistent (Org first, etc.)
    antecedents.sort(key=lambda x: clean_item(x)[0])
    
    # Join them with a "+" or newlines
    # We use a short cleaned string for each
    ant_parts = [clean_item(x)[1] for x in antecedents]
    ant_label = "\n".join(ant_parts) 

    # Clean Consequent (Supplier)
    con = list(row['consequents'])[0]
    con = str(con).replace("Supplier: ", "👤 ") # Person Icon
    con = con.replace("INCORPORATED", "").replace("CORPORATION", "").replace("INC.", "").replace("CORP.", "")
    
    return f"{ant_label}\n⬇\n{con.strip()}"

df['rule_name'] = df.apply(make_readable_label, axis=1)

# --- CHART 1: THE "HALL OF SHAME" (Detailed Version) ---
print("\nGenerating Top 10 Red Flags Chart...")

# Deduplicate by name first to avoid showing same rule twice
top_10_unique = df.sort_values(by='lift', ascending=False).drop_duplicates(subset='rule_name').head(10)

# Increase figure height because labels are now tall
plt.figure(figsize=(14, 12)) 

barplot = sns.barplot(
    data=top_10_unique,
    y='rule_name',
    x='lift',
    palette='Reds_r'
)

# Add Lift scores at the end of bars
for i, v in enumerate(top_10_unique['lift']):
    barplot.text(v + 0.5, i, f"{v:.1f}", va='center', fontweight='bold', color='black')

plt.title('Top 10 "Red Flag" Patterns (Full Context)', fontsize=16, fontweight='bold')
plt.xlabel('Lift Score (Strength of Favoritism)', fontsize=12)
plt.ylabel('Detected Pattern (Conditions → Winner)', fontsize=12)

# Adjust layout to make sure tall labels fit
plt.yticks(fontsize=10) # Smaller font for complex labels
plt.tight_layout()

plt.savefig(OUTPUT_BAR, dpi=300)
print(f"✅ Saved: {OUTPUT_BAR}")


# --- CHART 2: THE TIMELINE HEATMAP ---
print("\nGenerating Timeline Heatmap...")

# We want to visualize the Top 20 rules to see their consistency over years
top_20_names = df.sort_values(by='lift', ascending=False).drop_duplicates(subset='rule_name').head(20)['rule_name']
df_filtered = df[df['rule_name'].isin(top_20_names)]

# Pivot: Rows=Rule, Cols=Year, Values=Lift
heatmap_data = df_filtered.pivot_table(index='rule_name', columns='year', values='lift', aggfunc='max')

# Sort heatmap rows by average lift so the worst offenders are at the top
heatmap_data['mean'] = heatmap_data.mean(axis=1)
heatmap_data = heatmap_data.sort_values('mean', ascending=False).drop('mean', axis=1)

plt.figure(figsize=(18, 22))
sns.heatmap(
    heatmap_data, 
    cmap='OrRd',       # Orange to Red color scale
    annot=True,        # Show the Lift numbers
    fmt=".0f",         # No decimals to save space
    linewidths=0.5,    # Grid lines
    linecolor='gray',
    cbar_kws={'label': 'Lift Score'}
)

plt.title('Timeline of Corruption Risk (When were they active?)', fontsize=16, fontweight='bold')
plt.ylabel('Agency → Supplier Pattern', fontsize=12)
plt.xlabel('Fiscal Year', fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_HEATMAP, dpi=300)
print(f"✅ Saved: {OUTPUT_HEATMAP}")

print("\nAnalysis Complete. Check the 'results/' folder for images.")
