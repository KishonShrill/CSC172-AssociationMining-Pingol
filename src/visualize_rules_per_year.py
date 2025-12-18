import warnings
# Silence annoying warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
RESULTS_DIR = os.path.join(project_root, 'results')

# Auto-detect which file to use
if os.path.exists(os.path.join(RESULTS_DIR, 'all_years_rules_apriori.pkl')):
    INPUT_FILE = os.path.join(RESULTS_DIR, 'all_years_rules_apriori.pkl')
    print("ℹ️  Using Apriori Results.")
else:
    INPUT_FILE = os.path.join(RESULTS_DIR, 'all_years_rules.pkl')
    print("ℹ️  Using FP-Growth Results.")

# Output Config
OUTPUT_BAR = os.path.join(RESULTS_DIR, 'top_10_red_flags.png')
OUTPUT_HEATMAP = os.path.join(RESULTS_DIR, 'corruption_timeline_heatmap.png')
OUTPUT_SCATTER = os.path.join(RESULTS_DIR, 'rules_scatter_plot_global.png')
YEARLY_SCATTER_DIR = os.path.join(RESULTS_DIR, 'yearly_scatters')
os.makedirs(YEARLY_SCATTER_DIR, exist_ok=True)

# --- CONFIGURATION ---
sns.set_theme(style="whitegrid")

print("--- STARTING VISUALIZATION ANALYSIS ---")

# 1. LOAD DATA
if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: {INPUT_FILE} not found.")
    print("👉 You must run 'src/mining_yearly.py' first.")
    exit()

df = pd.read_pickle(INPUT_FILE)
print(f"Loaded {len(df):,} rules from {df['year'].min()} to {df['year'].max()}.")

# 2. CLEAN LABELS (Icon Version)
def make_readable_label(row):
    antecedents = list(row['antecedents'])
    
    # Priority: Org (0), Loc (1), Amt (2), Cat (3)
    def clean_item(item):
        s = str(item)
        if s.startswith("Org:"): return (0, s.replace("Org: ", "🏛️ ")) 
        if s.startswith("Loc:"): return (1, s.replace("Loc: ", "📍 ")) 
        if s.startswith("Amt:"): return (2, s.replace("Amt: ", "💰 ")) 
        if s.startswith("Cat:"): return (3, s.replace("Cat: ", "📦 ")) 
        return (4, s) 

    antecedents.sort(key=lambda x: clean_item(x)[0])
    ant_parts = [clean_item(x)[1] for x in antecedents]
    ant_label = "\n".join(ant_parts) 

    con = list(row['consequents'])[0]
    con = str(con).replace("Supplier: ", "👤 ")
    con = con.replace("INCORPORATED", "").replace("CORPORATION", "").replace("INC.", "").replace("CORP.", "")
    
    return f"{ant_label}\n⬇\n{con.strip()}"

df['rule_name'] = df.apply(make_readable_label, axis=1)

# ==========================================
# CHART 2: THE TIMELINE HEATMAP
# ==========================================
print("\nGenerating Timeline Heatmap...")

years = sorted(df['year'].unique())
top_rules_per_year = []

for year in years:
    year_rules = df[df['year'] == year].sort_values(by='lift', ascending=False).head(5)
    top_rules_per_year.append(year_rules)

combined_df = pd.concat(top_rules_per_year)
selected_rule_names = combined_df['rule_name'].unique()

print(f"Selected {len(selected_rule_names)} unique rules ensuring coverage for years: {years}")

df_filtered = df[df['rule_name'].isin(selected_rule_names)]
heatmap_data = df_filtered.pivot_table(index='rule_name', columns='year', values='lift', aggfunc='max')
heatmap_data['mean'] = heatmap_data.mean(axis=1)
heatmap_data = heatmap_data.sort_values('mean', ascending=False).drop('mean', axis=1)

plt.figure(figsize=(14, len(heatmap_data) * 0.6 + 2)) 
sns.heatmap(heatmap_data, cmap='OrRd', annot=True, fmt=".0f", linewidths=0.5, linecolor='gray', cbar_kws={'label': 'Lift Score'})

plt.title('Timeline of Corruption Risk (Top 5 Rules Per Year)', fontsize=16, fontweight='bold')
plt.ylabel('Agency → Supplier Pattern', fontsize=12)
plt.xlabel('Fiscal Year', fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_HEATMAP, dpi=300)
print(f"✅ Saved: {OUTPUT_HEATMAP}")


# ==========================================
# CHART 3: GLOBAL SCATTER PLOT
# ==========================================
print("\nGenerating Global Scatter Plot...")

if 'support' in df.columns:
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df, x='support', y='confidence', size='lift', hue='lift', sizes=(20, 200), palette='viridis', alpha=0.7, edgecolor='black')

    top_3 = df.sort_values(by='lift', ascending=False).drop_duplicates(subset='rule_name').head(3)
    for i, row in top_3.iterrows():
        simple_label = row['rule_name'].replace('\n', ' ').replace('⬇', '→')
        plt.text(row['support'], row['confidence'] + 0.005, simple_label[:50] + "...", horizontalalignment='left', size='x-small', color='red', weight='bold')

    plt.title('Global Association Rules Map (All Years)', fontsize=16, fontweight='bold')
    plt.xlabel('Support (Frequency)', fontsize=12)
    plt.ylabel('Confidence (Predictability)', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0., title='Lift Score')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_SCATTER, dpi=300)
    print(f"✅ Saved: {OUTPUT_SCATTER}")

# ==========================================
# CHART 4: YEARLY DASHBOARDS (FIXED)
# ==========================================
print("\nGenerating Yearly Dashboards (Scatter + Table)...")

if 'support' in df.columns:
    unique_years = sorted(df['year'].unique())
    
    for year in unique_years:
        df_year = df[df['year'] == year]
        
        if df_year.empty: continue

        # Create a layout with 2 columns: Scatter (Left) and Table (Right)
        fig = plt.figure(figsize=(22, 12)) # Increased size for safety
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.1) # Less gap between plots

        # --- LEFT: SCATTER PLOT ---
        ax_scatter = fig.add_subplot(gs[0])
        
        sns.scatterplot(
            data=df_year, 
            x='support', 
            y='confidence', 
            size='lift', 
            hue='lift', 
            sizes=(50, 400),
            palette='viridis', 
            alpha=0.7, 
            edgecolor='black',
            ax=ax_scatter
        )

        ax_scatter.set_title(f'Corruption Risk Map - {year}', fontsize=20, fontweight='bold')
        ax_scatter.set_xlabel('Support (Frequency)', fontsize=14)
        ax_scatter.set_ylabel('Confidence (Predictability)', fontsize=14)
        ax_scatter.grid(True, linestyle='--', alpha=0.5)
        ax_scatter.legend(title='Lift Score', loc='upper right', frameon=True)

        # --- RIGHT: TOP 5 TABLE ---
        ax_table = fig.add_subplot(gs[1])
        ax_table.axis('off') 
        
        # Prepare Data
        top_5_year = df_year.sort_values(by='lift', ascending=False).drop_duplicates(subset='rule_name').head(5)
        
        table_data = []
        for _, row in top_5_year.iterrows():
            parts = row['rule_name'].split('⬇')
            ant_raw = parts[0].strip() if len(parts) > 0 else ""
            cons_raw = parts[1].strip() if len(parts) > 1 else ""
            lift_val = f"{row['lift']:.1f}"
            table_data.append([ant_raw, cons_raw, lift_val])

        columns = ("Conditions", "Winner", "Lift")
        
        # Create Table
        the_table = ax_table.table(
            cellText=table_data,
            colLabels=columns,
            loc='center',
            cellLoc='left',
            colLoc='left',
            edges='horizontal' # Cleaner look
        )
        
        # Styling
        the_table.auto_set_font_size(False)
        the_table.set_fontsize(12)
        the_table.scale(1, 4.5) # Vertical stretch
        
        # Header Styling
        for (row, col), cell in the_table.get_celld().items():
            cell.set_edgecolor('white') # Remove harsh borders
            if row == 0:
                cell.set_text_props(weight='bold', color='white', fontsize=14)
                cell.set_facecolor('#40466e')
            else:
                cell.set_text_props(wrap=True) # Ensure text wrapping
                cell.set_facecolor('#f5f5f5' if row % 2 == 0 else 'white') # Zebra striping

        ax_table.set_title(f"Top 5 Red Flags ({year})", fontsize=18, fontweight='bold', pad=20)

        # Save BEFORE showing
        out_path = os.path.join(YEARLY_SCATTER_DIR, f'dashboard_{year}.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight') # bbox_inches='tight' fixes cropping
        print(f"   ✅ Saved Dashboard: {out_path}")
        
        plt.close(fig) # Clear memory (Do not use plt.show())


print("\n🎉 All Visualizations Complete!")
