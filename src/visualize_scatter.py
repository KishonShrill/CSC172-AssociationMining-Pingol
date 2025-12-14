import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
INPUT_FILE = os.path.join(project_root, 'results', 'association_rules.csv')
OUTPUT_CHART = os.path.join(project_root, 'results', 'rules_scatter_annotated.png')

# Load Rules
print("Loading rules...")
try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print("Error: Rules file not found. Run mining_safe.py first.")
    exit()

# --- HELPER: CLEAN LABELS ---
def make_short_label(row):
    def clean(s):
        s = re.sub(r"[{'}frozenset()]", "", str(s))
        s = s.replace("Supplier: ", "").replace("Org: ", "").replace("Loc: ", "")
        replacements = {
            "DEPARTMENT OF HEALTH TREATMENT AND REHABILITATION CENTER": "DOH Rehab",
            "DEPARTMENT OF PUBLIC WORKS AND HIGHWAYS": "DPWH",
            "MUNICIPALITY OF TANAUAN LEYTE": "Tanauan LGU",
            "MUNICIPALITY OF": "LGU",
            "GENERAL MERCHANDISE": "Gen. Merch",
            "OFFICE EQUIPMENT SUPPLIES AND CONSUMABLES": "Office Supplies",
            "MEDICAL SUPPLIES": "Med. Supplies",
            "Micro (<50k)": "", "Small (50k-1M)": "", "INCORPORATED": "", "CORPORATION": ""
        }
        for old, new in replacements.items():
            s = s.replace(old, new)
        return s.strip()

    target = clean(row['consequents'])
    condition_raw = str(row['antecedents'])
    
    # Extract Organization or Location
    if "Org:" in condition_raw:
        try:
            condition = clean(condition_raw.split("Org: ")[1].split(",")[0])
        except IndexError:
             condition = clean(condition_raw)
    elif "Loc:" in condition_raw:
        try:
             condition = clean(condition_raw.split("Loc: ")[1].split(",")[0])
        except IndexError:
             condition = clean(condition_raw)
    else:
        condition = "Various"
        
    return f"{condition} -> {target}"

# Get Top 10 Rules for overlay
top_rules = df.sort_values(by='lift', ascending=False).head(10)

# --- PLOT GENERATION ---
print("Generating Final Scatter Plot...")
plt.figure(figsize=(12, 8))

# 1. Base Scatter Plot (All Rules) - Using Seaborn for the nice color mapping
sns.scatterplot(
    data=df, 
    x='support', 
    y='confidence', 
    hue='lift', 
    palette='viridis', 
    size='lift', 
    sizes=(20, 200),
    alpha=0.6,
    legend='brief'
)

# 2. Overlay Top 10 Rules (Red Stars)
plt.scatter(
    top_rules['support'],
    top_rules['confidence'],
    s=top_rules['lift'] * 0.5, # Adjust size to be visible but not huge
    color='red',
    marker='*',
    edgecolor='black',
    label='Top 10 "Red Flags"',
    zorder=10 # Draw on top
)

# 3. Add Annotations
for idx, row in top_rules.iterrows():
    label = make_short_label(row)
    plt.annotate(
        label,
        xy=(row['support'], row['confidence']),
        xytext=(20, 20),
        textcoords='offset points',
        fontsize=9,
        fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color='black')
    )

# 4. Final Polish
plt.title('Procurement Anomaly Detection: High Confidence & High Lift', fontsize=16, fontweight='bold')
plt.xlabel('Support (Frequency of Occurrence)', fontsize=12)
plt.ylabel('Confidence (Reliability of Pattern)', fontsize=12)

# Fix the legend (Seaborn makes a messy legend sometimes)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Lift Score')

plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save
plt.savefig(OUTPUT_CHART, dpi=300) # High quality
print(f"Saved: {OUTPUT_CHART}")
