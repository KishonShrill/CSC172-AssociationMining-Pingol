import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import os
import re

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
INPUT_FILE = os.path.join(project_root, 'results', 'association_rules.csv')
OUTPUT_SCATTER = os.path.join(project_root, 'results', 'rules_scatter.png')
OUTPUT_NETWORK = os.path.join(project_root, 'results', 'rules_network.png')

# Load Rules
print("Loading rules...")
try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print("Error: Rules file not found. Run mining_safe.py first.")
    exit()

# --- PLOT 1: SCATTER PLOT (Support vs Confidence) ---
print("Generating Scatter Plot...")
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df, 
    x='support', 
    y='confidence', 
    hue='lift', 
    palette='viridis', 
    size='lift', 
    sizes=(20, 200),
    alpha=0.7
)
plt.title('Association Rules: Support vs Confidence (Color = Lift)')
plt.xlabel('Support (Frequency)')
plt.ylabel('Confidence (Reliability)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Lift')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_SCATTER)
print(f"Saved: {OUTPUT_SCATTER}")

# --- PLOT 2: NETWORK GRAPH (Top 10 Suspicious Rules) ---
print("Generating Network Graph...")

# Helper to clean up names for the chart
def clean_label(s):
    # Extract text inside frozenset({...}) and remove prefixes for cleaner view
    items = re.findall(r"'(.*?)'", s)
    cleaned_items = []
    for item in items:
        # Remove "Org:", "Loc:", "Supplier:" prefixes to save space
        item = re.sub(r'^(Org|Loc|Supplier|Cat|Amt): ', '', item)
        # Shorten long names
        item = item.replace('DEPARTMENT OF HEALTH', 'DOH')
        item = item.replace('TREATMENT AND REHABILITATION CENTER', 'REHAB')
        item = item.replace('MUNICIPALITY OF ', '')
        cleaned_items.append(item)
    return "\n+\n".join(cleaned_items)

# Filter for the "Juicy" rules (High Lift)
top_rules = df.sort_values(by='lift', ascending=False).head(10)

G = nx.DiGraph()

for i, row in top_rules.iterrows():
    ant = clean_label(row['antecedents'])
    con = clean_label(row['consequents'])
    lift = row['lift']
    
    # Add to graph
    G.add_edge(ant, con, weight=lift, label=f"Lift: {lift:.0f}")

plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, k=0.5, seed=42) # Seed for consistent layout

# Draw Nodes
nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='lightblue', edgecolors='black')
# Draw Edges
nx.draw_networkx_edges(G, pos, width=2, alpha=0.6, edge_color='gray', arrowsize=20)
# Draw Labels
nx.draw_networkx_labels(G, pos, font_size=8, font_family='sans-serif')
# Draw Edge Labels (Lift Values)
edge_labels = nx.get_edge_attributes(G, 'label')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

plt.title('Top 10 "Red Flag" Association Rules (Network Graph)')
plt.axis('off') # Hide axis
plt.tight_layout()
plt.savefig(OUTPUT_NETWORK)
print(f"Saved: {OUTPUT_NETWORK}")
