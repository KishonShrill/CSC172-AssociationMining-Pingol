import pandas as pd
import os

INPUT_FILE = os.path.join('assets', 'philgeps.parquet')

print("Loading dataset...")
# Load only relevant columns to be fast
df = pd.read_parquet(INPUT_FILE, columns=['award_date', 'organization_name', 'awardee_name', 'contract_amount'])

# Convert to datetime
df['award_date'] = pd.to_datetime(df['award_date'])

# Filter for "Future" dates (beyond current actual year)
future_mask = df['award_date'].dt.year > 2025
future_rows = df[future_mask]

print(f"\n--- 🕵️ FOUND {len(future_rows)} RECORDS FROM THE FUTURE ---")

if not future_rows.empty:
    print(future_rows.sort_values(by='award_date', ascending=False).head(10))
    
    print("\n--- Year Distribution of Future Errors ---")
    print(future_rows['award_date'].dt.year.value_counts())
else:
    print("No future dates found. Maybe they were filtered out already?")
