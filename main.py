import os
import pandas as pd

file_path = os.path.join('assets', 'philgeps.parquet')

try:
    df = pd.read_parquet(file_path, engine='pyarrow')

    # 1. View the first 5 rows to see what the data looks like
    print("--- First 5 Rows ---")
    print(df.head())
    
    # 2. Check data types nad total count (helps find missing data)
    print("\n--- Dataset Info (Columns & Types) ---")
    print(df.info())
    
    # 3. Get a list of all column headers
    print("\n--- Column Names ---")
    print(df.columns.tolist())

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")
