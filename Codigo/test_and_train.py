import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import glob
import os
import numpy as np

INPUT_PATH = "c:/Users/diego/Downloads/COMCAIIAM/archive/"
OUTPUT_PATH = "c:/Users/diego/Downloads/COMCAIIAM/processed_data/"
MODEL_PATH = "c:/Users/diego/Downloads/COMCAIIAM/models/"

ROW_LIMIT = 50000 

DROP_COLS = [
    'Flow ID', 'Source IP', 'Src IP', 'Source Port', 
    'Destination IP', 'Dst IP', 'Destination Port', 
    'Timestamp', 'Date', 'Time'
]

SEED = 42

for p in [OUTPUT_PATH, MODEL_PATH]:
    if not os.path.exists(p):
        os.makedirs(p)
        print(f"Created folder: {p}")

all_files = glob.glob(INPUT_PATH + "*.csv")
print(f"Found {len(all_files)} files. Starting Pipeline...\n")

for filename in all_files:
    file_short = os.path.basename(filename)
    print(f"Processing {file_short}...")
    
    try:
        df = pd.read_csv(filename)

        if len(df) > ROW_LIMIT:
            print(f"  -> Balancing: Reducing {len(df)} rows to {ROW_LIMIT}...")
            df = df.sample(n=ROW_LIMIT, random_state=SEED)
        else:
            print(f"  -> Balancing: Kept all {len(df)} rows.")

        df.drop(columns=DROP_COLS, inplace=True, errors='ignore')
        df.fillna(0, inplace=True)

        target_col = df.columns[-1] 
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.2, 
            random_state=SEED, 
            stratify=y
        )
        
        scaler = StandardScaler()
        
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        
        scaler.fit(X_train[numeric_cols])
        
        X_train[numeric_cols] = scaler.transform(X_train[numeric_cols])
        X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

        X_train.to_csv(f"{OUTPUT_PATH}X_train_{file_short}", index=False)
        X_test.to_csv(f"{OUTPUT_PATH}X_test_{file_short}", index=False)
        y_train.to_csv(f"{OUTPUT_PATH}y_train_{file_short}", index=False)
        y_test.to_csv(f"{OUTPUT_PATH}y_test_{file_short}", index=False)
        
        scaler_name = f"{MODEL_PATH}scaler_{file_short.replace('.csv','.pkl')}"
        joblib.dump(scaler, scaler_name)
        
        print(f"  -> Done! Saved processed files to {OUTPUT_PATH}")

    except Exception as e:
        print(f"  ERROR with {file_short}: {e}")

print("\nPipeline Complete! Your data is Balanced, Cleaned, Split, and Scaled.")