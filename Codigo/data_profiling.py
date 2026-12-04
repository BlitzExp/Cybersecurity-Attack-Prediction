import pandas as pd
import glob
from ydata_profiling import ProfileReport
import os

path = "c:/Users/diego/Downloads/COMCAIIAM/archive/"
all_files = glob.glob(path + "*.csv")

for filename in all_files:
    file_short = os.path.basename(filename)

    print(f"Reading {file_short}...")
    df = pd.read_csv(filename)

    if len(df) > 10000:
        print(f"Dataset has {len(df)} rows. Sampling 10,000 for profiling...")
        df_sample = df.sample(n=10000, random_state=42)
    else:
        df_sample = df

    print("Generating HTML report... (This might take a minute)")
    profile = ProfileReport(df_sample, title=f"Profiling Report: {file_short}", minimal=True)

    output_file = f"Report_{file_short.replace('.csv', '')}.html"
    profile.to_file(output_file)

    print(f"Done! Open '{output_file}' in your browser.")