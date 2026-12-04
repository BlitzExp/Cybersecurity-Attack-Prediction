import pandas as pd
import glob
import os

category_map = {
    'Recon': ['Recon Port Scan.csv', 'Recon Vulnerability Scan.csv', 'Recon OS Scan.csv', 'Recon Ping Sweep.csv'],
    'DoS': ['DoS TCP Flood.csv', 'DoS UDP Flood.csv', 'DoS ICMP Flood.csv'],
    'DDoS': ['DDoS ICMP Flood.csv', 'DDoS UDP Flood.csv'],
    'MQTT': ['MQTT Malformed.csv', 'MQTT DoS Connect Flood.csv', 'MQTT DoS Publish Flood.csv', 'MQTT DDoS Publish Flood.csv'],
    'Benign': ['Benign Traffic.csv'],
    'MITM': ['MITM ARP Spoofing.csv']
}

path = "c:/Users/diego/Downloads/COMCAIIAM/archive/"
all_files = glob.glob(path + "*.csv")

stats_list = []

for filename in all_files:
    df_temp = pd.read_csv(filename, usecols=[0])
    
    file_short = os.path.basename(filename)
    
    assigned_group = "Unknown"
    for group, files in category_map.items():
        if file_short in files:
            assigned_group = group
            break
            
    stats_list.append({
        'Filename': file_short,
        'Group': assigned_group,
        'Count': len(df_temp)
    })

df_stats = pd.DataFrame(stats_list)
print("=== Class Count Table ===")
print(df_stats)

print("\n=== Summary by Group ===")
print(df_stats.groupby('Group')['Count'].sum())