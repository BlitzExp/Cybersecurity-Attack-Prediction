import csv
import os
import shutil

file_path = 'DoS TCP Flood.csv'
temp_file = 'DoS_TCP_Flood_temp.csv'

# Using a set for lightning-fast lookups
columns_to_nuke = {
    'Protocol', 'Fwd Packet Length Min', 'Bwd Packet Length Min',
    'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
    'Packet Length Min', 'FIN Flag Count', 'SYN Flag Count',
    'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count',
    'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg',
    'Bwd Bytes/Bulk Avg', 'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg',
    'Attack Name', 'Label'
}

print(f"Streaming {file_path} line-by-line to save RAM...")

# Open the heavy file to read, and a temp file to write
with open(file_path, 'r', newline='', encoding='utf-8') as infile, \
     open(temp_file, 'w', newline='', encoding='utf-8') as outfile:
    
    reader = csv.reader(infile)
    writer = csv.writer(outfile)
    
    # Grab the headers first
    headers = next(reader)
    
    # Find the exact index positions of the columns we actually want to KEEP
    keep_indices = [i for i, col in enumerate(headers) if col.strip() not in columns_to_nuke]
    
    # Write the new, clean header row
    writer.writerow([headers[i] for i in keep_indices])
    
    # Stream and filter the remaining 2 million rows one by one
    for row in reader:
        # Basic safety check to ignore malformed rows
        if len(row) == len(headers): 
            writer.writerow([row[i] for i in keep_indices])

print("Overwriting the original file...")
# Instantly replace the original file with our cleaned temp file
shutil.move(temp_file, file_path)

print("Done. Columns dropped, file is safe, and your RAM is untouched.")