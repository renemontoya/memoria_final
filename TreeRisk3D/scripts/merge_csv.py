import glob
import csv

out_path = '../data/raw/metadata.csv'
files = glob.glob('../csv/*.csv')

total_rows = 0

if files:
    with open(out_path, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        headers_written = False
        
        for file in files:
            with open(file, 'r', newline='', encoding='utf-8-sig') as infile:
                reader = csv.reader(infile)
                try:
                    headers = next(reader)
                except StopIteration:
                    continue  # Empty file
                
                if not headers_written:
                    writer.writerow(headers)
                    headers_written = True
                
                rows = list(reader)
                writer.writerows(rows)
                total_rows += len(rows)

    print(f"Merged {len(files)} files into {out_path}.")
    print(f"Total rows: {total_rows}")
else:
    print("No CSV files found in ../csv/")
