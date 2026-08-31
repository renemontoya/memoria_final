import csv
import os

metadata_path = '../data/raw/metadata.csv'
images_path = '../data/raw/dataset_descargado'

# Get all unique IDs from the CSV
csv_ids = set()
with open(metadata_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if 'Id' in row:
            csv_ids.add(row['Id'].strip())

print(f"Total unique IDs in CSV: {len(csv_ids)}")

# Get all unique IDs from downloaded images
image_ids = set()
for root, dirs, files in os.walk(images_path):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            tree_id = file.split('-')[0]
            image_ids.add(tree_id)

print(f"Total unique IDs in downloaded images: {len(image_ids)}")

# Calculate intersection
intersection = csv_ids.intersection(image_ids)
print(f"Total matching IDs (Trees with both metadata and images): {len(intersection)}")

if intersection:
    print(f"Sample matches: {list(intersection)[:10]}")
else:
    print("NO MATCHES FOUND.")
