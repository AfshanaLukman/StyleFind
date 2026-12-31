
import pandas as pd
import shutil
from pathlib import Path

# Original dataset locations
metadata_file = Path("myntradataset/styles.csv")
source_folder = Path("myntradataset/images")
output_folder = Path("dataset/filtered_images")

# Select the 10 project categories
selected_categories = [
    "Tshirts",
    "Shirts",
    "Casual Shoes",
    "Watches",
    "Kurtas",
    "Tops",
    "Handbags",
    "Heels",
    "Jeans",
    "Sarees"
]

# Load metadata
df = pd.read_csv(metadata_file, on_bad_lines="skip")

# Start with a clean output folder
if output_folder.exists():
    shutil.rmtree(output_folder)

output_folder.mkdir(parents=True, exist_ok=True)

# Copy images belonging to selected categories
filtered_count = 0
category_counts = {}

for _, row in df.iterrows():
    if row["articleType"] not in selected_categories:
        continue

    image_name = f"{int(row['id'])}.jpg"
    source_path = source_folder / image_name
    destination_path = output_folder / image_name

    if source_path.exists():
        shutil.copy2(source_path, destination_path)
        filtered_count += 1
        category = row["articleType"]
        category_counts[category] = category_counts.get(category, 0) + 1

print("Image filtering completed!")
print("Total filtered images:", filtered_count)
print("\nImages in each category:")

for category, count in sorted(category_counts.items()):
    print(f"{category}: {count}")
