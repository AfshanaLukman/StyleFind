import pandas as pd
import random
import shutil
from pathlib import Path

# Folder paths
labels_file = Path("labels.csv")
images_folder = Path("dataset/processed_images")
output_folder = Path("dataset/split")

# Read image labels
df = pd.read_csv(labels_file)

# Remove old split folders if they exist
if output_folder.exists():
    shutil.rmtree(output_folder)

output_folder.mkdir(parents=True)

# Random seed ensures the same split every time
rng = random.Random(42)

split_data = {
    "train": [],
    "validation": [],
    "test": []
}

# Split each category separately
for category, group in df.groupby("category"):

    records = group.to_dict("records")
    rng.shuffle(records)

    total = len(records)

    train_end = int(total * 0.70)
    validation_end = train_end + int(total * 0.15)

    split_data["train"].extend(records[:train_end])
    split_data["validation"].extend(records[train_end:validation_end])
    split_data["test"].extend(records[validation_end:])

    print(f"{category}: {total} images split")

# Copy images into their respective folders
for split_name, records in split_data.items():

    for record in records:
        image_name = record["image_name"]
        category = record["category"]

        source = images_folder / image_name
        destination_folder = output_folder / split_name / category

        destination_folder.mkdir(parents=True, exist_ok=True)

        if source.exists():
            shutil.copy2(source, destination_folder / image_name)
        else:
            print(f"Missing image: {image_name}")

    # Save a CSV file for each split
    pd.DataFrame(records).to_csv(
        output_folder / f"{split_name}.csv",
        index=False
    )

# Display final counts
print("\nDataset splitting completed!")
for split_name, records in split_data.items():
    print(f"{split_name}: {len(records)} images")

print(f"Total images: {sum(len(records) for records in split_data.values())}")