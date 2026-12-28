import pandas as pd
import os

# Load dataset information
df = pd.read_csv("styles.csv", on_bad_lines="skip")

# Select 10 clothing categories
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

# Filter selected categories
filtered_df = df[df["articleType"].isin(selected_categories)]

# Processed image folder
image_folder = "dataset/processed_images"

# Store image names and category labels
labels = []

for _, row in filtered_df.iterrows():

    image_name = f"{row['id']}.jpg"
    image_path = os.path.join(image_folder, image_name)

    if os.path.exists(image_path):
        labels.append({
            "image_name": image_name,
            "category": row["articleType"]
        })

# Create labels DataFrame
labels_df = pd.DataFrame(labels)

# Save labels CSV in the main project folder
labels_df.to_csv("labels.csv", index=False)

print("Category labels created successfully!")
print("Total labeled images:", len(labels_df))

print("\nImages in each category:")
print(labels_df["category"].value_counts())

print("\nLabels saved in labels.csv")