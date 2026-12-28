import pandas as pd
import os

# Load CSV file
df = pd.read_csv("styles.csv", on_bad_lines="skip")

# Select the 10 categories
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

# Image folder
image_folder = "dataset/filtered_images"

print("Category-wise Image Verification\n")

total_available = 0

for category in selected_categories:

    category_df = filtered_df[
        filtered_df["articleType"] == category
    ]

    available = 0

    for product_id in category_df["id"]:
        image_name = f"{product_id}.jpg"
        image_path = os.path.join(image_folder, image_name)

        if os.path.exists(image_path):
            available += 1

    missing = len(category_df) - available
    total_available += available

    print(f"{category}:")
    print(f"  Expected images: {len(category_df)}")
    print(f"  Available images: {available}")
    print(f"  Missing images: {missing}\n")

print("Total available images:", total_available)