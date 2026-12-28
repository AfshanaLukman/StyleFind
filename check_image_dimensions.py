import os
from PIL import Image
from collections import Counter

image_folder = "dataset/filtered_images"

dimensions = Counter()
total_images = 0
invalid_images = 0

for filename in os.listdir(image_folder):
    if filename.lower().endswith(".jpg"):
        image_path = os.path.join(image_folder, filename)

        try:
            with Image.open(image_path) as img:
                dimensions[img.size] += 1
                total_images += 1

        except Exception:
            invalid_images += 1

print("Total valid images:", total_images)
print("Invalid images:", invalid_images)

print("\nImage dimensions:")
for size, count in dimensions.most_common(10):
    print(size, ":", count)