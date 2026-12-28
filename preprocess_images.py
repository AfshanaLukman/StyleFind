import os
from PIL import Image

# Input and output folders
input_folder = "dataset/filtered_images"
output_folder = "dataset/processed_images"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Target image size
image_size = (128, 128)

processed = 0
failed = 0

# Process each image
for filename in os.listdir(input_folder):

    if filename.lower().endswith(".jpg"):

        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        try:
            with Image.open(input_path) as img:
                img = img.convert("RGB")
                img = img.resize(image_size)
                img.save(output_path)

                processed += 1

        except Exception:
            failed += 1

print("Image preprocessing completed!")
print("Images processed:", processed)
print("Images failed:", failed)