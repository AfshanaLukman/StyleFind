
import os
import numpy as np
from skimage.io import imread

from image_preprocessing import extract_hog_features


# Folder containing training images
TRAIN_DIR = "dataset/split/train"

# File where HOG features and image paths will be saved
OUTPUT_FILE = "models/hog_features.npz"

# Supported image formats
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def save_hog_features():
    features = []
    filenames = []

    # Visit each clothing category folder
    for category in sorted(os.listdir(TRAIN_DIR)):
        category_path = os.path.join(TRAIN_DIR, category)

        if not os.path.isdir(category_path):
            continue

        print(f"Processing category: {category}")

        # Visit each image in the category
        for filename in sorted(os.listdir(category_path)):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue

            image_path = os.path.join(category_path, filename)

            try:
                image = imread(image_path)

                # Extract HOG features using shared preprocessing
                image_features = extract_hog_features(image)

                features.append(image_features)

                # Save the relative image path
                filenames.append(
                    os.path.relpath(image_path).replace("\\", "/")
                )

            except Exception as error:
                print(f"Skipping {image_path}: {error}")

    # Create the output folder if it does not exist
    os.makedirs("models", exist_ok=True)

    # Save features and corresponding image paths together
    np.savez_compressed(
        OUTPUT_FILE,
        features=np.array(features, dtype=np.float32),
        filenames=np.array(filenames, dtype=str)
    )

    print("\nHOG feature extraction completed!")
    print(f"Images processed: {len(filenames)}")
    print(f"Feature shape: {np.array(features).shape}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    save_hog_features()
