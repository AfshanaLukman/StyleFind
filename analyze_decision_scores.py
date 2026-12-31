
import os
import numpy as np
import pandas as pd
import joblib

from skimage.io import imread
from image_preprocessing import extract_hog_features


VALIDATION_DIR = "dataset/split/validation"
IMAGE_DIR = "myntradataset/images"
CSV_PATH = "myntradataset/styles.csv"

UNSUPPORTED_CATEGORIES = [
    "Skirts",
    "Sports Shoes",
    "Sunglasses",
    "Wallets",
    "Shorts",
    "Trousers",
    "Backpacks"
]

model = joblib.load("models/hog_svm_model.pkl")


def get_max_score(image_path):
    image = imread(image_path)
    features = extract_hog_features(image)

    scores = model.decision_function(
        features.reshape(1, -1)
    )

    return float(np.max(scores))


# Collect supported validation scores
supported_scores = []

for category in sorted(os.listdir(VALIDATION_DIR)):
    category_path = os.path.join(VALIDATION_DIR, category)

    if not os.path.isdir(category_path):
        continue

    for image_name in os.listdir(category_path):
        image_path = os.path.join(category_path, image_name)

        try:
            supported_scores.append(get_max_score(image_path))
        except Exception as error:
            print(f"Skipping {image_name}: {error}")


# Collect unsupported image scores
df = pd.read_csv(CSV_PATH, on_bad_lines="skip")
unsupported_scores = []
print("\nUNSUPPORTED CATEGORY SCORES")

for category in UNSUPPORTED_CATEGORIES:

    category_scores = []

    rows = df[df["articleType"] == category].head(100)

    for image_id in rows["id"]:

        image_path = os.path.join(
            IMAGE_DIR,
            f"{int(image_id)}.jpg"
        )

        if not os.path.exists(image_path):
            continue

        try:
         score = get_max_score(image_path)
         category_scores.append(score)
         unsupported_scores.append(score)

        except Exception as error:
            print(f"Skipping {image_id}: {error}")

    if category_scores:
        print(f"\n{category}")
        print(f"Images: {len(category_scores)}")
        print(f"Minimum: {np.min(category_scores):.4f}")
        print(f"Median: {np.median(category_scores):.4f}")
        print(f"Maximum: {np.max(category_scores):.4f}")

        detected = np.mean(
            np.array(category_scores) < 0.10
        ) * 100

        print(f"Detected at threshold 0.10: {detected:.2f}%")

# Supported validation score distribution
print("\nSUPPORTED VALIDATION IMAGES")
print(f"Total: {len(supported_scores)}")

for percentile in [1, 5, 10, 20, 50]:
    print(
        f"{percentile}th percentile: "
        f"{np.percentile(supported_scores, percentile):.4f}"
    )
# Compare possible thresholds
print("\nTHRESHOLD COMPARISON")

thresholds = [
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.50,
    0.75,
    1.0
]
for threshold in thresholds:

    supported_rejected = np.mean(
        np.array(supported_scores) < threshold
    ) * 100

    unsupported_detected = np.mean(
        np.array(unsupported_scores) < threshold
    ) * 100

    print(f"\nThreshold: {threshold}")
    print(f"Supported images rejected: {supported_rejected:.2f}%")
    print(f"Unsupported images detected: {unsupported_detected:.2f}%")
