import os
import numpy as np
import joblib

from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.feature import hog
from skimage.io import imread
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Dataset folders
TRAIN_DIR = "dataset/split/train"
VALIDATION_DIR = "dataset/split/validation"

IMG_SIZE = (128, 128)


def extract_features(data_dir):
    features = []
    labels = []

    for category in sorted(os.listdir(data_dir)):
        category_path = os.path.join(data_dir, category)

        if not os.path.isdir(category_path):
            continue

        print(f"Processing: {category}")

        for image_name in os.listdir(category_path):
            image_path = os.path.join(category_path, image_name)

            try:
                image = imread(image_path)

                # Convert to RGB if necessary
                if image.ndim == 2:
                    gray_image = image
                else:
                    image = image[:, :, :3]
                    gray_image = rgb2gray(image)

                # Resize image to a fixed size
                gray_image = resize(gray_image, IMG_SIZE, anti_aliasing=True)
                # Extract HOG features
                feature = hog(
                    gray_image,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys"
                    )

                features.append(feature)
                labels.append(category)

            except Exception as error:
                print(f"Skipping {image_name}: {error}")

    return np.array(features), np.array(labels)


print("Extracting training features...")
X_train, y_train = extract_features(TRAIN_DIR)

print("\nExtracting validation features...")
X_val, y_val = extract_features(VALIDATION_DIR)

# Encode category names
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_val_encoded = label_encoder.transform(y_val)

# Train SVM
print("\nTraining HOG + SVM model...")
svm_model = LinearSVC(
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

svm_model.fit(X_train, y_train_encoded)

# Save trained SVM model and label encoder
os.makedirs("models", exist_ok=True)

joblib.dump(svm_model, "models/hog_svm_model.pkl")
joblib.dump(label_encoder, "models/hog_svm_label_encoder.pkl")

print("SVM model and label encoder saved successfully!")

# Make predictions
print("\nEvaluating model...")
predictions = svm_model.predict(X_val)

# Calculate accuracy
accuracy = accuracy_score(y_val_encoded, predictions)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

# Calculate recall for each category
report = classification_report(
    y_val_encoded,
    predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
)

print("\nRecall and Classification Report:")
print(report)

# Save results
os.makedirs("results", exist_ok=True)

with open("results/hog_svm_report.txt", "w") as file:
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write("Recall and Classification Report:\n")
    file.write(report)

print("\nResults saved to results/hog_svm_report.txt")
