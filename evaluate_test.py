import os
import numpy as np
import joblib

from skimage.io import imread
from sklearn.metrics import accuracy_score, classification_report

from image_preprocessing import extract_hog_features


TEST_DIR = "dataset/split/test"
MODEL_PATH = "models/hog_svm_model.pkl"
ENCODER_PATH = "models/hog_svm_label_encoder.pkl"


def extract_test_features(data_dir):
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
                feature = extract_hog_features(image)

                features.append(feature)
                labels.append(category)

            except Exception as error:
                print(f"Skipping {image_name}: {error}")

    return np.array(features), np.array(labels)


# Load saved model and label encoder
print("Loading saved HOG + SVM model...")

svm_model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# Extract test features
print("\nExtracting test features...")

X_test, y_test = extract_test_features(TEST_DIR)

# Encode actual labels
y_test_encoded = label_encoder.transform(y_test)

# Predict using saved model
print("\nEvaluating test dataset...")

predictions = svm_model.predict(X_test)

# Calculate test accuracy
accuracy = accuracy_score(y_test_encoded, predictions)

# Generate classification report
report = classification_report(
    y_test_encoded,
    predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(report)

# Save results
os.makedirs("results", exist_ok=True)

with open("results/hog_svm_test_report.txt", "w") as file:
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write("Classification Report:\n")
    file.write(report)

print("\nResults saved to results/hog_svm_test_report.txt")