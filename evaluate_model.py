import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

from sklearn.metrics import classification_report

# Test dataset path
test_dir = "dataset/split/test"

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load test images
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# Load the trained CNN model
model = tf.keras.models.load_model("models/stylefind_cnn.keras")

# Predict clothing categories
predictions = model.predict(test_data)

predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_data.classes

# Get category names
class_labels = list(test_data.class_indices.keys())

# Generate classification report
report = classification_report(
    true_classes,
    predicted_classes,
    target_names=class_labels
)

print("\nClassification Report:")
print(report)

# Save classification report to a text file
with open("results/classification_report.txt", "w") as file:
    file.write(report)

print("\nClassification report saved successfully!")