import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Validation dataset path
validation_dir = "dataset/split/validation"

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load validation images
validation_datagen = ImageDataGenerator(rescale=1.0 / 255)

validation_data = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# Load trained CNN model
model = tf.keras.models.load_model("models/stylefind_cnn.keras")

# Predict clothing categories
predictions = model.predict(validation_data)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = validation_data.classes

# Get category names
class_labels = list(validation_data.class_indices.keys())

# Generate classification report
report = classification_report(
    true_classes,
    predicted_classes,
    target_names=class_labels
)

print("\nValidation Classification Report:")
print(report)

# Generate confusion matrix
matrix = confusion_matrix(true_classes, predicted_classes)

print("\nConfusion Matrix:")
print(matrix)
# Save validation results
import os

os.makedirs("results", exist_ok=True)

with open("results/validation_report.txt", "w") as file:
    file.write("Validation Classification Report:\n")
    file.write(report)
    file.write("\n\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))

print("\nValidation results saved successfully!")