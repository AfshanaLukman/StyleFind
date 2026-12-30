
import os
import uuid
import joblib
import numpy as np

from contextlib import asynccontextmanager
from image_preprocessing import extract_hog_features
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model and label encoder once at startup
    app.state.svm_model = joblib.load("models/hog_svm_model.pkl")
    app.state.label_encoder = joblib.load(
        "models/hog_svm_label_encoder.pkl"
    )

    # Load saved HOG features and filenames once at startup
    with np.load("models/hog_features.npz") as saved_data:
        app.state.training_features = saved_data["features"]
        app.state.training_filenames = saved_data["filenames"]

    print("HOG + SVM model loaded successfully!")
    print("HOG similarity features loaded successfully!")

    yield


app = FastAPI(title="StyleFind API", lifespan=lifespan)

UPLOAD_DIR = "uploads"
MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG"
}


# Shared function for image validation
async def validate_image(file: UploadFile):

    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG files are allowed."
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB."
        )

    try:
        with Image.open(BytesIO(contents)) as image:

            if image.format != ALLOWED_EXTENSIONS[extension]:
                raise HTTPException(
                    status_code=400,
                    detail="File extension does not match image format."
                )

            image.load()

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    return contents, extension


# Upload image endpoint
@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    contents, extension = await validate_image(file)

    new_filename = f"{uuid.uuid4().hex}{extension}"

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_path = os.path.join(UPLOAD_DIR, new_filename)

    with open(file_path, "wb") as image_file:
        image_file.write(contents)

    return {
        "message": "Image uploaded successfully!",
        "filename": new_filename
    }


# Predict clothing category endpoint
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    contents, extension = await validate_image(file)

    with Image.open(BytesIO(contents)) as image:
        image_array = np.array(image.convert("RGB"))

    features = extract_hog_features(image_array)

    prediction = app.state.svm_model.predict(
        features.reshape(1, -1)
    )

    category = app.state.label_encoder.inverse_transform(
        prediction
    )[0]

    return {"category": category}
# Find five similar clothing images endpoint
@app.post("/similar")
async def find_similar_images(file: UploadFile = File(...)):

    # Validate uploaded image
    contents, extension = await validate_image(file)

    # Read uploaded image
    with Image.open(BytesIO(contents)) as image:
        image_array = np.array(image.convert("RGB"))

    # Extract HOG features
    query_features = extract_hog_features(image_array)

    # Calculate cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity

    similarities = cosine_similarity(
        query_features.reshape(1, -1),
        app.state.training_features
    )[0]

    # Find five highest similarity scores
    top_indices = np.argsort(similarities)[::-1][:5]

    results = []

    for index in top_indices:
        results.append({
            "image_path": str(app.state.training_filenames[index]),
            "similarity": round(float(similarities[index]), 4)
        })

    return {
        "message": "Similar images found successfully!",
        "results": results
    }