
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

    print("HOG + SVM model loaded successfully!")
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
