
import os
import uuid
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="StyleFind API")

UPLOAD_DIR = "uploads"
MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG"
}


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    # Check file extension
    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG files are allowed."
        )

    # Read maximum 5 MB + 1 byte
    contents = await file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB."
        )

    # Verify actual image content
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format != ALLOWED_EXTENSIONS[extension]:
                raise HTTPException(
                    status_code=400,
                    detail="File extension does not match image format."
                )

            image.verify()

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # Generate a unique filename
    new_filename = f"{uuid.uuid4().hex}{extension}"

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_path = os.path.join(UPLOAD_DIR, new_filename)

    with open(file_path, "wb") as image_file:
        image_file.write(contents)

    return {
        "message": "Image uploaded successfully!",
        "filename": new_filename
    }
