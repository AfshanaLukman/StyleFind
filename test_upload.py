
import io

from fastapi.testclient import TestClient
from PIL import Image

from main import app

client = TestClient(app)


def create_test_image(image_format="JPEG"):
    image = Image.new("RGB", (100, 100), color="red")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format=image_format)
    image_bytes.seek(0)
    return image_bytes


# Test 1: Valid JPG image uploads successfully
def test_upload_valid_image():
    image = create_test_image("JPEG")

    response = client.post(
        "/upload",
        files={"file": ("shirt.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["message"] == "Image uploaded successfully!"


# Test 2: Wrong file type is rejected
def test_upload_wrong_file_type():
    response = client.post(
        "/upload",
        files={"file": ("document.txt", b"Hello", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only JPG and PNG files are allowed."


# Test 3: Image larger than 5 MB is rejected
def test_upload_large_image():
    large_file = b"x" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/upload",
        files={"file": ("large.jpg", large_file, "image/jpeg")}
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Image size must not exceed 5 MB."
# Test 4: Invalid image content is rejected even with a JPG filename
def test_upload_invalid_image_content():
    response = client.post(
        "/upload",
        files={"file": ("fake.jpg", b"This is not an image", "image/jpeg")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."
# Test 5: Half of a JPG image should be rejected
def test_upload_half_jpg_image():
    image = create_test_image("JPEG")
    data = image.getvalue()

    half_image = data[:len(data)//2]

    response = client.post(
        "/upload",
        files={"file": ("damaged.jpg", half_image, "image/jpeg")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."