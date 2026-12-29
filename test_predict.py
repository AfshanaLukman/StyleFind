
import io

from fastapi.testclient import TestClient
from PIL import Image

from main import app


def create_test_image():
    image = Image.new("RGB", (100, 100), color="red")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)
    return image_bytes


# Test 1: Valid image should return a predicted category
def test_predict_valid_image():
    image = create_test_image()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("shirt.jpg", image, "image/jpeg")}
        )

    assert response.status_code == 200
    assert "category" in response.json()
    assert response.json()["category"] in [
        "Casual Shoes",
        "Handbags",
        "Heels",
        "Jeans",
        "Kurtas",
        "Sarees",
        "Shirts",
        "Tops",
        "Tshirts",
        "Watches"
    ]


# Test 2: Invalid image should be rejected
def test_predict_invalid_image():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("fake.jpg", b"This is not an image", "image/jpeg")}
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."
