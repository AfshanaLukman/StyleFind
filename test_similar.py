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


# Test: Similar endpoint should return five images
def test_similar_returns_five_images():
    image = create_test_image()

    with TestClient(app) as client:
        response = client.post(
            "/similar",
            files={"file": ("shirt.jpg", image, "image/jpeg")}
        )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Similar images found successfully!"
    assert len(data["results"]) == 5

    for result in data["results"]:
        assert "image_path" in result
        assert "similarity" in result
        assert isinstance(result["similarity"], float)
        assert -1 <= result["similarity"] <= 1