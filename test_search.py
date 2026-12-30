
import io
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from main import app


def create_test_image():
    image = Image.new("RGB", (100, 100), color="red")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)
    return image_bytes


# Test: Search endpoint should return category and five products
def test_search_returns_five_products():
    image = create_test_image()

    with TestClient(app) as client:
        response = client.post(
            "/search",
            files={"file": ("shirt.jpg", image, "image/jpeg")}
        )

        assert response.status_code == 200

        data = response.json()

        assert "category" in data
        assert data["category"] in app.state.label_encoder.classes_
        assert len(data["results"]) == 5

        for product in data["results"]:
            assert "image_url" in product
            assert "product_name" in product
            assert "colour" in product
            assert "similarity" in product

            # Check that the product image is accessible
            image_response = client.get(product["image_url"])
            assert image_response.status_code == 200
            assert image_response.headers["content-type"].startswith(
                "image/"
            )


# Test: Search endpoint should reject an invalid image
def test_search_rejects_bad_image():
    bad_image = io.BytesIO(b"This is not a valid image")

    with TestClient(app) as client:
        response = client.post(
            "/search",
            files={"file": ("bad.jpg", bad_image, "image/jpeg")}
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."
    
# Test: Products with missing colours should return Unknown
def test_search_returns_unknown_for_missing_colour(monkeypatch):
    image = create_test_image()

    with TestClient(app) as client:
        products = app.state.products.copy()
        products["baseColour"] = pd.NA

        monkeypatch.setattr(app.state, "products", products)

        response = client.post(
            "/search",
            files={"file": ("shirt.jpg", image, "image/jpeg")}
        )

    assert response.status_code == 200

    data = response.json()

    for product in data["results"]:
        assert product["colour"] == "Unknown"