# StyleFind

AI-based clothing image classification and similarity search web application built using Python, HOG, SVM and FastAPI.

StyleFind allows users to upload a clothing image, predicts its category and displays five visually similar products with their names and colours.

## Features

- Upload clothing images.
- Predict clothing categories.
- Find five visually similar products.
- Display product names and colours.

## Technologies

- Python 3.12
- FastAPI
- Scikit-learn
- Scikit-image
- TensorFlow
- Pandas
- Pillow
- Pytest

## Supported Categories

1. Tshirts
2. Shirts
3. Casual Shoes
4. Watches
5. Kurtas
6. Tops
7. Handbags
8. Heels
9. Jeans
10. Sarees

## 1. Clone the Repository

```powershell
git clone https://github.com/AfshanaLukman/StyleFind.git
cd StyleFind
```

## 2. Create a Virtual Environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
```

## 3. Install Packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Download the Dataset

Download Fashion Product Images (Small) from Kaggle:

https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

Extract the dataset into the `myntradataset` folder.

Required structure:

```text
StyleFind/
|-- myntradataset/
|   |-- images/
|   `-- styles.csv
`-- styles.csv
```

Keep the root-level `styles.csv` file included in the Git repository.

## 5. Prepare the Dataset and Generate Model Files

Run these scripts from the project root in the following order.

### Step 1: Filter Images

```powershell
python filter_images.py
```

Selects the 10 clothing categories and copies matching images into `dataset/filtered_images`.

### Step 2: Preprocess Images

```powershell
python preprocess_images.py
```

Resizes images to 128 x 128 pixels and saves them in `dataset/processed_images`.

### Step 3: Prepare Labels

```powershell
python prepare_labels.py
```

Creates `labels.csv` with image names and category labels.

### Step 4: Split Dataset

```powershell
python split_dataset.py
```

Creates training, validation and test datasets inside `dataset/split`.

### Step 5: Train HOG + SVM Model

```powershell
python train_hog_svm.py
```

Generates the trained classification model and label encoder inside `models/`.

### Step 6: Save HOG Features

```powershell
python save_hog_features.py
```

Generates the feature file required for similarity search.

After completing these steps, the following files should exist:

```text
models/
|-- hog_svm_model.pkl
|-- hog_svm_label_encoder.pkl
`-- hog_features.npz
```

## 6. Start the Application

```powershell
uvicorn main:app --reload
```

Open the application:

http://127.0.0.1:8000

Upload a clothing image to view the predicted category and similar products.

## 7. Run Tests

Run the automated tests using:

```powershell
pytest -v
```

The tests cover prediction, product search, similar-image search and image uploads.

## 8. Application Screenshot

![StyleFind result page](docs/images/stylefind-results.png)

## Model Evaluation

- HOG + SVM validation accuracy: 93.38%.
- HOG + SVM test accuracy: 93.21%.
- Similarity search evaluation: 91% overall.
- Evaluation used 200 validation images and checked five similar results per image.
- Run `python evaluate_test.py` to evaluate the saved model on the test dataset.
- Test results are saved in `results/hog_svm_test_report.txt`.

## Known Limitations

- Similarity search is less accurate for the Tops category (51%).
- Tops, Shirts and Tshirts can have similar visual shapes.
- HOG focuses on image shapes and textures rather than understanding clothing categories.
- Images outside the 10 supported categories may still be classified as one of the 10 categories. For example, a skirt image may be incorrectly predicted as Shirts because the model does not currently detect unsupported categories.

## Important Notes

- Dataset images and generated model files are excluded from Git.
- Download the dataset and generate the model files before starting the application.
- Running `split_dataset.py` recreates the existing split folder.
- Do not delete the generated model and feature files after setup.
