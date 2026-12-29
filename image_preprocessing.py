
import numpy as np

from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.feature import hog

# Fixed image size
IMG_SIZE = (128, 128)


def extract_hog_features(image):
    """
    Convert an image into HOG features for the SVM model.
    """

    image = np.asarray(image)

    # Convert image to grayscale
    if image.ndim == 2:
        gray_image = image
    else:
        image = image[:, :, :3]
        gray_image = rgb2gray(image)

    # Resize image to 128 x 128
    gray_image = resize(
        gray_image,
        IMG_SIZE,
        anti_aliasing=True
    )

    # Extract HOG features
    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features
