
import os
import numpy as np
from skimage.io import imread
from sklearn.metrics.pairwise import cosine_similarity

from image_preprocessing import extract_hog_features


FEATURES_FILE = "models/hog_features.npz"
TOP_N = 5


def find_similar_images(query_image_path):
    # Load saved training features and image paths
    saved_data = np.load(FEATURES_FILE)

    training_features = saved_data["features"]
    training_filenames = saved_data["filenames"]

    # Read the new image
    query_image = imread(query_image_path)

    # Extract HOG features from the new image
    query_features = extract_hog_features(query_image)

    # Calculate cosine similarity against all training images
    similarities = cosine_similarity(
        query_features.reshape(1, -1),
        training_features
    )[0]

    # Find the five images with the highest similarity
    top_indices = np.argsort(similarities)[::-1][:TOP_N]

    print("\nTop 5 similar images:\n")

    results = []

    for rank, index in enumerate(top_indices, start=1):
        image_path = training_filenames[index]
        similarity_score = similarities[index]

        results.append({
            "image_path": image_path,
            "similarity": float(similarity_score)
        })

        print(f"{rank}. {image_path}")
        print(f"   Similarity: {similarity_score:.4f}\n")

    return results


if __name__ == "__main__":
    query_path = input("Enter the path of a clothing image: ").strip()

    if not os.path.isfile(query_path):
        print("Image file not found. Please check the path.")
    else:
        find_similar_images(query_path)
