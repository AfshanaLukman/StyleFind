import random
from pathlib import Path

import numpy as np
from skimage.io import imread
from sklearn.metrics.pairwise import cosine_similarity

from image_preprocessing import extract_hog_features


VALIDATION_DIR = Path("dataset/split/validation")
FEATURES_FILE = "models/hog_features.npz"
TOP_N = 5
IMAGES_PER_CATEGORY = 20
RANDOM_SEED = 42


def evaluate_similarity():
    random.seed(RANDOM_SEED)

    # Load saved training features only once
    saved_data = np.load(FEATURES_FILE)
    training_features = saved_data["features"]
    training_filenames = saved_data["filenames"]

    category_results = {}
    total_matches = 0
    total_queries = 0

    # Visit each validation category
    for category_dir in sorted(VALIDATION_DIR.iterdir()):
        if not category_dir.is_dir():
            continue

        category = category_dir.name

        # Get validation images
        image_files = sorted(
            file for file in category_dir.iterdir()
            if file.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

        if len(image_files) < IMAGES_PER_CATEGORY:
            print(f"Skipping {category}: not enough images.")
            continue

        # Select two validation images
        selected_images = random.sample(
            image_files, IMAGES_PER_CATEGORY
        )

        category_results[category] = []

        print(f"\nCategory: {category}")

        for query_path in selected_images:
            # Extract HOG features from the validation image
            image = imread(str(query_path))
            query_features = extract_hog_features(image)

            # Compare with all training images
            similarities = cosine_similarity(
                query_features.reshape(1, -1),
                training_features
            )[0]

            # Retrieve top five matches
            top_indices = np.argsort(similarities)[::-1][:TOP_N]

            # Count matches belonging to the query category
            matching_count = 0

            for index in top_indices:
                result_path = Path(training_filenames[index])
                result_category = result_path.parent.name

                if result_category == category:
                    matching_count += 1

            category_results[category].append(matching_count)
            total_matches += matching_count
            total_queries += 1

            print(
                f"  {query_path.name}: "
                f"{matching_count}/{TOP_N} same-category results"
            )

    if total_queries == 0:
        print("No validation images were evaluated.")
        return

    # Calculate overall average
    average_matches = total_matches / total_queries
    average_percentage = (average_matches / TOP_N) * 100

    print("\n========== EVALUATION RESULTS ==========")

    for category, counts in category_results.items():
        category_average = sum(counts) / len(counts)
        print(
            f"{category}: {category_average:.2f}/{TOP_N} "
            f"({category_average / TOP_N * 100:.1f}%)"
        )

    # Find the weakest category
    weakest_category = min(
        category_results,
        key=lambda category: sum(category_results[category])
        / len(category_results[category])
    )

    weakest_average = (
        sum(category_results[weakest_category])
        / len(category_results[weakest_category])
    )

    print("\n========== OVERALL PERFORMANCE ==========")
    print(f"Images evaluated: {total_queries}")
    print(f"Total same-category matches: {total_matches}")
    print(f"Average same-category matches: {average_matches:.2f}/{TOP_N}")
    print(f"Average match percentage: {average_percentage:.2f}%")
    print(
        f"Weakest category: {weakest_category} "
        f"({weakest_average:.2f}/{TOP_N})"
    )


if __name__ == "__main__":
    evaluate_similarity()