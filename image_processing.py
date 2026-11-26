import cv2
import numpy as np


def preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read currency image.")

    # Resize image
    image = cv2.resize(image, (800, 400))

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Noise reduction
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    enhanced = clahe.apply(denoised)

    return image, enhanced


def extract_features(image_path, reference_path):

    image, enhanced = preprocess_image(image_path)

    # Convert original image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Color histogram
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])

    histogram = cv2.normalize(histogram, histogram).flatten()

    # ORB feature detector
    orb = cv2.ORB_create(nfeatures=1000)

    keypoints, descriptors = orb.detectAndCompute(enhanced, None)

    # Reference image processing
    ref_image, ref_enhanced = preprocess_image(reference_path)

    ref_keypoints, ref_descriptors = orb.detectAndCompute(ref_enhanced, None)

    # Feature matching
    good_matches = []

    if (
        descriptors is not None
        and ref_descriptors is not None
        and len(descriptors) >= 2
        and len(ref_descriptors) >= 2
    ):

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        matches = matcher.knnMatch(descriptors, ref_descriptors, k=2)

        for pair in matches:

            if len(pair) == 2:

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

    # Matching information
    match_count = len(good_matches)

    match_ratio = match_count / max(len(keypoints), 1)

    # Color features
    color_mean = np.mean(image, axis=(0, 1))
    color_std = np.std(image, axis=(0, 1))

    # Edge detection
    edges = cv2.Canny(enhanced, 100, 200)

    edge_density = np.mean(edges > 0)

    # Normalize keypoint count
    keypoint_count = min(len(keypoints), 500) / 500

    normalized_matches = min(match_count, 100) / 100

    # Combine features
    features = np.concatenate(
        [
            histogram,
            color_mean,
            color_std,
            [edge_density, keypoint_count, match_ratio, normalized_matches],
        ]
    )

    return features, {
        "keypoints": len(keypoints),
        "matches": match_count,
        "match_ratio": match_ratio,
        "enhanced_image": cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB),
    }
