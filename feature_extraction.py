import cv2
import numpy as np


def extract_features(image_path):

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read currency image.")

    # Resize image
    image = cv2.resize(image, (800, 400))

    # Image enhancement
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Noise reduction
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    enhanced = clahe.apply(denoised)

    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Extract color histogram
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])

    histogram = cv2.normalize(histogram, histogram).flatten()

    # Extract texture information
    gray_mean = np.mean(enhanced)
    gray_std = np.std(enhanced)

    # Edge detection
    edges = cv2.Canny(enhanced, 100, 200)

    edge_density = np.mean(edges > 0)

    # ORB feature extraction
    orb = cv2.ORB_create(nfeatures=500)

    keypoints, descriptors = orb.detectAndCompute(enhanced, None)

    keypoint_count = len(keypoints)

    normalized_keypoints = min(keypoint_count, 500) / 500

    # Combine all features
    features = np.concatenate(
        [histogram, [gray_mean, gray_std, edge_density, normalized_keypoints]]
    )

    return features
