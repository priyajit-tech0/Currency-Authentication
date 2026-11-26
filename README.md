# 💵 Currency Note Authentication and Forgery Detection System

## 📌 Project Overview

The **Currency Note Authentication and Forgery Detection System** is a Python-based image processing application designed to analyze currency note images and compare their visual features with reference images of genuine banknotes.

The system uses image enhancement, color segmentation, feature extraction, and feature matching techniques to identify visual similarities and detect potentially suspicious currency images.

It provides an interactive interface where users can upload currency images and view image processing results along with similarity scores.

## 🎯 Project Objectives

- Analyze uploaded currency note images.
- Enhance image quality using image preprocessing techniques.
- Perform color segmentation to identify different color regions.
- Extract important image features using ORB.
- Compare uploaded images with genuine reference currency images.
- Generate visual similarity scores and display analysis results.

## 🛠️ Technologies and Libraries Used

| Technology / Library | Purpose                                     |
| -------------------- | ------------------------------------------- |
| Python               | Core programming language                   |
| NumPy                | Numerical operations and array manipulation |
| OpenCV               | Image processing and computer vision        |
| Scikit-learn         | Machine learning utilities                  |
| SciPy                | Scientific computing                        |
| Streamlit            | Interactive web application                 |
| Joblib               | Saving and loading serialized objects       |
| Pillow               | Image handling and processing               |

## ⚙️ Features

- **Image Upload:** Upload currency note images in JPG, JPEG, and PNG formats.
- **Image Enhancement:** Apply grayscale conversion, Gaussian blur, and CLAHE.
- **Color Segmentation:** Identify color regions using HSV color space and thresholding.
- **Feature Extraction:** Extract keypoints and descriptors using ORB.
- **Feature Matching:** Compare uploaded images with genuine reference images using Brute Force Matcher.
- **Similarity Calculation:** Calculate visual similarity using feature matching and color histogram comparison.
- **Result Display:** Display the similarity score, matched features, and reference image.

## 📁 Project Structure

```text
Currency_Authentication/
│
├── app.py
├── image_processing.py
├── feature_extraction.py
├── authentication.py
├── requirements.txt
├── README.md
│
└── dataset/
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Currency_Authentication
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install all required libraries using:

```bash
pip install -r requirements.txt
```

### 5. Prepare the Dataset

Download genuine Indian currency note images and place them inside:

```text
dataset/genuine/
```

The application supports JPG, JPEG, and PNG reference images. Images can also be organized into denomination subfolders if recursive dataset loading is enabled.

### 6. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 🔄 Project Workflow

1. Upload a currency note image.
2. Resize and preprocess the image.
3. Apply noise reduction and contrast enhancement.
4. Perform color segmentation.
5. Extract ORB keypoints and descriptors.
6. Compare features against genuine reference images.
7. Calculate feature and color similarity scores.
8. Display the analysis results.

## 🧠 Image Processing Techniques

| Technique            | Description                                               |
| -------------------- | --------------------------------------------------------- |
| Grayscale Conversion | Converts images into grayscale format                     |
| Gaussian Blur        | Reduces unwanted image noise                              |
| CLAHE                | Improves local image contrast                             |
| HSV Color Space      | Helps analyze color information                           |
| Color Histogram      | Compares color distributions                              |
| ORB                  | Extracts keypoints and image descriptors                  |
| Brute Force Matcher  | Matches image descriptors                                 |
| RANSAC Homography    | Estimates geometric consistency between matching features |

## 📊 Expected Output

The application displays:

- Original currency image.
- Enhanced currency image.
- Color-segmented image.
- ORB feature visualization.
- Best matching reference image.
- Visual similarity percentage.
- Number of matched features.
- Reference matching status.

## ⚠️ Limitations

- The system performs visual similarity analysis rather than certified currency authentication.
- Its performance depends on the quality and diversity of reference images.
- Different lighting conditions, camera angles, and image quality can affect matching results.
- RGB images cannot reliably verify physical security features such as watermarks, security threads, and fluorescence.
- The similarity threshold requires proper testing and calibration.

**Important:** A high similarity score does not prove that a banknote is genuine, and a low score does not prove that it is counterfeit. This project is intended for educational and academic purposes.

## 🚀 Future Improvements

- Automatic currency denomination recognition.
- Separate front-side and reverse-side reference matching.
- Improved image alignment and feature matching.
- Security-feature analysis using suitable imaging equipment.
- Better similarity threshold calibration using labelled test datasets.
- Detailed authentication reports.

## 👨‍💻 Author

Developed as a Python-based mini project using Image Processing and Computer Vision techniques.

---

⭐ If you find this project useful, consider giving the repository a star!
