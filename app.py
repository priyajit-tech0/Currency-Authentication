import streamlit as st
import numpy as np
import joblib
import os
import tempfile

from pathlib import Path
from PIL import Image
from feature_extraction import extract_features

# --------------------------------
# 1. Project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "currency_model.pkl"


# --------------------------------
# 2. Page configuration
# --------------------------------

st.set_page_config(
    page_title="Indian Currency Recognition", page_icon="💵", layout="centered"
)


# --------------------------------
# 3. Load trained model
# --------------------------------


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Currency model not found. " "Please run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


# --------------------------------
# 4. Currency category names
# --------------------------------

currency_names = {
    "fifty_new": "₹50 - New Series",
    "fifty_old": "₹50 - Old Series",
    "hundred_new": "₹100 - New Series",
    "hundred_old": "₹100 - Old Series",
    "two_hundred": "₹200",
    "five_hundred": "₹500",
    "twenty_new": "₹20 - New Series",
    "twenty_old": "₹20 - Old Series",
    "ten_new": "₹10 - New Series",
    "ten_old": "₹10 - Old Series",
}


# --------------------------------
# 5. Main application
# --------------------------------


def main():

    st.title("💵 Indian Currency Recognition System")

    st.write(
        "Upload an Indian currency note image "
        "to identify its denomination and series "
        "using image processing and machine learning."
    )

    st.divider()

    # Load model
    try:

        model = load_model()

    except Exception as e:

        st.error(str(e))
        return

    # Upload currency image
    uploaded_file = st.file_uploader(
        "Upload Currency Note Image", type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is None:

        st.info("Please upload a currency image.")
        return

    try:

        # Read image
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Currency Image")

        st.image(image, caption="Your uploaded currency note", use_container_width=True)

        st.divider()

        # Prediction button
        if st.button("Recognize Currency", type="primary", use_container_width=True):

            image_path = None

            try:

                # Save uploaded image temporarily
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:

                    image.save(temp.name, format="JPEG")

                    image_path = temp.name

                # Extract image features
                with st.spinner("Processing currency image..."):

                    features = extract_features(image_path)

                    features = features.reshape(1, -1)

                    # Predict currency
                    prediction = model.predict(features)[0]

                    # Calculate prediction score
                    probabilities = model.predict_proba(features)[0]

                    confidence = np.max(probabilities) * 100

                # Display result
                st.divider()

                st.subheader("Recognition Result")

                display_name = currency_names.get(str(prediction), str(prediction))

                st.success(f"Recognized Currency: {display_name}")

                st.metric("Prediction Score", f"{confidence:.2f}%")

                # Display all class scores
                st.subheader("Category-wise Scores")

                for class_name, probability in zip(model.classes_, probabilities):

                    name = currency_names.get(str(class_name), str(class_name))

                    st.write(name)

                    st.progress(float(probability))

                    st.caption(f"{probability * 100:.2f}%")

                st.info(
                    "This system recognizes currency "
                    "denominations and note series. "
                    "It does not verify whether a note "
                    "is genuine or counterfeit."
                )

            except Exception as e:

                st.error(f"Currency recognition error: {e}")

            finally:

                if image_path and os.path.exists(image_path):

                    os.remove(image_path)

    except Exception as e:

        st.error(f"Unable to read uploaded image: {e}")

    st.divider()

    st.caption("Developed using Python, OpenCV, " "Random Forest and Streamlit.")


# --------------------------------
# 6. Run application
# --------------------------------

if __name__ == "__main__":
    main()
