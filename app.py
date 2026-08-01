import os
import json

import streamlit as st
import pandas as pd

from io import BytesIO
from PIL import Image

from utils.inference import load_model, predict_document
from utils.visualization import draw_predictions

st.set_page_config(
    page_title="Document Intelligence AI",
    page_icon="📄",
    layout="wide"
)


st.title("📄 Document Intelligence AI")
st.markdown(
    "Upload a document image and its corresponding annotation file to classify document elements."
)


label2id = {
    "question": 0,
    "answer": 1,
    "header": 2,
    "other": 3
}

id2label = {
    v: k for k, v in label2id.items()
}


@st.cache_resource
def load_resources():

    processor, model = load_model()

    model.config.label2id = label2id
    model.config.id2label = id2label

    return processor, model


processor, model = load_resources()


col1, col2 = st.columns(2)

with col1:

    uploaded_image = st.file_uploader(
        "Upload Document Image",
        type=["png", "jpg", "jpeg"]
    )

with col2:

    uploaded_json = st.file_uploader(
        "Upload Annotation JSON",
        type=["json"]
    )
if uploaded_image is not None and uploaded_json is not None:

    image = Image.open(uploaded_image).convert("RGB")

    annotation = json.load(uploaded_json)

    words = []
    boxes = []

    for item in annotation["form"]:

        for word in item["words"]:

            if word["text"].strip():

                words.append(word["text"])
                boxes.append(word["box"])

    st.success(f"Total Words Detected: {len(words)}")

    predicted_labels = predict_document(
        image=image,
        words=words,
        boxes=boxes,
        processor=processor,
        model=model
    )

    annotated_image = draw_predictions(
        image=image,
        boxes=boxes,
        predicted_labels=predicted_labels
    )

    st.subheader("Prediction Result")

    st.image(
        annotated_image,
        use_container_width=True
    )
    st.subheader("Predicted Labels")

    prediction_data = []

    for word, label in zip(words, predicted_labels):
        prediction_data.append(
            {
                "Word": word,
                "Predicted Label": label
            }
        )

    st.dataframe(
        prediction_data,
        use_container_width=True,
        hide_index=True
    )

    output_path = "outputs/predicted_document.png"

    os.makedirs("outputs", exist_ok=True)

    annotated_image.save(output_path)

    with open(output_path, "rb") as file:

        st.download_button(
            label="📥 Download Annotated Image",
            data=file,
            file_name="predicted_document.png",
            mime="image/png"
        )

    st.success("Prediction Completed Successfully ✅")

else:

    st.info(
        "Please upload both the document image and its corresponding annotation JSON file."
    ) 
