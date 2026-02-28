import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ocr_pipeline import run_ocr


st.title("TextTract OCR Dashboard")


uploaded_file = st.file_uploader(
    "Upload Image",
    type=['jpg','png','jpeg']
)


if uploaded_file:

    image = Image.open(uploaded_file)

    image_np = np.array(image)


    output_image, data, time = run_ocr(image_np)


    st.subheader("Detected Image")

    st.image(output_image)


    st.subheader("Extracted Text")

    st.json(data)


    st.subheader("Inference Time")

    st.write(str(round(time,2)) + " seconds")

    for item in data:

        st.write("Text:", item["text"])

        st.write("Coordinates:", item["bbox"])

        st.write("Confidence:", round(item["confidence"], 3))

        st.write("------")


        
