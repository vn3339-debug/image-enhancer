import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("AI Image Enhancer (Divide & Conquer)")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])


def enhance_image(img):
    img = np.array(img)

    h, w, _ = img.shape
    parts = [
        img[0:h//2, 0:w//2],
        img[0:h//2, w//2:w],
        img[h//2:h, 0:w//2],
        img[h//2:h, w//2:w]
    ]

    enhanced_parts = []

    for part in parts:
        # Contrast enhancement
        lab = cv2.cvtColor(part, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # Sharpening filter
        kernel = np.array([[0, -1, 0],
                           [-1, 5,-1],
                           [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)

        enhanced_parts.append(enhanced)

    top = np.hstack((enhanced_parts[0], enhanced_parts[1]))
    bottom = np.hstack((enhanced_parts[2], enhanced_parts[3]))
    final = np.vstack((top, bottom))

    return final