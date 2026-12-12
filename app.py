import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Age & Gender Detection", page_icon="👤")
st.title("👤 Age, Group & Gender Detection")
st.write("Photo upload karo, model batayega - Gender, Exact Age aur Group")

# Models load karo
@st.cache_resource
def load_models():
    age_model = YOLO('age_99_model-2_best.pt')  # Apni best.pt ka naam yahan likho
    gender_model = YOLO('gender_model_best.pt') # Apni best.pt ka naam yahan likho
    return age_model, gender_model

age_model, gender_model = load_models()

# Photo upload
uploaded_file = st.file_uploader("Photo choose karo", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Photo dikhao
    image = Image.open(uploaded_file)
    st.image(image, caption="Tumhari Photo", use_column_width=True)

    if st.button("Predict Karo"):
        # Photo ko OpenCV me badlo
        img = np.array(image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # 1. Chehra kaato
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            x = max(0, x-20)
            y = max(0, y-20)
            w = w+40
            h = h+40
            cropped = img[y:y+h, x:x+w]
            cv2.imwrite('temp.jpg', cropped)
            test_img = 'temp.jpg'
            st.success("Chehra mil gaya, ab predict kar rahe hain...")
        else:
            cv2.imwrite('temp.jpg', img)
            test_img = 'temp.jpg'
            st.warning("Chehra nahi mila, poori photo pe predict kar rahe hain")

        # 2. Age predict
        age_pred = age_model(test_img)
        exact_age = int(age_pred[0].names[age_pred[0].probs.top1])

        # 3. Group banao
        if exact_age <= 19:
            group = '0-19'
        elif exact_age <= 39:
            group = '20-39'
        elif exact_age <= 59:
            group = '40-59'
        else:
            group = '60+'

        # 4. Gender predict
        gender_pred = gender_model(test_img)
        gender = gender_pred[0].names[gender_pred[0].probs.top1]

        # 5. Result dikhao
        st.markdown("---")
        st.subheader("✅ Final Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Gender", gender)
        col2.metric("Exact Age", f"{exact_age} saal")
        col3.metric("Age Group", group)
        st.success(f"Final Output: {gender}, {exact_age} saal, Group {group}")
