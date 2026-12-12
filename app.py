import streamlit as st
import cv2
import numpy as np
import re
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Age & Gender Detection", page_icon="👤")
st.title("👤 Age, Group & Gender Detection")
st.write("Photo upload karo, model batayega - Gender, Exact Age aur Group")

@st.cache_resource
def load_models():
    age_model = YOLO('age best.pt')
    gender_model = YOLO('gender best.pt')
    return age_model, gender_model

age_model, gender_model = load_models()

uploaded_file = st.file_uploader("Photo choose karo", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Tumhari Photo", use_column_width=True)

    if st.button("Predict Karo"):
        img = np.array(image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite('temp.jpg', img)
        test_img = 'temp.jpg'

        # --- AGE ---
        age_pred = age_model(test_img)
        probs = age_pred[0].probs
        top1 = int(probs.top1)
        age_label = str(age_pred[0].names[top1])
        # Label me se sirf number nikalo, chahe '19' ho ya 'age_19'
        numbers = re.findall(r'\d+', age_label)
        exact_age = int(numbers[0]) if numbers else top1

        if exact_age <= 19:
            group = '0-19'
        elif exact_age <= 39:
            group = '20-39'
        elif exact_age <= 59:
            group = '40-59'
        else:
            group = '60+'

        # --- GENDER ---
        gender_pred = gender_model(test_img)
        g_top1 = int(gender_pred[0].probs.top1)
        gender = str(gender_pred[0].names[g_top1])

        st.markdown("---")
        st.subheader("✅ Final Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Gender", gender)
        col2.metric("Exact Age", f"{exact_age} saal")
        col3.metric("Age Group", group)
        st.success(f"Final Output: {gender}, {exact_age} saal, Group {group}")
        st.caption(f"Model ne bola: Age Label = {age_label}, Gender Label = {gender}")
