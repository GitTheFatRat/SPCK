import streamlit as st
import tensorflow as tf
import numpy as np
import json

from tensorflow.keras.models import load_model

MODEL_PATCH = "best.h5"
model = load_model(MODEL_PATCH)
class_names = json.load(open("class_names.json", encoding="utf-8"))

st.write("👋Welcome👋")
st.write("Đây là Chatbot dự đoán con vật thông qua hình ảnh🖼️")
st.write("Hãy upload 1 hình ảnh con vật trong dataset để bắt đầu sử dụng chatbot👍")

uploaded_file = st.file_uploader("Chọn một hình ảnh...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="ảnh đã được upload✅✅✅✅✅")

    img = tf.keras.preprocessing.image.load_img(uploaded_file, target_size =(160,160))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis = 0)

    pred = model.predict(img_array)
    pred_class = class_names[np.argmax(pred)]
    pred_acc = float(np.max(pred)) * 100

    if pred_acc < 60:
        st.subheader("Loài này không tồn tại trong dataset hoặc ảnh quá mờ để nhận diện")
    else:
        st.subheader(f"Con vật này thuộc loài: **{pred_class}**")
        st.write(f"Độ chính xác là: **{pred_acc}**")
