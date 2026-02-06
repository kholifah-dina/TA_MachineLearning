import streamlit as st
import os
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils import extract_features

st.set_page_config(page_title="Klasifikasi Kepadatan Gulma", layout="wide")

st.title("Implementasi Algoritma Gradient Boosting untuk Klasifikasi Kepadatan Gulma")

tab1, tab2 = st.tabs(["Training Model", "Testing Citra"])

# =========================
# TAB TRAINING
# =========================
with tab1:
    st.subheader("Input Dataset Training")

    uploaded_files = st.file_uploader(
        "Unggah folder dataset (renggang / sedang / padat)",
        type=["jpg", "png", "jpeg"],
        accept_multiple_files=True
    )

    if uploaded_files:
        X, y = [], []
        label_map = {"renggang": 0, "sedang": 1, "padat": 2}

        count = {"renggang": 0, "sedang": 0, "padat": 0}

        for file in uploaded_files:
            label = file.name.split("/")[0].lower()
            if label not in label_map:
                continue

            img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), 1)
            features = extract_features(img)

            X.append(features)
            y.append(label_map[label])
            count[label] += 1

        st.subheader("Informasi Dataset")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Citra", sum(count.values()))
        col2.metric("Renggang", count["renggang"])
        col3.metric("Sedang", count["sedang"])
        col4.metric("Padat", count["padat"])

        st.subheader("Konfigurasi Training")
        train_size = st.slider("Data Latih (%)", 50, 80, 70)
        val_size = st.slider("Data Validasi (%)", 10, 30, 15)
        test_size = 100 - train_size - val_size

        st.write(f"Data Uji (%) : {test_size}")

        if test_size <= 0:
            st.error("Pembagian data tidak valid")
        else:
            if st.button("Latih Model"):
                X = np.array(X)
                y = np.array(y)

                X_train, X_temp, y_train, y_temp = train_test_split(
                    X, y,
                    test_size=(100 - train_size) / 100,
                    stratify=y,
                    random_state=42
                )

                val_ratio = val_size / (val_size + test_size)

                X_val, X_test, y_val, y_test = train_test_split(
                    X_temp, y_temp,
                    test_size=1 - val_ratio,
                    stratify=y_temp,
                    random_state=42
                )

                model = GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    random_state=42
                )

                model.fit(X_train, y_train)

                val_pred = model.predict(X_val)
                val_acc = accuracy_score(y_val, val_pred)

                os.makedirs("model", exist_ok=True)
                joblib.dump(model, "model/gradient_boosting.pkl")

                st.success("Model berhasil dilatih & disimpan")
                st.metric("Akurasi Validasi", f"{val_acc:.2%}")

# =========================
# TAB TESTING
# =========================
with tab2:
    st.subheader("Testing Citra Gulma")

    uploaded_image = st.file_uploader("Unggah satu citra gulma", type=["jpg", "png", "jpeg"])

    if uploaded_image:
        image = cv2.imdecode(np.frombuffer(uploaded_image.read(), np.uint8), 1)
        st.image(image, caption="Citra Uji", width=300)

        if os.path.exists("model/gradient_boosting.pkl"):
            model = joblib.load("model/gradient_boosting.pkl")

            features = extract_features(image)
            pred = model.predict([features])[0]

            label_map = {0: "Renggang", 1: "Sedang", 2: "Padat"}
            st.success(f"Hasil Prediksi: **{label_map[pred]}**")
        else:
            st.warning("Model belum dilatih")
