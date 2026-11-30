import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
import os

from skimage.feature import graycomatrix, graycoprops


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Identifikasi Penyakit Daun Padi",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 Identifikasi Penyakit Daun Padi")
st.write(
    "Aplikasi untuk mengidentifikasi penyakit daun padi "
    "menggunakan metode SVM berdasarkan fitur warna HSV "
    "dan tekstur GLCM."
)

st.divider()


# ==========================================
# 2. MEMUAT MODEL SVM
# ==========================================

lokasi_model = os.path.join(
    "hasil_klasifikasi_SVM",
    "model_svm_HSV_GLCM.pkl"
)

if not os.path.exists(lokasi_model):
    st.error(
        "File model tidak ditemukan. "
        "Pastikan model_svm_HSV_GLCM.pkl "
        "sudah disimpan di folder hasil_klasifikasi_SVM."
    )
    st.stop()

model_svm = joblib.load(lokasi_model)

st.success("Model SVM berhasil dimuat.")


# ==========================================
# 3. EKSTRAKSI FITUR HSV
# ==========================================

def ekstraksi_hsv(image):

    # Resize gambar
    image = cv2.resize(image, (224, 224))

    # Konversi BGR ke HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Memisahkan channel HSV
    H, S, V = cv2.split(hsv)

    # Menghitung mean dan standar deviasi
    fitur = {
        "Mean_H": np.mean(H),
        "Mean_S": np.mean(S),
        "Mean_V": np.mean(V),

        "Std_H": np.std(H),
        "Std_S": np.std(S),
        "Std_V": np.std(V)
    }

    return fitur


# ==========================================
# 4. EKSTRAKSI FITUR GLCM
# ==========================================

def ekstraksi_glcm(image):

    # Resize gambar
    image = cv2.resize(image, (224, 224))

    # Konversi ke grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Mengurangi level grayscale menjadi 64
    gray = (gray // 4).astype(np.uint8)

    # Menghitung GLCM
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=64,
        symmetric=True,
        normed=True
    )

    # Menghitung properti GLCM
    contrast = graycoprops(
        glcm, "contrast"
    ).mean()

    homogeneity = graycoprops(
        glcm, "homogeneity"
    ).mean()

    energy = graycoprops(
        glcm, "energy"
    ).mean()

    correlation = graycoprops(
        glcm, "correlation"
    ).mean()

    fitur = {
        "Contrast": contrast,
        "Homogeneity": homogeneity,
        "Energy": energy,
        "Correlation": correlation
    }

    return fitur


# ==========================================
# 5. UPLOAD GAMBAR
# ==========================================

st.subheader("Unggah Gambar Daun Padi")

file_gambar = st.file_uploader(
    "Pilih gambar daun padi",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 6. PROSES PREDIKSI
# ==========================================

if file_gambar is not None:

    # Membaca gambar
    bytes_gambar = np.frombuffer(
        file_gambar.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        bytes_gambar,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Gambar tidak dapat dibaca.")
        st.stop()

    # Menampilkan gambar
    gambar_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        gambar_rgb,
        caption="Gambar daun padi yang diunggah",
        use_container_width=True
    )

    if st.button(
        "🔍 Identifikasi Penyakit",
        use_container_width=True
    ):

        with st.spinner("Sedang memproses gambar..."):

            # Ekstraksi HSV
            fitur_hsv = ekstraksi_hsv(image)

            # Ekstraksi GLCM
            fitur_glcm = ekstraksi_glcm(image)

            # Menggabungkan 10 fitur
            semua_fitur = {
                **fitur_hsv,
                **fitur_glcm
            }

            # Urutan fitur harus sama dengan data pelatihan
            urutan_fitur = [
                "Mean_H",
                "Mean_S",
                "Mean_V",
                "Std_H",
                "Std_S",
                "Std_V",
                "Contrast",
                "Homogeneity",
                "Energy",
                "Correlation"
            ]

            data_fitur = pd.DataFrame(
                [[semua_fitur[nama] for nama in urutan_fitur]],
                columns=urutan_fitur
            )

            # Prediksi menggunakan model SVM
            hasil_prediksi = model_svm.predict(
                data_fitur
            )[0]

        # ==================================
        # 7. MENAMPILKAN HASIL
        # ==================================

        st.divider()

        st.subheader("Hasil Identifikasi")

        nama_penyakit = {
            "Brown_Spot": "Brown Spot",
            "Healthy": "Sehat",
            "Leaf_Blast": "Leaf Blast"
        }

        hasil_tampilan = nama_penyakit.get(
            hasil_prediksi,
            hasil_prediksi
        )

        if hasil_prediksi == "Healthy":

            st.success(
                f"Hasil Prediksi: {hasil_tampilan}"
            )

            st.write(
                "Model mengidentifikasi gambar sebagai "
                "daun padi sehat."
            )

        else:

            st.warning(
                f"Hasil Prediksi: {hasil_tampilan}"
            )

            st.write(
                "Model mengidentifikasi gambar sebagai "
                "daun padi yang termasuk kelas penyakit tersebut."
            )

        # Menampilkan fitur hasil ekstraksi
        st.subheader("Nilai Fitur Hasil Ekstraksi")

        tabel_fitur = pd.DataFrame(
            [semua_fitur]
        )

        st.dataframe(
            tabel_fitur,
            use_container_width=True
        )

        st.caption(
            "Hasil merupakan prediksi model SVM berdasarkan "
            "fitur warna HSV dan tekstur GLCM."
        )

else:

    st.info(
        "Silakan unggah gambar daun padi untuk memulai identifikasi."
    )