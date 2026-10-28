from pathlib import Path
import hashlib
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =========================================================
# CONFIG
# =========================================================
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "Models" / "fruit_quality.keras"
LABEL_PATH = APP_DIR / "Models" / "class_names.json"
IMAGE_SIZE = (224, 224)

LABELS = {
    "good": "Bagus",
    "medium": "Sedang",
    "bad": "Buruk",
}
DESCRIPTIONS = {
    "good": "Model menilai ciri visual buah paling sesuai dengan kategori bagus.",
    "medium": "Model menilai ciri visual buah paling sesuai dengan kategori sedang.",
    "bad": "Model menilai ciri visual buah paling sesuai dengan kategori buruk.",
}
COLORS = {
    "good": "#16a34a",
    "medium": "#d97706",
    "bad": "#e11d48",
}

# [BARU] Indeks kelas buah pada ImageNet (MobileNetV2 bawaan)
# 948 Granny Smith, 949 strawberry, 950 orange, 951 lemon, 952 fig,
# 953 pineapple, 954 banana, 955 jackfruit, 956 custard apple, 957 pomegranate
FRUIT_IMAGENET_IDS = [948, 949, 950, 951, 952, 953, 954, 955, 956, 957]
# [BARU] Total probabilitas kelas buah minimal agar gambar dianggap buah
FRUIT_MIN_SCORE = 0.30

st.set_page_config(
    page_title="Fruit Quality AI",
    page_icon="🍏",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# SIMPLE UI STYLING
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --page: #0b1020;
        --surface: #121a2d;
        --surface-soft: #172139;
        --border: #27334e;
        --text: #f4f6ff;
        --muted: #a8b2cc;
        --accent: #9b87f5;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 85% 0%, rgba(124, 92, 246, .14), transparent 34%),
            var(--page);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3, p, label { color: var(--text); }
    .brand {
        display:flex; align-items:center; gap:.7rem;
        font-weight:800; font-size:1.1rem; letter-spacing:-.3px;
    }
    .brand-mark {
        width:38px; height:38px; display:flex; align-items:center; justify-content:center;
        border-radius:12px; background:#211a43; border:1px solid #4a3c82;
        font-size:1.25rem;
    }
    .hero {
        padding:2.2rem 0 1.3rem;
    }
    .eyebrow {
        display:inline-block; color:#c4b5fd; font-size:.76rem; font-weight:700;
        letter-spacing:1.7px; text-transform:uppercase; margin-bottom:.7rem;
    }
    .hero h1 {
        font-size:clamp(2.2rem, 5vw, 3.6rem);
        line-height:1.08; letter-spacing:-1.8px; margin:0;
    }
    .hero h1 span { color:#b4a2ff; }
    .hero p {
        color:var(--muted); max-width:650px; line-height:1.75;
        font-size:1rem; margin-top:1rem;
    }
    .section-heading { font-size:1.05rem; font-weight:700; margin-bottom:.25rem; }
    .section-subtitle { color:var(--muted); font-size:.88rem; margin-bottom:1rem; }
    .surface {
        background:linear-gradient(145deg, rgba(23,33,57,.96), rgba(18,26,45,.96));
        border:1px solid var(--border); border-radius:18px; padding:1.25rem;
    }
    .small-label {
        color:var(--muted); text-transform:uppercase; letter-spacing:1px;
        font-size:.72rem; font-weight:700;
    }
    .result-card {
        border-radius:16px; padding:1.25rem; margin:.8rem 0 1rem;
        border:1px solid var(--border); background:var(--surface-soft);
    }
    .result-name { font-size:1.9rem; font-weight:800; margin:.25rem 0; }
    .result-description { color:var(--muted); line-height:1.65; font-size:.9rem; }
    .confidence {
        display:flex; justify-content:space-between; align-items:center;
        gap:1rem; margin:.9rem 0 .4rem;
    }
    .confidence strong { font-size:1.35rem; }
    .hint {
        border:1px solid var(--border); background:rgba(23,33,57,.55);
        border-radius:12px; padding:.85rem 1rem; color:var(--muted);
        font-size:.83rem; line-height:1.6;
    }
    .footer {
        border-top:1px solid var(--border); margin-top:2.5rem; padding-top:1rem;
        color:#8995b2; font-size:.78rem; text-align:center;
    }
    .stButton > button {
        border-radius:11px; min-height:2.8rem; font-weight:700;
        transition:all .15s ease;
    }
    .stButton > button[kind="primary"] {
        background:#8b75ef; border:1px solid #a596ff; color:white;
    }
    .stButton > button[kind="primary"]:hover {
        background:#9b87f5; border-color:#c4b5fd;
    }
    div[data-testid="stFileUploader"] {
        background:rgba(12,18,34,.55); border:1px dashed #6557a8;
        border-radius:13px; padding:.7rem;
    }
    div[data-testid="stRadio"] label { color:var(--text); }
    div[data-testid="stProgress"] > div > div {
        background:#9b87f5;
    }
    [data-testid="stMetric"] {
        background:rgba(23,33,57,.65); border:1px solid var(--border);
        border-radius:13px; padding:.8rem 1rem;
    }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    @media (max-width: 700px) {
        .block-container { padding:1.1rem 1rem 2rem; }
        .hero { padding-top:1.5rem; }
        .hero h1 { letter-spacing:-1px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL AND PREPROCESSING
# =========================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_labels():
    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Label tidak ditemukan: {LABEL_PATH}")
    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)
    if not isinstance(names, list) or not names:
        raise ValueError("class_names.json harus berisi daftar label.")
    return names


def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    array = preprocess_input(array)
    return np.expand_dims(array, axis=0)


def predict_image(image: Image.Image):
    model = load_model()
    class_names = load_labels()
    probabilities = model.predict(prepare_image(image), verbose=0)[0]

    if len(probabilities) != len(class_names):
        raise ValueError("Output model tidak sesuai dengan class_names.json.")

    index = int(np.argmax(probabilities))
    return {
        "class": class_names[index],
        "confidence": float(probabilities[index]),
        "scores": probabilities.tolist(),
    }


# [BARU] =================================================
# FRUIT VALIDATION
# =========================================================
@st.cache_resource
def load_fruit_detector():
    # Model ImageNet untuk memeriksa apakah gambar berisi buah
    return tf.keras.applications.MobileNetV2(
        weights="imagenet", input_shape=(224, 224, 3)
    )


@st.cache_data(show_spinner=False, max_entries=50)
def check_fruit(image_hash: str, _image: Image.Image) -> dict:
    # image_hash dipakai sebagai kunci cache; _image tidak di-hash
    detector = load_fruit_detector()
    array = np.asarray(_image.resize(IMAGE_SIZE), dtype=np.float32)
    probabilities = detector.predict(
        preprocess_input(np.expand_dims(array, axis=0)), verbose=0
    )[0]
    fruit_score = float(probabilities[FRUIT_IMAGENET_IDS].sum())
    return {"is_fruit": fruit_score >= FRUIT_MIN_SCORE, "score": fruit_score}


# =========================================================
# HEADER
# =========================================================
top_left, top_right = st.columns([3, 1])
with top_left:
    st.markdown(
        '<div class="brand"><div class="brand-mark">🍏</div>'
        '<span>Fruit Quality <span style="color:#b4a2ff">AI</span></span></div>',
        unsafe_allow_html=True,
    )
with top_right:
    st.markdown(
        '<div style="text-align:right;color:#a8b2cc;font-size:.82rem;padding-top:.65rem">'
        'MOBILE NET V2 · IMAGE CLASSIFIER</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Pemeriksaan kualitas berbasis AI</div>
        <h1>Kenali kualitas<br><span>buah dengan mudah.</span></h1>
        <p>Ambil foto atau unggah gambar buah untuk mendapatkan prediksi kualitas visual.
        Prosesnya sederhana: pilih gambar, analisis, lalu lihat hasilnya.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("Arsitektur", "MobileNetV2")
m2.metric("Kategori", "3 kelas")
m3.metric("Akurasi pengujian", "93,12%*")
st.caption("*Angka evaluasi dari pengujian sebelumnya; bukan jaminan untuk setiap foto baru.")

st.write("")


# =========================================================
# CHECK MODEL FILES
# =========================================================
if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    st.error(
        "File model atau label tidak ditemukan. Pastikan tersedia "
        "`Models/fruit_quality.keras` dan `Models/class_names.json`."
    )
    st.stop()

try:
    class_names = load_labels()
except Exception as error:
    st.error(f"Gagal membaca label: {error}")
    st.stop()


# =========================================================
# INPUT AND RESULT
# =========================================================
input_col, result_col = st.columns([1.08, 0.92], gap="large")

with input_col:
    st.markdown('<div class="section-heading">1. Masukkan foto</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Gunakan kamera atau pilih gambar dari perangkat.</div>',
        unsafe_allow_html=True,
    )

    source = st.radio(
        "Sumber gambar",
        ["Upload foto", "Kamera"],
        horizontal=True,
        label_visibility="collapsed",
        key="source_mode",
    )

    image_file = None
    if source == "Kamera":
        image_file = st.camera_input(
            "Ambil foto buah",
            help="Izinkan akses kamera pada browser jika diminta.",
            key="camera_capture",
        )
        st.caption("Kamera mengambil satu foto. Untuk video real-time diperlukan implementasi berbeda.")
    else:
        image_file = st.file_uploader(
            "Pilih gambar buah",
            type=["jpg", "jpeg", "png", "webp"],
            help="Gunakan gambar yang jelas dan cukup terang.",
            key="photo_upload",
        )

    image = None
    image_hash = None
    if image_file is not None:
        try:
            image_file.seek(0)
            image_bytes = image_file.getvalue()
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            image = ImageOps.exif_transpose(Image.open(image_file)).convert("RGB")
            st.image(image, caption="Pratinjau foto", use_container_width=True)
            st.caption(f"Ukuran foto: {image.width} × {image.height} px")
        except Exception:
            st.error("Gambar tidak dapat dibaca. Coba gunakan file gambar lain.")
            st.stop()
    else:
        st.markdown(
            """
            <div class="surface" style="min-height:210px;display:flex;flex-direction:column;
            align-items:center;justify-content:center;text-align:center">
                <div style="font-size:2.4rem;margin-bottom:.6rem">⌁</div>
                <div style="font-weight:700">Belum ada foto</div>
                <div style="color:#a8b2cc;font-size:.85rem;margin-top:.4rem">
                Foto yang dipilih akan muncul di sini.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # [BARU] Validasi apakah foto berisi buah
    fruit_check = None
    if image is not None:
        with st.spinner("Memeriksa apakah foto berisi buah..."):
            fruit_check = check_fruit(image_hash, image)
        if not fruit_check["is_fruit"]:
            st.error(
                "Foto ini tidak terdeteksi sebagai buah. "
                "Silakan unggah atau ambil foto buah yang jelas."
            )

    st.markdown(
        '<div class="hint">Tips: gunakan satu buah sebagai objek utama, pencahayaan cukup, '
        'dan hindari foto yang terlalu buram.</div>',
        unsafe_allow_html=True,
    )

with result_col:
    st.markdown('<div class="section-heading">2. Hasil analisis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Hasil akan muncul setelah kamu menjalankan analisis.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("active_image_hash") != image_hash:
        st.session_state.pop("prediction_result", None)
        st.session_state["active_image_hash"] = image_hash

    if image is None:
        st.markdown(
            """
            <div class="surface" style="min-height:270px;display:flex;flex-direction:column;
            align-items:center;justify-content:center;text-align:center">
                <div style="font-size:2.3rem;margin-bottom:.7rem">✳</div>
                <div style="font-weight:700">Menunggu gambar</div>
                <div style="color:#a8b2cc;font-size:.85rem;margin-top:.4rem">
                Hasil prediksi akan ditampilkan di panel ini.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    # [BARU] Jika bukan buah, tampilkan panel peringatan dan tidak menampilkan tombol analisis
    elif not fruit_check["is_fruit"]:
        st.markdown(
            """
            <div class="surface" style="min-height:270px;display:flex;flex-direction:column;
            align-items:center;justify-content:center;text-align:center;border-color:#e11d4888">
                <div style="font-size:2.3rem;margin-bottom:.7rem">⚠</div>
                <div style="font-weight:700">Bukan buah terdeteksi</div>
                <div style="color:#a8b2cc;font-size:.85rem;margin-top:.4rem">
                Analisis kualitas hanya dapat dilakukan untuk foto buah.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if st.button("Analisis kualitas buah", type="primary", use_container_width=True):
            try:
                with st.spinner("Menganalisis gambar..."):
                    prediction = predict_image(image)
                st.session_state["prediction_result"] = prediction
                st.session_state["active_image_hash"] = image_hash
            except Exception as error:
                st.error(f"Analisis gagal: {error}")

    result = st.session_state.get("prediction_result") if image is not None else None
    if result and fruit_check and fruit_check["is_fruit"]:
        predicted_class = result["class"]
        confidence = result["confidence"]
        scores = result["scores"]
        friendly_name = LABELS.get(predicted_class, predicted_class.title())
        accent = COLORS.get(predicted_class, "#9b87f5")
        description = DESCRIPTIONS.get(
            predicted_class,
            "Kategori yang paling sesuai menurut model.",
        )

        st.markdown(
            f"""
            <div class="result-card" style="border-color:{accent}66">
                <div class="small-label">Prediksi kualitas</div>
                <div class="result-name" style="color:{accent}">{friendly_name}</div>
                <div class="result-description">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        confidence_left, confidence_right = st.columns([2, 1])
        with confidence_left:
            st.markdown("**Skor keyakinan model**")
        with confidence_right:
            st.markdown(
                f'<div style="text-align:right;font-weight:800;color:{accent}">{confidence:.1%}</div>',
                unsafe_allow_html=True,
            )
        st.progress(max(0.0, min(1.0, confidence)))

        with st.expander("Lihat rincian skor semua kategori"):
            for index, name in enumerate(class_names):
                score = float(scores[index])
                st.write(f"**{LABELS.get(name, name.title())}** — {score:.1%}")
                st.progress(max(0.0, min(1.0, score)))

        st.markdown(
            '<div class="hint">Catatan: skor menunjukkan keyakinan relatif model, bukan jaminan '
            'kualitas atau keamanan konsumsi. Model ini belum memverifikasi apakah gambar '
            'benar-benar buah.</div>',
            unsafe_allow_html=True,
        )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
        Fruit Quality AI · MobileNetV2 · Dibuat dengan Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)