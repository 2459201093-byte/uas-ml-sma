import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Skrining Kecanduan Media Sosial", page_icon="📱", layout="centered")


@st.cache_resource
def muat_model():
    return joblib.load("model_sma.joblib")


art = muat_model()
model = art["model"]
FITUR = art["features"]          # contoh: ['SMAQ8', 'SMAQ9', ...]
LABEL = art["labels"]            # {1: 'Rendah', 2: 'Sedang', 3: 'Tinggi'}

# Dataset SMA10 tidak mencantumkan kalimat asli tiap pertanyaan (hanya kode SMAQ1-SMAQ10).
# Jika kamu mendapatkan kalimat aslinya (misalnya dari penulis dataset), isi di sini.
PERTANYAAN = {
    # "SMAQ2": "Kalimat pertanyaan asli...",
}

PILIHAN = {"Tidak pernah": 1, "Jarang": 2, "Kadang-kadang": 3, "Sering": 4, "Selalu": 5}
SARAN = {
    "Rendah": "Penggunaan media sosialmu tergolong sehat. Pertahankan kebiasaan ini.",
    "Sedang": "Mulai perhatikan durasi penggunaan. Coba atur batas waktu harian dan jeda layar.",
    "Tinggi": "Indikasi kecanduan tinggi. Pertimbangkan membatasi penggunaan dan bicara dengan orang terdekat atau konselor kampus.",
}

st.title("📱 Skrining Tingkat Kecanduan Media Sosial")
st.caption("Prototipe skrining awal untuk mahasiswa, bukan alat diagnosis.")

with st.form("form_skrining"):
    st.write("Jawab tiap item sesuai kebiasaanmu (1 = Tidak pernah sampai 5 = Selalu).")
    st.caption("Item mengikuti instrumen SMAQ pada dataset SMA10. Kode item (SMAQ) sama dengan kolom di dataset.")
    jawaban = {}
    for f in FITUR:
        teks = PERTANYAAN.get(f, f"Item {f}: seberapa sering kamu mengalaminya?")
        pilih = st.select_slider(teks, options=list(PILIHAN.keys()), value="Kadang-kadang", key=f)
        jawaban[f] = PILIHAN[pilih]
    kirim = st.form_submit_button("Prediksi", use_container_width=True)

if kirim:
    X = pd.DataFrame([jawaban], columns=FITUR)
    kelas = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    nama = LABEL[kelas]

    st.subheader(f"Tingkat kecanduan: {nama}")
    st.info(SARAN[nama])

    st.write("Probabilitas tiap kategori:")
    tabel = pd.DataFrame({"Probabilitas": proba}, index=[LABEL[int(c)] for c in model.classes_])
    st.bar_chart(tabel)

with st.expander("Tentang model"):
    st.write(
        "Model: Gradient Boosting, dilatih pada dataset SMA10 (Daffodil International University, "
        "Mendeley Data, CC BY 4.0) dengan 7 dari 10 pertanyaan. "
        "Akurasi data uji 88,3%, macro-F1 85,1%. "
        "Kelas Tinggi hanya sedikit di data, jadi hasilnya perlu dibaca hati-hati."
    )
