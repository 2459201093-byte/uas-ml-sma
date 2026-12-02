import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Dropout Mahasiswa", page_icon="🎓", layout="centered")


@st.cache_resource
def muat_model():
    return joblib.load("model_dropout.joblib")


art = muat_model()
model = art["model"]
FITUR = art["features"]
METRIK = art.get("metrics", {})

NAMA = {
    "Dropout": "Berisiko Dropout",
    "Enrolled": "Masih Aktif (Belum Lulus)",
    "Graduate": "Berpeluang Lulus",
}
SARAN = {
    "Dropout": "Ada indikasi risiko putus kuliah. Sebaiknya berkonsultasi dengan dosen wali, cek kemungkinan bantuan biaya, dan susun rencana belajar semester depan.",
    "Enrolled": "Kemungkinan masih berstatus aktif dan belum lulus tepat waktu. Pertahankan kelulusan mata kuliah tiap semester.",
    "Graduate": "Profil akademik mengarah ke kelulusan. Pertahankan nilai dan jumlah mata kuliah yang lulus.",
}

st.title("🎓 Prediksi Risiko Dropout Mahasiswa")
st.caption("Prototipe pendukung keputusan awal, bukan keputusan akhir. Paling relevan setelah akhir semester 2.")

with st.form("form_prediksi"):
    st.subheader("Data akademik")
    c1, c2 = st.columns(2)
    with c1:
        s1_lulus = st.number_input("Mata kuliah lulus semester 1", 0, 30, 5)
        s1_nilai = st.number_input("Rata-rata nilai semester 1 (0-20)", 0.0, 20.0, 12.0, step=0.1)
        s2_ambil = st.number_input("Mata kuliah diambil semester 2", 0, 30, 6)
    with c2:
        s2_lulus = st.number_input("Mata kuliah lulus semester 2", 0, 30, 5)
        s2_nilai = st.number_input("Rata-rata nilai semester 2 (0-20)", 0.0, 20.0, 12.0, step=0.1)
        nilai_masuk = st.number_input("Nilai masuk (0-200)", 0.0, 200.0, 125.0, step=0.5)

    st.subheader("Data pribadi dan keuangan")
    c3, c4 = st.columns(2)
    with c3:
        spp = st.selectbox("Pembayaran uang kuliah sudah lunas?", ["Ya", "Tidak"])
        beasiswa = st.selectbox("Penerima beasiswa?", ["Tidak", "Ya"])
    with c4:
        debitur = st.selectbox("Memiliki tunggakan (debitur)?", ["Tidak", "Ya"])
        usia = st.number_input("Usia saat mendaftar", 16, 70, 20)

    kirim = st.form_submit_button("Prediksi", use_container_width=True)

if kirim:
    if s2_lulus > s2_ambil:
        st.error("Mata kuliah lulus semester 2 tidak boleh lebih banyak dari yang diambil. Periksa kembali isian.")
        st.stop()

    nilai = {
        "Curricular units 1st sem (approved)": s1_lulus,
        "Curricular units 1st sem (grade)": s1_nilai,
        "Curricular units 2nd sem (enrolled)": s2_ambil,
        "Curricular units 2nd sem (approved)": s2_lulus,
        "Curricular units 2nd sem (grade)": s2_nilai,
        "Tuition fees up to date": 1 if spp == "Ya" else 0,
        "Scholarship holder": 1 if beasiswa == "Ya" else 0,
        "Debtor": 1 if debitur == "Ya" else 0,
        "Age at enrollment": usia,
        "Admission grade": nilai_masuk,
    }
    X = pd.DataFrame([nilai], columns=FITUR)

    hasil = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    st.subheader(f"Hasil: {NAMA.get(hasil, hasil)}")
    st.info(SARAN.get(hasil, ""))

    st.write("Probabilitas tiap kategori:")
    tabel = pd.DataFrame({"Probabilitas": proba},
                         index=[NAMA.get(c, c) for c in model.classes_])
    st.bar_chart(tabel)

with st.expander("Tentang model"):
    ket = (
        "Model dilatih pada dataset *Predict Students' Dropout and Academic Success* "
        "(UCI Machine Learning Repository, CC BY 4.0) dengan 10 fitur. "
    )
    if METRIK:
        ket += (f"Algoritma: {METRIK.get('model_name')}. Akurasi data uji "
                f"{METRIK.get('accuracy', 0) * 100:.1f}%, macro-F1 {METRIK.get('macro_f1', 0) * 100:.1f}%. ")
    ket += ("Data berasal dari institusi pendidikan di Portugal dan kelasnya tidak seimbang, "
            "jadi hasil perlu dibaca hati-hati.")
    st.write(ket)
