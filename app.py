import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier

# 1. Konfigurasi Halaman Web Streamlit
st.set_page_config(
    page_title="Sistem Cerdas Stres Akademik UHO",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Daftar 8 Fitur Utama (Urutan harus identik dengan saat pelatihan)
FITUR_8 = [
    "sleep_quality", "academic_performance", "study_load",
    "teacher_student_relationship", "future_career_concerns",
    "social_support", "peer_pressure", "extracurricular_activities"
]

# 3. Muat Model CatBoost yang sudah disimpan (menggunakan cache agar cepat)
@st.cache_resource
def muat_model():
    model = CatBoostClassifier()
    model.load_model("model_catboost_uho.cbm")
    return model

model_catboost = muat_model()

# 4. Basis Pengetahuan: 8 Aturan Utama IF-THEN + 1 Fallback (Forward Chaining - CF)
BASIS_ATURAN = [
    {
        "id": "R1",
        "nama": "Beban Tugas Tinggi & Kurang Tidur (Stres Tinggi)",
        "kondisi": lambda f: f["prediksi_stres"] == 2 and f["study_load"] >= 4 and f["sleep_quality"] <= 2,
        "rekomendasi": "Terapkan Matriks Eisenhower (prioritaskan tugas mendesak-penting) dan kunci jadwal tidur minimal 7 jam sebelum pukul 23.00 WITA.",
        "cf_pakar": 0.90
    },
    {
        "id": "R2",
        "nama": "Organisasi Terlalu Padat & Akademik Menurun (Stres Tinggi)",
        "kondisi": lambda f: f["prediksi_stres"] == 2 and f["extracurricular_activities"] >= 4 and f["academic_performance"] <= 2,
        "rekomendasi": "Kurangi sementara kegiatan organisasi/UKM non-prioritas dan alokasikan blok waktu wajib 2 jam/hari khusus mengejar materi kuliah.",
        "cf_pakar": 0.85
    },
    {
        "id": "R3",
        "nama": "Kecemasan Karier & Kelulusan Tinggi (Stres Tinggi)",
        "kondisi": lambda f: f["prediksi_stres"] == 2 and f["future_career_concerns"] >= 4,
        "rekomendasi": "Pecah target jangka panjang (skripsi/karier) menjadi target mingguan kecil (micro-goals) dan jadwalkan konsultasi dengan Dosen PA.",
        "cf_pakar": 0.80
    },
    {
        "id": "R4",
        "nama": "Beban Tugas Menengah & Pola Tidur Terganggu (Stres Sedang)",
        "kondisi": lambda f: f["prediksi_stres"] == 1 and f["study_load"] >= 3 and f["sleep_quality"] <= 3,
        "rekomendasi": "Gunakan teknik Pomodoro (25 menit fokus belajar, 5 menit istirahat) di sore/malam hari agar tugas selesai tanpa begadang.",
        "cf_pakar": 0.85
    },
    {
        "id": "R5",
        "nama": "Bentrok Jadwal Kuliah & Organisasi (Stres Sedang)",
        "kondisi": lambda f: f["prediksi_stres"] == 1 and f["extracurricular_activities"] >= 3 and f["study_load"] >= 3,
        "rekomendasi": "Terapkan metode Time Blocking di kalender mingguan untuk memisahkan jam kuliah, rapat organisasi, dan waktu istirahat.",
        "cf_pakar": 0.80
    },
    {
        "id": "R6",
        "nama": "Tekanan Pergaulan & Minim Dukungan Sosial (Stres Sedang)",
        "kondisi": lambda f: f["prediksi_stres"] == 1 and f["peer_pressure"] >= 4 and f["social_support"] <= 1,
        "rekomendasi": "Batasi distraksi media sosial saat jam belajar dan bentuk kelompok belajar kecil (2-3 teman) agar beban tugas terasa lebih ringan.",
        "cf_pakar": 0.75
    },
    {
        "id": "R7",
        "nama": "Performa Optimal & Tidur Terjaga (Stres Rendah)",
        "kondisi": lambda f: f["prediksi_stres"] == 0 and f["academic_performance"] >= 4 and f["sleep_quality"] >= 4,
        "rekomendasi": "Pertahankan ritme manajemen waktu saat ini dan gunakan 20% waktu luang mingguan untuk pengembangan skill atau portofolio karier.",
        "cf_pakar": 0.90
    },
    {
        "id": "R8",
        "nama": "Beban Ringan & Waktu Luang Berlebih (Stres Rendah)",
        "kondisi": lambda f: f["prediksi_stres"] == 0 and f["study_load"] <= 2 and f["extracurricular_activities"] <= 2,
        "rekomendasi": "Manfaatkan waktu luang secara terstruktur dengan menyusun jadwal belajar mandiri atau mengikuti kegiatan riset bersama dosen.",
        "cf_pakar": 0.80
    },
    {
        "id": "R9",
        "nama": "Aturan Penyeimbang Jadwal Harian (Fallback)",
        "kondisi": lambda f: True,
        "rekomendasi": "Buat daftar prioritas harian (To-Do List maksimal 3 tugas utama per hari) dan evaluasi penggunaan waktu setiap akhir pekan.",
        "cf_pakar": 0.65
    }
]

# 5. Fungsi Mesin Inferensi Forward Chaining + Certainty Factor
def jalankan_inferensi(input_dict):
    df_user = pd.DataFrame([input_dict])[FITUR_8]
    kelas = int(model_catboost.predict(df_user)[0][0])
    probabilitas = model_catboost.predict_proba(df_user)[0]
    cf_fakta = float(np.max(probabilitas))

    working_memory = input_dict.copy()
    working_memory["prediksi_stres"] = kelas

    aturan_aktif = []
    for aturan in BASIS_ATURAN:
        if aturan["kondisi"](working_memory):
            if aturan["id"] == "R9" and len(aturan_aktif) > 0:
                continue
            cf_hasil = round(cf_fakta * aturan["cf_pakar"], 4)
            aturan_aktif.append({
                "id": aturan["id"],
                "nama": aturan["nama"],
                "rekomendasi": aturan["rekomendasi"],
                "cf_pakar": aturan["cf_pakar"],
                "cf_hasil": cf_hasil
            })

    cf_total = aturan_aktif[0]["cf_hasil"]
    for i in range(1, len(aturan_aktif)):
        cf_total = cf_total + aturan_aktif[i]["cf_hasil"] * (1 - cf_total)

    return kelas, probabilitas, aturan_aktif, round(cf_total, 4)

# ==============================================================================
# ANTARMUKA PENGGUNA (UI STREAMLIT)
# ==============================================================================

# Header Utama
st.title("🎓 Sistem Klasifikasi Stres Akademik & Rekomendasi Manajemen Waktu")
st.markdown(
    "**Studi Kasus Mahasiswa Universitas Halu Oleo (UHO)** | "
    "Integrasi *CatBoost Classifier (8 Fitur)* dan *Forward Chaining – Certainty Factor*"
)
st.divider()

# Sidebar Kiri: Input Parameter Mahasiswa
with st.sidebar:
    st.header("📝 Input Kondisi Akademik")
    st.caption("Sesuaikan skala di bawah ini dengan kondisi Anda dalam seminggu terakhir:")

    sleep_quality = st.slider("1. Kualitas Tidur (0=Buruk, 5=Sangat Baik)", 0, 5, 2)
    academic_performance = st.slider("2. Performa Akademik / IPK (0=Rendah, 5=Memuaskan)", 0, 5, 3)
    study_load = st.slider("3. Beban Tugas & Kuliah (0=Ringan, 5=Sangat Berat)", 0, 5, 4)
    teacher_student = st.slider("4. Komunikasi dengan Dosen (0=Sulit, 5=Terbuka)", 0, 5, 3)
    future_career = st.slider("5. Kekhawatiran Karier & Lulus (0=Tenang, 5=Cemas)", 0, 5, 4)
    social_support = st.slider("6. Dukungan Sosial (0=Tidak Ada, 3=Sangat Kuat)", 0, 3, 2)
    peer_pressure = st.slider("7. Tekanan Teman Sebaya (0=Tidak Ada, 5=Tinggi)", 0, 5, 3)
    extracurricular = st.slider("8. Kepadatan Organisasi/UKM (0=Tidak Aktif, 5=Padat)", 0, 5, 3)

    tombol_analisis = st.button("🚀 Analisis & Buat Rekomendasi", type="primary", use_container_width=True)

# Susun dictionary input
data_mahasiswa = {
    "sleep_quality": sleep_quality,
    "academic_performance": academic_performance,
    "study_load": study_load,
    "teacher_student_relationship": teacher_student,
    "future_career_concerns": future_career,
    "social_support": social_support,
    "peer_pressure": peer_pressure,
    "extracurricular_activities": extracurricular
}

# Jalankan inferensi secara otomatis saat slider digeser atau tombol diklik
kelas_pred, prob_array, daftar_aturan, cf_gabungan = jalankan_inferensi(data_mahasiswa)
label_kelas = {0: "Stres Rendah", 1: "Stres Sedang", 2: "Stres Tinggi"}
status_teks = label_kelas[kelas_pred]

# Tabs Navigasi Utama
tab1, tab2, tab3 = st.tabs([
    "📊 Hasil Diagnosis & Rekomendasi",
    "📈 Perbandingan Model ML (XGBoost vs CatBoost)",
    "🧠 Basis Pengetahuan Aturan Pakar"
])

with tab1:
    # Baris 1: Kartu Metrik Ringkasan
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Prediksi Tingkat Stres", status_teks)
    with col_m2:
        st.metric("Keyakinan Model CatBoost", f"{np.max(prob_array)*100:.2f}%")
    with col_m3:
        st.metric("Keyakinan Rekomendasi (CF)", f"{cf_gabungan*100:.2f}%")

    # Alert Banner Berwarna sesuai Kelas Stres
    if kelas_pred == 0:
        st.success(f"**Status: {status_teks}** — Kondisi stres akademik Anda tergolong terkendali. Pertahankan keseimbangan jadwal belajar dan istirahat Anda.")
    elif kelas_pred == 1:
        st.warning(f"**Status: {status_teks}** — Terdeteksi peningkatan tekanan akademik. Diperlukan penyesuaian manajemen waktu agar tidak berlanjut ke stres berat.")
    else:
        st.error(f"**Status: {status_teks}** — Tingkat stres akademik Anda tinggi. Segera terapkan langkah prioritas manajemen waktu di bawah ini.")

    # Baris 2: Visualisasi Grafik Probabilitas & Profil Input
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("Distribusi Probabilitas CatBoost")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.2))
        kategori = ["Stres Rendah (0)", "Stres Sedang (1)", "Stres Tinggi (2)"]
        warna = ["#2ecc71", "#f39c12", "#e74c3c"]
        persen = [round(p * 100, 2) for p in prob_array]
        bars = ax1.barh(kategori, persen, color=warna, height=0.5)
        ax1.set_xlim(0, 118)
        ax1.set_xlabel("Probabilitas (%)")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        for b, v in zip(bars, persen):
            ax1.text(v + 2, b.get_y() + b.get_height()/2, f"{v}%", va="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig1)

    with col_g2:
        st.subheader("Profil Skor 8 Faktor Akademik Anda")
        df_profil = pd.DataFrame({
            "Faktor": ["Tidur", "Akademik", "Beban Tugas", "Dosen", "Karier", "Dukungan", "Tekanan", "Organisasi"],
            "Skor": list(data_mahasiswa.values())

    })
st.bar_chart(df_profil.set_index("Faktor"), height=265)
# Baris 3: Rekomendasi Manajemen Waktu dari Forward Chaining - CF
st.subheader("📋 Strategi Manajemen Waktu Personal (Forward Chaining – Certainty Factor)")
for r in daftar_aturan:
with st.container(border=True):
st.markdown(f"#### 🎯 [{r['id']}] {r['nama']}")
st.caption(f"Tingkat Keyakinan Aturan ($CF_{{hasil}}$): *{r['cf_hasil']100:.1f}% (Bobot Pakar: {r['cf_pakar']})")
st.write(r["rekomendasi"])
with tab2:
st.subheader("Hasil Evaluasi Eksperimen Model (Stratified 5-Fold CV & Data Uji)")
st.write("Perbandingan performa algoritma XGBoost dan CatBoost pada skenario 8 fitur, 19 fitur (tanpa blood_pressure), dan 20 fitur:")
try:
df_eksperimen = pd.read_csv("hasil_eksperimen_uho.csv")
st.dataframe(df_eksperimen, use_container_width=True, hide_index=True)
except FileNotFoundError:
st.info("File hasil_eksperimen_uho.csv belum ditemukan di folder yang sama dengan app.py.")
with tab3:
st.subheader("Basis Pengetahuan Aturan IF-THEN (Forward Chaining)")
st.write("Daftar aturan yang digunakan mesin inferensi untuk memetakan hasil prediksi CatBoost dan skor faktor dominan menjadi saran manajemen waktu:")
df_rules = pd.DataFrame([
{
"Kode Aturan": a["id"],
"Kondisi Pemicu (Premis)": a["nama"],
"CF Pakar": a["cf_pakar"],
"Rekomendasi Manajemen Waktu": a["rekomendasi"]
}
for a in BASIS_ATURAN
])
st.dataframe(df_rules, use_container_width=True, hide_index=True)
