import streamlit as st
import pandas as pd
import numpy as np
import json
from catboost import CatBoostClassifier

st.set_page_config(
    page_title="UHO StressCare | Sistem Deteksi Stres Akademik",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CSS_STYLE = """
<style>
    .stApp {
        background-color: #F4F7FB;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1E56A0 100%);
        padding: 2rem 2.4rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 25px rgba(15, 41, 66, 0.15);
    }
    .hero-badge {
        background-color: rgba(255, 255, 255, 0.18);
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        margin-top: 0.5rem;
    }
    .web-card {
        background-color: #FFFFFF;
        padding: 1.4rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
        margin-bottom: 1rem;
    }
    .section-title {
        color: #0F2942;
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .section-desc {
        color: #64748B;
        font-size: 0.88rem;
    }
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #1E56A0 0%, #163172 100%);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        border: none;
        width: 100%;
    }
    .wait-box {
        background-color: #FFFFFF;
        border: 2px dashed #CBD5E1;
        border-radius: 14px;
        padding: 2.8rem 1.5rem;
        text-align: center;
        color: #64748B;
    }
    .status-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1rem;
    }
    .status-rendah {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        color: #065F46;
    }
    .status-sedang {
        background-color: #FFFBEB;
        border: 2px solid #F59E0B;
        color: #92400E;
    }
    .status-tinggi {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        color: #991B1B;
    }
    .rec-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1E56A0;
        padding: 0.95rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.02);
    }
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    model = CatBoostClassifier()
    model.load_model("model_catboost_uho.cbm")
    try:
        with open("metadata_model.json", "r") as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    return model, meta


model, meta = load_assets()

HERO_HTML = (
    '<div class="hero-banner">'
    '<div class="hero-badge">🎓 UNIVERSITAS HALU OLEO • KOMPARASI XGBOOST & CATBOOST + SISTEM PAKAR</div>'
    '<div class="hero-title">UHO StressCare AI</div>'
    '<div class="hero-subtitle">'
    'Sistem klasifikasi tingkat stres akademik mahasiswa Universitas Halu Oleo menggunakan model terbaik hasil '
    'komparasi <b>XGBoost & CatBoost</b> yang terintegrasi dengan sistem pakar <b>Forward Chaining – Certainty Factor</b>.'
    '</div></div>'
)
st.markdown(HERO_HTML, unsafe_allow_html=True)

col_form, col_result = st.columns([1.35, 1], gap="large")

with col_form:
    st.markdown(
        '<div class="web-card">'
        '<div class="section-title">📋 Kuesioner 8 Indikator Utama Mahasiswa (Skala Likert 1–5)</div>'
        '<div class="section-desc">Pilih nilai 1 (Sangat Rendah/Tidak Pernah) hingga 5 (Sangat Tinggi/Selalu) sesuai kuesioner UHO.</div>'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("form_cek_stres"):
        c1, c2 = st.columns(2, gap="medium")

        with c1:
            st.markdown("##### 🧠 Kondisi Psikologis & Fisik")
            q_anxiety = st.slider("1. Tingkat Kecemasan Akademik (1–5)", 1, 5, 3)
            q_depression = st.slider("2. Tekanan Emosional / Depresi (1–5)", 1, 5, 3)
            q_sleep = st.slider("3. Kualitas Tidur (1=Sangat Buruk, 5=Sangat Baik)", 1, 5, 3)
            q_social = st.slider("4. Dukungan Sosial Keluarga/Teman (1–5)", 1, 5, 3)

        with c2:
            st.markdown("##### 📚 Beban Akademik & Karier")
            q_academic = st.slider("5. Performa Akademik / IPK (1=Rendah, 5=Sangat Baik)", 1, 5, 3)
            q_studyload = st.slider("6. Beban Studi & Tugas Kuliah (1=Ringan, 5=Sangat Berat)", 1, 5, 3)
            q_career = st.slider("7. Kekhawatiran Karier Masa Depan (1–5)", 1, 5, 3)
            q_extra = st.slider("8. Aktivitas Organisasi / Ekskul (1–5)", 1, 5, 3)

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍 Periksa Tingkat Stres Sekarang")


# Fungsi konversi skala kuesioner UHO (1-5) ke skala asli dataset latih model
def konversi_ke_skala_model(q_anx, q_dep, q_slp, q_aca, q_lod, q_car, q_ext, q_soc):
    return {
        "anxiety_level": round((q_anx - 1) * (21.0 / 4.0)),            # 1-5 -> 0-21
        "depression": round((q_dep - 1) * (27.0 / 4.0)),               # 1-5 -> 0-27
        "sleep_quality": round((q_slp - 1) * (5.0 / 4.0)),             # 1-5 -> 0-5
        "academic_performance": round((q_aca - 1) * (5.0 / 4.0)),      # 1-5 -> 0-5
        "study_load": round((q_lod - 1) * (5.0 / 4.0)),                # 1-5 -> 0-5
        "future_career_concerns": round((q_car - 1) * (5.0 / 4.0)),    # 1-5 -> 0-5
        "extracurricular_activities": round((q_ext - 1) * (5.0 / 4.0)),  # 1-5 -> 0-5
        "social_support": round((q_soc - 1) * (3.0 / 4.0))             # 1-5 -> 0-3
    }


def hitung_sistem_pakar(kelas_pred, data_input):
    rekomendasi = []
    cf_list = []

    def tambah_rule(judul, saran, cf_pakar, cf_user):
        cf_rule = round(cf_pakar * cf_user, 2)
        rekomendasi.append((judul, saran, cf_rule))
        cf_list.append(cf_rule)

    if kelas_pred == 2:
        tambah_rule(
            "Konseling Psikologis Prioritas",
            "Segera jadwalkan sesi konsultasi dengan dosen pembimbing akademik (PA) atau layanan konseling kampus UHO.",
            0.90, 0.90
        )
    if data_input["anxiety_level"] >= 14 or data_input["depression"] >= 15:
        tambah_rule(
            "Intervensi Manajemen Kecemasan & Emosi",
            "Terapkan teknik relaksasi pernapasan 4-7-8, kurangi kafein berlebih, dan batasi overthinking sebelum tidur.",
            0.85, 0.85
        )
    if data_input["sleep_quality"] <= 2:
        tambah_rule(
            "Perbaikan Pola & Higienitas Tidur",
            "Tetapkan jam tidur konsisten minimal 7 jam/malam dan hindari layar gawai 45 menit sebelum tidur.",
            0.80, 0.85
        )
    if data_input["study_load"] >= 4 or data_input["academic_performance"] <= 2:
        tambah_rule(
            "Restrukturisasi Jadwal & Prioritas Tugas",
            "Gunakan metode Pomodoro (25 menit fokus, 5 menit istirahat) dan pecah tugas besar menjadi target harian kecil.",
            0.80, 0.80
        )
    if data_input["future_career_concerns"] >= 4:
        tambah_rule(
            "Perencanaan Karier & Portofolio Bertahap",
            "Diskusikan peta jalan skripsi/karier bersama alumni atau dosen wali untuk mengurangi ketidakpastian pascakampus.",
            0.75, 0.80
        )
    if data_input["social_support"] <= 1:
        tambah_rule(
            "Penguatan Koneksi Sosial & Kelompok Belajar",
            "Bergabung dengan kelompok belajar atau komunitas positif di kampus agar beban akademik tidak dipikul sendirian.",
            0.75, 0.80
        )
    if not rekomendasi:
        tambah_rule(
            "Pemeliharaan Keseimbangan Akademik (Preventif)",
            "Pertahankan pola tidur, manajemen waktu kuliah, dan dukungan sosial yang sudah berjalan baik saat ini.",
            0.85, 0.85
        )

    cf_gabungan = cf_list[0]
    for cf_next in cf_list[1:]:
        cf_gabungan = cf_gabungan + cf_next * (1 - cf_gabungan)

    return rekomendasi, round(cf_gabungan * 100, 1)


with col_result:
    st.markdown(
        '<div class="web-card">'
        '<div class="section-title">📊 Hasil Analisis & Rekomendasi</div>'
        '<div class="section-desc">Hasil prediksi model CatBoost (terbaik dari komparasi XGBoost vs CatBoost) dan keyakinan pakar.</div>'
        '</div>',
        unsafe_allow_html=True
    )

    if not submitted:
        st.markdown(
            '<div class="wait-box">'
            '<div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🩺</div>'
            '<div style="font-weight: 700; color: #1E293B; font-size: 1.1rem;">Menunggu Pemeriksaan</div>'
            '<p style="margin-top: 0.4rem; font-size: 0.92rem;">Atur ke-8 indikator kuesioner (skala 1–5) di sebelah kiri, lalu klik tombol <b>Periksa Tingkat Stres Sekarang</b>.</p>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        input_dict = konversi_ke_skala_model(
            q_anxiety, q_depression, q_sleep, q_academic,
            q_studyload, q_career, q_extra, q_social
        )

        urutan_model = list(model.feature_names_) if model.feature_names_ else list(input_dict.keys())
        baris_data = [input_dict.get(col, 0) for col in urutan_model]
        df_input = pd.DataFrame([baris_data], columns=urutan_model)

        pred_kelas = int(model.predict(df_input).flatten()[0])
        proba = model.predict_proba(df_input)[0]
        conf_model = round(float(np.max(proba)) * 100, 1)

        label_map = {
            0: ("STRES RENDAH", "status-rendah", "🟢 Kondisi psikologis dan beban akademik Anda tergolong terkendali."),
            1: ("STRES SEDANG", "status-sedang", "🟡 Terdeteksi tekanan akademik/emosional moderat yang perlu dikelola."),
            2: ("STRES TINGGI", "status-tinggi", "🔴 Terdeteksi beban stres tinggi. Disarankan segera melakukan langkah pemulihan.")
        }
        judul_status, css_status, ket_status = label_map[pred_kelas]

        st.markdown(
            f'<div class="status-box {css_status}">'
            f'<div style="font-size: 0.85rem; font-weight: 700; letter-spacing: 0.05em;">KATEGORI TINGKAT STRES</div>'
            f'<div style="font-size: 1.75rem; font-weight: 800; margin: 0.3rem 0;">{judul_status}</div>'
            f'<div style="font-size: 0.92rem;">{ket_status}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        rekomendasi_list, cf_total = hitung_sistem_pakar(pred_kelas, input_dict)

        m1, m2 = st.columns(2)
        m1.metric("Probabilitas CatBoost", f"{conf_model}%")
        m2.metric("Keyakinan Pakar (CF)", f"{cf_total}%")

        with st.expander("Lihat Rincian Probabilitas & Hasil Konversi Skala"):
            st.write(f"- Stres Rendah: {proba[0]*100:.1f}%")
            st.write(f"- Stres Sedang: {proba[1]*100:.1f}%")
            st.write(f"- Stres Tinggi: {proba[2]*100:.1f}%")
            st.caption(f"Nilai terkonversi ke skala dataset latih: {input_dict}")

        st.markdown("#### 💡 Rekomendasi Penanganan")
        for judul_rec, isi_rec, cf_item in rekomendasi_list:
            st.markdown(
                f'<div class="rec-card">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">'
                f'<span style="font-weight: 700; color: #0F2942; font-size: 0.98rem;">{judul_rec}</span>'
                f'<span style="background-color: #E0E7FF; color: #1E40AF; padding: 2px 10px; border-radius: 12px; font-size: 0.78rem; font-weight: 700;">CF: {cf_item:.2f}</span>'
                f'</div>'
                f'<div style="color: #334155; font-size: 0.9rem; line-height: 1.45;">{isi_rec}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
