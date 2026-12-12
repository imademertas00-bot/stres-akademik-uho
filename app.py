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
        '<div class="section-title">📋 Kuesioner 8 Indikator Akademik & Sosial Mahasiswa UHO</div>'
        '<div class="section-desc">Isi setiap indikator sesuai skala asli kuesioner (0–5 untuk indikator umum, 0–3 untuk dukungan sosial).</div>'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("form_cek_stres"):
        c1, c2 = st.columns(2, gap="medium")

        with c1:
            st.markdown("##### 📚 Akademik & Masa Depan")
            sleep_quality = st.slider(
                "1. Kualitas Tidur (0 = Sangat Buruk, 5 = Sangat Baik)", 0, 5, 2
            )
            academic_performance = st.slider(
                "2. Performa Akademik / IPK (0 = Sangat Rendah, 5 = Sangat Baik)", 0, 5, 3
            )
            study_load = st.slider(
                "3. Beban Belajar & Tugas Kuliah (0 = Ringan, 5 = Sangat Berat)", 0, 5, 3
            )
            future_career_concerns = st.slider(
                "5. Kekhawatiran Karier Masa Depan (0 = Tidak Khawatir, 5 = Sangat Khawatir)", 0, 5, 3
            )

        with c2:
            st.markdown("##### 🤝 Lingkungan Kampus & Sosial")
            teacher_student_relationship = st.slider(
                "4. Hubungan Dosen–Mahasiswa (0 = Tidak Nyaman, 5 = Sangat Nyaman)", 0, 5, 3
            )
            social_support = st.slider(
                "6. Dukungan Sosial Keluarga/Teman (0 = Tidak Ada, 3 = Sangat Kuat)", 0, 3, 2
            )
            peer_pressure = st.slider(
                "7. Tekanan Teman Sebaya (0 = Tidak Ada, 5 = Sangat Tinggi)", 0, 5, 2
            )
            extracurricular_activities = st.slider(
                "8. Aktivitas Ekstrakurikuler / Organisasi (0 = Tidak Aktif, 5 = Sangat Padat)", 0, 5, 2
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍 Periksa Tingkat Stres Sekarang")


def hitung_sistem_pakar(kelas_pred, data_input):
    rekomendasi = []
    cf_list = []

    def tambah_rule(judul, saran, cf_pakar, cf_user):
        cf_rule = round(cf_pakar * cf_user, 2)
        rekomendasi.append((judul, saran, cf_rule))
        cf_list.append(cf_rule)

    if kelas_pred == 2:
        tambah_rule(
            "Konseling Akademik & Psikologis Prioritas",
            "Segera jadwalkan konsultasi dengan Dosen Pembimbing Akademik (PA) atau layanan konseling mahasiswa UHO.",
            0.90, 0.90
        )
    if data_input["sleep_quality"] <= 2:
        tambah_rule(
            "Perbaikan Pola & Higienitas Tidur (Sleep Hygiene)",
            "Tetapkan jam tidur teratur minimal 7 jam/malam dan hindari begadang mengerjakan laporan/tugas mendekati tenggat.",
            0.85, 0.85
        )
    if data_input["study_load"] >= 4 or data_input["academic_performance"] <= 2:
        tambah_rule(
            "Restrukturisasi Jadwal & Manajemen Tugas Kuliah",
            "Gunakan teknik Pomodoro (25 menit fokus, 5 menit istirahat) dan susun skala prioritas laporan praktikum serta tugas.",
            0.85, 0.80
        )
    if data_input["future_career_concerns"] >= 4:
        tambah_rule(
            "Perencanaan Studi Lanjut & Kesiapan Karier",
            "Susun peta jalan target semester hingga skripsi dan diskusikan prospek karier bersama dosen wali atau alumni.",
            0.80, 0.80
        )
    if data_input["teacher_student_relationship"] <= 2:
        tambah_rule(
            "Optimalisasi Komunikasi & Bimbingan Dosen",
            "Manfaatkan jam konsultasi akademik secara terstruktur dengan menyiapkan daftar pertanyaan sebelum menemui dosen.",
            0.75, 0.80
        )
    if data_input["social_support"] <= 1 or data_input["peer_pressure"] >= 4:
        tambah_rule(
            "Penguatan Dukungan Sosial & Regulasi Tekanan Sebaya",
            "Bangun kelompok belajar yang suportif di kampus dan kurangi perbandingan pencapaian sosial yang memicu tekanan.",
            0.80, 0.80
        )
    if data_input["extracurricular_activities"] >= 4 and data_input["study_load"] >= 4:
        tambah_rule(
            "Penyeimbangan Beban Organisasi dan Akademik",
            "Evaluasi kembali keterlibatan kepanitiaan/UKM agar tidak berbenturan dengan jadwal kuliah dan praktikum utama.",
            0.75, 0.85
        )
    if not rekomendasi:
        tambah_rule(
            "Pemeliharaan Keseimbangan Akademik (Preventif)",
            "Pertahankan pola tidur, manajemen beban belajar, dan dukungan sosial yang sudah berjalan baik saat ini.",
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
            '<p style="margin-top: 0.4rem; font-size: 0.92rem;">Isi ke-8 indikator sesuai skala kuesioner di sebelah kiri, lalu klik tombol <b>Periksa Tingkat Stres Sekarang</b>.</p>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        input_dict = {
            "sleep_quality": sleep_quality,
            "academic_performance": academic_performance,
            "study_load": study_load,
            "teacher_student_relationship": teacher_student_relationship,
            "future_career_concerns": future_career_concerns,
            "social_support": social_support,
            "peer_pressure": peer_pressure,
            "extracurricular_activities": extracurricular_activities
        }

        urutan_model = list(model.feature_names_) if model.feature_names_ else list(input_dict.keys())
        baris_data = [input_dict.get(col, 0) for col in urutan_model]
        df_input = pd.DataFrame([baris_data], columns=urutan_model)

        pred_kelas = int(model.predict(df_input).flatten()[0])
        proba = model.predict_proba(df_input)[0]
        conf_model = round(float(np.max(proba)) * 100, 1)

        label_map = {
            0: ("STRES RENDAH", "status-rendah", "🟢 Kondisi beban akademik dan lingkungan sosial Anda tergolong terkendali."),
            1: ("STRES SEDANG", "status-sedang", "🟡 Terdeteksi tekanan akademik/sosial moderat yang perlu dikelola."),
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

        with st.expander("Lihat Rincian Probabilitas 3 Kelas & Data Input"):
            st.write(f"- Stres Rendah: {proba[0]*100:.1f}%")
            st.write(f"- Stres Sedang: {proba[1]*100:.1f}%")
            st.write(f"- Stres Tinggi: {proba[2]*100:.1f}%")
            st.caption(f"Urutan fitur model: {urutan_model}")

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
