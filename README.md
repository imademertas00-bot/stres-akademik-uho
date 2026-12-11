# Klasifikasi Tingkat Stres Akademik Mahasiswa Menggunakan XGBoost dan CatBoost dengan Forward Chaining–Certainty Factor

**Proyek Final (UAS) Mata Kuliah Kecerdasan Buatan ()**  
* **Nama Mahasiswa:** `[I Made Merta Santika]`  
* **NIM:** `[E1E125012]`  
* **Program Studi:** Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo (UHO)  
* **Aplikasi Web Interaktif (Live Demo):** [Buka Aplikasi Streamlit](https://streamlit.app)

---

## 1. Deskripsi Proyek
Sistem cerdas hibrida ini memadukan algoritma pembelajaran mesin berbasis *ensemble* (**CatBoost** dan **XGBoost**) dengan sistem pakar berbasis aturan (**Forward Chaining** dan **Certainty Factor**) untuk:
1. Mengklasifikasikan tingkat stres akademik mahasiswa menjadi tiga kategori (**Stres Rendah**, **Stres Sedang**, dan **Stres Tinggi**) hanya menggunakan **8 indikator perilaku akademik non-sensitif** hasil seleksi korelasi peringkat Spearman dan prinsip minimisasi data sesuai **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)**.
2. Merumuskan rekomendasi strategi manajemen waktu yang spesifik dan terukur tingkat kepastiannya (*Certainty Factor*) melalui **9 aturan produksi (`R1`–`R9`)**.

---

## 2. Arsitektur & Alur Metode
1. **Akuisisi & Partisi Data:** Dataset publik *Student Stress Factors* (*n* = 1.100) dipartisi secara terstratifikasi menjadi **80% Data Latih (*n* = 880)** dan **20% Data Uji (*n* = 220)**.
2. **Seleksi Fitur & Privasi (UU PDP):** Eliminasi 12 variabel klinis/medis sensitif (`blood_pressure`, `depression`, `mental_health_history`, dll.) dan validasi korelasi Spearman pada 8 fitur terpilih (`sleep_quality`, `future_career_concerns`, `academic_performance`, `extracurricular_activities`, `peer_pressure`, `teacher_student_relationship`, `study_load`, `social_support`).
3. **Pemodelan & Evaluasi ML:** Komparasi *CatBoost* vs *XGBoost* menggunakan *Stratified 5-Fold Cross-Validation* (*Macro F1-Score*) dan pengujian akhir pada data uji (*Accuracy*, *Macro Precision*, *Macro Recall*, *Macro F1-Score*, serta *Learning Curve* deteksi *overfitting*).
4. **Sistem Pakar (Forward Chaining–Certainty Factor):** Menghubungkan probabilitas kelas prediksi model terbaik (`P_model`) dengan 9 aturan produksi (`R1`–`R9`) untuk menghitung keyakinan rekomendasi menggunakan kombinasi paralel *Certainty Factor*.
5. **Uji Lapangan Anonim (*Pilot Deployment*):** Diterapkan pada **60 responden mahasiswa aktif Universitas Halu Oleo** lintas fakultas secara anonim.

---

## 3. Struktur Repositori
```text
├── Proyek_UAS_AI_Stres_Akademik_UHO.ipynb   # Notebook lengkap (EDA, Modeling, Learning Curve, FC-CF, Uji UHO)
├── app.py                                   # Kode sumber aplikasi web interaktif Streamlit
├── model_catboost_uho.cbm                   # Model CatBoost 8 Fitur terlatih
├── metadata_model.json                      # Metadata fitur dan kelas target
├── requirements.txt                         # Daftar dependensi pustaka Python
├── StressLevelDataset.csv                   # Dataset publik pelatihan & pengujian (n = 1.100)
├── Hasil_Prediksi_Mahasiswa_UHO.xlsx        # Hasil uji coba lapangan 60 mahasiswa UHO (anonim)
├── hasil_evaluasi_model.csv                 # Rekap metrik evaluasi data uji
└── README.md                                # Dokumentasi proyek

```

---

## 4. Cara Menjalankan Secara Lokal
1. Kloning repositori ini:
   ```bash
   git clone https://github.com[username_github_anda]/[nama_repo_anda].git
   cd [nama_repo_anda]
   ```
2. Instal dependensi yang diperlukan:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## 5. Tata Kelola Etika AI & Kontribusi SDGs
* **Privasi Data:** Menerapkan *privacy-by-design* sesuai UU No. 27 Tahun 2022 (tanpa Nama, NIM, email, maupun data medis sensitif).
* **Kendali Manusia (*Human Oversight*):** Sesuai rekomendasi UNESCO (2021) dan SE Menkominfo No. 9/2023, sistem berfungsi sebagai skrining awal dan panduan manajemen waktu, bukan diagnosis klinis psikologis.
* **Kontribusi SDGs:** Mendukung **SDG 3 (*Good Health and Well-being*)** dan **SDG 4 (*Quality Education*)**.
