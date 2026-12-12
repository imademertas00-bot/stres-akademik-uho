        """, unsafe_allow_html=True)
    else:
        # Susun urutan fitur sesuai pelatihan model.
        input_dict = {
            "anxiety_level": anxiety_level,
            "depression": depression,
            "sleep_quality": sleep_quality,
            "academic_performance": academic_performance,
            "study_load": study_load,
            "future_career_concerns": future_career_concerns,
            "extracurricular_activities": extracurricular_activities,
            "social_support": social_support
        }

        urutan_fitur = meta.get("fitur", list(input_dict.keys()))

        # Pastikan seluruh fitur yang dibutuhkan model tersedia.
        fitur_hilang = [fitur for fitur in urutan_fitur if fitur not in input_dict]
        if fitur_hilang:
            st.error(
                "Fitur berikut tidak ditemukan pada input aplikasi: "
                + ", ".join(fitur_hilang)
            )
            st.stop()

        df_input = pd.DataFrame(
            [[input_dict[fitur] for fitur in urutan_fitur]],
            columns=urutan_fitur
        )

        # Prediksi kelas dan probabilitas dari CatBoost.
        pred_kelas = int(np.asarray(model.predict(df_input)).flatten()[0])
        proba = model.predict_proba(df_input)[0]
        conf_model = round(float(np.max(proba)) * 100, 1)

        label_map = {
            0: (
                "STRES RENDAH",
                "status-rendah",
                "🟢 Kondisi psikologis dan beban akademik Anda tergolong terkendali."
            ),
            1: (
                "STRES SEDANG",
                "status-sedang",
                "🟡 Terdeteksi tekanan akademik/emosional moderat yang perlu dikelola."
            ),
            2: (
                "STRES TINGGI",
                "status-tinggi",
                "🔴 Terdeteksi beban stres tinggi. Disarankan segera melakukan langkah pemulihan."
            )
        }

        if pred_kelas not in label_map:
            st.error(
                f"Label kelas hasil model ({pred_kelas}) tidak dikenali. "
                "Periksa kembali pemetaan label pada dataset."
            )
            st.stop()

        judul_status, css_status, ket_status = label_map[pred_kelas]

        st.markdown(
            f"""
            <div class="status-box {css_status}">
                <div style="font-size:0.85rem; font-weight:700; letter-spacing:0.5px;">
                    KATEGORI TINGKAT STRES
                </div>
                <h2 style="margin:0.45rem 0;">{judul_status}</h2>
                <p style="margin:0;">{ket_status}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Metrik probabilitas model dan CF sistem pakar.
        rekomendasi_list, cf_total = hitung_sistem_pakar(pred_kelas, input_dict)

        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Model CatBoost", f"{conf_model}%")
        m2.metric("Keyakinan Pakar (CF Gabungan)", f"{cf_total}%")

        # Rincian probabilitas tiga kelas.
        with st.expander("Lihat Rincian Probabilitas Tiap Kelas"):
            st.write(f"- **Stres Rendah:** {proba[0] * 100:.1f}%")
            st.write(f"- **Stres Sedang:** {proba[1] * 100:.1f}%")
            st.write(f"- **Stres Tinggi:** {proba[2] * 100:.1f}%")

        st.markdown("#### 💡 Rekomendasi Penanganan Terpersonalisasi")

        for judul_rec, isi_rec, cf_item in rekomendasi_list:
            st.markdown(
                f"""
                <div class="rec-card">
                    <strong>{judul_rec}</strong><br>
                    <span style="font-size:0.85rem; color:#64748B;">
                        CF Rule: {cf_item:.2f}
                    </span>
                    <p style="margin:0.55rem 0 0 0;">{isi_rec}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            "Catatan: Hasil ini merupakan keluaran model klasifikasi dan sistem rekomendasi, "
            "bukan diagnosis medis atau psikologis."
        )
