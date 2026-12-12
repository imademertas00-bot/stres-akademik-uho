import streamlit as st
import pandas as pd
import numpy as np
import json
from catboost import CatBoostClassifier

# ==========================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS WEB
# ==========================================
st.set_page_config(
    page_title="UHO StressCare | Sistem Deteksi Stres Akademik",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Latar belakang utama */
    .stApp {
        background-color: #F4F7FB;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    /* Sembunyikan menu bawaan Streamlit agar mirip web asli */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1E56A0 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 25px rgba(15, 41, 66, 0.15);
    }
    .hero-badge {
        background-color: rgba(255, 255, 255, 0.18);
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        display: inline-block;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        opacity: 0.9;
        margin-top: 0.5rem;
        max-width: 780px;
    }

    /* Card Container */
    .web-card {
        background-color: #FFFFFF;
        padding: 1.6rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
        margin-bottom: 1.2rem;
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
        margin-bottom: 1rem;
    }

    /* Tombol Periksa Utama */
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #1E56A0 0%, #163172 100%);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        border: none;
        width: 100%;
        transition: all 0.25s ease;
        box-shadow: 0 4px 14px rgba(30, 86, 160, 0.3);
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px);
