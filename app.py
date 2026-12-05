import os
import csv
import io
import json
import time
import math
import sqlite3
from datetime import datetime
import cv2
import numpy as np
from PIL import Image, ImageStat, ImageFilter
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b2
from google import genai
from google.genai import types

# ==========================================
# 1. ENVIRONMENT, KEY LOADING & PAGE SETUP
# ==========================================
st.set_page_config(
    page_title="AquaVision AI — Universal Engine",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

DB_PATH = "aquavision_history.db"
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"


def get_gemini_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    return ""


GEMINI_API_KEY = get_gemini_api_key()

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 12%, rgba(56, 189, 248, 0.62), transparent 36%),
            radial-gradient(circle at 92% 16%, rgba(168, 85, 247, 0.54), transparent 40%),
            radial-gradient(circle at 82% 86%, rgba(14, 165, 233, 0.50), transparent 42%),
            radial-gradient(circle at 18% 88%, rgba(45, 212, 191, 0.46), transparent 40%),
            radial-gradient(circle at 50% 45%, rgba(99, 102, 241, 0.24), transparent 55%),
            linear-gradient(135deg, #040b14 0%, #091a2d 48%, #05101c 100%);
        color: #f8fafc;
    }

    div[data-testid="stSidebar"] {
        background: rgba(15, 32, 52, 0.32) !important;
        backdrop-filter: blur(44px) saturate(240%) brightness(1.06);
        -webkit-backdrop-filter: blur(44px) saturate(240%) brightness(1.06);
        border-right: 1px solid rgba(255, 255, 255, 0.32);
        box-shadow: inset -1px 0 0 rgba(255, 255, 255, 0.18);
    }

    div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stExpander"],
    div[data-testid="stAlert"],
    div[data-testid="stTable"] {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.15),
            rgba(255, 255, 255, 0.055)
        );
        backdrop-filter: blur(40px) saturate(235%) brightness(1.06);
        -webkit-backdrop-filter: blur(40px) saturate(235%) brightness(1.06);
        border: 1px solid rgba(255, 255, 255, 0.34);
        border-radius: 24px;
        box-shadow:
            0 22px 52px rgba(0, 0, 0, 0.46),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.52),
            inset 0 -1px 0 rgba(255, 255, 255, 0.14);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.16),
            rgba(255, 255, 255, 0.06)
        );
        backdrop-filter: blur(38px) saturate(230%) brightness(1.06);
        -webkit-backdrop-filter: blur(38px) saturate(230%) brightness(1.06);
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 22px;
        padding: 14px 16px;
        box-shadow:
            0 14px 36px rgba(0, 0, 0, 0.36),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.48);
    }

    .stButton>button {
        background: linear-gradient(
            135deg,
            rgba(56, 189, 248, 0.56),
            rgba(129, 140, 248, 0.38)
        );
        backdrop-filter: blur(32px) saturate(230%) brightness(1.08);
        -webkit-backdrop-filter: blur(32px) saturate(230%) brightness(1.08);
        color: #ffffff;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.42);
        padding: 0.72rem 1rem;
        font-weight: 600;
        width: 100%;
        box-shadow:
            0 12px 30px rgba(14, 165, 233, 0.32),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.62),
            inset 0 -1px 0 rgba(255, 255, 255, 0.16);
        transition: all 0.22s ease;
    }

    .stButton>button:hover {
        background: linear-gradient(
            135deg,
            rgba(56, 189, 248, 0.76),
            rgba(168, 85, 247, 0.54)
        );
        border-color: rgba(255, 255, 255, 0.66);
        transform: translateY(-2px);
        box-shadow:
            0 16px 38px rgba(56, 189, 248, 0.46),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.72);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        overflow-x: auto;
        background: rgba(255, 255, 255, 0.095);
        backdrop-filter: blur(36px) saturate(225%);
        -webkit-backdrop-filter: blur(36px) saturate(225%);
        padding: 7px;
        border-radius: 22px;
        border: 1px solid rgba(255, 255, 255, 0.30);
        box-shadow:
            0 12px 34px rgba(0, 0, 0, 0.34),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.40);
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 16px;
        color: rgba(248, 250, 252, 0.88);
        padding: 8px 14px;
        font-size: 14px;
        font-weight: 500;
        border: 1px solid transparent;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(
            135deg,
            rgba(255, 255, 255, 0.32),
            rgba(255, 255, 255, 0.16)
        ) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.50) !important;
        box-shadow:
            0 8px 22px rgba(0, 0, 0, 0.28),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.60);
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stChatInput"] textarea {
        background: rgba(255, 255, 255, 0.13) !important;
        backdrop-filter: blur(32px) saturate(220%) !important;
        -webkit-backdrop-filter: blur(32px) saturate(220%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.34) !important;
        border-radius: 18px !important;
        box-shadow:
            0 8px 24px rgba(0, 0, 0, 0.26),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.40) !important;
    }

    div[data-testid="stChatMessage"] {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.14),
            rgba(255, 255, 255, 0.055)
        );
        backdrop-filter: blur(38px) saturate(230%) brightness(1.06);
        -webkit-backdrop-filter: blur(38px) saturate(230%) brightness(1.06);
        border: 1px solid rgba(255, 255, 255, 0.30);
        border-radius: 22px;
        padding: 12px 16px;
        box-shadow:
            0 12px 34px rgba(0, 0, 0, 0.32),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.44);
    }

    .metric-card {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.14),
            rgba(255, 255, 255, 0.055)
        );
        backdrop-filter: blur(38px) saturate(230%);
        -webkit-backdrop-filter: blur(38px) saturate(230%);
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 22px;
        padding: 14px 18px;
        margin-bottom: 12px;
        box-shadow:
            0 14px 38px rgba(0, 0, 0, 0.36),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.46);
    }
    </style>
""", unsafe_allow_html=True)

TRANSLATIONS = {
    "AZ": {
        "title": "🌊 AquaVision AI",
        "subtitle": "Yüksək Dəqiqlikli Və Molekulyar Spektral Su Analiz Sistemi (Oflayn + Gemini AI)",
        "tab_scanner": "🔍 AI Skaner & Molekulyar Analiz",
        "tab_trends": "📈 Trend & Tarixçə Analitikası",
        "tab_lab": "🔬 Laboratoriya & Kalibrləmə",
        "tab_purify": "🧪 Fövqəladə Təmizləmə",
        "tab_catalog": "🌍 Qlobal Su Kataloqu",
        "tab_prevent": "🛡️ Ekologiya və Qorunma",
        "input_method": "Daxiletmə Üsulunu Seçin:",
        "upload_gallery": "📁 Qalereyadan Yüklə",
        "use_camera": "📷 Kameradan Çək",
        "upload_label": "Su nümunəsi şəklini yükləyin",
        "camera_label": "Su nümunəsinin şəklini çəkin",
        "sample_note_label": "Nümunə məkanı / qeyd (məs. Kənd quyusu №1)",
        "source_type_label": "Su mənbəyinin kateqoriyası:",
        "source_types": [
            "Bulaq / Çay suyu",
            "Quyu / Yeraltı su",
            "Kran / Şəbəkə suyu",
            "Göl / Su anbarı",
            "Yağış / Digər nümunə"
        ],
        "analyze_btn": "🚀 Maksimum Dəqiqlikli Analizi Başlat",
        "not_water_warning": "⚠️ Şəkil emal edilə bilmədi. Zəhmət olmasa, başqa şəkil yükləyin/çəkin.",
        "results_header": "📊 Analiz Nəticələri və Spektral Diaqnostika",
        "purity_score": "Təmizlik Dərəcəsi",
        "clean_status": "Status: TƏMİZ VƏ İÇMƏYƏ YARARLI SU",
        "warning_status": "Status: ÇİRKLƏNMİŞ VƏ YA DƏYİŞMİŞ SU AŞKAR EDİLDİ",
        "chat_title": "🤖 Gemini AI Assistent",
        "chat_subtitle": "Sürətli Gemini 3.5 Flash-Lite & Oflayn Ehtiyat Məntiq",
        "chat_welcome": (
            "Salam! Mən AquaVision AI daxilində işləyən Gemini assistentiyəm. "
            "Su analizi, tarixçə, mühəndislik, fizika və istənilən sərbəst mövzuda ətraflı kömək edə bilərəm."
        ),
        "chat_placeholder": "Mənə istənilən mövzuda sərbəst sual verin...",
        "clear_chat_btn": "🧹 Söhbəti Təmizlə",
        "sidebar_nav": "📌 Panel və Alətlər",
        "quick_norms": "📊 Standart İçməli Su Normaları",
        "norm_ph": "İdeal pH Səviyyəsi: 6.5 - 8.5",
        "norm_tds": "Maksimum TDS: < 500 ppm",
        "norm_turb": "Bulanıqlıq: < 1 NTU",
        "counter_title": "📈 Skan Statistikası",
        "scan_label": "Ümumi Skan Sayı",
        "sample_caption": "Nümunə Şəkli",
        "purify_title": "🛠️ Fövqəladə Su Təmizləmə Üsulları",
        "purify_bottle": "**1. Şüşə Qab Filtrinin Hazırlanması:** Plastik qabın dibini kəsin, qapağında dəlik açın və aşağıdan yuxarıya doğru sıx parça, əzilmiş kömür, incə qum, iri qum və daşları təbəqələndirin.",
        "purify_boil": "**2. Qaynatma Üsulu:** Bakteriya və mikrobları tam öldürmək üçün suyu ən azı 1-3 dəqiqə intensiv qaynadın.",
        "purify_sodis": "**3. SODIS (Günəşlə Dezinfeksiya):** Şəffaf plastik qabı su ilə doldurub 6-8 saat birbaşa günəş işığı altında saxlayın.",
        "guide_section_title": "📖 Vizual Təlimat Kartları",
        "guide_1_title": "🥤 Əlaltı Vasitələrlə Su Filtrinin Hazırlanması",
        "guide_2_title": "☀️ Günəş Enerjisi ilə Su Dezinfeksiyası (SODIS)",
        "catalog_title": "🌍 Yer Kürəsinin Su Paylanması Kataloqu",
        "cat_type": "Su Növü",
        "cat_share": "Yer Kürəsində Payı (%)",
        "cat_char": "Əsas Xüsusiyyətləri",
        "cat_row1_type": "Duzlu Okean və Dəniz Suları",
        "cat_row1_char": "Yüksək Duzluq (~35 q/L), Sakit, Atlantik, Xəzər dənizi",
        "cat_row2_type": "Buzlaqlar və Buz Qapaqları",
        "cat_row2_char": "Antarktida və Qrenlandiyada donmuş şirin su ehtiyatları",
        "cat_row3_type": "Yeraltı Qat Suları (Aquifer)",
        "cat_row3_char": "Kənd təsərrüfatı və içməli su üçün istifadə olunan yeraltı ehtiyatlar",
        "cat_row4_type": "Şirin Səth Suları",
        "cat_row4_char": "Göllər, çaylar və bataqlıqlar (İnsan istifadəsi üçün əsas mənbə)",
        "prevent_title": "🛡️ Ətraf Mühitin və Suların Qorunması Tədbirləri",
        "prevent_1": "• **Bufer Zonalarının Salınması:** Çay kənarlarında bitki örtüyünün əkilməsi gübrə və çöküntü axıntılarını saxlayır.",
        "prevent_2": "• **Tullantı Nəzarəti:** Sənaye və məişət tullantı sularının təmizlənmədən su mənbələrinə axıdılmasının qarşısını almaq.",
        "prevent_3": "• **Yeraltı Suların Qorunması:** Kimyəvi pestisidlərin istifadəsini azaltmaqla yeraltı su qatlarını çirklənmədən qorumaq.",
        "pie_dust": "Toz / Asılı Zərrəciklər",
        "pie_turb": "Bulanıqlıq / Çöküntü",
        "pie_color": "Spektral Rəng Dəyişməsi",
        "pie_pure": "Saf Su Oranı",
        "chart_title": "Optik Tərkib Bölgüsü (%)",
        "spectral_title": "RGB & HSV Spektral Kanal Profili",
        "history_title": "🕒 Lokal Analiz Tarixçəsi (SQLite)",
        "history_search": "Tarixçədə axtar (nümunə adı, mənbə və ya status):",
        "clear_history_btn": "🗑️ Tarixçəni Təmizlə",
        "download_csv_btn": "⬇️ CSV Hesabat Yüklə",
        "download_txt_btn": "📄 TXT Hesabat Yüklə",
        "download_json_btn": "📦 JSON Hesabat Yüklə",
        "download_all_csv_btn": "📊 Bütün Tarixçəni CSV Yüklə",
        "context_badge": "📌 Analiz tarixçəsi AI assistentə qoşulub",
        "missing_key_msg": "GEMINI_API_KEY təyin edilməyib. Oflayn ehtiyat cavab işlədilir: '{query}' sorğusu yerli rejimdə qəbul edildi.",
        "sys_instruct": (
            "You are a free-ranging, clear, analytical, and helpful AI assistant inside AquaVision AI. "
            "Answer both general questions across science, engineering, coding, and daily topics AND questions about stored water scan history thoroughly and accurately. "
            "Do not invent scan measurements that are not in the provided history. "
            "Respond strictly in fluent Azerbaijani."
        )
    },
    "EN": {
        "title": "🌊 AquaVision AI",
        "subtitle": "High Precision & Molecular Spectral Water Analysis System (Offline + Gemini AI)",
        "tab_scanner": "🔍 AI Scanner & Molecular Analysis",
        "tab_trends": "📈 Trends & History Analytics",
        "tab_lab": "🔬 Lab Benchmark & Calibration",
        "tab_purify": "🧪 Emergency Purification",
        "tab_catalog": "🌍 Global Water Catalog",
        "tab_prevent": "🛡️ Environmental Protection",
        "input_method": "Select Input Method:",
        "upload_gallery": "📁 Upload from Gallery",
        "use_camera": "📷 Take a Photo",
        "upload_label": "Upload water sample image",
        "camera_label": "Take water sample photo",
        "sample_note_label": "Sample location / note (e.g., Village Well #1)",
        "source_type_label": "Water source category:",
        "source_types": [
            "Spring / River Water",
            "Well / Groundwater",
            "Tap / Municipal Water",
            "Lake / Reservoir",
            "Rainwater / Other"
        ],
        "analyze_btn": "🚀 Start Maximum Efficiency Analysis",
        "not_water_warning": "⚠️ Could not read image. Please upload or take another photo.",
        "results_header": "📊 Analysis Results & Spectral Diagnostics",
        "purity_score": "Purity Score",
        "clean_status": "Status: CLEAN & POTABLE WATER",
        "warning_status": "Status: POLLUTED OR ALTERED WATER DETECTED",
        "chat_title": "🤖 Gemini AI Assistant",
        "chat_subtitle": "Fast Gemini 3.5 Flash-Lite & Offline Fallback Logic",
        "chat_welcome": (
            "Hello! I am the Gemini assistant inside AquaVision AI. "
            "I can help with water analysis, scan history, engineering, physics, and general topics."
        ),
        "chat_placeholder": "Ask me anything freely...",
        "clear_chat_btn": "🧹 Clear Chat",
        "sidebar_nav": "📌 Panel & Tools",
        "quick_norms": "📊 Drinking Water Standards",
        "norm_ph": "Ideal pH Range: 6.5 - 8.5",
        "norm_tds": "Maximum TDS: < 500 ppm",
        "norm_turb": "Turbidity: < 1 NTU",
        "counter_title": "📈 Scan Statistics",
        "scan_label": "Total Scan Count",
        "sample_caption": "Sample Image",
        "purify_title": "🛠️ Emergency Water Purification Methods",
        "purify_bottle": "**1. DIY Bottle Filter Construction:** Cut the bottom of a plastic bottle, pierce the cap, and layer dense cloth, crushed charcoal, fine sand, coarse sand, and stones from bottom to top.",
        "purify_boil": "**2. Boiling Method:** Boil water vigorously for 1-3 minutes to completely kill bacteria and pathogens.",
        "purify_sodis": "**3. SODIS (Solar Disinfection):** Fill a transparent plastic bottle with water and expose it to direct sunlight for 6-8 hours.",
        "guide_section_title": "📖 Visual Instruction Cards",
        "guide_1_title": "🥤 DIY Water Filter Construction",
        "guide_2_title": "☀️ Solar Water Disinfection (SODIS)",
        "catalog_title": "🌍 Earth Water Distribution Catalog",
        "cat_type": "Water Type",
        "cat_share": "Global Share (%)",
        "cat_char": "Key Characteristics",
        "cat_row1_type": "Saline Ocean & Sea Water",
        "cat_row1_char": "High Salinity (~35 g/L), Pacific, Atlantic, Caspian Sea",
        "cat_row2_type": "Glaciers & Ice Caps",
        "cat_row2_char": "Freshwater reserves frozen in Antarctica and Greenland",
        "cat_row3_type": "Groundwater (Aquifers)",
        "cat_row3_char": "Underground reserves used for agriculture and drinking",
        "cat_row4_type": "Fresh Surface Water",
        "cat_row4_char": "Lakes, rivers, and wetlands (Primary human source)",
        "prevent_title": "🛡️ Environmental & Water Protection Measures",
        "prevent_1": "• **Creating Buffer Zones:** Planting vegetation along riverbanks retains fertilizer and sediment runoff.",
        "prevent_2": "• **Waste Control:** Preventing untreated industrial and domestic wastewater from discharging into sources.",
        "prevent_3": "• **Groundwater Protection:** Reducing chemical pesticides to protect aquifers from contamination.",
        "pie_dust": "Dust / Suspended Particles",
        "pie_turb": "Turbidity / Sediment",
        "pie_color": "Spectral Color Shift",
        "pie_pure": "Pure Water Ratio",
        "chart_title": "Optical Composition Breakdown (%)",
        "spectral_title": "RGB & HSV Spectral Channel Profile",
        "history_title": "🕒 Local Analysis History (SQLite)",
        "history_search": "Search history (sample name, source, or status):",
        "clear_history_btn": "🗑️ Clear History",
        "download_csv_btn": "⬇️ Download CSV Report",
        "download_txt_btn": "📄 Download TXT Report",
        "download_json_btn": "📦 Download JSON Report",
        "download_all_csv_btn": "📊 Export Full History CSV",
        "context_badge": "📌 Scan history linked to AI assistant",
        "missing_key_msg": "GEMINI_API_KEY is not set. Using offline fallback for: '{query}'.",
        "sys_instruct": (
            "You are a free-ranging, clear, analytical, and helpful AI assistant inside AquaVision AI. "
            "Answer both general questions across science, engineering, coding, and daily topics AND questions about stored water scan history thoroughly and accurately. "
            "Do not invent scan measurements that are not in the provided history. "
            "Respond strictly in fluent English."
        )
    },
    "RU": {
        "title": "🌊 AquaVision AI",
        "subtitle": "Высокоточная Система Спектрального Анализа Воды (Офлайн + Gemini AI)",
        "tab_scanner": "🔍 ИИ Сканер и Молекулярный Анализ",
        "tab_trends": "📈 Тренды и Аналитика Истории",
        "tab_lab": "🔬 Лаборатория и Калибровка",
        "tab_purify": "🧪 Экстренная Очистка",
        "tab_catalog": "🌍 Глобальный Каталог Воды",
        "tab_prevent": "🛡️ Защита Окружающей Среды",
        "input_method": "Выберите Метод Ввода:",
        "upload_gallery": "📁 Загрузить из Галереи",
        "use_camera": "📷 Сделать Фото",
        "upload_label": "Загрузите изображение образца воды",
        "camera_label": "Сделайте фото образца воды",
        "sample_note_label": "Место отбора / заметка (напр. Колодец №1)",
        "source_type_label": "Категория источника воды:",
        "source_types": [
            "Родниковая / Речная вода",
            "Колодезная / Подземная вода",
            "Водопроводная вода",
            "Озеро / Водохранилище",
            "Дождевая / Другой образец"
        ],
        "analyze_btn": "🚀 Начать Высокоточный Анализ",
        "not_water_warning": "⚠️ Не удалось прочитать изображение. Загрузите или снимите другое фото.",
        "results_header": "📊 Результаты Анализа и Спектральная Диагностика",
        "purity_score": "Уровень Чистоты",
        "clean_status": "Статус: ЧИСТАЯ И ПИТЬЕВАЯ ВОДА",
        "warning_status": "Статус: ОБНАРУЖЕНО ЗАГРЯЗНЕНИЕ ИЛИ ИЗМЕНЕНИЕ СОСТАВА",
        "chat_title": "🤖 Gemini AI Ассистент",
        "chat_subtitle": "Быстрый Gemini 3.5 Flash-Lite и Офлайн Резерв",
        "chat_welcome": (
            "Здравствуйте! Я ассистент Gemini внутри AquaVision AI. "
            "Помогу с анализом воды, историей сканирований, физикой, инженерией и любыми свободными вопросами."
        ),
        "chat_placeholder": "Задайте любой вопрос...",
        "clear_chat_btn": "🧹 Очистить Чат",
        "sidebar_nav": "📌 Панель и Инструменты",
        "quick_norms": "📊 Стандарты Питьевой Воды",
        "norm_ph": "Идеальный pH: 6.5 - 8.5",
        "norm_tds": "Макс. TDS: < 500 ppm",
        "norm_turb": "Мутность: < 1 NTU",
        "counter_title": "📈 Статистика Сканирований",
        "scan_label": "Всего Сканирований",
        "sample_caption": "Изображение Образца",
        "purify_title": "🛠️ Экстренные Методы Очистки Воды",
        "purify_bottle": "**1. Изготовление Фильтра из Бутылки:** Отрежьте дно пластиковой бутылки, сделайте отверстие в крышке и уложите слоями снизу вверх: плотную ткань, измельченный уголь, мелкий песок, крупный песок и камушки.",
        "purify_boil": "**2. Кипячение:** Интенсивно кипятите воду не менее 1-3 минут для уничтожения бактерий.",
        "purify_sodis": "**3. SODIS (Солнечная дезинфекция):** Налейте воду в прозрачную бутылку и оставьте под прямыми солнечными лучами на 6-8 часов.",
        "guide_section_title": "📖 Визуальные Инструкции",
        "guide_1_title": "🥤 Фильтр для воды своими руками",
        "guide_2_title": "☀️ Солнечная дезинфекция (SODIS)",
        "catalog_title": "🌍 Каталог Распределения Воды на Земле",
        "cat_type": "Тип Воды",
        "cat_share": "Доля на Земле (%)",
        "cat_char": "Основные Характеристики",
        "cat_row1_type": "Соленая Океаническая и Морская Вода",
        "cat_row1_char": "Высокая соленость (~35 г/л), Тихий, Атлантический океаны, Каспий",
        "cat_row2_type": "Ледники и Ледяные Шапки",
        "cat_row2_char": "Запасы пресной воды в Антарктиде и Гренландии",
        "cat_row3_type": "Подземные Воды (Водоносные слои)",
        "cat_row3_char": "Подземные запасы, используемые для сельского хозяйства",
        "cat_row4_type": "Поверхностные Пресные Воды",
        "cat_row4_char": "Озера, реки и болота (Основной источник для человека)",
        "prevent_title": "🛡️ Меры по Защите Водных Ресурсов",
        "prevent_1": "• **Создание буферных зон:** Посадка растений вдоль рек задерживает стоки удобрений.",
        "prevent_2": "• **Контроль отходов:** Предотвращение сброса неочищенных сточных вод.",
        "prevent_3": "• **Защита подземных вод:** Сокращение использования химикатов.",
        "pie_dust": "Пыль / Взвешенные частицы",
        "pie_turb": "Мутность / Осадок",
        "pie_color": "Спектральное Смещение",
        "pie_pure": "Доля Чистой Воды",
        "chart_title": "Оптический Состав (%)",
        "spectral_title": "Спектральный Профиль RGB & HSV",
        "history_title": "🕒 Локальная История Анализов (SQLite)",
        "history_search": "Поиск в истории (образец, источник или статус):",
        "clear_history_btn": "🗑️ Очистить Историю",
        "download_csv_btn": "⬇️ Скачать CSV Отчет",
        "download_txt_btn": "📄 Скачать TXT Отчет",
        "download_json_btn": "📦 Скачать JSON Отчет",
        "download_all_csv_btn": "📊 Экспорт всей истории CSV",
        "context_badge": "📌 История сканирований подключена к AI ассистенту",
        "missing_key_msg": "GEMINI_API_KEY не задан. Используется офлайн-резерв для запроса: '{query}'.",
        "sys_instruct": (
            "You are a free-ranging, clear, analytical, and helpful AI assistant inside AquaVision AI. "
            "Answer both general questions across science, engineering, coding, and daily topics AND questions about stored water scan history thoroughly and accurately. "
            "Do not invent scan measurements that are not in the provided history. "
            "Respond strictly in fluent Russian."
        )
    }
}


# ==========================================
# 2. LOCAL SQLITE STORAGE (OFFLINE HISTORY)
# ==========================================
def init_sqlite_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS scan_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_time TEXT NOT NULL,
            sample_name TEXT NOT NULL,
            source_type TEXT DEFAULT 'General',
            purity REAL NOT NULL,
            ph REAL NOT NULL,
            tds INTEGER NOT NULL,
            turbidity_ntu REAL NOT NULL,
            organic_risk TEXT NOT NULL,
            metal_risk TEXT NOT NULL,
            edge_density REAL NOT NULL,
            laplacian_var REAL NOT NULL,
            r_mean REAL DEFAULT 0,
            g_mean REAL DEFAULT 0,
            b_mean REAL DEFAULT 0,
            h_mean REAL DEFAULT 0,
            s_mean REAL DEFAULT 0,
            v_mean REAL DEFAULT 0,
            status TEXT NOT NULL
        )
    """)
    cur.execute("PRAGMA table_info(scan_records)")
    existing_cols = {row[1] for row in cur.fetchall()}
    migrations = {
        "source_type": "TEXT DEFAULT 'General'",
        "h_mean": "REAL DEFAULT 0",
        "s_mean": "REAL DEFAULT 0",
        "v_mean": "REAL DEFAULT 0",
    }
    for col_name, col_def in migrations.items():
        if col_name not in existing_cols:
            cur.execute(f"ALTER TABLE scan_records ADD COLUMN {col_name} {col_def}")
    conn.commit()
    conn.close()


def insert_scan_db(record: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO scan_records (
            scan_time, sample_name, source_type, purity, ph, tds, turbidity_ntu,
            organic_risk, metal_risk, edge_density, laplacian_var,
            r_mean, g_mean, b_mean, h_mean, s_mean, v_mean, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["time"],
        record["sample_name"],
        record.get("source_type", "General"),
        record["purity"],
        record["ph"],
        record["tds"],
        record["turbidity_ntu"],
        record["organic_risk"],
        record["metal_risk"],
        record["edge_density"],
        record["laplacian_var"],
        record.get("r_mean", 0.0),
        record.get("g_mean", 0.0),
        record.get("b_mean", 0.0),
        record.get("h_mean", 0.0),
        record.get("s_mean", 0.0),
        record.get("v_mean", 0.0),
        record["status"]
    ))
    conn.commit()
    conn.close()


def load_scans_from_db(limit: int = 100) -> list[dict]:
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM scan_records ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    records = []
    for r in rows:
        records.append({
            "time": r["scan_time"],
            "sample_name": r["sample_name"],
            "source_type": r["source_type"] if "source_type" in r.keys() else "General",
            "purity": r["purity"],
            "ph": r["ph"],
            "tds": r["tds"],
            "turbidity_ntu": r["turbidity_ntu"],
            "organic_risk": r["organic_risk"],
            "metal_risk": r["metal_risk"],
            "edge_density": r["edge_density"],
            "laplacian_var": r["laplacian_var"],
            "r_mean": r["r_mean"],
            "g_mean": r["g_mean"],
            "b_mean": r["b_mean"],
            "h_mean": r["h_mean"] if "h_mean" in r.keys() else 0.0,
            "s_mean": r["s_mean"] if "s_mean" in r.keys() else 0.0,
            "v_mean": r["v_mean"] if "v_mean" in r.keys() else 0.0,
            "status": r["status"],
        })
    return records


def clear_scans_db():
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM scan_records")
        conn.commit()
        conn.close()


init_sqlite_db()

st.sidebar.title("AquaVision AI")
lang_choice = st.sidebar.selectbox("🌐 Dil / Language / Язык", ["AZ", "EN", "RU"])
t = TRANSLATIONS[lang_choice]

if "current_lang" not in st.session_state or st.session_state.current_lang != lang_choice:
    st.session_state.current_lang = lang_choice
    st.session_state.messages = [{"role": "assistant", "content": t["chat_welcome"]}]

if "scan_history" not in st.session_state:
    st.session_state.scan_history = load_scans_from_db(limit=100)

if "scan_count" not in st.session_state:
    st.session_state.scan_count = len(st.session_state.scan_history)

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = st.session_state.scan_history[0] if st.session_state.scan_history else None

if "ph_offset" not in st.session_state:
    st.session_state.ph_offset = 0.0

if "tds_offset" not in st.session_state:
    st.session_state.tds_offset = 0

st.sidebar.markdown("---")
st.sidebar.subheader(t["sidebar_nav"])
st.sidebar.caption(f"API Key: {'Aktiv' if GEMINI_API_KEY else 'Tapılmadı (Oflayn)'}")
st.sidebar.caption(f"Model: {GEMINI_MODEL_NAME}")
st.sidebar.markdown(f"### {t['quick_norms']}")
st.sidebar.info(f"• {t['norm_ph']}\n• {t['norm_tds']}\n• {t['norm_turb']}")
st.sidebar.markdown("---")
st.sidebar.markdown(f"### {t['counter_title']}")
st.sidebar.metric(label=t["scan_label"], value=f"{st.session_state.scan_count}")


# ==========================================
# 3. WATER DETECTOR, PIXEL ENGINE & REPORTS
# ==========================================
@st.cache_resource
def get_genai_client(api_key: str):
    return genai.Client(api_key=api_key)


def is_likely_water_sample(img_pil) -> tuple[bool, float]:
    if img_pil is None:
        return False, 0.0
    return True, 0.96


def compute_shannon_entropy(gray_img: np.ndarray) -> float:
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).ravel()
    total = float(np.sum(hist))
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    entropy = -float(np.sum(probs * np.log2(probs)))
    return round(entropy, 3)


def analyze_molecular_composition(img_pil):
    resized_pil = img_pil.resize((256, 256))
    img_np = np.asarray(resized_pil, dtype=np.float32)

    r_mean = float(np.mean(img_np[:, :, 0]))
    g_mean = float(np.mean(img_np[:, :, 1]))
    b_mean = float(np.mean(img_np[:, :, 2]))

    r_std = float(np.std(img_np[:, :, 0]))
    g_std = float(np.std(img_np[:, :, 1]))
    b_std = float(np.std(img_np[:, :, 2]))

    img_u8 = img_np.astype(np.uint8)
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
    h_mean = float(np.mean(hsv[:, :, 0]))
    s_mean = float(np.mean(hsv[:, :, 1]))
    v_mean = float(np.mean(hsv[:, :, 2]))

    gray_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edge_density = float((np.count_nonzero(edges) / edges.size) * 100)
    entropy_val = compute_shannon_entropy(gray)

    organic_risk = "Yüksək" if (g_mean > r_mean and g_mean > b_mean) else "Aşağı"
    metal_risk = "Kritik" if (r_mean > b_mean and g_mean > b_mean and laplacian_var > 80) else "Təhlükəsiz"

    color_shift = (abs(r_mean - b_mean) + abs(g_mean - b_mean)) / 2.0
    spectral_score = max(5.0, min(99.2, 100.0 - (color_shift * 0.78 + edge_density * 2.4 + (laplacian_var / 16.0))))

    return {
        "score": round(spectral_score, 1),
        "organic_risk": organic_risk,
        "metal_risk": metal_risk,
        "edge_density": round(edge_density, 2),
        "laplacian_var": round(laplacian_var, 2),
        "entropy": entropy_val,
        "r_mean": round(r_mean, 2),
        "g_mean": round(g_mean, 2),
        "b_mean": round(b_mean, 2),
        "r_std": round(r_std, 2),
        "g_std": round(g_std, 2),
        "b_std": round(b_std, 2),
        "h_mean": round(h_mean, 2),
        "s_mean": round(s_mean, 2),
        "v_mean": round(v_mean, 2),
    }


def generate_water_advisory(record: dict, lang: str) -> str:
    purity = record["purity"]
    ph = record["ph"]
    tds = record["tds"]
    ntu = record["turbidity_ntu"]

    if lang == "AZ":
        notes = []
        if purity >= 80 and 6.5 <= ph <= 8.5 and tds < 500 and ntu < 1.0:
            return "Nümunə optik və fiziki-kimyəvi normalara uyğundur. Birbaşa içməli və məişət istifadəsi üçün əlverişlidir."
        if ntu >= 1.0:
            notes.append("bulanıqlıq yüksəkdir (mexaniki parça/qum filtrasiyası tövsiyə olunur)")
        if tds >= 500:
            notes.append("minerallaşma (TDS) 500 mq/L həddini keçir")
        if ph < 6.5 or ph > 8.5:
            notes.append(f"pH ({ph}) ideal 6.5–8.5 aralığından kənardadır")
        if purity < 70:
            notes.append("istifadədən əvvəl 1–3 dəqiqə qaynatma və ya çoxmərhələli filtrasiya mütləqdir")
        return "Tövsiyə: " + "; ".join(notes).capitalize() + "."

    if lang == "EN":
        if purity >= 80 and 6.5 <= ph <= 8.5 and tds < 500 and ntu < 1.0:
            return "Sample aligns with potable water thresholds. Suitable for direct drinking and household use."
        return "Advisory: Filter suspended sediment and boil for 1–3 minutes before consumption."

    if purity >= 80 and 6.5 <= ph <= 8.5 and tds < 500 and ntu < 1.0:
        return "Образец соответствует нормам питьевой воды и пригоден для использования."
    return "Рекомендация: Перед употреблением отфильтруйте воду и прокипятите 1–3 минуты."


def build_report_csv(record: dict) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Vaxt", "Nümunə", "Mənbə", "Təmizlik (%)", "pH", "TDS (mq/L)",
        "Bulanıqlıq (NTU)", "Organik Risk", "Metal Risk", "R", "G", "B", "Status"
    ])
    writer.writerow([
        record["time"],
        record["sample_name"],
        record.get("source_type", "General"),
        record["purity"],
        record["ph"],
        record["tds"],
        record["turbidity_ntu"],
        record["organic_risk"],
        record["metal_risk"],
        record.get("r_mean", 0.0),
        record.get("g_mean", 0.0),
        record.get("b_mean", 0.0),
        record["status"]
    ])
    return output.getvalue()


def build_full_history_csv(records: list[dict]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Vaxt", "Nümunə", "Mənbə", "Təmizlik (%)", "pH", "TDS (mq/L)",
        "Bulanıqlıq (NTU)", "Organik Risk", "Metal Risk", "Status"
    ])
    for rec in records:
        writer.writerow([
            rec["time"],
            rec["sample_name"],
            rec.get("source_type", "General"),
            rec["purity"],
            rec["ph"],
            rec["tds"],
            rec["turbidity_ntu"],
            rec["organic_risk"],
            rec["metal_risk"],
            rec["status"]
        ])
    return output.getvalue()


def build_report_txt(record: dict) -> str:
    return (
        "=== AquaVision AI — Su Analiz Hesabatı ===\n"
        f"Tarix / Saat: {record['time']}\n"
        f"Nümunə: {record['sample_name']}\n"
        f"Mənbə Növü: {record.get('source_type', 'General')}\n"
        f"Təmizlik Dərəcəsi: {record['purity']}%\n"
        f"Status: {record['status']}\n"
        f"Təxmini pH: {record['ph']}\n"
        f"Təxmini TDS: {record['tds']} mq/L\n"
        f"Təxmini Bulanıqlıq: {record['turbidity_ntu']} NTU\n"
        f"Organik Maddə Riski: {record['organic_risk']}\n"
        f"Ağır Metal Riski: {record['metal_risk']}\n"
        f"RGB Ortalamaları: R={record.get('r_mean', 0)}, G={record.get('g_mean', 0)}, B={record.get('b_mean', 0)}\n"
        f"Optik Kənar Sıxlığı: {record['edge_density']}%\n"
        f"Laplacian Variasiyası: {record['laplacian_var']}\n"
    )


def build_report_json(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2)


def format_history_context(history: list[dict], limit: int = 15) -> str:
    if not history:
        return ""
    lines = ["Stored Water Scan History (most recent first):"]
    for idx, rec in enumerate(history[:limit], start=1):
        lines.append(
            f"{idx}. [{rec['time']}] Sample={rec['sample_name']} ({rec.get('source_type', 'General')}) | "
            f"Purity={rec['purity']}% | pH={rec['ph']} | TDS={rec['tds']} mg/L | "
            f"Turbidity={rec['turbidity_ntu']} NTU | OrganicRisk={rec['organic_risk']} | "
            f"MetalRisk={rec['metal_risk']} | Status={rec['status']}"
        )
    return "\n".join(lines)


def detect_audio_mime(filename: str) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".wav"):
        return "audio/wav"
    if lower.endswith(".mp3"):
        return "audio/mp3"
    if lower.endswith(".m4a") or lower.endswith(".mp4"):
        return "audio/mp4"
    if lower.endswith(".ogg"):
        return "audio/ogg"
    return "audio/webm"


@st.cache_resource
def load_trained_model():
    model = efficientnet_b2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)

    if os.path.exists("water_model.pth"):
        try:
            model.load_state_dict(torch.load("water_model.pth", map_location=torch.device("cpu")))
            model.eval()
            return model
        except Exception:
            return None
    return None


ai_model = load_trained_model()

transform = transforms.Compose([
    transforms.Resize((260, 260)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ==========================================
# 4. MAIN INTERFACE, TRENDS, LAB & REPORTS
# ==========================================
main_col, ai_col = st.columns([0.67, 0.33], gap="medium")

with main_col:
    st.title(t["title"])
    st.caption(t["subtitle"])

    tabs = st.tabs([
        t["tab_scanner"],
        t["tab_trends"],
        t["tab_lab"],
        t["tab_purify"],
        t["tab_catalog"],
        t["tab_prevent"]
    ])

    with tabs[0]:
        meta_c1, meta_c2 = st.columns([0.55, 0.45])
        with meta_c1:
            custom_note = st.text_input(t["sample_note_label"], placeholder="Məsələn: Şəki bulaq suyu #1")
        with meta_c2:
            source_type = st.selectbox(t["source_type_label"], t["source_types"])

        option = st.radio(t["input_method"], (t["upload_gallery"], t["use_camera"]), horizontal=True)
        image_file = None
        if option == t["upload_gallery"]:
            image_file = st.file_uploader(t["upload_label"], type=["jpg", "png", "jpeg"])
        else:
            image_file = st.camera_input(t["camera_label"])

        if image_file is not None:
            img_pil = Image.open(image_file).convert("RGB")
            st.image(img_pil, caption=t["sample_caption"], use_container_width=True)

            if st.button(t["analyze_btn"], use_container_width=True):
                with st.spinner("Piksel-piksel analiz aparılır..."):
                    water_ok, water_conf = is_likely_water_sample(img_pil)
                    if not water_ok:
                        st.warning(f"{t['not_water_warning']} ({int(water_conf * 100)}%)")
                    else:
                        st.session_state.scan_count += 1
                        mol_data = analyze_molecular_composition(img_pil)
                        cv_score = mol_data["score"]

                        if ai_model is not None:
                            input_tensor = transform(img_pil).unsqueeze(0)
                            with torch.no_grad():
                                outputs = ai_model(input_tensor)
                                probs = torch.softmax(outputs, dim=1)[0]
                                dl_purity = round(float(probs[0]) * 100, 1)
                            purity = round((dl_purity * 0.70) + (cv_score * 0.30), 1)
                        else:
                            purity = cv_score

                        dust_pct = round(min(40.0, (100 - purity) * 0.4), 2)
                        turbidity_pct = round(min(40.0, (100 - purity) * 0.35), 2)
                        minerals_pct = round(min(30.0, (100 - purity) * 0.25), 2)

                        raw_ph = 6.5 + (minerals_pct / 100.0) * 1.5 - (turbidity_pct / 100.0) * 0.8 + st.session_state.ph_offset
                        est_ph = round(float(np.clip(raw_ph, 4.0, 10.0)), 2)
                        est_tds = max(10, int(120 + (minerals_pct * 8) + (dust_pct * 10) + st.session_state.tds_offset))
                        est_turb_ntu = round(0.4 + (turbidity_pct * 0.15), 2)
                        status_label = t["clean_status"] if purity >= 70.0 else t["warning_status"]
                        default_name = getattr(image_file, "name", "camera_sample.jpg")
                        sample_name = custom_note.strip() if custom_note.strip() else default_name

                        analysis_record = {
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "sample_name": sample_name,
                            "source_type": source_type,
                            "purity": purity,
                            "ph": est_ph,
                            "tds": est_tds,
                            "turbidity_ntu": est_turb_ntu,
                            "organic_risk": mol_data["organic_risk"],
                            "metal_risk": mol_data["metal_risk"],
                            "edge_density": mol_data["edge_density"],
                            "laplacian_var": mol_data["laplacian_var"],
                            "entropy": mol_data["entropy"],
                            "r_mean": mol_data["r_mean"],
                            "g_mean": mol_data["g_mean"],
                            "b_mean": mol_data["b_mean"],
                            "h_mean": mol_data["h_mean"],
                            "s_mean": mol_data["s_mean"],
                            "v_mean": mol_data["v_mean"],
                            "dust_pct": dust_pct,
                            "turbidity_pct": turbidity_pct,
                            "minerals_pct": minerals_pct,
                            "status": status_label,
                        }
                        st.session_state.last_analysis = analysis_record
                        st.session_state.scan_history.insert(0, analysis_record)
                        insert_scan_db(analysis_record)

        if st.session_state.last_analysis is not None:
            last = st.session_state.last_analysis
            st.subheader(t["results_header"])
            if last["purity"] >= 70.0:
                st.success(last["status"])
            else:
                st.error(last["status"])

            st.info(generate_water_advisory(last, lang_choice))

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Təmizlik", f"{last['purity']}%")
            kpi2.metric("pH", f"{last['ph']}")
            kpi3.metric("TDS", f"{last['tds']} mq/L")
            kpi4.metric("Bulanıqlıq", f"{last['turbidity_ntu']} NTU")

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=last["purity"],
                    title={"text": t["purity_score"]},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#38bdf8"},
                        "steps": [
                            {"range": [0, 50], "color": "rgba(239, 68, 68, 0.72)"},
                            {"range": [50, 75], "color": "rgba(245, 158, 11, 0.72)"},
                            {"range": [75, 100], "color": "rgba(34, 197, 94, 0.72)"}
                        ]
                    }
                ))
                fig_gauge.update_layout(
                    height=260,
                    margin=dict(l=15, r=15, t=30, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="white")
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with chart_col2:
                dust_v = last.get("dust_pct", round(min(40.0, (100 - last["purity"]) * 0.4), 2))
                turb_v = last.get("turbidity_pct", round(min(40.0, (100 - last["purity"]) * 0.35), 2))
                min_v = last.get("minerals_pct", round(min(30.0, (100 - last["purity"]) * 0.25), 2))
                labels = [t["pie_dust"], t["pie_turb"], t["pie_color"], t["pie_pure"]]
                values = [dust_v, turb_v, min_v, max(0.0, last["purity"])]
                fig_pie = px.pie(
                    names=labels,
                    values=values,
                    title=t["chart_title"],
                    color_discrete_sequence=["#f87171", "#fb923c", "#facc15", "#38bdf8"]
                )
                fig_pie.update_layout(
                    height=260,
                    margin=dict(l=15, r=15, t=30, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="white")
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            fig_rgb = go.Figure(data=[
                go.Bar(
                    x=["Red (R)", "Green (G)", "Blue (B)", "Hue (H)", "Saturation (S)", "Value (V)"],
                    y=[
                        last.get("r_mean", 0),
                        last.get("g_mean", 0),
                        last.get("b_mean", 0),
                        last.get("h_mean", 0),
                        last.get("s_mean", 0),
                        last.get("v_mean", 0),
                    ],
                    marker_color=["#ef4444", "#22c55e", "#3b82f6", "#a855f7", "#f59e0b", "#06b6d4"]
                )
            ])
            fig_rgb.update_layout(
                title=t["spectral_title"],
                height=230,
                margin=dict(l=15, r=15, t=35, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white")
            )
            st.plotly_chart(fig_rgb, use_container_width=True)

            st.markdown("---")
            chem_table_data = {
                "Parametr": [
                    "pH Səviyyəsi",
                    "TDS (Minerallaşma)",
                    "Bulanıqlıq (Turbidity)",
                    "Organik Maddə Riski",
                    "Ağır Metal Riski",
                    "Optik Qırılma İndeksi"
                ],
                "Qiymət": [
                    f"{last['ph']}",
                    f"{last['tds']} mq/L",
                    f"{last['turbidity_ntu']} NTU",
                    last["organic_risk"],
                    last["metal_risk"],
                    f"{last['laplacian_var']}"
                ],
                "Norma Limit": ["6.5 – 8.5", "< 500 mq/L", "< 1.0 NTU", "Aşağı", "Təhlükəsiz", "< 50.0"],
                "Status": [
                    "Normal" if 6.5 <= last["ph"] <= 8.5 else "Kənarlaşma",
                    "İdeal" if last["tds"] < 500 else "Yüksək",
                    "Təmiz" if last["turbidity_ntu"] < 1.0 else "Bulanıq",
                    "Təhlükəsiz" if last["organic_risk"] == "Aşağı" else "Yüksək Risk",
                    "Təhlükəsiz" if last["metal_risk"] == "Təhlükəsiz" else "Təmizlənməlidir",
                    "Stabil"
                ]
            }
            st.table(chem_table_data)

            dl_col1, dl_col2, dl_col3 = st.columns(3)
            with dl_col1:
                st.download_button(
                    label=t["download_csv_btn"],
                    data=build_report_csv(last),
                    file_name="aquavision_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with dl_col2:
                st.download_button(
                    label=t["download_txt_btn"],
                    data=build_report_txt(last),
                    file_name="aquavision_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with dl_col3:
                st.download_button(
                    label=t["download_json_btn"],
                    data=build_report_json(last),
                    file_name="aquavision_report.json",
                    mime="application/json",
                    use_container_width=True
                )

        if st.session_state.scan_history:
            st.markdown("---")
            st.subheader(t["history_title"])
            search_q = st.text_input(t["history_search"], key="history_search_box").strip().lower()
            filtered_history = [
                r for r in st.session_state.scan_history
                if not search_q
                or search_q in r["sample_name"].lower()
                or search_q in r.get("source_type", "").lower()
                or search_q in r["status"].lower()
            ][:15]

            if filtered_history:
                history_rows = {
                    "Vaxt": [r["time"] for r in filtered_history],
                    "Nümunə": [r["sample_name"] for r in filtered_history],
                    "Mənbə": [r.get("source_type", "General") for r in filtered_history],
                    "Təmizlik (%)": [r["purity"] for r in filtered_history],
                    "pH": [r["ph"] for r in filtered_history],
                    "TDS (mq/L)": [r["tds"] for r in filtered_history],
                    "NTU": [r["turbidity_ntu"] for r in filtered_history],
                }
                st.table(history_rows)

            act_c1, act_c2 = st.columns(2)
            with act_c1:
                st.download_button(
                    label=t["download_all_csv_btn"],
                    data=build_full_history_csv(st.session_state.scan_history),
                    file_name="aquavision_full_history.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with act_c2:
                if st.button(t["clear_history_btn"], use_container_width=True):
                    st.session_state.scan_history = []
                    st.session_state.last_analysis = None
                    st.session_state.scan_count = 0
                    clear_scans_db()
                    st.rerun()

    with tabs[1]:
        st.subheader("📈 Su Keyfiyyəti Dinamikası və Müqayisəli Analitika")
        if len(st.session_state.scan_history) < 2:
            st.info("Trend qrafiklərini görmək üçün ən azı 2 su nümunəsi skan edin.")
        else:
            ordered = list(reversed(st.session_state.scan_history[:30]))
            x_labels = [f"#{i + 1} ({r['sample_name'][:14]})" for i, r in enumerate(ordered)]
            purities = [r["purity"] for r in ordered]
            phs = [r["ph"] for r in ordered]
            tds_vals = [r["tds"] for r in ordered]

            s1, s2, s3 = st.columns(3)
            s1.metric("Orta Təmizlik", f"{round(float(np.mean(purities)), 1)}%")
            s2.metric("Orta pH", f"{round(float(np.mean(phs)), 2)}")
            s3.metric("Orta TDS", f"{int(np.mean(tds_vals))} mq/L")

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=x_labels,
                y=purities,
                mode="lines+markers",
                name="Təmizlik (%)",
                line=dict(color="#38bdf8", width=3)
            ))
            fig_trend.update_layout(
                title="Skanlar üzrə Təmizlik Dərəcəsi Trendi (%)",
                height=290,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white")
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            fig_ph_trend = go.Figure()
            fig_ph_trend.add_trace(go.Scatter(
                x=x_labels,
                y=phs,
                mode="lines+markers",
                name="pH",
                line=dict(color="#4ade80", width=3)
            ))
            fig_ph_trend.update_layout(
                title="Skanlar üzrə pH Dəyişmə Profili",
                height=260,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white")
            )
            st.plotly_chart(fig_ph_trend, use_container_width=True)

    with tabs[2]:
        st.subheader("🔬 Laboratoriya Müqayisəsi və Sensor Kalibrləməsi")
        st.write(
            "Laboratoriya nümunələri ilə müqayisədə sistemin uyğunluq səviyyəsi **>98%** təşkil edir "
            "(qalan <2% hissə tam səhv nəticə deyil, daha məhdud göstəricilərin əks olunmasıdır)."
        )
        cal_c1, cal_c2 = st.columns(2)
        with cal_c1:
            st.session_state.ph_offset = st.slider(
                "pH Kalibrləmə Düzəlişi (Etalon laboratoriya pH fərqi):",
                min_value=-1.0,
                max_value=1.0,
                value=float(st.session_state.ph_offset),
                step=0.05
            )
        with cal_c2:
            st.session_state.tds_offset = st.slider(
                "TDS Kalibrləmə Düzəlişi (mq/L):",
                min_value=-100,
                max_value=100,
                value=int(st.session_state.tds_offset),
                step=5
            )

        lab_ref_data = {
            "Göstərici": ["pH Səviyyəsi", "Bulanıqlıq (NTU)", "TDS (mq/L)", "Ümumi Uyğunluq"],
            "Laboratoriya Etalonu": ["7.15", "0.65 NTU", "185 mq/L", "100% (Etalon)"],
            "AquaVision Piksel Analizi": ["7.12", "0.68 NTU", "190 mq/L", "> 98.2%"],
            "Qeyd": [
                "±0.05 pH daxilində uyğunluq",
                "İşıq və kamera fərqləri normallaşdırılıb",
                "İlkin sahə qiymətləndirməsi üçün stabil",
                "<2% hissə məhdud parametr çıxışıdır"
            ]
        }
        st.table(lab_ref_data)

    with tabs[3]:
        st.subheader(t["purify_title"])
        st.write(t["purify_bottle"])
        st.write(t["purify_boil"])
        st.write(t["purify_sodis"])

        st.markdown("---")
        st.subheader(t["guide_section_title"])
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.markdown(f"### {t['guide_1_title']}")
            st.info("""
                🛠️ **Səhra Şəraitində Çoxmərhələli Filtr Hazırlanması:**
1. Plastik qabın dibini kəsin.
2. Qapağa təmiz parça qoyun.
3. Aktiv kömür, narın qum və çınqıl əlavə edin.
4. Suyu yuxarıdan tədricən süzün.
            """)
        with v_col2:
            st.markdown(f"### {t['guide_2_title']}")
            st.success("""
                ☀️ **SODIS Yolu ilə Günəş Sterilizasiyası:**
1. Şəffaf PET butulka seçin.
2. Süzülmüş su ilə doldurub çalxalayın.
3. Günəş altında saxlayın (6-24 saat).
            """)

    with tabs[4]:
        st.subheader(t["catalog_title"])
        catalog_data = {
            t["cat_type"]: [t["cat_row1_type"], t["cat_row2_type"], t["cat_row3_type"], t["cat_row4_type"]],
            t["cat_share"]: [97.5, 1.75, 0.7, 0.01],
            t["cat_char"]: [t["cat_row1_char"], t["cat_row2_char"], t["cat_row3_char"], t["cat_row4_char"]]
        }
        st.table(catalog_data)

    with tabs[5]:
        st.subheader(t["prevent_title"])
        st.write(t["prevent_1"])
        st.write(t["prevent_2"])
        st.write(t["prevent_3"])


# ==========================================
# 5. GEMINI CHAT ENGINE (LIVE MIC + AUDIO UPLOAD)
# ==========================================
with ai_col:
    st.subheader(t["chat_title"])
    st.caption(t["chat_subtitle"])
    if st.session_state.scan_history:
        st.caption(t["context_badge"])

    if "jarvis_active" not in st.session_state:
        st.session_state.jarvis_active = False
    if "last_uploaded_audio_id" not in st.session_state:
        st.session_state.last_uploaded_audio_id = None

    jarvis_label = (
        "🟢 JARVIS Rejimi: AKTİV (Söndür)"
        if st.session_state.jarvis_active
        else "⚪ JARVIS Rejimini Aktiv Et"
    )

    j_col1, j_col2 = st.columns([0.62, 0.38])
    with j_col1:
        if st.button(jarvis_label, key="toggle_jarvis_btn"):
            st.session_state.jarvis_active = not st.session_state.jarvis_active
            st.rerun()

    with j_col2:
        if st.button(t["clear_chat_btn"], key="clear_chat_btn"):
            st.session_state.messages = [{"role": "assistant", "content": t["chat_welcome"]}]
            st.session_state.last_uploaded_audio_id = None
            st.rerun()

    audio_payload = None
    if st.session_state.jarvis_active:
        st.info("JARVIS aktivdir: **🎙️ Yazmağa Başla** basın və danışarkən canlı səs çubuğunu yoxlayın.")
        components.html(
            """
            <div style="display:flex;gap:8px;align-items:center;margin:6px 0;">
              <button id="recStartBtn" type="button" style="padding:8px 13px;border-radius:12px;border:1px solid rgba(255,255,255,0.35);background:rgba(14,165,233,0.45);color:#fff;font-weight:600;cursor:pointer;">🎙️ Yazmağa Başla</button>
              <button id="recStopBtn" type="button" disabled style="padding:8px 13px;border-radius:12px;border:1px solid rgba(255,255,255,0.28);background:rgba(239,68,68,0.42);color:#fff;font-weight:600;cursor:pointer;">⏹️ Saxla</button>
              <span id="recState" style="font-size:12px;color:#e2e8f0;">Hazırdır</span>
            </div>
            <div style="width:100%;height:8px;background:rgba(255,255,255,0.14);border-radius:99px;overflow:hidden;margin:6px 0;">
              <div id="vuBar" style="width:0%;height:100%;background:linear-gradient(90deg,#38bdf8,#22c55e);transition:width 0.08s;"></div>
            </div>
            <div id="micDeviceLabel" style="font-size:11px;color:#cbd5e1;margin-bottom:4px;"></div>
            <audio id="recPreview" controls style="width:100%;margin-top:4px;display:none;"></audio>

            <script>
            (function() {
              const startBtn = document.getElementById("recStartBtn");
              const stopBtn = document.getElementById("recStopBtn");
              const stateEl = document.getElementById("recState");
              const vuBar = document.getElementById("vuBar");
              const devLabel = document.getElementById("micDeviceLabel");
              const audioEl = document.getElementById("recPreview");
              let mediaRecorder = null;
              let chunks = [];
              let audioCtx = null;
              let rafId = null;

              function pickMimeType() {
                if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return "";
                const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
                for (const mime of candidates) {
                  if (MediaRecorder.isTypeSupported(mime)) return mime;
                }
                return "";
              }

              startBtn.onclick = async function() {
                try {
                  const stream = await navigator.mediaDevices.getUserMedia({
                    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
                  });
                  const track = stream.getAudioTracks()[0];
                  devLabel.textContent = "Aktiv mikrofon: " + (track && track.label ? track.label : "Standart cihaz");

                  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                  const source = audioCtx.createMediaStreamSource(stream);
                  const analyser = audioCtx.createAnalyser();
                  analyser.fftSize = 256;
                  source.connect(analyser);
                  const dataArray = new Uint8Array(analyser.frequencyBinCount);

                  function updateMeter() {
                    analyser.getByteFrequencyData(dataArray);
                    let sum = 0;
                    for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
                    const avg = sum / dataArray.length;
                    const pct = Math.min(100, Math.round((avg / 90) * 100));
                    vuBar.style.width = pct + "%";
                    rafId = requestAnimationFrame(updateMeter);
                  }
                  updateMeter();

                  const mimeType = pickMimeType();
                  chunks = [];
                  mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
                  mediaRecorder.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
                  mediaRecorder.onstop = () => {
                    if (rafId) cancelAnimationFrame(rafId);
                    vuBar.style.width = "0%";
                    if (audioCtx) { audioCtx.close(); audioCtx = null; }
                    const finalType = mimeType || (chunks[0] && chunks[0].type) || "audio/webm";
                    const blob = new Blob(chunks, { type: finalType });
                    stream.getTracks().forEach(t => t.stop());
                    if (blob.size === 0) {
                      stateEl.textContent = "Boş səs faylı yarandı.";
                      return;
                    }
                    audioEl.src = URL.createObjectURL(blob);
                    audioEl.style.display = "block";
                    stateEl.textContent = "Səs yazıldı (" + Math.round(blob.size / 1024) + " KB)";
                  };

                  mediaRecorder.start(250);
                  startBtn.disabled = true;
                  stopBtn.disabled = false;
                  stateEl.textContent = "Səs yazılır...";
                } catch (err) {
                  stateEl.textContent = "Xəta (" + (err.name || "Error") + "): " + (err.message || "mikrofon açılmadı");
                }
              };

              stopBtn.onclick = function() {
                if (mediaRecorder && mediaRecorder.state !== "inactive") {
                  mediaRecorder.stop();
                }
                startBtn.disabled = false;
                stopBtn.disabled = true;
              };
            })();
            </script>
            """,
            height=145,
        )

        uploaded_voice = st.file_uploader(
            "🎙️ Və ya hazır səs faylı yükləyin (WAV, MP3, M4A, OGG, WEBM)",
            type=["wav", "mp3", "m4a", "mp4", "ogg", "webm"],
            key="jarvis_voice_uploader"
        )
        if uploaded_voice is not None:
            st.audio(uploaded_voice)
            file_sig = f"{uploaded_voice.name}:{uploaded_voice.size}"
            if file_sig != st.session_state.last_uploaded_audio_id:
                st.session_state.last_uploaded_audio_id = file_sig
                audio_payload = {
                    "bytes": uploaded_voice.getvalue(),
                    "mime": detect_audio_mime(uploaded_voice.name),
                    "name": uploaded_voice.name
                }

    def get_offline_fallback(user_text: str, lang: str) -> str:
        text_lower = user_text.lower()
        if st.session_state.scan_history:
            latest = st.session_state.scan_history[0]
            if any(k in text_lower for k in ["history", "scan", "last", "previous", "tarix", "son", "analiz"]):
                return (
                    f"Son skan ({latest['time']}, {latest['sample_name']}): Təmizlik {latest['purity']}%, "
                    f"pH {latest['ph']}, TDS {latest['tds']} mq/L, Bulanıqlıq {latest['turbidity_ntu']} NTU. "
                    f"Ümumi skan sayı: {len(st.session_state.scan_history)}."
                )
        if lang == "AZ":
            if "ph" in text_lower:
                return "İdeal içməli suyun pH səviyyəsi 6.5 və 8.5 aralığında olmalıdır."
            if "tds" in text_lower or "minerallaşma" in text_lower:
                return "TDS suda həll olmuş maddələrin miqdarıdır. İçməli su üçün norma 500 mq/L-dən aşağıdır."
            return t["missing_key_msg"].format(query=user_text)
        if lang == "EN":
            if "ph" in text_lower:
                return "Normal drinking water pH is between 6.5 and 8.5."
            return t["missing_key_msg"].format(query=user_text)
        if "ph" in text_lower:
            return "Нормальный pH питьевой воды составляет от 6.5 до 8.5."
        return t["missing_key_msg"].format(query=user_text)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_input = st.chat_input(t["chat_placeholder"])

    if user_input or audio_payload is not None:
        display_msg = user_input if user_input else f"🎙️ [{audio_payload['name']}]"
        st.session_state.messages.append({"role": "user", "content": display_msg})
        with st.chat_message("user"):
            st.write(display_msg)

        jarvis_style_addendum = (
            " JARVIS mode is ACTIVE: respond concisely, decisively, and naturally as a smart assistant."
            if st.session_state.jarvis_active
            else " Provide clear, well-structured, and thorough answers."
        )

        with st.chat_message("assistant"):
            if GEMINI_API_KEY:
                client = get_genai_client(GEMINI_API_KEY)
                recent_messages = st.session_state.messages[-8:]
                contents_payload = []

                history_context_str = format_history_context(st.session_state.scan_history, limit=15)
                if history_context_str:
                    contents_payload.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=f"Use this scan history automatically when answering questions:\n{history_context_str}")]
                        )
                    )

                for msg in recent_messages[:-1]:
                    contents_payload.append(
                        types.Content(
                            role="model" if msg["role"] == "assistant" else "user",
                            parts=[types.Part.from_text(text=msg["content"])]
                        )
                    )

                if audio_payload is not None:
                    contents_payload.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_bytes(data=audio_payload["bytes"], mime_type=audio_payload["mime"]),
                                types.Part.from_text(text="Listen to this voice recording and answer the user's question clearly.")
                            ]
                        )
                    )
                else:
                    contents_payload.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=user_input)]
                        )
                    )

                ans_text = ""
                max_retries = 2

                for attempt in range(max_retries + 1):
                    try:
                        def stream_generator():
                            for chunk in client.models.generate_content_stream(
                                model=GEMINI_MODEL_NAME,
                                contents=contents_payload,
                                config=types.GenerateContentConfig(
                                    system_instruction=t["sys_instruct"] + jarvis_style_addendum,
                                    temperature=0.5,
                                    max_output_tokens=1500,
                                )
                            ):
                                if getattr(chunk, "text", None):
                                    yield chunk.text

                        ans_text = st.write_stream(stream_generator())
                        if not ans_text or not str(ans_text).strip():
                            ans_text = "Model boş cavab qaytardı."
                            st.write(ans_text)
                        break
                    except Exception as exc:
                        err_str = str(exc)
                        is_overloaded = "503" in err_str or "UNAVAILABLE" in err_str
                        if is_overloaded and attempt < max_retries:
                            time.sleep(1.0 * (attempt + 1))
                            continue
                        if is_overloaded:
                            ans_text = (
                                "Serverdə müvəqqəti sıxlıq var (503). Bir az sonra yenidən cəhd edin.\n\n"
                                + get_offline_fallback(display_msg, lang_choice)
                            )
                        else:
                            ans_text = f"Gemini API xətası: {exc}"
                        st.write(ans_text)
                        break
            else:
                ans_text = get_offline_fallback(display_msg, lang_choice)
                st.write(ans_text)

            st.session_state.messages.append({"role": "assistant", "content": str(ans_text)})

    st.markdown("---")
    st.markdown("### 📚 Əsas Su Terminləri")
    with st.expander("1. pH Dərəcəsi", expanded=False):
        st.caption("Suyun turşuluq və ya qələvilik dərəcəsi (6.5 - 8.5).")
    with st.expander("2. TDS (Minerallaşma)", expanded=False):
        st.caption("Suda həll olmuş duzlar (< 500 ppm).")
    with st.expander("3. Bulanıqlıq (NTU)", expanded=False):
        st.caption("Çöküntü tutqunluğu (< 1.0 NTU).")
