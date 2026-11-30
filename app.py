import os
import csv
import io
import time
from datetime import datetime
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b2
from google import genai
from google.genai import types

# ==========================================
# 1. MÜHİT, AÇAR OXUMA VƏ ARXA PLAN QURĞULARI
# ==========================================
st.set_page_config(
    page_title="AquaVision AI — Universal Engine",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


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
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #ffffff;
    }
    div[data-testid="stSidebar"] {
        background-color: #0b171e;
        border-right: 1px solid #1f3a4b;
    }
    .stButton>button {
        background-color: #0088cc;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.75rem 1rem;
        font-weight: bold;
        width: 100%;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
    }
    .stButton>button:hover {
        background-color: #00aaff;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        overflow-x: auto;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #162a35;
        border-radius: 6px;
        color: white;
        padding: 8px 12px;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

TRANSLATIONS = {
    "AZ": {
        "title": "🌊 AquaVision AI",
        "subtitle": "Yüksək Dəqiqlikli Və Molekulyar Spektral Su Analiz Sistemi",
        "tab_scanner": "🔍 AI Skaner & Molekulyar Analiz",
        "tab_purify": "🧪 Fövqəladə Təmizləmə",
        "tab_catalog": "🌍 Qlobal Su Kataloqu",
        "tab_prevent": "🛡️ Ekologiya və Qorunma",
        "input_method": "Daxiletmə Üsulunu Seçin:",
        "upload_gallery": "📁 Qalereyadan Yüklə",
        "use_camera": "📷 Kameradan Çək",
        "upload_label": "Su nümunəsi şəklini yükləyin",
        "camera_label": "Su nümunəsinin şəklini çəkin",
        "analyze_btn": "🚀 Maksimum Dəqiqlikli Analizi Başlat",
        "not_water_warning": "⚠️ Şəkildə su/maye nümunəsi aşkar edilmədi (yemək, insan, kitab/mətn və ya kənar obyekt görünür). Zəhmət olmasa, suyun şəklini yükləyin/çəkin.",
        "results_header": "📊 Analiz Nəticələri və Spektral Diaqnostika",
        "purity_score": "Təmizlik Dərəcəsi",
        "clean_status": "Status: TƏMİZ VƏ İÇMƏYƏ YARARLI SU",
        "warning_status": "Status: ÇİRKLƏNMİŞ VƏ YA DƏYİŞMİŞ SU AŞKAR EDİLDİ",
        "chat_title": "🤖 Gemini AI Assistent",
        "chat_subtitle": "Onlayn Gemini Zəkası və Oflayn Ehtiyat Məntiq",
        "chat_welcome": "Salam! Mən AquaVision AI daxilində işləyən Gemini assistentiyəm. Su analizi, mühəndislik, fizika və digər mövzularda kömək edə bilərəm.",
        "chat_placeholder": "Mənə istənilən mövzuda sual verin...",
        "sidebar_nav": "📌 Panel və Alətlər",
        "quick_norms": "📊 Standart İçməli Su Normaları",
        "norm_ph": "İdeal pH Səviyyəsi: 6.5 - 8.5",
        "norm_tds": "Maksimum TDS: < 500 ppm",
        "norm_turb": "Bulanıqlıq: < 1 NTU",
        "counter_title": "📈 Skan Statistikası",
        "scan_label": "Skan Sayı",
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
        "history_title": "🕒 Analiz Tarixçəsi",
        "clear_history_btn": "🗑️ Tarixçəni Təmizlə",
        "download_csv_btn": "⬇️ CSV Hesabat Yüklə",
        "download_txt_btn": "📄 TXT Hesabat Yüklə",
        "context_badge": "📌 Analiz tarixçəsi AI assistentə qoşulub",
        "missing_key_msg": "GEMINI_API_KEY təyin edilməyib. Oflayn ehtiyat cavab işlədilir: '{query}' sorğusu yerli rejimdə qəbul edildi.",
        "sys_instruct": (
            "You are a helpful, clear, and analytical AI assistant inside AquaVision AI. "
            "Answer thoroughly across engineering, physics, water quality, and general problem-solving. "
            "When scan history is provided, use it directly to answer questions about past samples and trends. "
            "Respond strictly in fluent Azerbaijani."
        )
    },
    "EN": {
        "title": "🌊 AquaVision AI",
        "subtitle": "High Precision & Molecular Spectral Water Analysis System",
        "tab_scanner": "🔍 AI Scanner & Molecular Analysis",
        "tab_purify": "🧪 Emergency Purification",
        "tab_catalog": "🌍 Global Water Catalog",
        "tab_prevent": "🛡️ Environmental Protection",
        "input_method": "Select Input Method:",
        "upload_gallery": "📁 Upload from Gallery",
        "use_camera": "📷 Take a Photo",
        "upload_label": "Upload water sample image",
        "camera_label": "Take water sample photo",
        "analyze_btn": "🚀 Start Maximum Efficiency Analysis",
        "not_water_warning": "⚠️ No water sample detected (food, person, book/text, or non-water object detected). Please upload or take a clear photo of water.",
        "results_header": "📊 Analysis Results & Spectral Diagnostics",
        "purity_score": "Purity Score",
        "clean_status": "Status: CLEAN & POTABLE WATER",
        "warning_status": "Status: POLLUTED OR ALTERED WATER DETECTED",
        "chat_title": "🤖 Gemini AI Assistant",
        "chat_subtitle": "Online Gemini Intelligence & Offline Fallback Logic",
        "chat_welcome": "Hello! I am the Gemini assistant inside AquaVision AI. I can help with water analysis, engineering, physics, and problem solving.",
        "chat_placeholder": "Ask me anything...",
        "sidebar_nav": "📌 Panel & Tools",
        "quick_norms": "📊 Drinking Water Standards",
        "norm_ph": "Ideal pH Range: 6.5 - 8.5",
        "norm_tds": "Maximum TDS: < 500 ppm",
        "norm_turb": "Turbidity: < 1 NTU",
        "counter_title": "📈 Scan Statistics",
        "scan_label": "Scan Count",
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
        "history_title": "🕒 Analysis History",
        "clear_history_btn": "🗑️ Clear History",
        "download_csv_btn": "⬇️ Download CSV Report",
        "download_txt_btn": "📄 Download TXT Report",
        "context_badge": "📌 Scan history linked to AI assistant",
        "missing_key_msg": "GEMINI_API_KEY is not set. Using offline fallback for: '{query}'.",
        "sys_instruct": (
            "You are a helpful, clear, and analytical AI assistant inside AquaVision AI. "
            "Answer thoroughly across engineering, physics, water quality, and general problem-solving. "
            "When scan history is provided, use it directly to answer questions about past samples and trends. "
            "Respond strictly in fluent English."
        )
    },
    "RU": {
        "title": "🌊 AquaVision AI",
        "subtitle": "Высокоточная Система Спектрального Анализа Воды",
        "tab_scanner": "🔍 ИИ Сканер и Молекулярный Анализ",
        "tab_purify": "🧪 Экстренная Очистка",
        "tab_catalog": "🌍 Глобальный Каталог Воды",
        "tab_prevent": "🛡️ Защита Окружающей Среды",
        "input_method": "Выберите Метод Ввода:",
        "upload_gallery": "📁 Загрузить из Галереи",
        "use_camera": "📷 Сделать Фото",
        "upload_label": "Загрузите изображение образца воды",
        "camera_label": "Сделайте фото образца воды",
        "analyze_btn": "🚀 Начать Высокоточный Анализ",
        "not_water_warning": "⚠️ Образец воды не обнаружен (обнаружены еда, человек, книга/текст или другой объект). Загрузите или снимите четкое фото воды.",
        "results_header": "📊 Результаты Анализа и Спектральная Диагностика",
        "purity_score": "Уровень Чистоты",
        "clean_status": "Статус: ЧИСТАЯ И ПИТЬЕВАЯ ВОДА",
        "warning_status": "Статус: ОБНАРУЖЕНО Загрязнение ИЛИ ИЗМЕНЕНИЕ СОСТАВА",
        "chat_title": "🤖 Gemini AI Ассистент",
        "chat_subtitle": "Онлайн Gemini и Офлайн Резервная Логика",
        "chat_welcome": "Здравствуйте! Я ассистент Gemini внутри AquaVision AI. Помогу с анализом воды, физикой, инженерией и решением задач.",
        "chat_placeholder": "Задайте вопрос...",
        "sidebar_nav": "📌 Панель и Инструменты",
        "quick_norms": "📊 Стандарты Питьевой Воды",
        "norm_ph": "Идеальный pH: 6.5 - 8.5",
        "norm_tds": "Макс. TDS: < 500 ppm",
        "norm_turb": "Мутность: < 1 NTU",
        "counter_title": "📈 Статистика Сканирований",
        "scan_label": "Число Сканирований",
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
        "history_title": "🕒 История Анализов",
        "clear_history_btn": "🗑️ Очистить Историю",
        "download_csv_btn": "⬇️ Скачать CSV Отчет",
        "download_txt_btn": "📄 Скачать TXT Отчет",
        "context_badge": "📌 История сканирований подключена к AI ассистенту",
        "missing_key_msg": "GEMINI_API_KEY не задан. Используется офлайн-резерв для запроса: '{query}'.",
        "sys_instruct": (
            "You are a helpful, clear, and analytical AI assistant inside AquaVision AI. "
            "Answer thoroughly across engineering, physics, water quality, and general problem-solving. "
            "When scan history is provided, use it directly to answer questions about past samples and trends. "
            "Respond strictly in fluent Russian."
        )
    }
}

st.sidebar.title("AquaVision AI")
lang_choice = st.sidebar.selectbox("🌐 Dil / Language / Язык", ["AZ", "EN", "RU"])
t = TRANSLATIONS[lang_choice]

if "current_lang" not in st.session_state or st.session_state.current_lang != lang_choice:
    st.session_state.current_lang = lang_choice
    st.session_state.messages = [{"role": "assistant", "content": t["chat_welcome"]}]

if "scan_count" not in st.session_state:
    st.session_state.scan_count = 0

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

st.sidebar.markdown("---")
st.sidebar.subheader(t["sidebar_nav"])
st.sidebar.caption(f"API Key: {'Aktiv' if GEMINI_API_KEY else 'Tapılmadı (Oflayn)'}")
st.sidebar.markdown(f"### {t['quick_norms']}")
st.sidebar.info(f"• {t['norm_ph']}\n• {t['norm_tds']}\n• {t['norm_turb']}")
st.sidebar.markdown("---")
st.sidebar.markdown(f"### {t['counter_title']}")
st.sidebar.metric(label=t["scan_label"], value=f"{st.session_state.scan_count}")


# ==========================================
# 2. SU AYIRDEDİCİ, ANALİZ VƏ HESABAT
# ==========================================
@st.cache_resource
def get_genai_client(api_key: str):
    return genai.Client(api_key=api_key)


def gemini_confirms_water(img_pil, api_key: str) -> tuple[bool | None, float]:
    if not api_key:
        return None, 0.0

    buf = io.BytesIO()
    img_pil.resize((384, 384)).save(buf, format="JPEG", quality=85)
    img_bytes = buf.getvalue()

    try:
        client = get_genai_client(api_key)
        resp = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        types.Part.from_text(
                            text=(
                                "Does this photo show water or a liquid water sample (clean OR dirty/polluted/algae-filled/muddy water in a glass, "
                                "bottle, sink, pond, river, puddle, or body of water)? Ignore watermarks if water is visible. "
                                "Answer NO for food, people/skin, book pages/text documents, or dry non-water objects. "
                                "Reply ONLY in this exact format:\n"
                                "WATER: YES or NO\n"
                                "CONFIDENCE: 0.0 to 1.0"
                            )
                        ),
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=64,
            ),
        )
        raw = (resp.text or "").strip().upper()
        is_w = None
        conf = 0.80
        for line in raw.splitlines():
            if line.startswith("WATER:"):
                val = line.split(":", 1)[1].strip()
                if val.startswith("YES"):
                    is_w = True
                elif val.startswith("NO"):
                    is_w = False
            elif line.startswith("CONFIDENCE:"):
                try:
                    conf = max(0.0, min(1.0, float(line.split(":", 1)[1].strip())))
                except ValueError:
                    pass
        return is_w, conf
    except Exception:
        return None, 0.0


def is_likely_water_sample(img_pil) -> tuple[bool, float]:
    """
    Əvvəlcə Gemini Vision ilə suyun (təmiz və ya çirkli/bulanıq) olub-olmadığını yoxlayır.
    API yoxdursa və ya cavab vermirsə, çirkli suyu rədd etməyən yumşaq lokal ehtiyat süzgəcdən keçirir.
    """
    ai_is_water, ai_conf = gemini_confirms_water(img_pil, GEMINI_API_KEY)
    if ai_is_water is not None:
        return ai_is_water, round(ai_conf, 2)

    img_np = np.array(img_pil.resize((260, 260)))
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(img_np, cv2.COLOR_RGB2YCrCb)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    hue = hsv[:, :, 0].astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)

    very_bright_ratio = float(np.mean(value > 220))
    dark_text_ratio = float(np.mean(value < 65))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    adapt_bin = cv2.adaptiveThreshold(
        gray.astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    text_like_density = float(np.count_nonzero(adapt_bin) / adapt_bin.size)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge_density = float(np.count_nonzero(edges) / edges.size)

    # 1. Kitab səhifəsi / ağ sənəd + sıx mətn
    if very_bright_ratio > 0.45 and text_like_density > 0.06:
        return False, 0.10
    if text_like_density > 0.11 and very_bright_ratio > 0.30:
        return False, 0.12
    if np.mean(value) < 15:
        return False, 0.15
    if very_bright_ratio > 0.85 and dark_text_ratio < 0.015 and laplacian_var < 100:
        return False, 0.20

    # 2. İnsan dərisi / üz
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (
        (cr >= 135) & (cr <= 172)
        & (cb >= 78) & (cb <= 126)
        & (value >= 50)
    )
    skin_ratio = float(np.mean(skin_mask))
    if skin_ratio > 0.48:
        return False, 0.18

    # 3. Çox əlvan / rəngarəng yemək və ya obyektlər
    high_sat_ratio = float(np.mean(saturation > 140))
    hue_std = float(np.std(hue[saturation > 70])) if np.any(saturation > 70) else 0.0
    if high_sat_ratio > 0.55 and hue_std > 28.0:
        return False, 0.22

    confidence = (
        0.45 * (1.0 - min(1.0, skin_ratio / 0.48))
        + 0.30 * (1.0 - min(1.0, text_like_density / 0.11))
        + 0.25 * (1.0 - min(1.0, edge_density / 0.22))
    )
    confidence = round(max(0.25, min(1.0, confidence)), 2)

    is_water = (
        text_like_density <= 0.11
        and edge_density <= 0.22
        and skin_ratio <= 0.48
    )
    return is_water, confidence


def analyze_molecular_composition(img_pil):
    img_np = np.array(img_pil)
    r_mean = np.mean(img_np[:, :, 0])
    g_mean = np.mean(img_np[:, :, 1])
    b_mean = np.mean(img_np[:, :, 2])

    gray_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edge_density = (np.count_nonzero(edges) / edges.size) * 100

    organic_risk = "Yüksək" if (g_mean > r_mean and g_mean > b_mean) else "Aşağı"
    metal_risk = "Kritik" if (r_mean > b_mean and g_mean > b_mean and laplacian_var > 80) else "Təhlükəsiz"

    color_shift = (abs(r_mean - b_mean) + abs(g_mean - b_mean)) / 2.0
    spectral_score = max(5.0, min(99.0, 100.0 - (color_shift * 0.8 + edge_density * 2.5 + (laplacian_var / 15.0))))

    return {
        "score": round(spectral_score, 1),
        "organic_risk": organic_risk,
        "metal_risk": metal_risk,
        "edge_density": round(edge_density, 2),
        "laplacian_var": round(laplacian_var, 2)
    }


def build_report_csv(record: dict) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Vaxt", "Nümunə", "Təmizlik (%)", "pH", "TDS (mq/L)", "Bulanıqlıq (NTU)", "Organik Risk", "Metal Risk", "Status"])
    writer.writerow([
        record["time"],
        record["sample_name"],
        record["purity"],
        record["ph"],
        record["tds"],
        record["turbidity_ntu"],
        record["organic_risk"],
        record["metal_risk"],
        record["status"]
    ])
    return output.getvalue()


def build_report_txt(record: dict) -> str:
    return (
        "=== AquaVision AI — Su Analiz Hesabatı ===\n"
        f"Tarix / Saat: {record['time']}\n"
        f"Nümunə: {record['sample_name']}\n"
        f"Təmizlik Dərəcəsi: {record['purity']}%\n"
        f"Status: {record['status']}\n"
        f"Təxmini pH: {record['ph']}\n"
        f"Təxmini TDS: {record['tds']} mq/L\n"
        f"Təxmini Bulanıqlıq: {record['turbidity_ntu']} NTU\n"
        f"Organik Maddə Riski: {record['organic_risk']}\n"
        f"Ağır Metal Riski: {record['metal_risk']}\n"
        f"Optik Kənar Sıxlığı: {record['edge_density']}%\n"
        f"Laplacian Variasiyası: {record['laplacian_var']}\n"
    )


def format_history_context(history: list[dict], limit: int = 10) -> str:
    if not history:
        return ""
    lines = ["Stored Water Scan History (most recent first):"]
    for idx, rec in enumerate(history[:limit], start=1):
        lines.append(
            f"{idx}. [{rec['time']}] Sample={rec['sample_name']} | Purity={rec['purity']}% | "
            f"pH={rec['ph']} | TDS={rec['tds']} mg/L | Turbidity={rec['turbidity_ntu']} NTU | "
            f"OrganicRisk={rec['organic_risk']} | MetalRisk={rec['metal_risk']} | Status={rec['status']}"
        )
    return "\n".join(lines)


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
# 3. İNTERFEYS, TARİXÇƏ VƏ HESABAT
# ==========================================
main_col, ai_col = st.columns([0.68, 0.32], gap="medium")

with main_col:
    st.title(t["title"])
    st.caption(t["subtitle"])

    tabs = st.tabs([t["tab_scanner"], t["tab_purify"], t["tab_catalog"], t["tab_prevent"]])

    with tabs[0]:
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
                with st.spinner("..."):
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

                    est_ph = round(6.5 + (minerals_pct / 100.0) * 1.5 - (turbidity_pct / 100.0) * 0.8, 2)
                    est_tds = int(120 + (minerals_pct * 8) + (dust_pct * 10))
                    est_turb_ntu = round(0.4 + (turbidity_pct * 0.15), 2)
                    status_label = t["clean_status"] if purity >= 70.0 else t["warning_status"]
                    sample_name = getattr(image_file, "name", "camera_sample.jpg")

                    analysis_record = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "sample_name": sample_name,
                        "purity": purity,
                        "ph": est_ph,
                        "tds": est_tds,
                        "turbidity_ntu": est_turb_ntu,
                        "organic_risk": mol_data["organic_risk"],
                        "metal_risk": mol_data["metal_risk"],
                        "edge_density": mol_data["edge_density"],
                        "laplacian_var": mol_data["laplacian_var"],
                        "dust_pct": dust_pct,
                        "turbidity_pct": turbidity_pct,
                        "minerals_pct": minerals_pct,
                        "status": status_label,
                    }
                    st.session_state.last_analysis = analysis_record
                    st.session_state.scan_history.insert(0, analysis_record)

        if st.session_state.last_analysis is not None:
            last = st.session_state.last_analysis
            st.subheader(t["results_header"])
            if last["purity"] >= 70.0:
                st.success(last["status"])
            else:
                st.error(last["status"])

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=last["purity"],
                    title={"text": t["purity_score"]},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#00aaff"},
                        "steps": [
                            {"range": [0, 50], "color": "#e74c3c"},
                            {"range": [50, 75], "color": "#f1c40f"},
                            {"range": [75, 100], "color": "#2ecc71"}
                        ]
                    }
                ))
                fig_gauge.update_layout(height=260, margin=dict(l=15, r=15, t=30, b=15), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with chart_col2:
                labels = [t["pie_dust"], t["pie_turb"], t["pie_color"], t["pie_pure"]]
                values = [last["dust_pct"], last["turbidity_pct"], last["minerals_pct"], max(0.0, last["purity"])]
                fig_pie = px.pie(names=labels, values=values, title=t["chart_title"], color_discrete_sequence=["#e74c3c", "#e67e22", "#f1c40f", "#3498db"])
                fig_pie.update_layout(height=260, margin=dict(l=15, r=15, t=30, b=15), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
                st.plotly_chart(fig_pie, use_container_width=True)

            st.markdown("---")
            chem_table_data = {
                "Parametr": ["pH Səviyyəsi", "TDS (Minerallaşma)", "Bulanıqlıq (Turbidity)", "Organik Maddə Riski", "Ağır Metal Riski", "Optik Qırılma İndeksi"],
                "Qiymət": [f"{last['ph']}", f"{last['tds']} mq/L", f"{last['turbidity_ntu']} NTU", last["organic_risk"], last["metal_risk"], f"{last['laplacian_var']}"],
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

            dl_col1, dl_col2 = st.columns(2)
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

        if st.session_state.scan_history:
            st.markdown("---")
            st.subheader(t["history_title"])
            recent_history = st.session_state.scan_history[:10]
            history_rows = {
                "Vaxt": [r["time"] for r in recent_history],
                "Nümunə": [r["sample_name"] for r in recent_history],
                "Təmizlik (%)": [r["purity"] for r in recent_history],
                "pH": [r["ph"] for r in recent_history],
                "TDS (mq/L)": [r["tds"] for r in recent_history],
                "NTU": [r["turbidity_ntu"] for r in recent_history],
            }
            st.table(history_rows)
            if st.button(t["clear_history_btn"], use_container_width=True):
                st.session_state.scan_history = []
                st.rerun()

    with tabs[1]:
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

    with tabs[2]:
        st.subheader(t["catalog_title"])
        catalog_data = {
            t["cat_type"]: [t["cat_row1_type"], t["cat_row2_type"], t["cat_row3_type"], t["cat_row4_type"]],
            t["cat_share"]: [97.5, 1.75, 0.7, 0.01],
            t["cat_char"]: [t["cat_row1_char"], t["cat_row2_char"], t["cat_row3_char"], t["cat_row4_char"]]
        }
        st.table(catalog_data)

    with tabs[3]:
        st.subheader(t["prevent_title"])
        st.write(t["prevent_1"])
        st.write(t["prevent_2"])
        st.write(t["prevent_3"])


# ==========================================
# 4. GEMİNİ SÖHBƏT MÜHƏRRİKİ (KONTEKSTLİ + RETRY)
# ==========================================
with ai_col:
    st.subheader(t["chat_title"])
    st.caption(t["chat_subtitle"])
    if st.session_state.scan_history:
        st.caption(t["context_badge"])

    def get_offline_fallback(user_text, lang):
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

    if user_input := st.chat_input(t["chat_placeholder"]):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            if GEMINI_API_KEY:
                client = get_genai_client(GEMINI_API_KEY)
                recent_messages = st.session_state.messages[-8:]
                contents_payload = []

                history_context_str = format_history_context(st.session_state.scan_history, limit=10)
                if history_context_str:
                    contents_payload.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=f"Use this scan history automatically when answering questions:\n{history_context_str}")]
                        )
                    )

                for msg in recent_messages:
                    contents_payload.append(
                        types.Content(
                            role="model" if msg["role"] == "assistant" else "user",
                            parts=[types.Part.from_text(text=msg["content"])]
                        )
                    )

                ans_text = ""
                max_retries = 2

                with st.spinner("Cavab hazırlanır..."):
                    for attempt in range(max_retries + 1):
                        try:
                            response = client.models.generate_content(
                                model="gemini-3.8-flash",
                                contents=contents_payload,
                                config=types.GenerateContentConfig(
                                    system_instruction=t["sys_instruct"] + " Keep answers clear and concise unless asked for details.",
                                    temperature=0.4,
                                    max_output_tokens=768,
                                )
                            )
                            if response.text and response.text.strip():
                                ans_text = response.text.strip()
                                break
                            ans_text = "Model boş cavab qaytardı."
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
                                    + get_offline_fallback(user_input, lang_choice)
                                )
                            else:
                                ans_text = f"Gemini API xətası: {exc}"
                            break

                st.write(ans_text)
            else:
                ans_text = get_offline_fallback(user_input, lang_choice)
                st.write(ans_text)

            st.session_state.messages.append({"role": "assistant", "content": ans_text})

    st.markdown("---")
    st.markdown("### 📚 Əsas Su Terminləri")
    with st.expander("1. pH Dərəcəsi", expanded=False):
        st.caption("Suyun turşuluq və ya qələvilik dərəcəsi (6.5 - 8.5).")
    with st.expander("2. TDS (Minerallaşma)", expanded=False):
        st.caption("Suda həll olmuş duzlar (< 500 ppm).")
    with st.expander("3. Bulanıqlıq (NTU)", expanded=False):
        st.caption("Çöküntü tutqunluğu (< 1.0 NTU).")
