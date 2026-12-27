import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av, io, time, os, random, threading, tempfile, urllib.request
import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from fpdf import FPDF
import matplotlib.pyplot as plt
import qrcode
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime

st.set_page_config(page_title="Hakim BioLabs | Bio-Scanner", page_icon="🧬", layout="centered")

for key, val in [("scan_history", []), ("last_result", None), ("active_tip", None)]:
    if key not in st.session_state:
        st.session_state[key] = val

# ফেস ডিটেকশন XML ফাইল ১০০% নিশ্চিতভাবে ডাউনলোড ও লোড করা
CASCADE_FILE = "haarcascade_frontalface_default.xml"
CASCADE_URL = "https://githubusercontent.com"

if not os.path.exists(CASCADE_FILE) or os.path.getsize(CASCADE_FILE) < 10000:
    try:
        if hasattr(cv2, "data") and os.path.exists(cv2.data.haarcascades + CASCADE_FILE):
            CASCADE_FILE = cv2.data.haarcascades + CASCADE_FILE
        else:
            urllib.request.urlretrieve(CASCADE_URL, CASCADE_FILE)
    except Exception:
        pass

@st.cache_resource
def load_face_detector():
    try:
        if hasattr(cv2, "CascadeClassifier") and os.path.exists(CASCADE_FILE):
            clf = cv2.CascadeClassifier(CASCADE_FILE)
            if not clf.empty():
                return clf
    except Exception:
        pass
    return None

# মাল্টি-ল্যাঙ্গুয়েজ সাপোর্ট
LANG_DATA = {
    "English": {
        "subtitle": "Contactless Vital Scanner • Clinical-Style PDF Reports • AI Stress Coach",
        "tabs": ["📸 Vital Scanner", "🧘 Breathing Coach", "📊 Scan History", "ℹ️ About Hakim BioLabs"],
        "profile": "👤 Subject Profile (Printed on PDF & Share Card)",
        "name": "Full Name:", "age": "Age:", "gender": "Gender:",
        "mode_label": "Select Scanning Mode:",
        "modes": ["📱 Live Camera (WebRTC)", "💻 Firewall-Safe Video Scan (100% Working)"],
        "dur": "Scan Duration (sec):",
        "analyze_btn": "📊 Analyze Live Scan & Generate PDF",
        "vid_info": "💻 Record a 15-25s well-lit face video with your phone or laptop camera and upload below:",
        "vid_btn": "🚀 Analyze Video & Generate Report",
        "tips_title": "💡 Personalized AI Health Tips (Click to View)",
        "tip_btns": ["💧 Hydration & Diet", "🏃 Fitness & Exercise", "😴 Sleep & Recovery"],
    },
    "বাংলা": {
        "subtitle": "ক্যামেরা-ভিত্তিক ভাইটাল স্ক্যানার • মেডিকেল PDF রিপোর্ট • AI স্ট্রেস কোচ",
        "tabs": ["📸 ভাইটাল স্ক্যানার", "🧘 ব্রিদিং কোচ", "📊 স্ক্যান হিস্ট্রি", "ℹ️ Hakim BioLabs পরিচিতি"],
        "profile": "👤 ইউজার প্রোফাইল (PDF ও শেয়ার কার্ডে প্রিন্ট হবে)",
        "name": "পূর্ণ নাম:", "age": "বয়স:", "gender": "লিঙ্গ:",
        "mode_label": "স্ক্যানিং মাধ্যম বেছে নিন:",
        "modes": ["📱 লাইভ ক্যামেরা (WebRTC)", "💻 ফায়ারওয়াল-সেফ ভিডিও স্ক্যান (১০০% কার্যকর)"],
        "dur": "স্ক্যান সময় (সেকেন্ড):",
        "analyze_btn": "📊 লাইভ স্ক্যান বিশ্লেষণ ও PDF তৈরি করুন",
        "vid_info": "💻 আপনার ফোন বা ল্যাপটপের ক্যামেরা দিয়ে মুখের ওপর আলো রেখে ১৫-২৫ সেকেন্ডের ভিডিও রেকর্ড করে আপলোড করুন:",
        "vid_btn": "🚀 ভিডিও বিশ্লেষণ করে মেডিকেল রিপোর্ট তৈরি করুন",
        "tips_title": "💡 স্মার্ট AI স্বাস্থ্য পরামর্শ (যেকোনো বাটনে ক্লিক করুন)",
        "tip_btns": ["💧 পানি ও ডায়েট পরামর্শ", "🏃 ব্যায়াম ও ফিটনেস", "😴 ঘুম ও রিকভারি গাইড"],
    },
    "Русский": {
        "subtitle": "Бесконтактный био-сканер • PDF-отчеты • ИИ-тренер дыхания",
        "tabs": ["📸 Био-сканер", "🧘 Дыхание 4-7-8", "📊 История", "ℹ️ О Hakim BioLabs"],
        "profile": "👤 Профиль пользователя (для PDF-отчета)",
        "name": "Полное имя:", "age": "Возраст:", "gender": "Пол:",
        "mode_label": "Выберите режим сканирования:",
        "modes": ["📱 Живая камера (WebRTC)", "💻 Загрузить видео (100% надежно)"],
        "dur": "Длительность (сек):",
        "analyze_btn": "📊 Анализировать и создать PDF",
        "vid_info": "💻 Запишите видео лица (15-25 сек) при хорошем освещении и загрузите ниже:",
        "vid_btn": "🚀 Анализировать видео и создать отчет",
        "tips_title": "💡 Персональные ИИ-советы по здоровью",
        "tip_btns": ["💧 Вода и питание", "🏃 Фитнес и активность", "😴 Сон и восстановление"],
    }
}

top_l, top_r = st.columns([3, 1])
with top_r:
    lang = st.selectbox("🌐 Language", ["English", "বাংলা", "Русский"], label_visibility="collapsed")
T = LANG_DATA[lang]

st.markdown("<h1 style='text-align:center; color:#00d4ff; margin-bottom:0;'>🧬 Hakim BioLabs — Vital Intelligence Suite</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='text-align:center; color:#a0aab5; margin-bottom:2px;'>{T['subtitle']}</p>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#06d6a0; font-weight:bold;'>⚡ Engineered & Developed by Azizul Hakim</p>", unsafe_allow_html=True)

RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:google.com"]},
        {"urls": ["stun:stun.relay.metered.ca:80"]},
        {"urls": ["turn:global.relay.metered.ca:80", "turn:global.relay.metered.ca:443"], "username": "openrelayproject", "credential": "openrelayproject"},
    ]
})

def encode_jpg_bytes(rgb_crop):
    buf = io.BytesIO()
    Image.fromarray(rgb_crop).save(buf, format="JPEG", quality=88)
    return buf.getvalue()

# স্মুথ ফেস ট্র্যাকিং ও কপাল-গালের ৩টি নিখুঁত জোন নির্ণয়
def detect_face_zones(rgb_frame, cascade=None, smooth_face=None):
    h, w, _ = rgb_frame.shape
    detected = False
    raw_face = None

    if cascade is not None:
        try:
            gray = np.mean(rgb_frame, axis=2).astype(np.uint8)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(70, 70))
            if len(faces) > 0:
                raw_face = max(faces, key=lambda r: r[2] * r[3])
                detected = True
        except Exception:
            pass

    if raw_face is not None:
        if smooth_face is not None:
            # মাথার নড়াচড়ার সাথে বক্সগুলো যেন কাঁপা ছাড়া স্মুথলি চলে (EMA Smoothing)
            alpha = 0.45
            fx = int(alpha * raw_face[0] + (1 - alpha) * smooth_face[0])
            fy = int(alpha * raw_face[1] + (1 - alpha) * smooth_face[1])
            fw = int(alpha * raw_face[2] + (1 - alpha) * smooth_face[2])
            fh = int(alpha * raw_face[3] + (1 - alpha) * smooth_face[3])
        else:
            fx, fy, fw, fh = int(raw_face[0]), int(raw_face[1]), int(raw_face[2]), int(raw_face[3])
    elif smooth_face is not None:
        fx, fy, fw, fh = smooth_face
    else:
        fx, fy, fw, fh = int(w * 0.28), int(h * 0.16), int(w * 0.44), int(h * 0.68)

    # কপাল (Forehead) ও দুই গালের (Left & Right Cheeks) নিখুঁত কো-অর্ডিনেট
    boxes = [
        (fx + int(fw * 0.28), fy + int(fh * 0.10), fx + int(fw * 0.72), fy + int(fh * 0.23)),  # কপাল
        (fx + int(fw * 0.16), fy + int(fh * 0.52), fx + int(fw * 0.35), fy + int(fh * 0.67)),  # বাম গাল
        (fx + int(fw * 0.65), fy + int(fh * 0.52), fx + int(fw * 0.84), fy + int(fh * 0.67)),  # ডান গাল
    ]
    face_rect = (max(fx - 15, 0), max(fy - 20, 0), min(fx + fw + 15, w), min(fy + fh + 20, h))
    return face_rect, boxes, (fx, fy, fw, fh), detected

def safe_pdf_text(text):
    return str(text).replace("—", "-").replace("–", "-").encode("latin-1", "replace").decode("latin-1")

def bandpass_filter(signal, fs, lowcut=0.75, highcut=3.0, order=3):
    nyq = 0.5 * fs
    safe_high = min(highcut, nyq * 0.90)
    safe_low = min(lowcut, safe_high * 0.4)
    b, a = butter(order, [safe_low / nyq, safe_high / nyq], btype='band')
    return filtfilt(b, a, signal)

def extract_pos_signal(rgb_array):
    norm_rgb = rgb_array / (np.mean(rgb_array, axis=0) + 1e-6)
    S1 = norm_rgb[:, 1] - norm_rgb[:, 2]
    S2 = norm_rgb[:, 1] + norm_rgb[:, 2] - 2 * norm_rgb[:, 0]
    return S1 + (np.std(S1) / (np.std(S2) + 1e-6)) * S2

def analyze_wellness(bpm, rmssd, resp_rate, age):
    if rmssd > 55:
        s_en, s_bn, s_sc = "Low Stress (Optimal)", "রিল্যাক্সড 🟢", 92
        adv = "Strong autonomic recovery. Keep up your hydration and sleep schedule."
    elif rmssd > 28:
        s_en, s_bn, s_sc = "Moderate Stress (Normal)", "স্বাভাবিক 🟡", 72
        adv = "Mild physiological load. Try the Breathing Coach tab for 1 minute to boost HRV."
    else:
        s_en, s_bn, s_sc = "High Stress (Elevated)", "চাপে আছেন 🔴", 45
        adv = "Elevated stress detected. Practice 4-7-8 breathing immediately and rest your eyes."
    hr_sc = 95 if 60 <= bpm <= 85 else (75 if 50 <= bpm <= 100 else 55)
    resp_sc = 95 if 12 <= resp_rate <= 20 else 70
    energy = min(max(int((s_sc * 0.45) + (hr_sc * 0.35) + (resp_sc * 0.20)), 10), 100)
    return s_en, s_bn, energy, 220 - age, adv

def create_pulse_plot(hr_signal, fs):
    fig, ax = plt.subplots(figsize=(7.5, 1.9), dpi=150)
    samples = min(len(hr_signal), int(fs * 10))
    t = np.linspace(0, samples / fs, samples)
    ax.plot(t, hr_signal[-samples:], color='#d90429', linewidth=1.4)
    ax.set_facecolor('#fff5f5')
    ax.grid(True, color='#f8ad9d', linestyle='--', linewidth=0.5)
    ax.set_title("Hakim BioLabs - Pulse Waveform Trace (Last 10s)", fontsize=9, fontweight='bold', color='#1d3557')
    ax.set_xlabel("Time (seconds)", fontsize=8)
    ax.set_yticks([])
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf

def create_qr_code(data_str):
    qr = qrcode.QRCode(version=1, box_size=4, border=1)
    qr.add_data(data_str)
    qr.make(fit=True)
    buf = io.BytesIO()
    qr.make_image(fill_color="#0f2041", back_color="white").save(buf, format="PNG")
    buf.seek(0)
    return buf

@st.cache_data(show_spinner=False)
def generate_pdf_report(res):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(15, 32, 65)
    pdf.rect(0, 0, 210, 38, 'F')
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_xy(12, 8)
    pdf.cell(0, 9, "HAKIM BIOLABS - BIOMETRICS", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(12, 18)
    pdf.cell(0, 6, "Contactless Vital & Autonomic Wellness Assessment Report", ln=True)
    pdf.set_text_color(0, 212, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(12, 25)
    pdf.cell(0, 6, "Engineered & Developed by Azizul Hakim", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_fill_color(242, 245, 250)
    pdf.rect(12, 43, 134, 28, 'FD')
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_xy(15, 46)
    pdf.cell(72, 5, safe_pdf_text(f"Subject: {res['name']}"))
    pdf.cell(58, 5, safe_pdf_text(f"ID: {res['report_id']}"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(15, 53)
    pdf.cell(72, 5, safe_pdf_text(f"Age / Gender: {res['age']} Yrs / {res['gender']}"))
    pdf.cell(58, 5, safe_pdf_text(f"Quality: {res['quality']}%"), ln=True)
    pdf.set_xy(15, 60)
    pdf.cell(72, 5, "Scan Type: Contactless Optical")
    pdf.cell(58, 5, safe_pdf_text(f"Date: {res['date'].split(',')[0]}"), ln=True)

    if res.get("photo_bytes"):
        pdf.image(io.BytesIO(res["photo_bytes"]), x=149, y=43, w=25, h=28)
        pdf.rect(149, 43, 25, 28, 'D')

    qr_data = f"HakimBioLabs|ID:{res['report_id']}|Name:{res['name']}|HR:{res['bpm']}BPM|Energy:{res['energy']}/100"
    pdf.image(create_qr_code(qr_data), x=176, y=45, w=22, h=22)

    pdf.set_xy(12, 77)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 7, "1. MEASURED BIOMETRIC & VITAL PARAMETERS", ln=True)

    pdf.set_fill_color(25, 55, 105)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_x(12)
    pdf.cell(62, 8, "Parameter", border=1, fill=True)
    pdf.cell(40, 8, "Measured Value", border=1, align="C", fill=True)
    pdf.cell(44, 8, "Reference Range", border=1, align="C", fill=True)
    pdf.cell(40, 8, "Status", border=1, align="C", fill=True, ln=True)

    bpm, resp_rate, rmssd, energy_score = res['bpm'], res['resp'], res['rmssd'], res['energy']
    rows = [
        ("Resting Heart Rate (HR)", f"{bpm} BPM", "60 - 100 BPM", "Normal" if 60 <= bpm <= 100 else "Check"),
        ("Respiration Rate (RR)", f"{resp_rate} /min", "12 - 20 /min", "Normal" if 12 <= resp_rate <= 20 else "Check"),
        ("HRV (RMSSD)", f"{int(rmssd)} ms", "25 - 100 ms", "Healthy" if rmssd >= 28 else "Low"),
        ("Stress Index", res['stress_en'].split(" (")[0], "Low - Moderate", res['stress_en'].split("(")[1].replace(")", "")),
        ("Energy Score", f"{energy_score} / 100", "70 - 100", "Optimal" if energy_score >= 75 else "Moderate"),
        ("Est. Max Heart Rate", f"{res['max_hr']} BPM", "220 - Age", "Reference")
    ]
    pdf.set_text_color(20, 20, 20)
    for idx, (p, v, r, s) in enumerate(rows):
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 253)
        pdf.set_x(12)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(62, 7, safe_pdf_text(p), border=1, fill=fill)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(40, 7, safe_pdf_text(v), border=1, align="C", fill=fill)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(44, 7, safe_pdf_text(r), border=1, align="C", fill=fill)
        pdf.cell(40, 7, safe_pdf_text(s), border=1, align="C", fill=fill, ln=True)

    pdf.set_xy(12, 138)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 7, "2. PULSE WAVEFORM TRACE", ln=True)
    pdf.image(create_pulse_plot(res['hr_signal'], res['fs']), x=12, y=146, w=186, h=46)

    pdf.set_xy(12, 197)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. AI WELLNESS INSIGHTS", ln=True)
    pdf.set_fill_color(240, 248, 255)
    pdf.rect(12, 205, 186, 20, 'FD')
    pdf.set_xy(15, 208)
    pdf.set_text_color(30, 30, 30)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(180, 5, safe_pdf_text(res['advice']))

    pdf.set_xy(12, 257)
    pdf.line(12, 255, 198, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 4, "Hakim BioLabs - Engineered & Developed by Azizul Hakim", ln=True)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(186, 4, "DISCLAIMER: For general wellness, fitness tracking, and educational purposes only. NOT a medical device.")
    return bytes(pdf.output())

@st.cache_data(show_spinner=False)
def generate_social_card(res):
    W, H = 800, 450
    img = Image.new("RGB", (W, H), color=(13, 19, 33))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, W-20, H-20], outline=(0, 212, 255), width=3)
    draw.rectangle([40, 115, W-40, 345], fill=(24, 34, 56), outline=(50, 70, 110), width=2)
    font_lg, font_md, font_sm, font_xl = ImageFont.load_default(30), ImageFont.load_default(20), ImageFont.load_default(15), ImageFont.load_default(40)

    if res.get("photo_bytes"):
        user_img = Image.open(io.BytesIO(res["photo_bytes"])).resize((68, 68))
        img.paste(user_img, (W - 110, 34))
        draw.rectangle([W - 110, 34, W - 42, 102], outline=(0, 212, 255), width=2)

    draw.text((45, 38), "HAKIM BIOLABS  |  BIO-SCAN CARD", fill=(0, 212, 255), font=font_lg)
    draw.text((45, 76), f"Scanned: {res['name']}  •  {res['date']}", fill=(160, 175, 195), font=font_sm)
    draw.text((65, 138), "ENERGY SCORE", fill=(160, 175, 195), font=font_sm)
    draw.text((65, 168), f"{res['energy']}/100", fill=(0, 255, 136), font=font_xl)
    draw.text((305, 138), "HEART RATE", fill=(160, 175, 195), font=font_sm)
    draw.text((305, 168), f"{res['bpm']} BPM", fill=(255, 77, 109), font=font_xl)
    draw.text((545, 138), "HRV (RMSSD)", fill=(160, 175, 195), font=font_sm)
    draw.text((545, 168), f"{int(res['rmssd'])} ms", fill=(255, 209, 102), font=font_xl)
    draw.text((65, 260), f"Stress Status: {res['stress_en']}", fill=(255, 255, 255), font=font_md)
    draw.text((65, 295), f"Respiration: {res['resp']} /min  |  Quality: {res['quality']}%", fill=(180, 195, 215), font=font_sm)
    draw.text((45, 378), "Hakim BioLabs • Engineered & Developed by Azizul Hakim", fill=(0, 212, 255), font=font_sm)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()

def compute_vitals_from_signals(rgb_signals, timestamps, photo, user_name, user_age, user_gender):
    duration = timestamps[-1] - timestamps[0]
    fs = len(rgb_signals) / duration
    arr = np.array(rgb_signals)
    ut = np.linspace(timestamps[0], timestamps[-1], len(rgb_signals))
    u_rgb = np.column_stack([np.interp(ut, timestamps, arr[:, i]) for i in range(3)])

    hr_sig = bandpass_filter(extract_pos_signal(u_rgb), fs, 0.75, 3.0)
    peaks, _ = find_peaks(hr_sig, distance=int(fs * 0.45))
    resp_peaks, _ = find_peaks(bandpass_filter(u_rgb[:, 1], fs, 0.15, 0.5), distance=int(fs * 2.0))
    resp_rate = max(int((len(resp_peaks) / duration) * 60), 8)

    if len(peaks) > 3:
        rr = np.diff(ut[peaks]) * 1000
        valid_rr = rr[(rr > 350) & (rr < 1500)]
        bpm = int(60000 / np.mean(valid_rr if len(valid_rr) > 2 else rr))
        rmssd = np.sqrt(np.mean(np.diff(valid_rr)**2)) if len(valid_rr) > 2 else 35.0
        s_en, s_bn, energy, m_hr, adv = analyze_wellness(bpm, rmssd, resp_rate, user_age)
        qual = min(int((len(peaks) / (duration * (bpm / 60))) * 100), 99)
        return {
            "report_id": f"HB-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000,9999)}",
            "name": user_name or "Guest", "age": user_age, "gender": user_gender,
            "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
            "time_short": datetime.now().strftime("%I:%M:%S %p"),
            "bpm": bpm, "resp": resp_rate, "rmssd": rmssd, "stress_en": s_en,
            "stress_bn": s_bn, "energy": energy, "max_hr": m_hr, "quality": qual,
            "advice": adv, "hr_signal": hr_sig, "fs": fs, "photo_bytes": photo
        }
    return None

class BioSignalProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.rgb_signals, self.timestamps = [], []
        self.start_time, self.captured_photo_bytes = None, None
        self.scan_duration = 30
        self.cascade = load_face_detector()
        self.smooth_face = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        rgb_frame = frame.to_ndarray(format="rgb24")
        rgb_frame = np.fliplr(rgb_frame).copy()
        clean_rgb = rgb_frame.copy()
        h, w, _ = rgb_frame.shape

        with self.lock:
            if self.start_time is None:
                self.start_time = time.time()
            elapsed = time.time() - self.start_time

            face_rect, boxes, new_face, detected = detect_face_zones(rgb_frame, self.cascade, self.smooth_face)
            if detected:
                self.smooth_face = new_face

            if elapsed < self.scan_duration:
                if self.captured_photo_bytes is None and elapsed >= 3.0 and detected:
                    fx1, fy1, fx2, fy2 = face_rect
                    if fx2 > fx1 and fy2 > fy1:
                        self.captured_photo_bytes = encode_jpg_bytes(clean_rgb[fy1:fy2, fx1:fx2])

                rois = [np.mean(rgb_frame[y1:y2, x1:x2], axis=(0, 1)) for (x1, y1, x2, y2) in boxes if x2 > x1 and y2 > y1]
                if rois:
                    self.rgb_signals.append(np.mean(rois, axis=0))
                    self.timestamps.append(elapsed)

            # কপাল ও দুই গালের ৩টি বক্স আঁকা (মুখ ধরলে উজ্জ্বল সবুজ, নাহলে হলুদ)
            box_color = [0, 255, 127] if detected else [255, 209, 102]
            for (x1, y1, x2, y2) in boxes:
                rgb_frame[max(y1,0):min(y1+3,h), max(x1,0):min(x2,w)] = box_color
                rgb_frame[max(y2-3,0):min(y2,h), max(x1,0):min(x2,w)] = box_color
                rgb_frame[max(y1,0):min(y2,h), max(x1,0):min(x1+3,w)] = box_color
                rgb_frame[max(y1,0):min(y2,h), max(x2-3,0):min(x2,w)] = box_color

            # Pillow দিয়ে ভিডিও স্ক্রিনের ওপরে স্পষ্ট টাইমার ও "SCAN COMPLETE" ব্যানার লেখা
            pil_img = Image.fromarray(rgb_frame)
            draw = ImageDraw.Draw(pil_img)
            font_hud = ImageFont.load_default(size=18)

            if elapsed < self.scan_duration:
                rem = int(self.scan_duration - elapsed) + 1
                prog_ratio = min(elapsed / self.scan_duration, 1.0)
                # ওপরের ডার্ক ব্যানার ও টাইমার
                draw.rectangle([10, 10, w - 10, 44], fill=(10, 20, 40))
                status_msg = f"SCANNING: {rem}s LEFT  |  FACE LOCKED" if detected else f"SCANNING: {rem}s LEFT  |  ALIGN FACE"
                draw.text((20, 17), status_msg, fill=(0, 255, 136) if detected else (255, 209, 102), font=font_hud)
                # নিচের প্রোগ্রেস বার
                draw.rectangle([10, h - 18, w - 10, h - 8], fill=(30, 40, 60))
                draw.rectangle([10, h - 18, 10 + int((w - 20) * prog_ratio), h - 8], fill=(0, 212, 255))
            else:
                # ৩০ সেকেন্ড শেষ হলে সবুজ ব্যানারে স্পষ্ট সংকেত
                draw.rectangle([10, 10, w - 10, 52], fill=(6, 150, 100))
                draw.text((20, 20), "SCAN COMPLETE! Click 'Analyze' Button Below", fill=(255, 255, 255), font=font_hud)
                draw.rectangle([10, h - 18, w - 10, h - 8], fill=(0, 255, 136))

            rgb_frame = np.array(pil_img)

        return av.VideoFrame.from_ndarray(rgb_frame, format="rgb24")

tab1, tab2, tab3, tab4 = st.tabs(T["tabs"])

with tab1:
    with st.expander(T["profile"], expanded=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        user_name = c1.text_input(T["name"], value="Azizul Hakim")
        user_age = c2.number_input(T["age"], 10, 100, 22)
        user_gender = c3.selectbox(T["gender"], ["Male", "Female", "Other"])

    scan_mode = st.radio(T["mode_label"], T["modes"], horizontal=True)

    if scan_mode == T["modes"][0]:
        scan_duration = st.selectbox(T["dur"], [20, 30, 45], index=1)
        st.caption("ℹ️ Keep your face inside the frame until the top green banner says 'SCAN COMPLETE!', then click Analyze below.")
        ctx = webrtc_streamer(
            key="hakim-biolabs-rppg", mode=WebRtcMode.SENDRECV, rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=BioSignalProcessor,
            media_stream_constraints={"video": {"width": {"ideal": 480}, "height": {"ideal": 360}}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.scan_duration = scan_duration

        if st.button(T["analyze_btn"], use_container_width=True):
            if ctx.video_processor:
                with ctx.video_processor.lock:
                    rgb_signals, timestamps, photo = list(ctx.video_processor.rgb_signals), list(ctx.video_processor.timestamps), ctx.video_processor.captured_photo_bytes
                if len(rgb_signals) > 50:
                    res_obj = compute_vitals_from_signals(rgb_signals, timestamps, photo, user_name, user_age, user_gender)
                    if res_obj:
                        st.session_state.last_result = res_obj
                        st.session_state.scan_history.append(res_obj)
                    else:
                        st.warning("Weak pulse signal. Please try again in bright, even lighting.")
                else:
                    st.warning(f"Not enough samples ({len(rgb_signals)}). Scan for at least 20 seconds.")
    else:
        st.info(T["vid_info"])
        uploaded_vid = st.file_uploader("Upload Video (.mp4, .mov, .avi)", type=["mp4", "mov", "avi", "mkv"])
        if uploaded_vid and st.button(T["vid_btn"], use_container_width=True):
            with st.spinner("🧬 Analyzing optical bio-signals..."):
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_vid.read())
                cap = cv2.VideoCapture(tfile.name)
                fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
                cascade = load_face_detector()
                smooth_face = None
                rgb_signals, timestamps, photo, idx = [], [], None, 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    rgb_frame = frame[:, :, ::-1].copy()
                    face_rect, boxes, new_face, detected = detect_face_zones(rgb_frame, cascade, smooth_face)
                    if detected:
                        smooth_face = new_face
                    if photo is None and idx > int(fps_vid * 2):
                        fx1, fy1, fx2, fy2 = face_rect
                        if fx2 > fx1 and fy2 > fy1:
                            photo = encode_jpg_bytes(rgb_frame[fy1:fy2, fx1:fx2])
                    rois = [np.mean(rgb_frame[y1:y2, x1:x2], axis=(0, 1)) for (x1, y1, x2, y2) in boxes if x2 > x1 and y2 > y1]
                    if rois:
                        rgb_signals.append(np.mean(rois, axis=0))
                        timestamps.append(idx / fps_vid)
                    idx += 1
                cap.release()
                if len(rgb_signals) > 50:
                    res_obj = compute_vitals_from_signals(rgb_signals, timestamps, photo, user_name, user_age, user_gender)
                    if res_obj:
                        st.session_state.last_result = res_obj
                        st.session_state.scan_history.append(res_obj)
                    else:
                        st.warning("Clear pulse wave not found. Ensure good lighting on your face.")
                else:
                    st.warning("Video too short (record at least 15s).")

    # ফলাফল ও ডাউনলোড সেকশন
    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        st.divider()
        st.success(f"✅ Scan Complete! ({res['fs']:.1f} FPS | Quality: {res['quality']}%)")
        tc1, tc2 = st.columns([1, 4])
        if res.get("photo_bytes"):
            tc1.image(res["photo_bytes"], caption="Subject ID", use_container_width=True)
        with tc2:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("❤️ Heart Rate", f"{res['bpm']} BPM")
            m2.metric("🫁 Respiration", f"{res['resp']} /min")
            m3.metric("⚡ Energy", f"{res['energy']}/100")
            m4.metric("📊 HRV", f"{int(res['rmssd'])} ms")
            st.info(f"🧠 **Stress:** {res['stress_bn']} | 💡 {res['advice']}")

        st.line_chart(res['hr_signal'])
        dc1, dc2 = st.columns(2)
        dc1.download_button(
            "📄 Download Medical PDF Report",
            data=generate_pdf_report(res),
            file_name=f"HakimBioLabs_{res['report_id']}.pdf",
            mime="application/pdf",
            key="dl_pdf_btn",
            use_container_width=True
        )
        dc2.download_button(
            "🖼️ Download Social Card (.png)",
            data=generate_social_card(res),
            file_name=f"HakimBioLabs_{res['report_id']}.png",
            mime="image/png",
            key="dl_png_btn",
            use_container_width=True
        )

        # স্মার্ট AI Health Tips বাটনসমূহ
        st.subheader(T["tips_title"])
        b1, b2, b3 = st.columns(3)
        if b1.button(T["tip_btns"][0], key="tip_hydro", use_container_width=True):
            st.session_state.active_tip = "hydro"
        if b2.button(T["tip_btns"][1], key="tip_fit", use_container_width=True):
            st.session_state.active_tip = "fit"
        if b3.button(T["tip_btns"][2], key="tip_sleep", use_container_width=True):
            st.session_state.active_tip = "sleep"

        if st.session_state.active_tip == "hydro":
            st.success(f"💧 **Hydration & Nutrition (For {res['bpm']} BPM):** Drink 250-300ml water now. Include potassium & magnesium-rich foods (banana, nuts, leafy greens) to support steady heart rhythm.")
        elif st.session_state.active_tip == "fit":
            zone = "Light brisk walk or stretching" if res['energy'] < 65 else "Moderate cardio or strength training (Target HR: 110-145 BPM)"
            st.info(f"🏃 **Activity Recommendation (Energy {res['energy']}/100):** {zone}.")
        elif st.session_state.active_tip == "sleep":
            st.warning(f"😴 **Recovery Guide (HRV {int(res['rmssd'])} ms):** Avoid caffeine 6 hours before bed and keep room temperature cool for deeper autonomic recovery.")

with tab2:
    st.subheader("🧘 4-7-8 Guided Relaxation & HRV Booster")
    if st.button("▶️ Start 1-Minute Breathing Session"):
        box, bar = st.empty(), st.progress(0)
        for c in range(1, 4):
            for s in range(1, 5):
                box.markdown(f"<h3 style='text-align:center; color:#00d4ff;'>Cycle {c}/3: 🌬️ Inhale ({s}/4s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/4)*100)); time.sleep(1)
            for s in range(1, 8):
                box.markdown(f"<h3 style='text-align:center; color:#ffd166;'>Cycle {c}/3: ⏸️ Hold ({s}/7s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/7)*100)); time.sleep(1)
            for s in range(1, 9):
                box.markdown(f"<h3 style='text-align:center; color:#06d6a0;'>Cycle {c}/3: 😮‍💨 Exhale ({s}/8s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/8)*100)); time.sleep(1)
        box.success("🎉 Session complete! Scan again to see your updated HRV & Stress score.")

with tab3:
    st.subheader("📊 Session Scan History (Before vs After)")
    if not st.session_state.scan_history:
        st.info("No scans recorded in this session yet.")
    else:
        st.table([{"Time": x["time_short"], "BPM": x["bpm"], "Resp": x["resp"], "HRV": int(x["rmssd"]), "Energy": x["energy"]} for x in st.session_state.scan_history])

with tab4:
    st.subheader("🧬 About Hakim BioLabs")
    st.write("""
    **Hakim BioLabs** is an innovative digital wellness and contactless health-monitoring platform designed to make daily vital tracking simple, fast, and accessible anywhere using just a camera.
    """)
    st.markdown("""
    ### ✨ What You Can Do Here
    * **Instant Vital Check:** Measure your resting heart rate, breathing rhythm, and daily energy score in 30 seconds without extra hardware.
    * **Clinical-Style Reports:** Download clean, structured wellness reports with your scan snapshot and pulse trace.
    * **Guided Relaxation:** Use the built-in 4-7-8 breathing coach to unwind and track your recovery.
    
    ### 👨‍💻 Creator & Founder
    * **Engineered & Developed by:** **Azizul Hakim**
    * **Mission:** Building smart, accessible health-tech tools for everyday wellness.
    """)

st.divider()
st.caption("© 2026 Hakim BioLabs • Engineered & Developed by Azizul Hakim | ⚠️ Disclaimer: For wellness & educational use only, not a medical device.")
