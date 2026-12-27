import streamlit as st
import streamlit.components.v1 as components
import base64, io, time, os, random, json
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from fpdf import FPDF
import matplotlib.pyplot as plt
import qrcode
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime

st.set_page_config(page_title="Hakim BioLabs | Bio-Scanner", page_icon="🧬", layout="centered")

for key, val in [("scan_history", []), ("last_result", None), ("active_tip", None), ("processed_id", "")]:
    if key not in st.session_state:
        st.session_state[key] = val

# মাল্টি-ল্যাঙ্গুয়েজ সাপোর্ট
LANG_DATA = {
    "English": {
        "subtitle": "Contactless Vital Scanner • Clinical-Style PDF Reports • AI Stress Coach",
        "tabs": ["📸 Vital Scanner", "🧘 Breathing Coach", "📊 Scan History", "ℹ️ About Hakim BioLabs"],
        "profile": "👤 Subject Profile (Printed on PDF & Share Card)",
        "name": "Full Name:", "age": "Age:", "gender": "Gender:",
        "dur": "Scan Duration (sec):",
        "cam_guide": "👇 Click **Start Live Camera** below, align your face inside the frame in good light—your report with photo will appear automatically!",
        "tips_title": "💡 Personalized AI Health Tips (Click to View)",
        "tip_btns": ["💧 Hydration & Diet", "🏃 Fitness & Exercise", "😴 Sleep & Recovery"],
    },
    "বাংলা": {
        "subtitle": "ক্যামেরা-ভিত্তিক ভাইটাল স্ক্যানার • মেডিকেল PDF রিপোর্ট • AI স্ট্রেস কোচ",
        "tabs": ["📸 ভাইটাল স্ক্যানার", "🧘 ব্রিদিং কোচ", "📊 স্ক্যান হিস্ট্রি", "ℹ️ Hakim BioLabs পরিচিতি"],
        "profile": "👤 ইউজার প্রোফাইল (PDF ও শেয়ার কার্ডে প্রিন্ট হবে)",
        "name": "পূর্ণ নাম:", "age": "বয়স:", "gender": "লিঙ্গ:",
        "dur": "স্ক্যান সময় (সেকেন্ড):",
        "cam_guide": "👇 নিচের **Start Live Camera** বাটনে ক্লিক করে ক্যামেরা চালু করুন এবং মুখের ওপর আলো রেখে স্থির তাকান—স্ক্যান শেষে ছবিসহ রিপোর্ট অটোমেটিক তৈরি হবে!",
        "tips_title": "💡 স্মার্ট AI স্বাস্থ্য পরামর্শ (যেকোনো বাটনে ক্লিক করুন)",
        "tip_btns": ["💧 পানি ও ডায়েট পরামর্শ", "🏃 ব্যায়াম ও ফিটনেস", "😴 ঘুম ও রিকভারি গাইড"],
    },
    "Русский": {
        "subtitle": "Бесконтактный био-сканер • PDF-отчеты • ИИ-тренер дыхания",
        "tabs": ["📸 Био-сканер", "🧘 Дыхание 4-7-8", "📊 История", "ℹ️ О Hakim BioLabs"],
        "profile": "👤 Профиль пользователя (для PDF-отчета)",
        "name": "Полное имя:", "age": "Возраст:", "gender": "Пол:",
        "dur": "Длительность (сек):",
        "cam_guide": "👇 Нажмите **Start Live Camera** ниже, держите лицо в кадре при хорошем освещении — отчет с фото создастся автоматически!",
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
        pdf.image(io.BytesIO(res["photo_bytes"]), x=149, y=43, w=25, h=28, type="JPEG")
        pdf.set_draw_color(15, 32, 65)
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
    if duration < 10.0:
        return None
    fs = len(rgb_signals) / duration
    arr = np.array(rgb_signals)
    ut = np.linspace(timestamps[0], timestamps[-1], len(rgb_signals))
    u_rgb = np.column_stack([np.interp(ut, timestamps, arr[:, i]) for i in range(3)])

    hr_sig = bandpass_filter(extract_pos_signal(u_rgb), fs, 0.75, 3.0)
    peaks, _ = find_peaks(hr_sig, distance=int(fs * 0.45))
    resp_peaks, _ = find_peaks(bandpass_filter(u_rgb[:, 1], fs, 0.15, 0.5), distance=int(fs * 2.0))
    resp_rate = max(int((len(resp_peaks) / duration) * 60), 8)

    if len(peaks) > 5:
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

def live_camera_scanner_widget(duration_sec, u_name, u_age, u_gender):
    safe_n = json.dumps(u_name)
    safe_g = json.dumps(u_gender)
    html_code = f"""
    <div style="background:#0d1321; border:2px solid #00d4ff; border-radius:14px; padding:14px; text-align:center; font-family:sans-serif; color:white;">
      <div id="status_bar" style="background:#182238; padding:10px; border-radius:8px; font-weight:bold; font-size:15px; color:#ffd166; margin-bottom:10px;">
        📷 Ready — Click "Start Live Camera" to begin {duration_sec}s scan
      </div>
      <div style="position:relative; display:inline-block; max-width:100%;">
        <video id="vid" autoplay playsinline muted style="display:none;"></video>
        <canvas id="cvs" width="440" height="330" style="width:100%; max-width:440px; border-radius:10px; background:#000; border:1px solid #334;"></canvas>
      </div>
      <div style="width:100%; max-width:440px; height:10px; background:#1e293b; border-radius:5px; margin:10px auto; overflow:hidden;">
        <div id="prog" style="width:0%; height:100%; background:#00d4ff; transition:width 0.2s;"></div>
      </div>
      <div style="margin-top:10px;">
        <button id="start_btn" onclick="startCam()" style="background:#06d6a0; color:#000; border:none; padding:10px 22px; font-size:15px; font-weight:bold; border-radius:8px; cursor:pointer;">
          ▶️ Start Live Camera
        </button>
        <button id="reset_btn" onclick="resetCam()" style="background:#ef476f; color:#fff; border:none; padding:10px 18px; font-size:14px; font-weight:bold; border-radius:8px; cursor:pointer; display:none; margin-left:8px;">
          🔄 Reset
        </button>
      </div>
    </div>

    <script>
      const DURATION = {duration_sec};
      const U_NAME = {safe_n};
      const U_AGE = {int(u_age)};
      const U_GENDER = {safe_g};

      const vid = document.getElementById('vid');
      const cvs = document.getElementById('cvs');
      const ctx = cvs.getContext('2d', {{ willReadFrequently: true }});
      const statusBar = document.getElementById('status_bar');
      const progBar = document.getElementById('prog');
      const startBtn = document.getElementById('start_btn');
      const resetBtn = document.getElementById('reset_btn');

      let running = false;
      let signals = [];
      let times = [];
      let activeSec = 0;
      let lastTick = null;
      let lastSampleTime = -1;
      let snapshotB64 = "";
      let streamObj = null;

      // স্মুথিং ও অ্যান্টি-ফ্লিকার ভেরিয়েবল
      let smoothFace = null;
      let missedFrames = 0;
      let nativeDetector = null;
      if ('FaceDetector' in window) {{
        try {{ nativeDetector = new FaceDetector({{ fastMode: true, maxDetectedFaces: 1 }}); }} catch(e) {{}}
      }}

      async function startCam() {{
        try {{
          streamObj = await navigator.mediaDevices.getUserMedia({{ video: {{ facingMode: "user", width: 440, height: 330 }}, audio: false }});
          vid.srcObject = streamObj;
          await vid.play();
          running = true;
          signals = [];
          times = [];
          activeSec = 0;
          lastTick = performance.now();
          lastSampleTime = -1;
          snapshotB64 = "";
          smoothFace = null;
          missedFrames = 0;
          startBtn.style.display = "none";
          resetBtn.style.display = "inline-block";
          requestAnimationFrame(processLoop);
        }} catch (err) {{
          statusBar.style.color = "#ff4d6d";
          statusBar.innerText = "⚠️ Camera Permission Denied or Not Found!";
        }}
      }}

      function resetCam() {{
        running = false;
        if (streamObj) streamObj.getTracks().forEach(t => t.stop());
        signals = [];
        times = [];
        activeSec = 0;
        snapshotB64 = "";
        smoothFace = null;
        progBar.style.width = "0%";
        statusBar.style.background = "#182238";
        statusBar.style.color = "#ffd166";
        statusBar.innerText = "📷 Reset complete — Click Start Live Camera";
        startBtn.style.display = "inline-block";
        resetBtn.style.display = "none";
      }}

      // অপ্টিমাইজড ফেস ডিটেক্টর: দেয়াল বাতিল করবে কিন্তু মুখ একবার ধরলে কাঁপবে না
      function detectHumanFaceFallback(imgData, w, h) {{
        const d = imgData.data;
        let minX = w, maxX = 0, minY = h, maxY = 0, skinCount = 0;
        let sumX = 0, sumY = 0;

        for (let y = Math.floor(h * 0.08); y < Math.floor(h * 0.92); y += 3) {{
          for (let x = Math.floor(w * 0.16); x < Math.floor(w * 0.84); x += 3) {{
            const i = (y * w + x) * 4;
            const r = d[i], g = d[i+1], b = d[i+2];
            const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            if (r > 55 && g > 35 && b > 18 && r > g && r > b && cb >= 75 && cb <= 130 && cr >= 131 && cr <= 176) {{
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
              sumX += x;
              sumY += y;
              skinCount++;
            }}
          }}
        }}

        const bw = maxX - minX;
        const bh = maxY - minY;
        // দেয়াল (খুব বড়) বা ছোট বস্তু বাতিল করা
        if (skinCount < 250 || bw < 75 || bw > w * 0.72 || bh < 90 || bh > h * 0.88) {{
          return null;
        }}

        const aspect = bh / bw;
        if (aspect < 0.95 || aspect > 2.0) {{
          return null;
        }}

        const cx = Math.floor(sumX / skinCount);
        const fy = minY;
        const fh = bh;
        const fw = Math.min(bw, Math.floor(bh / 1.25));
        const fx = Math.max(10, Math.min(w - fw - 10, cx - Math.floor(fw / 2)));

        function regionLuma(rx1, ry1, rx2, ry2) {{
          let lum = 0, cnt = 0;
          for (let y = Math.max(0, ry1); y < Math.min(h, ry2); y += 2) {{
            for (let x = Math.max(0, rx1); x < Math.min(w, rx2); x += 2) {{
              const idx = (y * w + x) * 4;
              lum += 0.299 * d[idx] + 0.587 * d[idx+1] + 0.114 * d[idx+2];
              cnt++;
            }}
          }}
          return cnt > 0 ? lum / cnt : 0;
        }}

        const foreheadLum = regionLuma(fx + fw*0.30, fy + fh*0.10, fx + fw*0.70, fy + fh*0.24);
        const eyeBandLum  = regionLuma(fx + fw*0.20, fy + fh*0.30, fx + fw*0.80, fy + fh*0.45);
        const cheekLum    = regionLuma(fx + fw*0.20, fy + fh*0.50, fx + fw*0.80, fy + fh*0.66);

        // সূক্ষ্ম চোখ-কপাল কন্ট্রাস্ট (3.0 থ্রেশহোল্ড, যাতে কম আলোতেও না কাঁপে কিন্তু সমতল দেয়াল বাতিল হয়)
        if ((foreheadLum - eyeBandLum) < 3.0 && (cheekLum - eyeBandLum) < 3.0) {{
          return null;
        }}

        return {{ x: fx, y: fy, w: fw, h: fh }};
      }}

      function sampleZoneRGB(imgData, w, x1, y1, x2, y2) {{
        const d = imgData.data;
        let r = 0, g = 0, b = 0, n = 0;
        for (let y = Math.max(0, y1); y < y2; y++) {{
          for (let x = Math.max(0, x1); x < x2; x++) {{
            const i = (y * w + x) * 4;
            r += d[i]; g += d[i+1]; b += d[i+2]; n++;
          }}
        }}
        return n > 0 ? [+(r/n).toFixed(2), +(g/n).toFixed(2), +(b/n).toFixed(2)] : null;
      }}

      function sendToPython(payloadStr) {{
        try {{
          const parentDoc = window.parent.document;
          const inputs = parentDoc.querySelectorAll('input[type="text"]');
          for (let inp of inputs) {{
            if (inp.getAttribute('aria-label') === 'SCAN_BRIDGE_INPUT') {{
              const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
              nativeInputValueSetter.call(inp, payloadStr);
              inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
              inp.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }}));
              return true;
            }}
          }}
        }} catch (e) {{}}
        return false;
      }}

      async function processLoop(now) {{
        if (!running) return;
        const w = cvs.width, h = cvs.height;
        const dt = Math.min((now - lastTick) / 1000.0, 0.25);
        lastTick = now;

        ctx.save();
        ctx.scale(-1, 1);
        ctx.drawImage(vid, -w, 0, w, h);
        ctx.restore();

        const frame = ctx.getImageData(0, 0, w, h);
        let rawFace = null;

        // ১. ব্রাউজারের বিল্ট-ইন Chrome FaceDetector AI ব্যবহারের চেষ্টা
        if (nativeDetector) {{
          try {{
            const detectedFaces = await nativeDetector.detect(cvs);
            if (detectedFaces && detectedFaces.length > 0) {{
              const b = detectedFaces[0].boundingBox;
              rawFace = {{ x: b.x, y: b.y, w: b.width, h: b.height }};
            }}
          }} catch (e) {{}}
        }}

        // ২. ব্যাকআপ হিসেবে আমাদের অপ্টিমাইজড ফেস ডিটেক্টর
        if (!rawFace) {{
          rawFace = detectHumanFaceFallback(frame, w, h);
        }}

        // অ্যান্টি-ফ্লিকার হোল্ড বাফার (মুখ লক থাকলে সামান্য নড়লেও ছেড়ে দেবে না)
        let activeFace = null;
        if (rawFace) {{
          missedFrames = 0;
          if (smoothFace) {{
            const a = 0.45;
            smoothFace = {{
              x: Math.round(a * rawFace.x + (1 - a) * smoothFace.x),
              y: Math.round(a * rawFace.y + (1 - a) * smoothFace.y),
              w: Math.round(a * rawFace.w + (1 - a) * smoothFace.w),
              h: Math.round(a * rawFace.h + (1 - a) * smoothFace.h)
            }};
          }} else {{
            smoothFace = rawFace;
          }}
          activeFace = smoothFace;
        }} else if (smoothFace && missedFrames < 12) {{
          missedFrames++;
          activeFace = smoothFace;
        }} else {{
          smoothFace = null;
          activeFace = null;
        }}

        if (activeFace) {{
          activeSec += dt;

          if (!snapshotB64 && activeSec >= 2.5) {{
            const snapCvs = document.createElement('canvas');
            snapCvs.width = 180;
            snapCvs.height = 200;
            const sCtx = snapCvs.getContext('2d');
            const sx = Math.max(0, activeFace.x - 15);
            const sy = Math.max(0, activeFace.y - 20);
            const sw = Math.min(w - sx, activeFace.w + 30);
            const sh = Math.min(h - sy, activeFace.h + 35);
            sCtx.drawImage(cvs, sx, sy, sw, sh, 0, 0, 180, 200);
            snapshotB64 = snapCvs.toDataURL("image/jpeg", 0.78);
          }}

          const z1 = [Math.floor(activeFace.x + activeFace.w*0.28), Math.floor(activeFace.y + activeFace.h*0.10), Math.floor(activeFace.x + activeFace.w*0.72), Math.floor(activeFace.y + activeFace.h*0.23)];
          const z2 = [Math.floor(activeFace.x + activeFace.w*0.16), Math.floor(activeFace.y + activeFace.h*0.50), Math.floor(activeFace.x + activeFace.w*0.36), Math.floor(activeFace.y + activeFace.h*0.66)];
          const z3 = [Math.floor(activeFace.x + activeFace.w*0.64), Math.floor(activeFace.y + activeFace.h*0.50), Math.floor(activeFace.x + activeFace.w*0.84), Math.floor(activeFace.y + activeFace.h*0.66)];

          if (activeSec - lastSampleTime >= 0.065) {{
            lastSampleTime = activeSec;
            const c1 = sampleZoneRGB(frame, w, ...z1);
            const c2 = sampleZoneRGB(frame, w, ...z2);
            const c3 = sampleZoneRGB(frame, w, ...z3);
            if (c1 && c2 && c3) {{
              signals.push([+((c1[0]+c2[0]+c3[0])/3).toFixed(2), +((c1[1]+c2[1]+c3[1])/3).toFixed(2), +((c1[2]+c2[2]+c3[2])/3).toFixed(2)]);
              times.push(+activeSec.toFixed(3));
            }}
          }}

          ctx.strokeStyle = "#00ff88";
          ctx.lineWidth = 2.5;
          [z1, z2, z3].forEach(z => ctx.strokeRect(z[0], z[1], z[2]-z[0], z[3]-z[1]));

          const rem = Math.max(0, Math.ceil(DURATION - activeSec));
          statusBar.style.color = "#06d6a0";
          statusBar.innerText = `✅ FACE LOCKED • Scanning: ${{rem}}s left (${{signals.length}} samples)`;
          progBar.style.width = `${{Math.min((activeSec / DURATION) * 100, 100)}}%`;
        }} else {{
          ctx.strokeStyle = "#ff4d6d";
          ctx.lineWidth = 3;
          ctx.strokeRect(w*0.28, h*0.16, w*0.44, h*0.68);
          statusBar.style.color = "#ff4d6d";
          statusBar.innerText = "⚠️ NO FACE DETECTED — Timer Paused (Align Face in Box)";
        }}

        if (activeSec >= DURATION && signals.length >= 80) {{
          running = false;
          if (streamObj) streamObj.getTracks().forEach(t => t.stop());
          statusBar.style.background = "#069668";
          statusBar.style.color = "#ffffff";
          statusBar.innerText = "🎉 SCAN COMPLETE! Generating Report with Photo...";
          progBar.style.background = "#00ff88";

          const payloadStr = JSON.stringify({{ id: Date.now().toString(), s: signals, t: times, p: snapshotB64, n: U_NAME, a: U_AGE, g: U_GENDER }});
          sendToPython(payloadStr);
          return;
        }}

        requestAnimationFrame(processLoop);
      }}
    </script>
    """
    components.html(html_code, height=465)

tab1, tab2, tab3, tab4 = st.tabs(T["tabs"])

with tab1:
    with st.expander(T["profile"], expanded=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        user_name = c1.text_input(T["name"], value="Azizul Hakim")
        user_age = c2.number_input(T["age"], 10, 100, 22)
        user_gender = c3.selectbox(T["gender"], ["Male", "Female", "Other"])

    scan_duration = st.selectbox(T["dur"], [20, 30, 45], index=1)
    st.info(T["cam_guide"])

    live_camera_scanner_widget(scan_duration, user_name, user_age, user_gender)

    st.markdown("<style>div[data-testid='stTextInput']:has(input[aria-label='SCAN_BRIDGE_INPUT']) {position:fixed; left:-9999px; opacity:0; height:0;}</style>", unsafe_allow_html=True)
    bridge_raw = st.text_input("SCAN_BRIDGE_INPUT", key="scan_bridge_box", label_visibility="collapsed")

    if bridge_raw:
        try:
            decoded = json.loads(bridge_raw)
            scan_sid = decoded.get("id", "")
            if scan_sid and scan_sid != st.session_state.processed_id:
                s_vals = decoded.get("s", [])
                t_vals = decoded.get("t", [])
                p_b64  = decoded.get("p", "")
                u_n = decoded.get("n", user_name)
                u_a = int(decoded.get("a", user_age))
                u_g = decoded.get("g", user_gender)

                photo_bytes = None
                if p_b64 and "," in p_b64:
                    try:
                        photo_bytes = base64.b64decode(p_b64.split(",")[1])
                    except Exception:
                        photo_bytes = None

                if len(s_vals) >= 80:
                    res_obj = compute_vitals_from_signals(s_vals, t_vals, photo_bytes, u_n, u_a, u_g)
                    if res_obj:
                        st.session_state.last_result = res_obj
                        st.session_state.scan_history.append(res_obj)
                        st.session_state.processed_id = scan_sid
        except Exception:
            pass

    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        st.divider()
        st.success(f"✅ Scan Complete! ({res['fs']:.1f} FPS | Signal Quality: {res['quality']}%)")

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
