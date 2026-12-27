import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from fpdf import FPDF
import matplotlib.pyplot as plt
import qrcode
from PIL import Image, ImageDraw, ImageFont
import io, time, os, random, threading, tempfile
from datetime import datetime

st.set_page_config(page_title="Hakim BioLabs | Bio-Scanner", page_icon="🧬", layout="centered")

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

st.markdown("<h1 style='text-align:center; color:#00d4ff;'>🧬 Hakim BioLabs — Vital Intelligence Suite</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#06d6a0; font-weight:bold;'>⚡ Engineered & Developed by Azizul Hakim</p>", unsafe_allow_html=True)

RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:google.com"]},
        {"urls": ["stun:stun.relay.metered.ca:80"]},
        {
            "urls": [
                "turn:global.relay.metered.ca:80",
                "turn:global.relay.metered.ca:80?transport=tcp",
                "turn:global.relay.metered.ca:443",
                "turns:global.relay.metered.ca:443?transport=tcp",
            ],
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ]
})

def safe_pdf_text(text):
    return str(text).replace("—", "-").replace("–", "-").encode("latin-1", "replace").decode("latin-1")

def bandpass_filter(signal, fs, lowcut=0.75, highcut=3.0, order=3):
    nyq = 0.5 * fs
    safe_high = min(highcut, nyq * 0.90)
    safe_low = min(lowcut, safe_high * 0.4)
    b, a = butter(order, [safe_low / nyq, safe_high / nyq], btype='band')
    return filtfilt(b, a, signal)

def extract_pos_signal(rgb_array):
    mean_rgb = np.mean(rgb_array, axis=0)
    norm_rgb = rgb_array / (mean_rgb + 1e-6)
    S1 = norm_rgb[:, 1] - norm_rgb[:, 2]
    S2 = norm_rgb[:, 1] + norm_rgb[:, 2] - 2 * norm_rgb[:, 0]
    alpha = np.std(S1) / (np.std(S2) + 1e-6)
    return S1 + alpha * S2

def analyze_wellness(bpm, rmssd, resp_rate, age):
    if rmssd > 55:
        stress_en, stress_bn, stress_score = "Low Stress (Optimal)", "রিল্যাক্সড 🟢", 92
        advice = "Strong parasympathetic recovery. Maintain your current hydration and sleep routine."
    elif rmssd > 28:
        stress_en, stress_bn, stress_score = "Moderate Stress (Normal)", "স্বাভাবিক 🟡", 72
        advice = "Mild physiological load. Try the AI Breathing Coach tab for 1 minute to boost HRV."
    else:
        stress_en, stress_bn, stress_score = "High Stress (Elevated)", "চাপে আছেন 🔴", 45
        advice = "Elevated stress detected. Use our 4-7-8 Breathing Coach immediately and rest your eyes."

    hr_score = 95 if 60 <= bpm <= 85 else (75 if 50 <= bpm <= 100 else 55)
    resp_score = 95 if 12 <= resp_rate <= 20 else 70
    energy_score = min(max(int((stress_score * 0.45) + (hr_score * 0.35) + (resp_score * 0.20)), 10), 100)
    return stress_en, stress_bn, energy_score, 220 - age, advice

def create_pulse_plot(hr_signal, fs):
    fig, ax = plt.subplots(figsize=(7.5, 1.9), dpi=150)
    samples = min(len(hr_signal), int(fs * 10))
    seg = hr_signal[-samples:]
    t = np.linspace(0, samples / fs, samples)
    ax.plot(t, seg, color='#d90429', linewidth=1.4)
    ax.set_facecolor('#fff5f5')
    ax.grid(True, color='#f8ad9d', linestyle='--', linewidth=0.5)
    ax.set_title("Hakim BioLabs - Optical rPPG Pulse Trace (Last 10s)", fontsize=9, fontweight='bold', color='#1d3557')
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
    pdf.cell(0, 6, "Contactless Optical Photoplethysmography (rPPG) Wellness Assessment", ln=True)
    pdf.set_text_color(0, 212, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(12, 25)
    pdf.cell(0, 6, "Engineered & Developed by Azizul Hakim", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_fill_color(242, 245, 250)
    pdf.rect(12, 43, 134, 28, 'F')
    pdf.rect(12, 43, 134, 28, 'D')
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_xy(15, 46)
    pdf.cell(72, 5, safe_pdf_text(f"Subject: {res['name']}"))
    pdf.cell(58, 5, safe_pdf_text(f"ID: {res['report_id']}"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(15, 53)
    pdf.cell(72, 5, safe_pdf_text(f"Age / Gender: {res['age']} Yrs / {res['gender']}"))
    pdf.cell(58, 5, safe_pdf_text(f"Quality: {res['quality']}%"), ln=True)
    pdf.set_xy(15, 60)
    pdf.cell(72, 5, "Method: Facial rPPG (POS)")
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
    pdf.cell(0, 7, "2. OPTICAL PULSE WAVEFORM TRACE", ln=True)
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
    pdf.multi_cell(186, 4, "DISCLAIMER: Experimental camera-based rPPG for wellness & educational purposes only. NOT a medical device.")
    return bytes(pdf.output())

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
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        clean_frame = img.copy()
        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        with self.lock:
            if self.start_time is None:
                self.start_time = time.time()
            elapsed = time.time() - self.start_time

            if elapsed >= self.scan_duration:
                cv2.putText(img, "SCAN COMPLETE! Click 'Generate Report' below.", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 136), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.2, 5)
            if len(faces) > 0:
                (fx, fy, fw, fh) = faces[0]
                if self.captured_photo_bytes is None and elapsed >= 3.0:
                    face_crop = clean_frame[max(fy-20, 0):min(fy+fh+20, h), max(fx-15, 0):min(fx+fw+15, w)]
                    _, enc = cv2.imencode('.jpg', face_crop)
                    self.captured_photo_bytes = enc.tobytes()

                boxes = [
                    (fx + int(fw*0.25), fy + int(fh*0.12), fx + int(fw*0.75), fy + int(fh*0.28)),
                    (fx + int(fw*0.15), fy + int(fh*0.50), fx + int(fw*0.35), fy + int(fh*0.68)),
                    (fx + int(fw*0.65), fy + int(fh*0.50), fx + int(fw*0.85), fy + int(fh*0.68))
                ]
                rois = []
                for (x1, y1, x2, y2) in boxes:
                    if x2 > x1 and y2 > y1:
                        rois.append(np.mean(rgb_frame[y1:y2, x1:x2], axis=(0, 1)))
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 127), 2)
                if rois:
                    self.rgb_signals.append(np.mean(rois, axis=0))
                    self.timestamps.append(elapsed)

            rem = max(0, int(self.scan_duration - elapsed))
            cv2.putText(img, f"Scanning: {rem}s left | Samples: {len(self.rgb_signals)}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 212, 255), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

tab1, tab2, tab3 = st.tabs(["📸 Vital Scanner", "🧘 AI Breathing Coach", "📊 Scan History"])

with tab1:
    with st.expander("👤 ইউজার প্রোফাইল", expanded=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        user_name = c1.text_input("পূর্ণ নাম:", value="Azizul Hakim")
        user_age = c2.number_input("বয়স:", 10, 100, 22)
        user_gender = c3.selectbox("লিঙ্গ:", ["Male", "Female", "Other"])

    scan_mode = st.radio(
        "স্ক্যানিং মাধ্যম বেছে নিন:",
        ["📱 Mobile / Direct Live Camera (WebRTC)", "💻 Laptop / Firewall-Safe Video Scan (100% Working)"],
        horizontal=True
    )

    if scan_mode == "📱 Mobile / Direct Live Camera (WebRTC)":
        scan_duration = st.selectbox("স্ক্যান সময় (সেকেন্ড):", [20, 30, 45], index=1)
        ctx = webrtc_streamer(
            key="hakim-biolabs-rppg",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=BioSignalProcessor,
            media_stream_constraints={"video": {"width": {"ideal": 480}, "height": {"ideal": 360}}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.scan_duration = scan_duration

        if st.button("📊 লাইভ স্ক্যান বিশ্লেষণ ও PDF তৈরি করুন", use_container_width=True):
            if ctx.video_processor:
                with ctx.video_processor.lock:
                    rgb_signals = list(ctx.video_processor.rgb_signals)
                    timestamps = list(ctx.video_processor.timestamps)
                    photo = ctx.video_processor.captured_photo_bytes

                if len(rgb_signals) > 50:
                    res_obj = compute_vitals_from_signals(rgb_signals, timestamps, photo, user_name, user_age, user_gender)
                    if res_obj:
                        st.session_state.last_result = res_obj
                        st.session_state.scan_history.append(res_obj)
                    else:
                        st.warning("সঠিক পালস পাওয়া যায়নি। ভালো আলোতে স্থির হয়ে আবার চেষ্টা করুন।")
                else:
                    st.warning(f"পর্যাপ্ত ডেটা পাওয়া যায়নি ({len(rgb_signals)} samples)। অন্তত ২০ সেকেন্ড স্ক্যান করুন।")

    else:
        st.info("💻 **ল্যাপটপ বা ফায়ারওয়াল নেটওয়ার্কের জন্য:** আপনার ল্যাপটপের **Camera অ্যাপ** (Windows Search -> Camera) বা ফোনের ক্যামেরা দিয়ে মুখের ওপর আলো রেখে **১৫-২৫ সেকেন্ডের একটি ভিডিও** রেকর্ড করে নিচে ড্র্যাগ-অ্যান্ড-ড্রপ করুন:")
        uploaded_vid = st.file_uploader("ফেস ভিডিও আপলোড করুন (.mp4, .mov, .avi)", type=["mp4", "mov", "avi", "mkv"])
        if uploaded_vid is not None:
            if st.button("🚀 ভিডিও বিশ্লেষণ করে মেডিকেল রিপোর্ট তৈরি করুন", use_container_width=True):
                with st.spinner("🧬 ভিডিও ফ্রেম থেকে বায়ো-সিগন্যাল বিশ্লেষণ চলছে..."):
                    tfile = tempfile.NamedTemporaryFile(delete=False)
                    tfile.write(uploaded_vid.read())
                    cap = cv2.VideoCapture(tfile.name)
                    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

                    rgb_signals, timestamps = [], []
                    photo = None
                    idx = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        h, w, _ = frame.shape
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        faces = face_cascade.detectMultiScale(gray, 1.2, 5)
                        if len(faces) > 0:
                            (fx, fy, fw, fh) = faces[0]
                            if photo is None and idx > int(fps_vid * 2):
                                crop = frame[max(fy-20,0):min(fy+fh+20,h), max(fx-15,0):min(fx+fw+15,w)]
                                _, enc = cv2.imencode('.jpg', crop)
                                photo = enc.tobytes()
                            boxes = [
                                (fx + int(fw*0.25), fy + int(fh*0.12), fx + int(fw*0.75), fy + int(fh*0.28)),
                                (fx + int(fw*0.15), fy + int(fh*0.50), fx + int(fw*0.35), fy + int(fh*0.68)),
                                (fx + int(fw*0.65), fy + int(fh*0.50), fx + int(fw*0.85), fy + int(fh*0.68))
                            ]
                            rois = [np.mean(rgb_frame[y1:y2, x1:x2], axis=(0, 1)) for (x1,y1,x2,y2) in boxes if x2>x1 and y2>y1]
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
                            st.warning("ভিডিওতে স্পষ্ট পালস সিগন্যাল পাওয়া যায়নি। মুখের ওপর ভালো আলো রেখে স্থির ভিডিও দিন।")
                    else:
                        st.warning("ভিডিওতে মুখ শনাক্ত করা যায়নি বা ভিডিওটি অনেক ছোট (অন্তত ১৫ সেকেন্ডের ভিডিও দিন)।")

    if st.session_state.last_result:
        res = st.session_state.last_result
        st.success(f"✅ স্ক্যান সম্পন্ন! ({res['fs']:.1f} FPS | Quality: {res['quality']}%)")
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
        dc1.download_button("📄 মেডিকেল PDF রিপোর্ট", generate_pdf_report(res), f"HakimBioLabs_{res['report_id']}.pdf", "application/pdf", use_container_width=True)
        dc2.download_button("🖼️ Social Share কার্ড (.png)", generate_social_card(res), f"HakimBioLabs_{res['report_id']}.png", "image/png", use_container_width=True)

with tab2:
    st.subheader("🧘 4-7-8 Guided Relaxation")
    if st.button("▶️ ১ মিনিটের ব্রিদিং সেশন শুরু করুন"):
        box, bar = st.empty(), st.progress(0)
        for c in range(1, 4):
            for s in range(1, 5):
                box.markdown(f"<h3 style='text-align:center; color:#00d4ff;'>Cycle {c}/3: 🌬️ শ্বাস নিন ({s}/4s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/4)*100)); time.sleep(1)
            for s in range(1, 8):
                box.markdown(f"<h3 style='text-align:center; color:#ffd166;'>Cycle {c}/3: ⏸️ ধরে রাখুন ({s}/7s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/7)*100)); time.sleep(1)
            for s in range(1, 9):
                box.markdown(f"<h3 style='text-align:center; color:#06d6a0;'>Cycle {c}/3: 😮‍💨 ধীরে ছাড়ুন ({s}/8s)</h3>", unsafe_allow_html=True)
                bar.progress(int((s/8)*100)); time.sleep(1)
        box.success("🎉 সেশন সম্পন্ন! এবার আবার স্ক্যান করে পার্থক্য দেখুন।")

with tab3:
    st.subheader("📊 সেশন স্ক্যান হিস্ট্রি")
    if not st.session_state.scan_history:
        st.info("এখনো কোনো স্ক্যান করা হয়নি।")
    else:
        st.table([{"Time": x["time_short"], "BPM": x["bpm"], "Resp": x["resp"], "HRV": int(x["rmssd"]), "Energy": x["energy"]} for x in st.session_state.scan_history])

st.divider()
st.caption("© 2026 Hakim BioLabs • Engineered & Developed by Azizul Hakim")
