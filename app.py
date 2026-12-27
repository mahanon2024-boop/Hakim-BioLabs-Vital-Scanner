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
import io
import time
import os
import random
import threading
from datetime import datetime

# পেজ কনফিগারেশন
st.set_page_config(page_title="Hakim BioLabs | Contactless Bio-Scanner", page_icon="🧬", layout="centered")

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

st.markdown("""
    <style>
    .main-header {text-align: center; color: #00d4ff; padding-bottom: 2px;}
    .sub-header {text-align: center; color: #a0aab5; font-size: 15px; margin-bottom: 5px;}
    .dev-badge {text-align: center; color: #06d6a0; font-size: 13px; font-weight: bold; margin-bottom: 20px;}
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🧬 Hakim BioLabs — Vital Intelligence Suite</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Contactless Optical rPPG Scanner • Clinical-Style Reporting • AI Stress Coach</p>", unsafe_allow_html=True)
st.markdown("<p class='dev-badge'>⚡ Engineered & Developed by Azizul Hakim</p>", unsafe_allow_html=True)

MODEL_PATH = "face_landmarker.task"

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:google.com"]}]}
)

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
        stress_en = "Low Stress (Optimal)"
        stress_bn = "রিল্যাক্সড 🟢"
        stress_score = 92
        advice = "Your autonomic nervous system shows strong parasympathetic recovery. Maintain your current hydration and sleep routine."
    elif rmssd > 28:
        stress_en = "Moderate Stress (Normal)"
        stress_bn = "স্বাভাবিক 🟡"
        stress_score = 72
        advice = "Mild physiological load detected. Try the AI Breathing Coach tab for 1 minute to boost heart rate variability."
    else:
        stress_en = "High Stress (Elevated)"
        stress_bn = "চাপে আছেন 🔴"
        stress_score = 45
        advice = "Elevated sympathetic nervous activity detected. Use our 4-7-8 Breathing Coach immediately and rest your eyes."

    hr_score = 95 if 60 <= bpm <= 85 else (75 if 50 <= bpm <= 100 else 55)
    resp_score = 95 if 12 <= resp_rate <= 20 else 70
    energy_score = min(max(int((stress_score * 0.45) + (hr_score * 0.35) + (resp_score * 0.20)), 10), 100)
    max_hr = 220 - age

    return stress_en, stress_bn, energy_score, max_hr, advice

def create_pulse_plot(hr_signal, fs):
    fig, ax = plt.subplots(figsize=(7.5, 1.9), dpi=150)
    samples_to_show = min(len(hr_signal), int(fs * 10))
    segment = hr_signal[-samples_to_show:]
    t = np.linspace(0, samples_to_show / fs, samples_to_show)
    
    ax.plot(t, segment, color='#d90429', linewidth=1.4)
    ax.set_facecolor('#fff5f5')
    ax.grid(True, which='both', color='#f8ad9d', linestyle='--', linewidth=0.5)
    ax.set_title("Hakim BioLabs - Optical Photoplethysmogram (rPPG) Trace (Last 10s)", fontsize=9, fontweight='bold', color='#1d3557')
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
    img = qr.make_image(fill_color="#0f2041", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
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
    pdf.cell(0, 9, safe_pdf_text("HAKIM BIOLABS - BIOMETRICS"), ln=True)
    
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(12, 18)
    pdf.cell(0, 6, safe_pdf_text("Contactless Optical Photoplethysmography (rPPG) Wellness & Autonomic Assessment"), ln=True)

    pdf.set_text_color(0, 212, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(12, 25)
    pdf.cell(0, 6, safe_pdf_text("Engineered & Developed by Azizul Hakim"), ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_fill_color(242, 245, 250)
    pdf.rect(12, 43, 134, 28, 'F')
    pdf.set_draw_color(200, 210, 225)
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
    pdf.cell(72, 5, safe_pdf_text("Method: Facial rPPG (POS)"))
    pdf.cell(58, 5, safe_pdf_text(f"Date: {res['date'].split(',')[0]}"), ln=True)

    if res.get("photo_bytes"):
        photo_buf = io.BytesIO(res["photo_bytes"])
        pdf.image(photo_buf, x=149, y=43, w=25, h=28)
        pdf.set_draw_color(15, 32, 65)
        pdf.rect(149, 43, 25, 28, 'D')

    qr_data = f"HakimBioLabs|ID:{res['report_id']}|Name:{res['name']}|HR:{res['bpm']}BPM|Energy:{res['energy']}/100|Date:{res['date']}"
    qr_buf = create_qr_code(qr_data)
    pdf.image(qr_buf, x=176, y=45, w=22, h=22)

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
    hr_status = "Normal" if 60 <= bpm <= 100 else ("Low" if bpm < 60 else "Elevated")
    resp_status = "Normal" if 12 <= resp_rate <= 20 else "Outside Range"
    hrv_status = "Healthy" if rmssd >= 28 else "Low (Fatigue)"
    energy_status = "Optimal" if energy_score >= 75 else ("Moderate" if energy_score >= 50 else "Low")

    rows = [
        ("Resting Heart Rate (HR)", f"{bpm} BPM", "60 - 100 BPM", hr_status),
        ("Respiration Rate (RR)", f"{resp_rate} breaths/min", "12 - 20 /min", resp_status),
        ("Heart Rate Variability (RMSSD)", f"{int(rmssd)} ms", "25 - 100 ms", hrv_status),
        ("Autonomic Stress Index", res['stress_en'].split(" (")[0], "Low - Moderate", res['stress_en'].split("(")[1].replace(")", "")),
        ("Wellness & Recovery Score", f"{energy_score} / 100", "70 - 100", energy_status),
        ("Est. Max Heart Rate (Age-Adj)", f"{res['max_hr']} BPM", "220 - Age", "Reference")
    ]

    pdf.set_text_color(20, 20, 20)
    for idx, (param, val, ref, stat) in enumerate(rows):
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 253)
        pdf.set_x(12)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(62, 7, safe_pdf_text(param), border=1, fill=fill)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(40, 7, safe_pdf_text(val), border=1, align="C", fill=fill)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(44, 7, safe_pdf_text(ref), border=1, align="C", fill=fill)
        pdf.cell(40, 7, safe_pdf_text(stat), border=1, align="C", fill=fill, ln=True)

    pdf.set_xy(12, 138)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 7, "2. OPTICAL PULSE WAVEFORM TRACE", ln=True)
    
    plot_buf = create_pulse_plot(res['hr_signal'], res['fs'])
    pdf.image(plot_buf, x=12, y=146, w=186, h=46)

    pdf.set_xy(12, 197)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 7, "3. AI WELLNESS & AUTONOMIC RECOVERY INSIGHTS", ln=True)

    pdf.set_fill_color(240, 248, 255)
    pdf.set_draw_color(100, 150, 220)
    pdf.rect(12, 205, 186, 22, 'FD')
    pdf.set_xy(15, 208)
    pdf.set_text_color(30, 30, 30)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(180, 5, safe_pdf_text(res['advice']))

    pdf.set_xy(12, 257)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(12, 255, 198, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(15, 32, 65)
    pdf.cell(0, 4, safe_pdf_text("Hakim BioLabs - Engineered & Developed by Azizul Hakim"), ln=True)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(186, 4, safe_pdf_text("DISCLAIMER: Generated via camera-based remote photoplethysmography (rPPG) for general wellness, fitness tracking, and educational purposes only. NOT a medical diagnosis or clinical device."))

    return bytes(pdf.output())

def generate_social_card(res):
    W, H = 800, 450
    img = Image.new("RGB", (W, H), color=(13, 19, 33))
    draw = ImageDraw.Draw(img)

    draw.rectangle([20, 20, W-20, H-20], outline=(0, 212, 255), width=3)
    draw.rectangle([40, 115, W-40, 345], fill=(24, 34, 56), outline=(50, 70, 110), width=2)

    font_lg = ImageFont.load_default(size=30)
    font_md = ImageFont.load_default(size=20)
    font_sm = ImageFont.load_default(size=15)
    font_xl = ImageFont.load_default(size=40)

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
    draw.text((65, 295), f"Respiration Rate: {res['resp']} breaths/min  |  Signal Quality: {res['quality']}%", fill=(180, 195, 215), font=font_sm)

    draw.text((45, 378), "Hakim BioLabs • Engineered & Developed by Azizul Hakim", fill=(0, 212, 255), font=font_sm)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()

def get_roi_rgb(rgb_frame, landmarks, indices, w, h, pad=10):
    xs = [int(landmarks[i].x * w) for i in indices]
    ys = [int(landmarks[i].y * h) for i in indices]
    x1, x2 = max(min(xs) - pad, 0), min(max(xs) + pad, w)
    y1, y2 = max(min(ys) - pad, 0), min(max(ys) + pad, h)
    if x2 > x1 and y2 > y1:
        roi = rgb_frame[y1:y2, x1:x2]
        return np.mean(roi, axis=(0, 1)), (x1, y1, x2, y2)
    return None, None

# --- হাইব্রিড ভিডিও প্রসেসর (MediaPipe + OpenCV অটো ফলব্যাক) ---
class BioSignalProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.rgb_signals = []
        self.timestamps = []
        self.start_time = None
        self.captured_photo_bytes = None
        self.scan_duration = 30
        self.use_mediapipe = False
        self.detector = None

        # প্রথমে MediaPipe লোড করার চেষ্টা করবে, সার্ভারে না চললে OpenCV ব্যবহার করবে
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            if os.path.exists(MODEL_PATH):
                base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1
                )
                self.detector = vision.FaceLandmarker.create_from_options(options)
                self.mp = mp
                self.use_mediapipe = True
        except Exception:
            self.use_mediapipe = False

        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        clean_frame = img.copy()
        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        with self.lock:
            if self.start_time is None:
                self.start_time = time.time()
            elapsed = time.time() - self.start_time

            if elapsed >= self.scan_duration:
                cv2.putText(img, "SCAN COMPLETE! Click 'Generate Report' below.", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

            face_detected = False

            if self.use_mediapipe and self.detector is not None:
                mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_frame)
                detection_result = self.detector.detect(mp_image)

                if detection_result.face_landmarks:
                    face_detected = True
                    landmarks = detection_result.face_landmarks[0]

                    if self.captured_photo_bytes is None and elapsed >= 3.5:
                        all_x = [int(lm.x * w) for lm in landmarks]
                        all_y = [int(lm.y * h) for lm in landmarks]
                        fx1, fx2 = max(min(all_x) - 35, 0), min(max(all_x) + 35, w)
                        fy1, fy2 = max(min(all_y) - 45, 0), min(max(all_y) + 35, h)
                        if fx2 > fx1 and fy2 > fy1:
                            face_crop = clean_frame[fy1:fy2, fx1:fx2]
                            _, img_encoded = cv2.imencode('.jpg', face_crop)
                            self.captured_photo_bytes = img_encoded.tobytes()

                    fh_rgb, fh_box = get_roi_rgb(rgb_frame, landmarks, [109, 338, 297, 67], w, h, pad=8)
                    lc_rgb, lc_box = get_roi_rgb(rgb_frame, landmarks, [118, 119, 100, 126], w, h, pad=6)
                    rc_rgb, rc_box = get_roi_rgb(rgb_frame, landmarks, [347, 348, 329, 355], w, h, pad=6)

                    valid_rgbs = [r for r in [fh_rgb, lc_rgb, rc_rgb] if r is not None]
                    if len(valid_rgbs) > 0:
                        self.rgb_signals.append(np.mean(valid_rgbs, axis=0))
                        self.timestamps.append(elapsed)
                        for box in [fh_box, lc_box, rc_box]:
                            if box:
                                cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 255, 127), 2)

            # OpenCV ফলব্যাক মোড (যদি সার্ভারে MediaPipe C++ লাইব্রেরি ব্লক থাকে)
            if not face_detected and not self.use_mediapipe:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.2, 5)
                if len(faces) > 0:
                    (fx, fy, fw, fh) = faces[0]
                    if self.captured_photo_bytes is None and elapsed >= 3.5:
                        face_crop = clean_frame[max(fy-20, 0):min(fy+fh+20, h), max(fx-15, 0):min(fx+fw+15, w)]
                        _, img_encoded = cv2.imencode('.jpg', face_crop)
                        self.captured_photo_bytes = img_encoded.tobytes()

                    # কপাল ও গালের জোন বের করা
                    fh_box = (fx + int(fw * 0.25), fy + int(fh * 0.12), fx + int(fw * 0.75), fy + int(fh * 0.28))
                    lc_box = (fx + int(fw * 0.15), fy + int(fh * 0.50), fx + int(fw * 0.35), fy + int(fh * 0.68))
                    rc_box = (fx + int(fw * 0.65), fy + int(fh * 0.50), fx + int(fw * 0.85), fy + int(fh * 0.68))

                    rois = []
                    for (x1, y1, x2, y2) in [fh_box, lc_box, rc_box]:
                        if x2 > x1 and y2 > y1:
                            rois.append(np.mean(rgb_frame[y1:y2, x1:x2], axis=(0, 1)))
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 127), 2)

                    if len(rois) > 0:
                        self.rgb_signals.append(np.mean(rois, axis=0))
                        self.timestamps.append(elapsed)

            rem = max(0, int(self.scan_duration - elapsed))
            cv2.putText(img, f"Scanning... {rem}s left | Samples: {len(self.rgb_signals)}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 212, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- ট্যাব নেভিগেশন ---
tab1, tab2, tab3 = st.tabs(["📸 Vital Scanner", "🧘 AI Breathing Coach", "📊 Scan History"])

# ==================== TAB 1: VITAL SCANNER ====================
with tab1:
    with st.expander("👤 ইউজার প্রোফাইল (PDF ও শেয়ার কার্ডে প্রিন্ট হবে)", expanded=True):
        u_col1, u_col2, u_col3 = st.columns([2, 1, 1])
        user_name = u_col1.text_input("পূর্ণ নাম (ইংরেজিতে):", value="Azizul Hakim")
        user_age = u_col2.number_input("বয়স:", min_value=10, max_value=100, value=22)
        user_gender = u_col3.selectbox("লিঙ্গ:", ["Male", "Female", "Other"])

    scan_duration = st.selectbox("স্ক্যান সময় (সেকেন্ড):", [20, 30, 45], index=1)
    st.info("👇 নিচের **START** বাটনে ক্লিক করে ক্যামেরা পারমিশন দিন এবং ৩০ সেকেন্ড স্থির হয়ে তাকান। স্ক্যান শেষ হলে **'📊 রেজাল্ট ও PDF রিপোর্ট তৈরি করুন'** বাটনে ক্লিক করুন।")

    ctx = webrtc_streamer(
        key="hakim-biolabs-rppg",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=BioSignalProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        ctx.video_processor.scan_duration = scan_duration

    if st.button("📊 রেজাল্ট বিশ্লেষণ ও PDF রিপোর্ট তৈরি করুন", use_container_width=True):
        if ctx.video_processor:
            with ctx.video_processor.lock:
                rgb_signals = list(ctx.video_processor.rgb_signals)
                timestamps = list(ctx.video_processor.timestamps)
                captured_photo_bytes = ctx.video_processor.captured_photo_bytes

            if len(rgb_signals) > 60:
                duration = timestamps[-1] - timestamps[0]
                fs = len(rgb_signals) / duration
                rgb_array = np.array(rgb_signals)

                uniform_times = np.linspace(timestamps[0], timestamps[-1], len(rgb_signals))
                r_interp = np.interp(uniform_times, timestamps, rgb_array[:, 0])
                g_interp = np.interp(uniform_times, timestamps, rgb_array[:, 1])
                b_interp = np.interp(uniform_times, timestamps, rgb_array[:, 2])
                uniform_rgb = np.column_stack((r_interp, g_interp, b_interp))

                pos_raw = extract_pos_signal(uniform_rgb)
                hr_signal = bandpass_filter(pos_raw, fs, lowcut=0.75, highcut=3.0)
                peaks, _ = find_peaks(hr_signal, distance=int(fs * 0.45))

                resp_signal = bandpass_filter(g_interp, fs, lowcut=0.15, highcut=0.5)
                resp_peaks, _ = find_peaks(resp_signal, distance=int(fs * 2.0))
                resp_rate = max(int((len(resp_peaks) / duration) * 60), 8)

                if len(peaks) > 3:
                    peak_times = uniform_times[peaks]
                    rr_intervals = np.diff(peak_times) * 1000
                    valid_rr = rr_intervals[(rr_intervals > 350) & (rr_intervals < 1500)]
                    
                    if len(valid_rr) > 2:
                        bpm = int(60000 / np.mean(valid_rr))
                        rmssd = np.sqrt(np.mean(np.diff(valid_rr) ** 2))
                    else:
                        bpm = int(60000 / np.mean(rr_intervals))
                        rmssd = 35.0

                    stress_en, stress_bn, energy_score, max_hr, advice = analyze_wellness(bpm, rmssd, resp_rate, user_age)
                    signal_quality = min(int((len(peaks) / (duration * (bpm / 60))) * 100), 99)

                    result_obj = {
                        "report_id": f"HB-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000, 9999)}",
                        "name": user_name if user_name else "Guest User",
                        "age": user_age,
                        "gender": user_gender,
                        "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                        "time_short": datetime.now().strftime("%I:%M:%S %p"),
                        "bpm": bpm,
                        "resp": resp_rate,
                        "rmssd": rmssd,
                        "stress_en": stress_en,
                        "stress_bn": stress_bn,
                        "energy": energy_score,
                        "max_hr": max_hr,
                        "quality": signal_quality,
                        "advice": advice,
                        "hr_signal": hr_signal,
                        "fs": fs,
                        "photo_bytes": captured_photo_bytes
                    }
                    st.session_state.last_result = result_obj
                    st.session_state.scan_history.append(result_obj)
                else:
                    st.warning("সঠিক পালস ওয়েভ শনাক্ত করা যায়নি। মুখের ওপর পর্যাপ্ত আলো রেখে আরও ১০ সেকেন্ড স্ক্যান করুন।")
            else:
                st.warning(f"পর্যাপ্ত ডেটা সংগ্রহ হয়নি ({len(rgb_signals)} samples)। অনুগ্রহ করে অন্তত ২০ সেকেন্ড ক্যামেরার সামনে স্থির থাকুন।")
        else:
            st.warning("প্রথমে ক্যামেরার **START** বাটনে ক্লিক করে স্ক্যান শুরু করুন!")

    if st.session_state.last_result:
        res = st.session_state.last_result
        st.success(f"✅ স্ক্যান সম্পন্ন! (Speed: {res['fs']:.1f} FPS | Signal Quality: {res['quality']}%)")

        top_c1, top_c2 = st.columns([1, 4])
        with top_c1:
            if res.get("photo_bytes"):
                st.image(res["photo_bytes"], caption="Subject ID", use_container_width=True)
        with top_c2:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("❤️ Heart Rate", f"{res['bpm']} BPM")
            c2.metric("🫁 Respiration", f"{res['resp']} /min")
            c3.metric("⚡ Energy Score", f"{res['energy']}/100")
            c4.metric("📊 HRV (RMSSD)", f"{int(res['rmssd'])} ms")
            st.info(f"🧠 **Stress Level:** {res['stress_bn']} | 💡 **AI পরামর্শ:** {res['advice']}")

        st.subheader("📈 রিয়েল-টাইম পালস ওয়েভফর্ম (POS Filtered Signal)")
        st.line_chart(res['hr_signal'])

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            pdf_bytes = generate_pdf_report(res)
            st.download_button(
                label="📄 মেডিকেল PDF রিপোর্ট (ছবি, গ্রাফ ও QR সহ)",
                data=pdf_bytes,
                file_name=f"HakimBioLabs_Report_{res['report_id']}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        with d_col2:
            png_bytes = generate_social_card(res)
            st.download_button(
                label="🖼️ Social Share কার্ড ডাউনলোড (.png)",
                data=png_bytes,
                file_name=f"HakimBioLabs_ScoreCard_{res['report_id']}.png",
                mime="image/png",
                use_container_width=True
            )

# ==================== TAB 2: AI BREATHING COACH ====================
with tab2:
    st.subheader("🧘 4-7-8 Guided Relaxation & HRV Booster")
    st.write("মানসিক চাপ বা হার্ট রেট কমাতে এই ১ মিনিটের বৈজ্ঞানিক ব্রিদিং এক্সারসাইজটি অনুসরণ করুন এবং এরপর আবার স্ক্যান করে পার্থক্য দেখুন!")

    if st.button("▶️ ১ মিনিটের ব্রিদিং সেশন শুরু করুন"):
        breath_box = st.empty()
        breath_bar = st.progress(0)
        
        cycles = 3
        for cycle in range(1, cycles + 1):
            for s in range(1, 5):
                breath_box.markdown(f"<h2 style='text-align:center; color:#00d4ff;'>Cycle {cycle}/{cycles}: 🌬️ নাক দিয়ে ধীরে শ্বাস নিন ({s}/4s)</h2>", unsafe_allow_html=True)
                breath_bar.progress(int((s / 4) * 100))
                time.sleep(1)
            for s in range(1, 8):
                breath_box.markdown(f"<h2 style='text-align:center; color:#ffd166;'>Cycle {cycle}/{cycles}: ⏸️ শ্বাস ধরে রাখুন ({s}/7s)</h2>", unsafe_allow_html=True)
                breath_bar.progress(int((s / 7) * 100))
                time.sleep(1)
            for s in range(1, 9):
                breath_box.markdown(f"<h2 style='text-align:center; color:#06d6a0;'>Cycle {cycle}/{cycles}: 😮‍💨 মুখ দিয়ে ধীরে শ্বাস ছাড়ুন ({s}/8s)</h2>", unsafe_allow_html=True)
                breath_bar.progress(int((s / 8) * 100))
                time.sleep(1)

        breath_box.success("🎉 দারুণ! আপনার সেশন সম্পন্ন হয়েছে। এবার 'Vital Scanner' ট্যাবে গিয়ে আবার স্ক্যান করে আপনার নতুন HRV ও Stress Score চেক করুন!")

# ==================== TAB 3: SCAN HISTORY ====================
with tab3:
    st.subheader("📊 আপনার সেশন স্ক্যান হিস্ট্রি (Before vs After)")
    if len(st.session_state.scan_history) == 0:
        st.info("এখনো কোনো স্ক্যান করা হয়নি। প্রথম ট্যাবে গিয়ে স্ক্যান শুরু করুন!")
    else:
        history_data = [
            {
                "Time": item["time_short"],
                "Heart Rate (BPM)": item["bpm"],
                "Respiration (/min)": item["resp"],
                "HRV (ms)": int(item["rmssd"]),
                "Energy Score": item["energy"],
                "Stress": item["stress_en"].split(" (")[0]
            }
            for item in st.session_state.scan_history
        ]
        st.table(history_data)

        if len(history_data) > 1:
            st.subheader("📈 প্রোগ্রেস ট্রেন্ড (Heart Rate & Energy Score)")
            chart_dict = {
                "Heart Rate (BPM)": [x["Heart Rate (BPM)"] for x in history_data],
                "Energy Score": [x["Energy Score"] for x in history_data]
            }
            st.line_chart(chart_dict)

st.divider()
st.caption("© 2026 Hakim BioLabs • Engineered & Developed by Azizul Hakim | ⚠️ সতর্কতা: এটি শুধুমাত্র ওয়েলনেস ও শিক্ষামূলক প্রজেক্টের জন্য, কোনো মেডিকেল ডায়াগনোসিসের বিকল্প নয়।")
