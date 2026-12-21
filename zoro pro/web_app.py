
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av
import mediapipe as mp

# -------------------------------
# PAGE SETTINGS
# -------------------------------
st.set_page_config(
    page_title="ZORO PRO | AI Hand Sign Recognition",
    page_icon="✋",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "models" / "hand_sign_model.pkl"

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

try:
    model = load_model()
except Exception:
    st.error("AI model not found. Check models/hand_sign_model.pkl")
    st.stop()

# -------------------------------
# WEBSITE DESIGN
# -------------------------------
st.markdown("""
<style>
.stApp {
    background: #10121c;
    color: white;
}
.hero {
    text-align: center;
    padding: 35px 10px;
}
.hero h1 {
    font-size: 52px;
    color: #a78bfa;
    font-weight: 800;
}
.hero p {
    font-size: 18px;
    color: #cbd5e1;
}
.stButton button {
    background: #7655d9;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px 30px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>✋ ZORO PRO</h1>
    <h2>AI HAND SIGN RECOGNITION</h2>
    <p>Recognize hand gestures using Artificial Intelligence</p>
</div>
""", unsafe_allow_html=True)

st.divider()

st.markdown("### 🚀 Start your recognition experience")
st.write("Click the camera start button below and allow camera access.")

# -------------------------------
# HAND RECOGNITION
# -------------------------------
class HandSignProcessor(VideoProcessorBase):

    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.prediction = "Show your hand"

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            mp.solutions.drawing_utils.draw_landmarks(
                image,
                hand,
                mp.solutions.hands.HAND_CONNECTIONS
            )

            xs = [int(p.x * image.shape[1]) for p in hand.landmark]
            ys = [int(p.y * image.shape[0]) for p in hand.landmark]

            wrist_x, wrist_y = xs[0], ys[0]
            scale = max(
                max(xs) - min(xs),
                max(ys) - min(ys),
                1
            )

            nx = [(x - wrist_x) / scale for x in xs]
            ny = [(y - wrist_y) / scale for y in ys]

            features = pd.DataFrame(
                [nx + ny],
                columns=model.feature_names_in_
            )

            self.prediction = model.predict(features)[0]

            cv2.rectangle(
                image, (0, 0), (image.shape[1], 65),
                (25, 15, 35), -1
            )

            cv2.putText(
                image,
                "Recognized Sign: " + str(self.prediction),
                (15, 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 180),
                2
            )

        else:
            self.prediction = "Show your hand"

        return av.VideoFrame.from_ndarray(
            image, format="bgr24"
        )

# -------------------------------
# CAMERA INTERFACE
# -------------------------------
webrtc_streamer(
    key="zoro-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=HandSignProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.divider()

# -------------------------------
# SUPPORTED SIGNS
# -------------------------------
st.markdown("### ✋ Supported Hand Signs")

letters = ["A", "B", "C", "D", "E", "F", "I", "L", "V", "Y"]

cols = st.columns(5)

for index, letter in enumerate(letters):
    with cols[index % 5]:
        st.markdown(
            f"""
            <div style="
                background:#28243a;
                padding:20px;
                margin:5px;
                border-radius:12px;
                text-align:center;
                font-size:25px;
                font-weight:bold;
                color:#c4b5fd;">
                {letter}
            </div>
            """,
            unsafe_allow_html=True
        )

st.divider()

st.markdown("""
<div style="text-align:center; color:#94a3b8;">
    <h3>ZORO PRO</h3>
    AI-Based Hand Sign Recognition System<br>
    Built with Python · OpenCV · MediaPipe · Machine Learning
</div>
""", unsafe_allow_html=True)
