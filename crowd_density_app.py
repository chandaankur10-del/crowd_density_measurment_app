import tempfile
import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import torch
import os
from pathlib import Path
import shutil


# Set up Page configuration
st.set_page_config(page_title="Crowd Density Estimator", page_icon="👥", layout="centered")

st.title("👥 AI Crowd Density Estimator")
st.write("Upload a crowd video, and this application will count people and compute crowd density in real-time using YOLO!")

# Sidebar options
st.sidebar.header("Configuration")
physical_area = st.sidebar.slider("Estimated Physical Area (sq. meters)", min_value=1.0, max_value=500.0, value=25.0, step=1.0)
confidence_threshold = st.sidebar.slider("YOLO Confidence Threshold", min_value=0.1, max_value=1.0, value=0.25, step=0.05)
max_frames = st.sidebar.number_input("Max Frames to Process (for demo speed)", min_value=10, max_value=1000, value=150, step=10)

# System Environment & ffmpeg Verification Diagnostic
st.sidebar.subheader("🛠️ System Diagnostics")
ffmpeg_path = shutil.which("ffmpeg")
if ffmpeg_path:
    st.sidebar.success(f"✅ ffmpeg found!")
    st.sidebar.text(f"Path: {ffmpeg_path}")
    try:
        ffmpeg_version = subprocess.check_output([ffmpeg_path, "-version"], stderr=subprocess.STDOUT).decode().split("\n")[0]
        st.sidebar.text_area("Version Info:", value=ffmpeg_version, height=70, disabled=True)
    except Exception as e:
        st.sidebar.warning(f"Could not fetch version: {e}")
else:
    st.sidebar.error("❌ ffmpeg NOT detected!")
    st.sidebar.info("Make sure 'packages.txt' containing 'ffmpeg' is uploaded or install ffmpeg on your hosting system.")

# Sidebar options
st.sidebar.header("Configuration")
physical_area = st.sidebar.slider("Estimated Physical Area (sq. meters)", min_value=1.0, max_value=500.0, value=25.0, step=1.0)
confidence_threshold = st.sidebar.slider("YOLO Confidence Threshold", min_value=0.1, max_value=1.0, value=0.25, step=0.05)
max_frames = st.sidebar.number_input("Max Frames to Process (for demo speed)", min_value=10, max_value=1000, value=150, step=10)


# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO('yolo11n.pt')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading YOLO model: {e}")

uploaded_file = st.file_uploader("Choose a video file (MP4 format preferred)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded file to a temporary location
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    tfile.close()

    st.video(tfile.name)

    if st.button("🚀 Process Video"):
        cap = cv2.VideoCapture(tfile.name)

        if not cap.isOpened():
            st.error("Error: Could not open video file.")
        else:
            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            # Setup output temporary file path
            temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            # Using avc1 (H.264) codec if supported natively by OpenCV, else fallback to mp4v
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))
            if not out.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

            progress_bar = st.progress(0)
            status_text = st.empty()

            frame_count = 0
            total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames)

            while cap.isOpened() and frame_count < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                # Run detection
                results = model(frame, conf=confidence_threshold, verbose=False)

                person_count = 0
                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        if cls == 0:  # Class 'person'
                            person_count += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Calculate Density
                density = person_count / physical_area

                # Annotation overlay
                cv2.putText(frame, f"Count: {person_count}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Density: {density:.3f} p/m2", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                out.write(frame)
                frame_count += 1

                # Update progress
                progress_bar.progress(frame_count / total_frames)
                status_text.text(f"Processing frame {frame_count}/{total_frames}... (Current Count: {person_count})")

            cap.release()
            out.release()
            status_text.text("Processing complete! Finalizing output video stream...")

            # Initialize variables to avoid NameError
            h264_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            ffmpeg_available = shutil.which("ffmpeg") is not None
            video_to_display = temp_output

            if ffmpeg_available:
                # Standard H.264 profile encoding with Web Playback compatibility
                ffmpeg_cmd = f"ffmpeg -y -i {temp_output} -vcodec libx264 -pix_fmt yuv420p -profile:v high -level:v 4.0 -an {h264_output}"
                try:
                    subprocess.run(ffmpeg_cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                    if os.path.exists(h264_output) and os.path.getsize(h264_output) > 0:
                        video_to_display = h264_output
                except Exception:
                    pass
            else:
                st.warning("⚠️ ffmpeg was not detected. Direct browser video playback might fail on some platforms.")

            st.success("🎉 Video successfully processed!")

            # Direct safe file reading for streaming with explicit mime configuration
            try:
                with open(video_to_display, 'rb') as f:
                    video_bytes = f.read()
                st.video(video_bytes, format="video/mp4")
            except Exception as display_error:
                st.error(f"Failed to play video directly: {display_error}")

            # Clean up files safely
            for path in [tfile.name, temp_output, h264_output]:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass
