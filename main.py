import os
import time
from typing import Dict, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from ultralytics import YOLO


st.set_page_config(page_title="YOLO - Upload & Realtime Camera", layout="wide")
st.title("YOLO Deteksi: Upload Gambar + Realtime Camera (OpenCV)")

# ---------------- Sidebar ----------------
st.sidebar.header("Model")
weights_path = st.sidebar.text_input("Path model (.pt)", value="best.pt")

st.sidebar.header("Inference")
conf = st.sidebar.slider("Confidence", 0.05, 0.95, 0.35, 0.01)
iou = st.sidebar.slider("IoU", 0.05, 0.95, 0.45, 0.01)
imgsz = st.sidebar.selectbox("Image size (imgsz)", [320, 416, 512, 640, 800], index=3)

st.sidebar.header("Output")
show_counts = st.sidebar.checkbox("Tampilkan jumlah per kelas", value=True)
show_fps = st.sidebar.checkbox("Tampilkan FPS", value=True)

# Camera controls
st.sidebar.header("Camera")
cam_index = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
mirror = st.sidebar.checkbox("Mirror (flip kiri-kanan)", value=True)
frame_skip = st.sidebar.slider("Deteksi tiap N frame (hemat CPU)", 1, 10, 1)
target_width = st.sidebar.selectbox("Resolusi lebar (opsional)", [0, 640, 800, 1280], index=1)
target_height = st.sidebar.selectbox("Resolusi tinggi (opsional)", [0, 480, 600, 720], index=1)

# ---------------- Load model ----------------
@st.cache_resource
def load_model(path: str) -> YOLO:
    # Kalau file lokal custom -> harus ada
    if path.endswith(".pt") and (not os.path.exists(path)):
        # Kalau nama pretrained (mis yolov8n.pt / yolov12s.pt) biasanya auto-download
        if path.lower().startswith(("yolo", "yolov")):
            return YOLO(path)
        raise FileNotFoundError(f"Model tidak ditemukan: {path}")
    return YOLO(path)

try:
    model = load_model(weights_path)
except Exception as e:
    st.error(f"Gagal load model: {e}")
    st.stop()


def predict_bgr(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Run YOLO and return annotated BGR + counts per class."""
    results = model.predict(
        source=img_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    r0 = results[0]
    annotated_bgr = r0.plot()

    counts: Dict[str, int] = {}
    if getattr(r0, "boxes", None) is not None and len(r0.boxes) > 0:
        cls_ids = r0.boxes.cls
        if cls_ids is not None:
            cls_ids = cls_ids.cpu().numpy().astype(int).tolist()
            names = getattr(r0, "names", {})
            for cid in cls_ids:
                cname = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
                counts[cname] = counts.get(cname, 0) + 1

    return annotated_bgr, counts


def overlay_counts(img_bgr: np.ndarray, counts: Dict[str, int]) -> None:
    if not counts:
        return
    x, y = 10, 30
    for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        cv2.putText(img_bgr, f"{k}: {v}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        y += 28


def overlay_fps(img_bgr: np.ndarray, fps: float) -> None:
    cv2.putText(img_bgr, f"FPS: {fps:.1f}", (10, img_bgr.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)


# ---------------- App Modes ----------------
tab_upload, tab_cam = st.tabs(["📷 Upload Gambar", "🎥 Realtime Camera"])

# ===== Upload Tab =====
with tab_upload:
    uploaded = st.file_uploader("Upload gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload gambar untuk dideteksi.")
    else:
        img_pil = Image.open(uploaded).convert("RGB")
        img_rgb = np.array(img_pil)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Gambar Asli")
            st.image(img_rgb, use_container_width=True)

        if st.button("🔎 Jalankan Deteksi (Upload)", type="primary"):
            with st.spinner("Mendeteksi..."):
                annotated_bgr, counts = predict_bgr(img_bgr)
                if show_counts:
                    overlay_counts(annotated_bgr, counts)

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            with col2:
                st.subheader("Hasil Deteksi")
                st.image(annotated_rgb, use_container_width=True)

                if counts:
                    st.markdown("**Ringkasan:**")
                    for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                        st.write(f"- {k}: {v}")
                else:
                    st.warning("Tidak ada objek terdeteksi. Coba turunkan confidence.")

                ok, buf = cv2.imencode(".png", annotated_bgr)
                if ok:
                    st.download_button(
                        "⬇️ Download hasil (PNG)",
                        data=buf.tobytes(),
                        file_name="hasil_deteksi.png",
                        mime="image/png",
                    )

# ===== Camera Tab (OpenCV) =====
with tab_cam:
    st.write("Realtime kamera via OpenCV (stabil, tanpa WebRTC).")

    # session_state flag untuk start/stop
    if "cam_running" not in st.session_state:
        st.session_state.cam_running = False

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("▶️ Start Camera", type="primary"):
            st.session_state.cam_running = True
            st.rerun()

    with c2:
        if st.button("⏹️ Stop Camera"):
            st.session_state.cam_running = False
            st.rerun()

    frame_box = st.empty()
    info_box = st.empty()

    if st.session_state.cam_running:
        cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error("Kamera tidak bisa dibuka. Coba ganti camera index (0/1/2) atau tutup aplikasi lain yang pakai kamera.")
            st.session_state.cam_running = False
            st.stop()

        # set resolusi opsional
        if target_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(target_width))
        if target_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(target_height))

        frame_i = 0
        last_time = time.time()
        last_annotated_rgb = None  # supaya kalau frame_skip>1, tetap tampil frame terakhir yg terdeteksi
        last_counts: Dict[str, int] = {}

        try:
            while st.session_state.cam_running:
                ret, frame = cap.read()
                if not ret:
                    info_box.error("Gagal membaca frame dari kamera.")
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)

                frame_i += 1

                # Deteksi tiap N frame
                if frame_i % int(frame_skip) == 0:
                    annotated_bgr, counts = predict_bgr(frame)
                    if show_counts:
                        overlay_counts(annotated_bgr, counts)

                    # FPS
                    now = time.time()
                    fps = 1.0 / max(now - last_time, 1e-6)
                    last_time = now
                    if show_fps:
                        overlay_fps(annotated_bgr, fps)

                    last_annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    last_counts = counts

                # Tampilkan frame terakhir (hasil deteksi) agar tidak flicker
                if last_annotated_rgb is not None:
                    frame_box.image(last_annotated_rgb, channels="RGB", use_container_width=True)
                else:
                    frame_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                # info ringkas
                if show_counts:
                    if last_counts:
                        info_box.markdown(
                            "**Ringkasan deteksi:**\n" +
                            "\n".join([f"- {k}: {v}" for k, v in sorted(last_counts.items(), key=lambda kv: (-kv[1], kv[0]))])
                        )
                    else:
                        info_box.info("Belum ada deteksi / kosong (coba turunkan confidence).")

                # kecilin beban CPU + kasih kesempatan Streamlit update UI
                time.sleep(0.01)

        finally:
            cap.release()
            st.session_state.cam_running = False
            # jangan st.rerun() di finally, biar nggak loop tanpa henti
