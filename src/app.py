"""Bounded local webcam monitoring demo."""
import time
import streamlit as st
from src import config
from src.analytics import DrowsinessAnalytics

def main():
    st.set_page_config(page_title="DriveGuard", layout="wide")
    st.title("DriveGuard | Fatigue monitoring")
    st.warning("Experimental prototype. Use only while stationary; not a driving safety device.")
    threshold = st.sidebar.slider("Eye closure threshold", 0.10, 0.40, config.EAR_THRESHOLD, 0.01)
    duration = st.sidebar.slider("Session duration (seconds)", 5, 60, 15)
    if not st.button("Start bounded webcam session"):
        return
    try:
        import cv2
        from src.detector import FaceFeatureExtractor
    except (ImportError, AttributeError) as exc:
        st.error(f"Camera dependencies unavailable: {exc}")
        return
    analytics = DrowsinessAnalytics(ear_threshold=threshold)
    camera = cv2.VideoCapture(config.CAMERA_INDEX)
    preview = st.empty()
    metrics = st.empty()
    status = st.empty()
    try:
        if not camera.isOpened():
            st.error("Cannot open webcam. Check permissions and camera availability.")
            return
        with FaceFeatureExtractor() as detector:
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if not ok:
                    st.error("Camera frame unavailable; monitoring stopped.")
                    break
                annotated, ear, mar = detector.process_frame(frame)
                result = analytics.update(ear, mar)
                preview.image(annotated, channels="BGR")
                with metrics.container():
                    a, b, c = st.columns(3)
                    a.metric("EAR", "Unavailable" if ear is None else f"{ear:.3f}")
                    b.metric("MAR", "Unavailable" if mar is None else f"{mar:.3f}")
                    c.metric("Frame-based PERCLOS", f"{result.perclos:.1%}" if result.face_detected else "Unavailable")
                if not result.face_detected:
                    status.warning("Face unavailable — no current fatigue assessment.")
                elif result.state == config.STATE_CRITICAL_DROWSY:
                    status.error("Critical fatigue indicator detected.")
                elif result.state == config.STATE_MILD_FATIGUE:
                    status.warning("Possible fatigue indicator detected.")
                else:
                    status.info("No threshold reached; this does not establish alertness.")
                time.sleep(0.03)
    except Exception as exc:
        st.error(f"Monitoring interrupted: {exc}")
    finally:
        camera.release()
    st.caption("Session ended. Camera released.")

if __name__ == "__main__":
    main()
