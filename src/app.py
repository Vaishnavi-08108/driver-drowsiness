"""Bounded local webcam monitoring demo."""
import time
import streamlit as st
from src import config
from src.analytics import DrowsinessAnalytics
from src.calibration import calibrated_threshold
from src.alerts import AlertSender
from src.temporal import TimeClosure

def main():
    st.set_page_config(page_title="DriveGuard", layout="wide")
    st.markdown("""
    <style>
    .block-container {max-width: 1320px; padding-top: 2.5rem;}
    [data-testid="stMetric"] {background: #ffffff; border: 1px solid #dce7e9; border-radius: 14px; padding: 16px; box-shadow: 0 3px 12px #173b4610;}
    [data-testid="stMetricLabel"] {color: #496471;}
    [data-testid="stSidebar"] {border-right: 1px solid #dce7e9;}
    .dg-camera {min-height: 240px; display: flex; flex-direction: column; align-items: center; justify-content: center; background: linear-gradient(145deg,#152c38,#244c58); border-radius: 18px; color: #e0f2f1; text-align: center; padding: 24px;}
    .dg-camera small {color: #b7d5da;}
    .dg-kicker {font-size: .75rem; letter-spacing: .15em; font-weight: 700; color: #176b87;}
    </style>
    <div class="dg-kicker">DRIVER WELLNESS / MONITORING LAB</div>
    """, unsafe_allow_html=True)
    st.title("DriveGuard")
    st.caption("Computer vision • Fatigue indicators • Experimental notifications")
    st.sidebar.header("Monitoring settings")
    st.warning("Experimental prototype. Use only while stationary; not a driving safety device.")
    threshold = st.sidebar.slider("Eye closure threshold", 0.10, 0.40, config.EAR_THRESHOLD, 0.01)
    duration = st.sidebar.slider("Session duration (seconds)", 5, 60, 15)
    calibrate = st.sidebar.checkbox("Calibrate using first 30 valid open-eye samples")
    consent = st.sidebar.checkbox("Opt in to configured Telegram notifications")
    location = None
    if consent and st.sidebar.checkbox("Include manually entered location in alerts"):
        st.sidebar.caption("Coordinates are shared with configured recipients; not live GPS.")
        raw = st.sidebar.text_input("Latitude, longitude")
        try:
            lat, lon = map(float, raw.split(","))
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError()
            location = (lat, lon)
        except ValueError:
            st.sidebar.warning("Enter valid coordinates before starting.")
            return
    if "sender" not in st.session_state:
        st.session_state.sender = AlertSender()
    previous_outcome = st.session_state.sender.poll()
    if previous_outcome:
        st.info("Previous notification: " + previous_outcome)
    start = st.button("Start monitoring", type="primary")
    video_col, telemetry_col = st.columns([3, 2])
    with video_col:
        st.subheader("Live camera")
        preview = st.empty()
    with telemetry_col:
        st.subheader("Session telemetry")
        status = st.empty()
        metrics = st.empty()
    performance = st.empty()
    if not start:
        preview.markdown('<div class="dg-camera"><strong>Camera offline</strong><small>Start a session to enable local video</small></div>', unsafe_allow_html=True)
        status.info("Standby · No assessment")
        with metrics.container():
            a, b = st.columns(2)
            c, d = st.columns(2)
            a.metric("EAR", "—")
            b.metric("MAR", "—")
            c.metric("Frame-based PERCLOS", "—")
            d.metric("Time-weighted closure", "—")
        st.subheader("Ready to monitor")
        st.write("Configure your session, sit in front of the local camera and start monitoring. No video is saved by this application.")
        return
    try:
        import cv2
        from src.detector import FaceFeatureExtractor
    except (ImportError, AttributeError) as exc:
        st.error(f"Camera dependencies unavailable: {exc}")
        return
    analytics = DrowsinessAnalytics(ear_threshold=threshold)
    temporal = TimeClosure()
    samples = []
    processed = 0
    started = time.monotonic()
    calibrated = not calibrate
    camera = None
    try:
        camera = cv2.VideoCapture(config.CAMERA_INDEX)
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
                frame_started = time.monotonic()
                annotated, ear, mar = detector.process_frame(frame)
                latency = (time.monotonic() - frame_started) * 1000
                processed += 1
                performance.caption(f'Frames: {processed} | Session FPS: {processed / max(time.monotonic() - started, 0.001):.1f} | Latest extraction: {latency:.1f} ms')
                if not calibrated:
                    preview.image(annotated, channels="BGR")
                    status.info("Calibration: keep eyes naturally open while stationary.")
                    if ear is not None and 0.1 <= ear <= 0.6:
                        samples.append(ear)
                    if len(samples) >= 30:
                        analytics = DrowsinessAnalytics(ear_threshold=calibrated_threshold(samples))
                        calibrated = True
                    continue
                result = analytics.update(ear, mar)
                weighted, coverage = temporal.update(time.monotonic(), result.eyes_closed if result.face_detected else None)
                preview.image(annotated, channels="BGR")
                with metrics.container():
                    a, b = st.columns(2)
                    c, d = st.columns(2)
                    a.metric("EAR", "Unavailable" if ear is None else f"{ear:.3f}")
                    b.metric("MAR", "Unavailable" if mar is None else f"{mar:.3f}")
                    c.metric("Frame-based PERCLOS", f"{result.perclos:.1%}" if result.face_detected else "Unavailable")
                    d.metric("Time-weighted closure", f"{weighted:.1%}" if weighted is not None and coverage >= 2 and result.face_detected else "Insufficient data")
                    st.caption(f"Observed time in rolling window: {coverage:.1f} s | Yawns: {result.yawn_count} | Active EAR threshold: {analytics.ear_threshold:.3f}")
                if not result.face_detected:
                    status.warning("Face unavailable — no current fatigue assessment.")
                elif result.state == config.STATE_CRITICAL_DROWSY:
                    status.error("Critical fatigue indicator detected.")
                    st.session_state.sender.submit(consent=consent, location=location)
                elif result.state == config.STATE_MILD_FATIGUE:
                    status.warning("Possible fatigue indicator detected.")
                else:
                    status.info("No threshold reached; this does not establish alertness.")
                outcome = st.session_state.sender.poll()
                if outcome:
                    st.toast("Notification: " + outcome)
                time.sleep(0.03)
    except Exception as exc:
        st.error(f"Monitoring interrupted: {exc}")
    finally:
        if camera is not None:
            camera.release()
    if not calibrated:
        st.warning("Calibration incomplete; no fatigue assessment was performed.")
    st.caption("Session ended. Camera released.")

if __name__ == "__main__":
    main()
