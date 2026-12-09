"""Local webcam monitoring demo with continuous mode."""
import time
import streamlit as st
from src import config
from src.analytics import DrowsinessAnalytics
from src.calibration import calibrated_threshold
from src.alerts import AlertSender
from src.temporal import TimeClosure

def wellness_page(page):
    import os
    from datetime import date, timedelta
    if page == "Travel Readiness":
        st.header("Travel Readiness")
        st.caption("Self-reported sleep diary; not automatic sleep detection or clearance to drive.")
        if "sleep_diary" not in st.session_state:
            st.session_state.sleep_diary = {}
        with st.form("sleep_entry"):
            day = st.date_input("Sleep date", max_value=date.today())
            hours = st.number_input("Hours slept (total for this date)", 0.0, 24.0, 7.0, 0.5)
            rested = st.checkbox("I feel rested")
            if st.form_submit_button("Save sleep entry"):
                st.session_state.sleep_diary[day.isoformat()] = (hours, rested)
        diary = st.session_state.sleep_diary
        days = [(date.today()-timedelta(days=i)).isoformat() for i in range(7)]
        entries = [diary[d][0] for d in days if d in diary]
        a,b,c = st.columns(3)
        a.metric("Last 7 days logged", f"{len(entries)}/7")
        b.metric("Cumulative logged sleep", f"{sum(entries):.1f} h")
        c.metric("Average logged sleep", f"{sum(entries)/len(entries):.1f} h" if entries else "—")
        if diary:
            st.table([{"Date":d,"Hours":v[0],"Feels rested":v[1]} for d,v in sorted(diary.items(),reverse=True)])
        today = diary.get(date.today().isoformat())
        if today and (today[0] < 7 or not today[1]):
            st.warning("Reported short sleep or tiredness. Avoid driving while sleepy.")
        st.info("Adults generally need at least 7 hours of sleep. Sleep duration alone cannot establish fitness to drive. Entries are session-only.")
    elif page == "Emergency & Alerts":
        st.header("Emergency & Alerts")
        st.caption("Telegram recipients must first start your bot. Phone numbers alone cannot receive bot messages.")
        st.text_input("Bot token", type="password", key="bot_token")
        for i in range(5):
            st.text_input(f"Emergency contact {i+1} name", key=f"contact_name_{i}")
            st.text_input(f"Contact {i+1} Telegram chat ID", key=f"contact_chat_{i}")
        st.caption("Contact settings stay in this browser session; no credentials are written to disk.")
        if st.button("Save emergency settings"):
            st.session_state.saved_bot_token = st.session_state.get("bot_token", "")
            st.session_state.saved_chats = session_chats()
            st.success("Emergency settings saved for this session.")
        consent = st.checkbox("I consent to sending a test message to these recipients")
        if st.button("Send test notification", disabled=not consent):
            sender = AlertSender(token=st.session_state.bot_token or None, chats=session_chats())
            st.info("Test result: " + sender.send(consent=True, test=True))
    else:
        st.header("DriveGuard Assistant")
        st.caption("Built-in educational FAQ assistant, not a generative AI or medical diagnosis.")
        question = st.text_input("Ask about sleep, fatigue or DriveGuard")
        if question:
            q = question.lower()
            if any(w in q for w in ("hour","sleep","rest")):
                st.write("Most adults need at least 7 hours of sleep regularly. If you feel sleepy, avoid driving even if you slept enough.")
            elif any(w in q for w in ("ear","perclos","mar")):
                st.write("EAR estimates eye openness, MAR estimates mouth opening, and PERCLOS estimates the fraction of observed time or frames with closed eyes.")
            elif any(w in q for w in ("tired","fatigue","drows","drive","alert")):
                st.write("If you become sleepy while driving, pull over somewhere safe and rest. Do not rely on this prototype to keep you awake.")
            else:
                st.write("I can answer basic questions about sleep duration, fatigue, EAR, MAR and PERCLOS.")

def session_chats():
    return [st.session_state.get(f"contact_chat_{i}", "").strip() for i in range(5) if st.session_state.get(f"contact_chat_{i}", "").strip()]

def main():
    st.set_page_config(page_title="DriveGuard", layout="wide", initial_sidebar_state="expanded")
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
    page = st.sidebar.radio("Navigation", ["Live Monitoring", "Travel Readiness", "Emergency & Alerts", "DriveGuard Assistant"])
    if page != "Live Monitoring":
        wellness_page(page)
        return
    st.sidebar.header("Monitoring settings")
    st.warning("Experimental prototype. Use only while stationary; not a driving safety device.")
    threshold = st.sidebar.slider("Eye closure threshold", 0.10, 0.40, config.EAR_THRESHOLD, 0.01)
    continuous = st.sidebar.checkbox("Continuous monitoring", value=True)
    duration = st.sidebar.slider("Session duration (seconds)", 5, 60, 60, disabled=continuous)
    audio = st.sidebar.checkbox("Audible warnings", value=True)
    mild_seconds = st.sidebar.slider("Mild eye closure (seconds)", 0.5, 2.0, 0.8, 0.1)
    critical_seconds = st.sidebar.slider("Critical eye closure (seconds)", 2.0, 5.0, 2.0, 0.1)
    st.sidebar.caption("Green: ALERT · Amber: MILD FATIGUE · Red: CRITICAL DROWSINESS")
    calibrate = st.sidebar.checkbox("Calibrate using first 30 valid open-eye samples")
    consent = st.sidebar.checkbox("Opt in to configured Telegram notifications")
    location = None
    share_location = st.sidebar.checkbox("Include manually entered location in alerts", disabled=not consent)
    if consent and share_location:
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
    share_photo = st.sidebar.checkbox("Include driver snapshot in SOS", disabled=not consent)
    saved_token = st.session_state.get("saved_bot_token") or st.session_state.get("bot_token")
    saved_chats = st.session_state.get("saved_chats") or session_chats()
    settings = (saved_token, tuple(saved_chats))
    if "sender" not in st.session_state or st.session_state.get("sender_settings") != settings:
        st.session_state.sender_settings = settings
        st.session_state.sender = AlertSender(token=saved_token or None, chats=saved_chats or None)
    previous_outcome = st.session_state.sender.poll()
    if previous_outcome:
        st.info("Previous notification: " + previous_outcome)
    start = st.button("Start monitoring", type="primary")
    stop = st.button("Stop monitoring")
    if stop:
        start = False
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
        st.write("Configure your session, sit in front of the local camera and start monitoring. No video is saved locally; opted-in SOS snapshots may be sent to Telegram.")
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
    closed_since = None
    yawn_since = None
    previous_time = None
    previous_state = None
    last_render = 0.0
    alarm = st.empty()
    camera = None
    try:
        camera = cv2.VideoCapture(config.CAMERA_INDEX)
        if not camera.isOpened():
            st.error("Cannot open webcam. Check permissions and camera availability.")
            return
        with FaceFeatureExtractor() as detector:
            deadline = time.monotonic() + duration
            while continuous or time.monotonic() < deadline:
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
                        analytics = DrowsinessAnalytics(ear_threshold=min(threshold, calibrated_threshold(samples)))
                        calibrated = True
                    continue
                result = analytics.update(ear, mar)
                weighted, coverage = temporal.update(time.monotonic(), result.eyes_closed if result.face_detected else None)
                if time.monotonic() - last_render >= 0.2:
                    preview.image(annotated, channels="BGR")
                    last_render = time.monotonic()
                with metrics.container():
                    a, b = st.columns(2)
                    c, d = st.columns(2)
                    a.metric("EAR", "Unavailable" if ear is None else f"{ear:.3f}")
                    b.metric("MAR", "Unavailable" if mar is None else f"{mar:.3f}")
                    c.metric("Frame-based PERCLOS", f"{result.perclos:.1%}" if result.face_detected else "Unavailable")
                    d.metric("Time-weighted closure", f"{weighted:.1%}" if weighted is not None and coverage >= 2 and result.face_detected else "Insufficient data")
                    st.caption(f"Observed time in rolling window: {coverage:.1f} s | Yawns: {result.yawn_count} | Active EAR threshold: {analytics.ear_threshold:.3f}")
                now = time.monotonic()
                if previous_time is not None and now - previous_time > 0.5:
                    closed_since = yawn_since = None
                previous_time = now
                closed_since = (closed_since if closed_since is not None else now) if result.face_detected and result.eyes_closed else None
                yawn_since = (yawn_since if yawn_since is not None else now) if result.face_detected and result.yawning else None
                closed_for = now - closed_since if closed_since is not None else 0.0
                yawn_for = now - yawn_since if yawn_since is not None else 0.0
                state = config.STATE_ALERT
                if closed_for >= critical_seconds or (coverage >= 5 and weighted is not None and weighted >= 0.4):
                    state = config.STATE_CRITICAL_DROWSY
                elif closed_for >= mild_seconds or yawn_for >= 1.5 or (coverage >= 5 and weighted is not None and weighted >= 0.2):
                    state = config.STATE_MILD_FATIGUE
                if not result.face_detected:
                    state = None
                    status.warning("Face unavailable — no current fatigue assessment.")
                elif state == config.STATE_CRITICAL_DROWSY:
                    status.error("CRITICAL DROWSINESS — Critical fatigue indicator detected.")
                    snapshot = None
                    if consent and share_photo:
                        encoded_ok, jpeg = cv2.imencode(".jpg", frame)
                        if encoded_ok:
                            snapshot = jpeg.tobytes()
                    st.session_state.sender.submit(consent=consent, location=location, snapshot=snapshot)
                elif state == config.STATE_MILD_FATIGUE:
                    status.warning("MILD FATIGUE — Possible fatigue indicator detected.")
                else:
                    status.success("ALERT — No threshold reached; this does not establish alertness.")
                if state != previous_state:
                    alarm.empty()
                    if audio and state in (config.STATE_MILD_FATIGUE, config.STATE_CRITICAL_DROWSY):
                        import io, wave, math, struct, base64
                        buffer = io.BytesIO()
                        with wave.open(buffer, "wb") as wav:
                            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                            frequency = 880 if state == config.STATE_CRITICAL_DROWSY else 440
                            wav.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * frequency * i / 16000)) if i % 16000 < 8000 else 0) for i in range(16000)))
                        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                        loop = "loop" if state == config.STATE_CRITICAL_DROWSY else ""
                        alarm.markdown(f'<audio autoplay {loop} style="display:none" src="data:audio/wav;base64,{encoded}"></audio>', unsafe_allow_html=True)
                    previous_state = state
                outcome = st.session_state.sender.poll()
                if outcome:
                    st.toast("Notification: " + outcome)
                time.sleep(0.03)
    except Exception as exc:
        st.error(f"Monitoring interrupted: {exc}")
    finally:
        alarm.empty()
        if camera is not None:
            camera.release()
    if not calibrated:
        st.warning("Calibration incomplete; no fatigue assessment was performed.")
    st.caption("Session ended. Camera released.")

if __name__ == "__main__":
    main()
