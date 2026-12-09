"""Local webcam monitoring demo with continuous mode."""
import time
import streamlit as st
from src import config
from src.analytics import DrowsinessAnalytics
from src.calibration import calibrated_threshold
from src.alerts import AlertSender
from src.temporal import TimeClosure

def load_local_settings():
    if st.session_state.get("_local_loaded"):
        return
    st.session_state._local_loaded = True
    try:
        import json
        import keyring
        raw = keyring.get_password("DriveGuard-local", "settings")
        if raw:
            data = json.loads(raw)
            for key in ("saved_bot_token", "saved_chats", "emergency_contacts", "saved_groq_key"):
                if key in data:
                    st.session_state[key] = data[key]
    except Exception:
        st.warning("Local credential storage unavailable. Settings will remain session-only.")

def save_local_settings():
    try:
        import json
        import keyring
        data = {key: st.session_state.get(key) for key in ("saved_bot_token", "saved_chats", "emergency_contacts", "saved_groq_key") if key in st.session_state}
        keyring.set_password("DriveGuard-local", "settings", json.dumps(data))
        return True
    except Exception:
        st.warning("Could not save to system credential storage. Settings remain session-only.")
        return False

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
        st.subheader("Travel Readiness Score")
        st.caption("Experimental sleep-wellness index only — not a driving safety assessment.")
        if today:
            sleep_points = 50 * min(today[0] / 7, 1)
            rested_points = 25 if today[1] else 0
            history_points = 25 * min((sum(entries) / len(entries)) / 7, 1)
            score = round(sleep_points + rested_points + history_points)
            st.metric("Sleep-wellness score", f"{score}/100")
            st.progress(score)
            st.caption(f"Today's sleep: {sleep_points:.0f}/50 · Self-reported rest: {rested_points}/25 · Logged sleep average: {history_points:.0f}/25")
            if len(entries) < 7:
                st.caption(f"Limited history: only {len(entries)} of 7 days logged.")
            if today[0] < 7 or not today[1]:
                st.warning("Rest recommended. Do not drive while sleepy.")
            else:
                st.info("Reported sleep target met. This does not establish fitness to drive.")
        else:
            st.info("Log today's sleep to calculate your score.")
        if today and (today[0] < 7 or not today[1]):
            st.warning("Reported short sleep or tiredness. Avoid driving while sleepy.")
        st.info("Adults generally need at least 7 hours of sleep. Sleep duration alone cannot establish fitness to drive. Entries are session-only.")
    elif page == "Emergency & Alerts":
        st.header("Emergency & Alerts")
        st.caption("Telegram recipients must first start your bot. Phone numbers alone cannot receive bot messages.")
        with st.form("telegram_credentials"):
            token = st.text_input("Bot token", type="password", value=st.session_state.get("saved_bot_token", ""))
            if st.form_submit_button("Save bot token"):
                st.session_state.saved_bot_token = token.strip()
                if save_local_settings():
                    st.success("Bot token saved to system credential storage.")
        if "emergency_contacts" not in st.session_state:
            st.session_state.emergency_contacts = [{"name": "Contact "+str(i+1), "chat": chat} for i, chat in enumerate(st.session_state.get("saved_chats", []))]
        contacts = st.session_state.emergency_contacts
        st.subheader("Emergency contacts")
        st.caption(f"{len(contacts)}/5 contacts configured")
        for i, contact in enumerate(contacts):
            left, right = st.columns([4, 1])
            left.write(contact["name"] + " · Chat ID ending " + contact["chat"][-4:])
            if right.button("Remove", key=f"remove_contact_{i}"):
                contacts.pop(i)
                st.session_state.saved_chats = [c["chat"] for c in contacts]
                save_local_settings()
                st.rerun()
        if len(contacts) < 5:
            with st.form("add_emergency_contact", clear_on_submit=True):
                name = st.text_input("Contact name")
                chat = st.text_input("Telegram chat ID")
                if st.form_submit_button("Add contact"):
                    if not name.strip() or not chat.strip().lstrip("-").isdigit():
                        st.error("Enter a name and a numeric Telegram chat ID.")
                    elif any(c["chat"] == chat.strip() for c in contacts):
                        st.warning("This chat ID is already added.")
                    else:
                        contacts.append({"name": name.strip(), "chat": chat.strip()})
                        st.session_state.saved_chats = [c["chat"] for c in contacts]
                        save_local_settings()
                        st.rerun()
        st.caption("Settings are saved in the system credential store when available.")
        consent = st.checkbox("I consent to sending a test message to these recipients")
        if st.button("Send test notification", disabled=not consent):
            sender = AlertSender(token=st.session_state.get("saved_bot_token") or None, chats=st.session_state.get("saved_chats") or None)
            st.info("Test result: " + sender.send(consent=True, test=True))
    else:
        st.header("DriveGuard Assistant")
        st.caption("Generative AI assistant powered by Groq when configured. Educational guidance, not a medical diagnosis or driving clearance.")
        import re
        faqs = {
            "How much sleep do I need?": "Most adults need at least 7 hours of sleep regularly. Sleep needs vary; avoid driving if you feel sleepy.",
            "What should I do if I feel sleepy while driving?": "Pull over somewhere safe and rest. Do not rely on alarms, caffeine or this prototype to keep you awake.",
            "Can I drive after drinking alcohol?": "Do not drive after drinking alcohol. Feeling sober or waiting an hour does not establish that you are safe to drive. Arrange a sober driver, taxi or public transport.",
            "Can coffee replace sleep?": "No. Caffeine may temporarily increase alertness but cannot replace sleep. If sleepy, do not drive.",
            "Can medication affect driving?": "Some medicines cause drowsiness or impair reaction time. Check the label and ask a pharmacist or doctor; do not drive if impaired.",
            "What is EAR?": "Eye Aspect Ratio measures eye openness using facial landmark distances. Lower values indicate possible eye closure.",
            "What is MAR?": "Mouth Aspect Ratio measures mouth opening relative to width. Sustained high values may indicate yawning.",
            "What is PERCLOS?": "PERCLOS estimates the proportion of valid observations with closed eyes over a rolling window.",
            "How does emergency SOS work?": "With consent and configured Telegram contacts, critical fatigue indicators can trigger a notification with an optional snapshot and manually supplied location.",
            "Can DriveGuard guarantee safe driving?": "No. Lighting, camera quality, calibration and network failures can affect this experimental prototype."
        }
        if "assistant_history" not in st.session_state:
            st.session_state.assistant_history = []
        api_key = st.text_input("Groq API key (optional if set in environment)", type="password", key="assistant_groq_key", value=st.session_state.get("saved_groq_key", "")) or os.environ.get("GROQ_API_KEY", "")
        if st.button("Save Groq key locally"):
            st.session_state.saved_groq_key = api_key
            if save_local_settings():
                st.success("Groq key saved.")
        def fallback_answer(question):
            if question in faqs:
                return faqs[question]
            words = set(re.findall(r"[a-z]+", question.lower()))
            for terms, key in [
                ({"alcohol","drunk","beer","wine","whisky","whiskey","vodka","drinking","liquor","intoxicated"}, "Can I drive after drinking alcohol?"),
                ({"medicine","medication","medications","sedative","tablets","antihistamine"}, "Can medication affect driving?"),
                ({"coffee","caffeine","energy"}, "Can coffee replace sleep?"),
                ({"sos","telegram","emergency","snapshot","location"}, "How does emergency SOS work?"),
                ({"perclos"}, "What is PERCLOS?"),
                ({"ear","eyes","blink"}, "What is EAR?"),
                ({"mar","yawn","yawning"}, "What is MAR?"),
                ({"sleepy","drowsy","tired","fatigue"}, "What should I do if I feel sleepy while driving?"),
                ({"sleep","hours","rest"}, "How much sleep do I need?"),
                ({"accuracy","safe","guarantee","limitations"}, "Can DriveGuard guarantee safe driving?")
            ]:
                if words & terms:
                    return faqs[key]
            if words & {"drive", "driving", "trip"}:
                return "I cannot determine whether you are fit to drive. If you are sleepy, impaired or unsure, do not drive; arrange alternative transport."
            return "I don't have a reliable answer to that question. Try asking about sleep, fatigue, EAR, MAR, PERCLOS or emergency SOS."
        def answer(question):
            import json
            from urllib.request import Request, urlopen
            words = set(re.findall(r"[a-z]+", question.lower()))
            if words & {"alcohol","drunk","beer","wine","whisky","whiskey","vodka","liquor","intoxicated"}:
                return faqs["Can I drive after drinking alcohol?"]
            if not api_key:
                return fallback_answer(question) + "\n\n(Offline FAQ mode: configure a Groq API key for generative answers.)"
            system = (
                "You are DriveGuard's educational driver wellness assistant. Answer clearly and concisely. "
                "Never certify fitness to drive, estimate safe alcohol waiting times, or encourage impaired or sleepy driving. "
                "Recommend safe alternative transport or pulling over safely when appropriate. "
                "For urgent symptoms recommend local emergency help. Do not diagnose or invent project capabilities. "
                "DriveGuard is a stationary experimental prototype using OpenCV, MediaPipe facial landmarks, EAR, MAR, "
                "frame-based PERCLOS and time-weighted eye closure, threshold-based fatigue states, optional Telegram "
                "SOS with consented snapshots and manually entered coordinates, and a self-reported sleep diary. "
                "Automatic GPS and scientifically validated accuracy are not established. "
                "Do not request secrets, contact IDs or identifying information."
            )
            messages = [{"role":"system","content":system}]
            for old_q, old_a in st.session_state.assistant_history[-6:]:
                messages.extend([{"role":"user","content":old_q[:2000]}, {"role":"assistant","content":old_a[:3000]}])
            messages.append({"role":"user","content":question[:2000]})
            payload = json.dumps({"model":os.environ.get("DRIVEGUARD_GROQ_MODEL","llama-3.3-70b-versatile"),"messages":messages,"temperature":0.3,"max_tokens":400}).encode()
            try:
                req = Request("https://api.groq.com/openai/v1/chat/completions", data=payload, headers={"Authorization":"Bearer "+api_key,"Content-Type":"application/json"})
                with urlopen(req, timeout=20) as response:
                    reply = json.load(response)["choices"][0]["message"]["content"]
                return reply.strip() if reply else fallback_answer(question)
            except Exception:
                return fallback_answer(question) + "\n\n(Groq unavailable; showing offline FAQ response. Check your key, model and connection.)"
        st.caption("Questions and recent chat history are sent to Groq when AI is enabled. Do not enter personal or sensitive information.")
        st.caption("Mode: Generative AI configured" if api_key else "Mode: Offline FAQ — add a Groq key to enable AI")
        left, right = st.columns([1, 2], gap="large")
        selected = None
        with left:
            st.subheader("Popular questions")
            st.caption("Select a question to start.")
            for i, question in enumerate(faqs):
                if st.button(question, key=f"faq_{i}", use_container_width=True):
                    selected = question
        with right:
            st.subheader("Ask DriveGuard")
            if st.button("Clear conversation", key="clear_assistant"):
                st.session_state.assistant_history = []
            with st.form("assistant_question", clear_on_submit=True):
                typed = st.text_input("Your question", placeholder="Ask about fatigue, sleep or SOS...")
                submitted = st.form_submit_button("Ask")
            question = typed.strip() if submitted else selected
            if question:
                with st.spinner("Preparing answer..."):
                    reply = answer(question)
                st.session_state.assistant_history.append((question, reply))
                st.session_state.assistant_history = st.session_state.assistant_history[-30:]
            if not st.session_state.assistant_history:
                st.info("Choose a popular question or type your own to get started.")
            for question, reply in st.session_state.assistant_history:
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    st.write(reply)

def session_chats():
    return [st.session_state.get(f"contact_chat_{i}", "").strip() for i in range(5) if st.session_state.get(f"contact_chat_{i}", "").strip()]

def main():
    st.set_page_config(page_title="DriveGuard", layout="wide", initial_sidebar_state="expanded")
    load_local_settings()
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
    sos_delay = st.sidebar.slider("Emergency SOS delay (seconds)", 5, 30, 5)
    critical_seconds = st.sidebar.slider("Critical eye closure (seconds)", 2.0, 5.0, 2.0, 0.1)
    st.sidebar.caption("Green: ALERT · Amber: MILD FATIGUE · Red: CRITICAL DROWSINESS")
    calibrate = st.sidebar.checkbox("Calibrate using first 30 valid open-eye samples")
    consent = st.sidebar.checkbox("Opt in to configured Telegram notifications")
    location = None
    fix = None
    share_location = st.sidebar.checkbox("Include device location in SOS", disabled=not consent)
    if consent and share_location:
        from src.location import device_location
        fix = device_location()
        if fix:
            location = (fix["lat"], fix["lon"])
            st.sidebar.success(f'Location captured · accuracy ±{fix["accuracy"]:.0f} m')
        else:
            st.sidebar.warning("Location unavailable. Allow browser location access before starting; SOS can still send without location.")
    share_photo = st.sidebar.checkbox("Include driver snapshot in SOS", disabled=not consent)
    saved_token = st.session_state.get("saved_bot_token") or st.session_state.get("bot_token")
    saved_chats = st.session_state.get("saved_chats") or session_chats()
    st.sidebar.caption(f"Telegram: {len(saved_chats)} saved contacts · token {'configured' if saved_token else 'not configured'}")
    settings = (saved_token, tuple(saved_chats))
    if "sender" not in st.session_state or st.session_state.get("sender_settings") != settings:
        st.session_state.sender_settings = settings
        st.session_state.sender = AlertSender(token=saved_token or None, chats=saved_chats or None)
    delivery_status = st.empty()
    previous_outcome = st.session_state.sender.poll()
    if previous_outcome:
        st.info("Previous notification: " + previous_outcome)
    if consent and st.button("Test SOS delivery (stationary demo)"):
        if not saved_token or not saved_chats:
            st.error("Save a bot token and at least one emergency contact first.")
        else:
            snapshot = None
            if share_photo:
                import cv2
                cam = cv2.VideoCapture(config.CAMERA_INDEX)
                try:
                    ok, image = cam.read()
                    if ok:
                        encoded, jpeg = cv2.imencode(".jpg", image)
                        if encoded:
                            snapshot = jpeg.tobytes()
                finally:
                    cam.release()
                if snapshot is None:
                    st.warning("Camera snapshot unavailable; testing text delivery.")
            with st.spinner("Sending test SOS..."):
                test_sender = AlertSender(token=saved_token, chats=saved_chats)
                outcome = test_sender.send(consent=True, test=True, location=location, snapshot=snapshot)
            delivery_status.info("Test SOS delivery: " + outcome)
    if consent and (not saved_token or not saved_chats):
        st.error("SOS not configured: save a bot token and emergency contact.")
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
    critical_since = None
    sos_queued = False
    sos_status = st.empty()
    sos_status.info(f"SOS standby · {sos_delay} seconds of sustained critical fatigue required.")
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
                if previous_time is not None and now - previous_time > 2.0:
                    closed_since = yawn_since = critical_since = None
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
                    if critical_since is None:
                        critical_since = now
                    remaining = max(0, sos_delay - (now - critical_since))
                    if consent and not sos_queued:
                        sos_status.warning(f"Emergency SOS in {remaining:.1f} seconds if critical state persists.")
                    snapshot = None
                    if consent and share_photo and remaining == 0 and not sos_queued:
                        encoded_ok, jpeg = cv2.imencode(".jpg", frame)
                        if encoded_ok:
                            snapshot = jpeg.tobytes()
                    if consent and remaining == 0 and not sos_queued:
                        queued = st.session_state.sender.submit(consent=True, location=location if fix and time.time() - fix["timestamp"] <= 120 else None, snapshot=snapshot)
                        if queued == "queued":
                            sos_queued = True
                            sos_status.info("Emergency SOS queued for delivery.")
                        else:
                            sos_status.warning("SOS: " + queued)
                    elif not consent:
                        sos_status.caption("Emergency notifications disabled.")
                elif state == config.STATE_MILD_FATIGUE:
                    status.warning("MILD FATIGUE — Possible fatigue indicator detected.")
                else:
                    status.success("ALERT — No threshold reached; this does not establish alertness.")
                if state != config.STATE_CRITICAL_DROWSY:
                    critical_since = None
                    sos_queued = False
                    sos_status.info(f"SOS standby · {sos_delay} seconds of sustained critical fatigue required.")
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
                    delivery_status.info("SOS delivery: " + outcome)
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
