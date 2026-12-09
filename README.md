# DriveGuard — Driver Drowsiness Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Status](https://img.shields.io/badge/Status-Experimental-yellow)

DriveGuard is a computer vision prototype that explores how facial landmarks and temporal eye-closure patterns can be used to identify potential driver fatigue.

## Problem statement

Driver fatigue can impair attention and reaction time. DriveGuard explores a camera-based approach to estimating visible fatigue indicators using ordinary webcam hardware, without requiring wearable sensors.

## Core features

- Facial landmark extraction using MediaPipe Face Mesh.
- Eye Aspect Ratio (EAR) calculated from both eyes.
- Mouth Aspect Ratio (MAR) for estimating mouth opening.
- Rolling PERCLOS estimation and consecutive-frame tracking.
- Three-state fatigue classification: alert, mild fatigue and critical drowsiness.
- Eye and mouth landmark overlays in the detector module.
- Experimental Streamlit dashboard and optional Arduino buzzer sketch.

## System architecture

![System architecture](docs/architecture.png)

The intended processing pipeline is:

```mermaid
flowchart LR
    A[Webcam] --> B[OpenCV]
    B --> C[MediaPipe Face Mesh]
    C --> D[EAR and MAR]
    D --> E[Rolling analytics]
    E --> F[Fatigue classification]
    F -.-> G[Streamlit dashboard]
    F -.-> H[Optional buzzer]
```

Dashed connections represent integration work that is not yet verified end to end.

## Detection methodology

| Metric | Purpose |
| --- | --- |
| EAR | Measures eye opening relative to eye width. |
| MAR | Measures mouth opening relative to mouth width. |
| PERCLOS | Estimates the proportion of recent valid frames classified as eyes closed. |

The analytics module uses configurable thresholds, consecutive-frame streaks and a rolling window. Missing-face observations are excluded from the eye-closure window rather than treated as closed eyes. Frame-based PERCLOS is an approximation of time-based eye closure and depends on sampling consistency.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Computer vision | OpenCV |
| Facial landmarks | MediaPipe Face Mesh |
| Numerical computation | NumPy |
| Dashboard | Streamlit |
| Optional hardware | Arduino, buzzer, PySerial |

## Project structure

```text
driver-drowsiness/
├── src/
│   ├── app.py          # Experimental dashboard
│   ├── detector.py     # Facial landmarks and aspect ratios
│   ├── analytics.py    # Rolling metrics and fatigue classification
│   └── config.py       # Configuration and thresholds
├── hardware/
│   └── buzzer_alert/
│       └── buzzer_alert.ino
├── docs/
│   └── architecture.png
├── tests/
├── requirements.txt
└── README.md
```

## Getting started

Python 3.10–3.12 is recommended, subject to MediaPipe compatibility on your platform. A webcam is required for camera experiments.

```powershell
git clone https://github.com/Vaishnavi-08108/driver-drowsiness.git
cd driver-drowsiness
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, create the environment with a compatible Python interpreter and activate it using `source .venv/bin/activate`.

### Dashboard entry point

```bash
python -m streamlit run src/app.py
```

The hardening branch connects the dashboard to the detector and analytics classes and supports bounded 5–60 second local webcam sessions. Optional calibration uses the first 30 plausible EAR samples while the user keeps their eyes open. This baseline is experimental; it is not independently validated.

### Tests

```bash
python -m unittest discover -s tests -v
```

Test results and webcam performance have not been independently verified for this README revision.

### Optional hardware

The Arduino sketch is intended to receive newline-terminated `ALERT` and `CLEAR` commands over serial at 9600 baud and control a buzzer on digital pin 8. Automatic serial integration with the dashboard is not currently established. Follow the board manufacturer's electrical guidance.

## Current status and roadmap

- [x] Facial feature extraction module
- [x] EAR and MAR geometry
- [x] Rolling-window fatigue classification logic
- [x] Reconcile dashboard and core module interfaces
- [ ] Validate continuous webcam monitoring and sampling consistency
- [x] Implement experimental individual calibration
- [ ] Evaluate detection accuracy
- [ ] Integrate and verify hardware and emergency notification workflows
- [ ] Evaluate performance under varied lighting, camera angles and eyewear

Checked items indicate code present in the repository, not independently validated performance.

## Privacy and safety

Use only consented recordings and keep facial video and personal data out of the repository. Local test data can be placed under the ignored `data/` directory.

DriveGuard is an educational engineering prototype, not a certified driver-monitoring system or medical diagnostic tool. It must not be relied upon to determine fitness to drive, prevent accidents or replace rest and established vehicle safety equipment.

---

**DriveGuard** | Computer Vision · Human-Centered Safety · Applied Python Engineering

## Hardening branch verification

Run the new dependency-free tests with `python -m unittest discover -s tests -p 'test_portfolio*.py' -v`. GitHub Actions is configured to compile source and run this subset; existing tests and camera integration still require separate verification.

For optional Telegram alerts, configure DRIVEGUARD_TELEGRAM_TOKEN and DRIVEGUARD_TELEGRAM_CHAT_ID locally, then explicitly opt in through the dashboard. Never commit credentials. Notifications use a 120-second attempt cooldown and a five-second network timeout. Optional manually entered coordinates are supported; live GPS is not implemented.

To evaluate labelled binary predictions, prepare a CSV with actual,predicted columns containing 0 or 1 and run `python -m src.evaluate predictions.csv`. This computes confusion counts, precision, recall, F1 and false-positive rate. No labelled dataset or measured accuracy is claimed.

### Multiple emergency recipients

Set DRIVEGUARD_TELEGRAM_CHAT_ID to a comma-separated list of up to five consenting recipient chat IDs. Duplicate IDs are removed. Delivery runs in a background worker; partial delivery is reported separately. The cooldown applies to notification attempts, not confirmed deliveries. Do not use this prototype as an emergency dispatch service.

See [validation protocol](docs/VALIDATION.md) for acceptance and evaluation requirements.

### Time-weighted closure

The dashboard additionally reports a 10-second elapsed-time closure estimate, excluding missing-face intervals and sampling gaps above 0.5 seconds. It requires at least two seconds of observed coverage for display. The existing frame-based classifier remains the alert decision source. Optional location sharing requires separate consent and manually entered coordinates; it is not automatic GPS tracking.
