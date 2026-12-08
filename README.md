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

**Current integration limitation:** The dashboard is designed for manual frame capture, but its imports and analytics calls do not currently match the detector and analytics module interfaces on the main branch. These need to be reconciled before the dashboard can be considered runnable end to end. Continuous monitoring is not implemented in this dashboard.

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
- [ ] Reconcile dashboard and core module interfaces
- [ ] Validate continuous webcam monitoring and sampling consistency
- [ ] Add individual calibration and evaluate detection accuracy
- [ ] Integrate and verify hardware and emergency notification workflows
- [ ] Evaluate performance under varied lighting, camera angles and eyewear

Checked items indicate code present in the repository, not independently validated performance.

## Privacy and safety

Use only consented recordings and keep facial video and personal data out of the repository. Local test data can be placed under the ignored `data/` directory.

DriveGuard is an educational engineering prototype, not a certified driver-monitoring system or medical diagnostic tool. It must not be relied upon to determine fitness to drive, prevent accidents or replace rest and established vehicle safety equipment.

---

**DriveGuard** | Computer Vision · Human-Centered Safety · Applied Python Engineering
