# DriveGuard handover

Branch: portfolio-hardening. Keep main unchanged until review.

## Windows local acceptance (Python 3.11)
```powershell
git fetch origin
git switch portfolio-hardening
git pull --ff-only
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_portfolio*.py' -v
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

Use a stationary consenting participant only. Follow VALIDATION.md. Do not claim clinical or road safety performance.

## Status
CI run 48094760034 succeeded, including runtime dependency installation and detector import checks. A Streamlit startup test was added subsequently; its outcome is pending. Webcam, Telegram credentials, Arduino, live phone GPS, representative labelled dataset and end-to-end latency remain unverified or unimplemented. Time-weighted closure is informational only. No secrets should be committed.

## Next engineering steps
Verify dependency installation and camera startup. Collect consented stationary labelled recordings, evaluate participant-separated held-out data, and report uncertainty. Implement browser/device GPS only with explicit permission, freshness and accuracy checks. Do not substitute manually entered coordinates for live GPS. Review all changes before merging.

## Dashboard startup regression
Run python -m unittest discover -s tests -p 'test_dashboard_smoke.py' -v after installing dependencies. This does not exercise camera capture or browser appearance.
