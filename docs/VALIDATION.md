# Validation protocol

All camera experiments must be stationary and consented. Never test fatigue by driving while sleepy.

## Automated checks
Run python -m unittest discover -s tests -p 'test_portfolio*.py' -v.
Run the full existing suite separately. Record Python and dependency versions.

## Local acceptance
- Confirm camera opens and releases after each bounded session.
- Check missing-face status, denied camera permissions and camera disconnection.
- Compare manual and calibrated thresholds with natural blinks.
- Confirm notifications are disabled by default; use a consenting test recipient and verify cooldown.
- Record FPS and extraction latency on the target computer.

## Evaluation
Use consented, independently labelled recordings. Split by participant rather than frame to avoid leakage. Freeze thresholds before held-out evaluation. Report participant counts, class balance, missing-face coverage, confusion counts, precision, recall, F1 and false-positive rate. Report event-level false alarms per hour separately from frame-level false positives. Extraction latency is not end-to-end alert latency.

The CSV evaluator accepts actual,predicted and optional latency_ms columns. No accuracy or runtime results are claimed until measurements are collected.

## Outstanding
Location sharing, multiple emergency contacts, hardware verification, end-to-end alert latency and representative dataset evaluation remain pending.
