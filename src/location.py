from pathlib import Path
import math
import time
import streamlit.components.v1 as components

_component = components.declare_component("driveguard_location", path=str(Path(__file__).parent / "location_ui"))

def device_location():
    value = _component(key="driveguard_location", default=None)
    if not isinstance(value, dict):
        return None
    try:
        lat, lon, accuracy, stamp = (float(value[k]) for k in ("lat", "lon", "accuracy", "timestamp"))
        if not all(map(math.isfinite, (lat, lon, accuracy, stamp))):
            return None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180 and accuracy >= 0 and -10 <= time.time() - stamp <= 120):
            return None
        return {"lat": lat, "lon": lon, "accuracy": accuracy, "timestamp": stamp}
    except (KeyError, TypeError, ValueError):
        return None
