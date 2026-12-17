"""Shared LBPH recognition and access decision logic."""
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import csv, json
import cv2
import numpy as np
import pandas as pd

THRESHOLD = 60
CONFIRM_FRAMES = 5
DENY_FRAMES = 10
COOLDOWN = 6
BAUD = 9600
FACE_SIZE = (200, 200)

class FaceModel:
    def __init__(self, model_path, labels):
        self.labels = {str(k): str(v) for k, v in labels.items()}
        if not self.labels or any(not v.strip() for v in self.labels.values()):
            raise ValueError("labels.json must map numeric IDs to nonempty names.")
        self.rec = cv2.face.LBPHFaceRecognizer_create()
        self.rec.read(str(model_path))
        trained_ids = set(str(int(v)) for v in self.rec.getLabels().flatten())
        if not trained_ids or trained_ids != set(self.labels):
            raise ValueError("The label IDs do not match the trained model.")
        self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.det.empty():
            raise RuntimeError("Haar Cascade could not be loaded.")

    @property
    def details(self):
        ids = self.rec.getLabels().flatten()
        return {"samples": len(ids), "people": len(self.labels),
                "radius": self.rec.getRadius(), "neighbors": self.rec.getNeighbors(),
                "grid_x": self.rec.getGridX(), "grid_y": self.rec.getGridY(),
                "enrollment": [{"ID": k, "Name": v, "Training samples": int(np.sum(ids == int(k)))}
                               for k,v in self.labels.items()]}

    def assess(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.det.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
        # Same largest-face criterion as the supplied run.py.
        if len(faces) == 0:
            return {"state": "No face", "name": None, "distance": None, "faces": 0}, frame.copy()
        x,y,w,h = max(faces, key=lambda a: a[2]*a[3])
        ident, dist = self.rec.predict(cv2.resize(gray[y:y+h,x:x+w], FACE_SIZE))
        allowed = dist < THRESHOLD and str(ident) in self.labels
        name = self.labels[str(ident)] if allowed else "Unknown"
        outcome = {"state": "Match" if allowed else "Unknown", "name": name,
                   "distance": float(dist), "faces": len(faces)}
        annotated = frame.copy()
        color = (36,190,80) if allowed else (45,55,220)
        cv2.rectangle(annotated, (x,y), (x+w,y+h), color, 3)
        cv2.putText(annotated, f"{name} | {dist:.1f}", (x,max(24,y-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)
        return outcome, annotated

def decode_image(raw):
    if len(raw) > 15 * 1024 * 1024:
        raise ValueError("Image exceeds 15 MB.")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Image could not be decoded.")
    h,w = frame.shape[:2]
    if max(h,w) > 1600:
        frame = cv2.resize(frame, (round(w*1600/max(h,w)), round(h*1600/max(h,w))))
    return frame

@dataclass
class GateLogic:
    good: int = 0
    bad: int = 0
    last_name: str | None = None
    last_action: float = float("-inf")

    def step(self, state, name, now):
        if state == "No face":
            self.good = self.bad = 0
            self.last_name = None
            return None
        if state == "Match":
            self.good = self.good + 1 if name == self.last_name else 1
            self.bad = 0
        else:
            self.good = 0
            self.bad += 1
        self.last_name = name
        if now - self.last_action <= COOLDOWN:
            return None
        if self.good >= CONFIRM_FRAMES:
            self.last_action, self.good = now, 0
            return "Granted"
        if self.bad >= DENY_FRAMES:
            self.last_action, self.bad = now, 0
            return "Denied"
        return None

def read_logs(source):
    """Read original headerless CSV or a headered exported file."""
    if hasattr(source, "read"):
        raw = source.read()
        raw = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    else:
        raw = Path(source).read_text(encoding="utf-8-sig")
    rows = []
    import io
    for r in csv.reader(io.StringIO(raw)):
        if len(r) != 3 or r[2].strip() not in {"Granted", "Denied"}:
            continue
        stamp = pd.to_datetime(r[1].strip(), errors="coerce")
        if pd.notna(stamp):
            rows.append((r[0].strip(), stamp, r[2].strip()))
    return pd.DataFrame(rows, columns=["Name", "Timestamp", "Status"])

def append_log(path, name, status):
    with Path(path).open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), status])

def demo_logs():
    # Illustrative data only; not copied from the supplied private access log.
    base = pd.Timestamp("2026-01-15 09:00:00")
    states = ["Granted", "Granted", "Denied", "Granted", "Denied", "Granted", "Granted", "Granted"]
    return pd.DataFrame([("Demo User" if s=="Granted" else "Unknown",
                          base + pd.Timedelta(minutes=i*4), s) for i,s in enumerate(states)],
                        columns=["Name","Timestamp","Status"])
