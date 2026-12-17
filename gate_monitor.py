"""Run on the computer connected to the camera and ESP8266.

The Streamlit app observes this process; it never sends gate commands.
Use --simulate to test the real camera/model without sending serial commands.
"""
import argparse, json, time, os
from pathlib import Path
from datetime import datetime
import cv2
import serial
from core import FaceModel, GateLogic, append_log, BAUD

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private_data"
RUNTIME = PRIVATE / "runtime"

def atomic_write(path, raw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)

def publish(status, image=None):
    if image is not None:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            atomic_write(RUNTIME / "preview.jpg", buf.tobytes())
    status["updated_at"] = datetime.now().isoformat(timespec="seconds")
    status["heartbeat"] = time.time()
    atomic_write(RUNTIME / "status.json", json.dumps(status).encode())

def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", help="Physical ESP8266 serial port, e.g. COM10")
    mode.add_argument("--simulate", action="store_true", help="Camera/model only; never actuate hardware.")
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    model = FaceModel(PRIVATE / "trainer.yml", json.loads((PRIVATE / "labels.json").read_text()))
    cam, esp = None, None
    mode_name = "SIMULATION • no serial commands" if args.simulate else f"SERIAL • {args.port}"
    status = {"running": False, "mode":mode_name, "state":"Connecting", "last_event":None,
              "serial_connected":False, "good":0, "bad":0, "distance":None, "name":None}
    logic = GateLogic()
    try:
        if args.port:
            esp = serial.Serial(args.port, BAUD, timeout=1, write_timeout=1)
            status["serial_connected"] = True
            time.sleep(2)
        cam = cv2.VideoCapture(args.camera)
        if not cam.isOpened():
            raise RuntimeError("Camera not available. Close other apps using it.")
        status["running"] = True
        print("Gate monitor running. Open the Live gate page. Press Ctrl+C to stop.")
        last_publish = 0
        while True:
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Camera frame unavailable.")
            result, preview = model.assess(frame)
            decision = logic.step(result["state"], result["name"], time.monotonic())
            if decision:
                if esp is not None:
                    code = b"A" if decision == "Granted" else b"U"
                    if esp.write(code) != 1:
                        raise RuntimeError("Serial command could not be written.")
                    esp.flush()
                    append_log(PRIVATE / "access_log.csv", result["name"] or "Unknown", decision)
                else:
                    append_log(PRIVATE / "simulation_log.csv", result["name"] or "Unknown", decision)
                status["last_event"] = {"decision": decision, "name": result["name"],
                                        "time":datetime.now().isoformat(timespec="seconds"),
                                        "serial_command_sent":esp is not None}
            status.update(result)
            status.update({"good":logic.good, "bad":logic.bad})
            if time.monotonic() - last_publish > .2:
                publish(status, preview)
                last_publish = time.monotonic()
    except KeyboardInterrupt:
        print("Monitor stopped.")
    except Exception as exc:
        status["error"] = str(exc)
        print(f"Monitor error: {exc}")
    finally:
        if cam is not None: cam.release()
        if esp is not None: esp.close()
        status.update({"running":False,"serial_connected":False,"state":"Stopped"})
        publish(status)
        # Don't retain the camera preview once stopped.
        (RUNTIME / "preview.jpg").unlink(missing_ok=True)

if __name__ == "__main__":
    main()
