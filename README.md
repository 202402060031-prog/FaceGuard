# FaceGuard — Smart Face Recognition Access Control
Examiner-ready Python dashboard for the supplied Haar Cascade + LBPH + ESP8266 project.

## Choose your package
- **FaceGuard_Local_Project.zip**: private project. Includes the supplied 80-sample trained model, label map and original access log. The original scripts are preserved in `legacy/`. Do **not** upload this archive or its `private_data/` to a public repository.
- **FaceGuard_Cloud_Deploy.zip**: public-safe source code. Includes a clearly labelled illustrative log and interactive decision simulator, not the biometric model, names or private log. It can load model files in an access-controlled session, but physical gate control stays on your laptop.

## Quick start on Windows
1. Extract the private/local project ZIP to a normal folder.
2. Install Python 3.11 or 3.12 from https://www.python.org/downloads/ (tick Add Python to PATH).
3. Double-click `START_DASHBOARD.bat`, or open Command Prompt in the extracted project folder and run:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

A browser should open at http://localhost:8501. Allow the browser camera when using face verification. The local model and log are loaded automatically. If the camera is running in the local gate monitor, stop that monitor before using webcam snapshots.

On macOS/Linux use `source .venv/bin/activate` instead of the Windows activation command.

## Local hardware demonstration
1. Open the dashboard as above.
2. Open a second Command Prompt in the same folder; activate the same virtual environment.
3. First test the actual recognition model/camera without actuating hardware:

```bat
.venv\Scripts\activate
python gate_monitor.py --simulate
```

4. Select **Live gate** in the dashboard. See live camera frames, detection result, LBPH distance, consecutive-frame counts and decisions. Simulation writes to `private_data/simulation_log.csv`, separately from actual logs.
5. Stop it with Ctrl+C. Connect the tested ESP8266 with compatible firmware and check the correct port using Windows Device Manager. Close Arduino Serial Monitor. Ensure the gate test area is safe.
6. Start the hardware process, replacing COM10 with the correct port:

```bat
python gate_monitor.py --port COM10
```

This process uses the supplied decision rules (threshold 60, match 5 frames, deny 10 frames, cooldown 6 seconds), and writes A or U over 9600 baud. Its successful serial writes are logged to `private_data/access_log.csv`. It does NOT receive confirmation of motor/lock state. Ctrl+C stops the monitor. No browser snapshot, simulator or cloud session sends commands.

Keep the dashboard bound to localhost for the private live feed. The local monitor keeps one latest preview while running and removes it on normal exit; if the process is killed, manually remove `private_data/runtime/`.

## Free online deployment — Streamlit Community Cloud
Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud

1. Extract **FaceGuard_Cloud_Deploy.zip**. Open https://github.com and create a repository (e.g. faceguard-access-control). This safe archive can go into a public repository; never add `private_data/`, the trained model or original logs to it.
2. Upload the contents of the extracted folder to the root of your repository. Keep `app.py`, `core.py`, `requirements.txt`, and `.streamlit/config.toml` in their correct paths. If GitHub's web uploader skips dotfiles, add the .streamlit/config.toml file separately, or use GitHub Desktop / git.
3. Sign in at https://share.streamlit.io with GitHub and authorize access to the repository.
4. Choose **Create app → Deploy a public app from GitHub** (the button labels may vary), select the repository, branch (usually main), and main file path `app.py`. Choose Python 3.12 if the advanced setting is available.
5. Deploy, wait for dependencies to install, and copy the generated Streamlit app URL for your examiner. Streamlit Community Cloud is free; hosting limits/availability apply.
6. Test the URL on a different browser. The cloud-safe version starts with illustrative access records and a real decision-rule simulator. It cannot see your laptop's COM10/USB or server-side webcam. Browser webcam snapshots can be analyzed only when a matching model is loaded.

For real model inference online, use a restricted-access app and a private repository if available; upload your original trainer.yml and labels.json in **Enrollment & model** only if you have permission and accept that the uploaded biometric-derived files are processed by the host. Prefer the local demonstration for real biometric data. Uploaded models and records are session-local in this app; server/session isolation does not guarantee confidentiality. Do not expose this prototype to untrusted visitors.

## Examiner flow
1. **Overview:** source-labelled metrics, grant/deny distribution, recent activity, process flow.
2. **Enrollment & model:** show actual sample count, enrolled identity and LBPH parameters in the private project; load model/labels where appropriate; optional local session-only enrollment/training.
3. **Face verification:** consent, webcam snapshot or image upload, annotated face, recognition result and numeric LBPH distance. With no model, use the clearly labelled decision simulator. A single photograph is not a real gate authorization.
4. **Live gate:** real local camera and ESP8266 serial status, or run local simulation without serial commands.
5. **Access records:** search, filter, import and export. The original log has 12 events: 10 Granted and 2 Denied. 83.3% is grant rate, NOT accuracy. Simulation and browser checks are not mixed into actual records.
6. **Project details:** software stack, file responsibilities, threshold, confirmation rules, serial protocol and limitations.

## Project structure
```
app.py                 Streamlit dashboard
core.py                Shared recognition, decision state machine and log helpers
gate_monitor.py        Optional laptop camera + serial monitor
requirements.txt       Python dependencies
.streamlit/config.toml Theme and upload limit
tests/test_core.py     Automated tests
private_data/          LOCAL PACKAGE ONLY: model/labels/log; runtime data
legacy/                LOCAL PACKAGE ONLY: untouched supplied scripts
```

## Notes
- The model file contains 80 enrolled samples for one identity; the original photo dataset and ESP8266 firmware were not supplied. The actual model and original log are preserved, not retrained or fabricated.
- The old scripts are snapshots for reference. They use OpenCV GUI functions and the old relative paths; the new dashboard and monitor are the recommended workflow. If you run the legacy GUI capture/run scripts, use a separate environment with opencv-contrib-python (non-headless), original file paths and the appropriate dataset/port.
- To train new identities, open Enrollment & model in the local app, upload permitted photos or capture samples, add identities, train and download the resulting trainer.yml/labels.json. This is session-only and does not change the original model. To use the new model in the hardware monitor, stop it and back up and replace both files in private_data, then restart the app and monitor together.
- No liveness detection, anti-spoofing, security certification, lock-position feedback or held-out accuracy evaluation is included. This is an academic prototype, not a production security controller.
- No personal data is required to try cloud demo mode.
