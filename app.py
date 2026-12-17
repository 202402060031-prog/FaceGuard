"""FaceGuard: examiner-ready Streamlit dashboard."""
from pathlib import Path
from datetime import datetime
import io, json, tempfile, time, hashlib
import cv2
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from core import FaceModel, GateLogic, decode_image, read_logs, demo_logs, THRESHOLD, CONFIRM_FRAMES, DENY_FRAMES, COOLDOWN, BAUD, FACE_SIZE
from browser_gate import show_browser_gate, get_gate

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private_data"
RUNTIME = PRIVATE / "runtime"
LOCAL = PRIVATE.is_dir()
st.set_page_config(page_title="FaceGuard | Smart Access Control", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #F5F7FB;}
[data-testid="stHeader"] {background: rgba(245,247,251,.92);}
[data-testid="stSidebar"] {background: #14263C;}
[data-testid="stSidebar"] :is(h1,h2,h3,p,span,label,small,div[data-testid="stMarkdownContainer"]) {color:#EAF0F7;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.5rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.3rem .15rem;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#A9BCD1;}
[data-testid="stSidebar"] hr {border-color:#375068;}
.block-container {padding-top:2.25rem; padding-bottom:3rem; max-width:1320px;}
h1 {font-size:2.15rem !important; letter-spacing:-.04em; color:#14263C;}
h2 {font-size:1.35rem !important; letter-spacing:-.02em; color:#14263C;}
h3 {font-size:1.04rem !important; color:#17283D;}
[data-testid="stMetric"] {background:#fff; border:1px solid #E3E8F1;border-radius:14px;padding:1rem 1.15rem;box-shadow:0 3px 12px #1a395009;}
[data-testid="stMetricLabel"] p {color:#687B91; font-weight:600;}
[data-testid="stMetricValue"] {font-size:2rem;color:#14263C; font-weight:700;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#E3E8F1;border-radius:14px;background:#fff;}
.stButton > button,.stDownloadButton > button {border-radius:9px;font-weight:600;}
[data-testid="stDataFrame"] {border-radius:10px;}
.fg-brand {font-size:1.6rem;font-weight:750;letter-spacing:-.045em;line-height:1.15;color:#fff;}
.fg-brandmark {display:inline-grid;place-items:center;width:38px;height:38px;background:#087F8C;border-radius:11px;margin-bottom:10px;color:#fff;}
.fg-overline {font-size:.72rem;font-weight:750;letter-spacing:.12em;text-transform:uppercase;color:#087F8C;margin-bottom:.35rem;}
.fg-hero {background:linear-gradient(115deg,#14263C,#1B4154);color:#fff;border-radius:16px;padding:1.45rem 1.7rem;margin-bottom:.75rem;}
.fg-hero h2 {color:#fff!important;margin:0 0 .35rem;padding:0;font-size:1.6rem!important;}
.fg-hero p {color:#C4DAE6;margin:0;line-height:1.5;font-size:.94rem;}
.fg-chip {display:inline-block;background:#E2F4F3;color:#087F8C;border-radius:999px;padding:5px 11px;font-size:.73rem;font-weight:720;letter-spacing:.025em;}
.fg-step {background:#F0F7F8;border:1px solid #D6E9EB;border-radius:10px;padding:.82rem;text-align:center;min-height:88px;color:#154A56;font-size:.85rem;}
.fg-step b {display:block;color:#087F8C;font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.35rem;}
.fg-live-empty {display:grid;place-items:center;background:#162A40;color:#CFDCE8;min-height:220px;border-radius:12px;text-align:center;padding:1.5rem;}
@media(max-width:640px){.block-container{padding-top:1rem}.fg-hero{padding:1rem}h1{font-size:1.7rem!important;}}
</style>""", unsafe_allow_html=True)

def heading(eyebrow, title, desc):
    st.markdown(f'<div class="fg-overline">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(desc)

def section(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)

def load_model_bytes(model_bytes, label_bytes):
    if len(model_bytes) > 24*1024*1024 or len(label_bytes) > 100_000:
        raise ValueError("Model or labels file is too large.")
    labels = json.loads(label_bytes)
    if not isinstance(labels, dict):
        raise ValueError("labels.json must be a JSON object.")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/"trainer.yml"
        p.write_bytes(model_bytes)
        return FaceModel(p, labels)

def local_model():
    if not LOCAL:
        return None
    try:
        p, lp = PRIVATE/"trainer.yml", PRIVATE/"labels.json"
        if p.exists() and lp.exists():
            return FaceModel(p, json.loads(lp.read_text(encoding="utf-8")))
    except Exception as e:
        st.session_state.local_error = str(e)
    return None

if "model" not in st.session_state:
    st.session_state.model = local_model()
    st.session_state.model_source = "Private local model" if st.session_state.model else "No model loaded"
if "checks" not in st.session_state:
    st.session_state.checks = []
if "samples" not in st.session_state:
    st.session_state.samples = {}
if "sample_hashes" not in st.session_state:
    st.session_state.sample_hashes = set()
model = st.session_state.model

def browser_live_records():
    events=get_gate().events
    if not events:
        return pd.DataFrame(columns=["Timestamp","Name","Decision","LBPH distance","Serial"])
    return pd.DataFrame(events).drop(columns=["id"]).sort_values("Timestamp",ascending=False)

def browser_live_table(download=False):
    history=browser_live_records()
    st.caption("Actual browser recognition decisions, not simulated identity results. Serial status is reported separately; it does not establish physical gate movement. Session-only; export before closing or refreshing.")
    if history.empty:
        st.info("No live decisions yet. Start the camera and wait for a confirmed result.")
    else:
        st.dataframe(history,hide_index=True,width="stretch")
        if download:
            st.download_button("Export live gate records",history.to_csv(index=False).encode(),"faceguard_live_gate.csv","text/csv",key="download_browser_gate")

def active_logs():
    if st.session_state.get("imported_logs") is not None:
        return st.session_state.imported_logs.copy(), "Imported access records"
    live=browser_live_records()
    if not live.empty:
        df=live[["Name","Timestamp","Decision"]].rename(columns={"Decision":"Status"}).copy()
        df["Timestamp"]=pd.to_datetime(df["Timestamp"],utc=True,errors="coerce").dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        return df, "Live browser decisions (session; times IST; hardware status separate)"
    if LOCAL and (PRIVATE/"access_log.csv").exists():
        try:
            return read_logs(PRIVATE/"access_log.csv"), "Local project access records"
        except (OSError, UnicodeError):
            pass
    return demo_logs(), "Illustrative demo records"

def log_table(df):
    display = df.sort_values("Timestamp", ascending=False).reset_index(drop=True).copy()
    st.dataframe(display, hide_index=True, width="stretch",
                 column_config={"Timestamp":st.column_config.DatetimeColumn("Date & time",format="DD MMM YYYY, HH:mm:ss"),
                                "Status":st.column_config.TextColumn("Decision")})

def metrics(df):
    n=len(df)
    grant=int((df.Status=="Granted").sum())
    deny=int((df.Status=="Denied").sum())
    cols=st.columns(4)
    for c,label,value in zip(cols,["Total attempts","Granted","Denied","Grant rate"],[n,grant,deny,f"{grant/n*100:.1f}%" if n else "—"]):
        c.metric(label,value)

def chart(df):
    counts=df.Status.value_counts().reindex(["Granted","Denied"],fill_value=0).rename_axis("Decision").reset_index(name="Count")
    base=alt.Chart(counts).encode(color=alt.Color("Decision:N",scale=alt.Scale(domain=["Granted","Denied"],range=["#0D9488","#E26B5F"]),legend=alt.Legend(title=None,orient="bottom")),
                                  tooltip=["Decision","Count"])
    donut=base.mark_arc(innerRadius=68,outerRadius=102).encode(theta=alt.Theta("Count:Q"))
    label=alt.Chart(pd.DataFrame({"Total":[len(df)]})).mark_text(size=28,fontWeight="bold",color="#17283D").encode(text="Total:Q")
    st.altair_chart((donut+label).properties(height=235),width="stretch")

def draw_pipeline():
    cols=st.columns(5)
    for c,(num,t) in zip(cols, [("01","Camera input"),("02","Haar detection"),("03","LBPH matching"),("04","Frame validation"),("05","ESP8266 + log")]):
        c.markdown(f'<div class="fg-step"><b>{num}</b>{t}</div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="fg-brandmark">🛡</div><div class="fg-brand">FaceGuard</div>',unsafe_allow_html=True)
    st.caption("Smart face recognition access control")
    st.divider()
    page=st.radio("Navigation",["Overview","Face verification","Live gate","Access records","Enrollment & model","Project details"],label_visibility="collapsed")
    st.divider()
    st.markdown("**Environment**")
    st.write("Local project" if LOCAL else "Cloud-safe demo")
    st.caption("LBPH model loaded" if model else "Model not loaded")
    st.caption("Live camera via browser • optional browser USB on compatible devices.")
    st.caption("Academic project • Examiner demonstration")

df, source = active_logs()
if page=="Overview":
    heading("Access control dashboard","System overview","Monitor recognition, access decisions and system status in one place.")
    st.markdown('<div class="fg-hero"><h2>Smart entry. Verified identity.</h2><p>Camera-based face recognition with consecutive-frame validation, ESP8266 serial commands and recorded access decisions.</p></div>',unsafe_allow_html=True)
    st.markdown('**Data source:** '+source)
    if source.startswith("Illustrative"):
        st.info("The cloud dashboard starts with clearly labelled illustrative records. Load your own model and records on an access-controlled deployment or use the private local package.")
    metrics(df)
    st.caption("Grant rate is the proportion of logged granted requests, not model accuracy.")
    left,right=st.columns([1,1.6])
    with left:
        with st.container(border=True):
            section("Access distribution")
            chart(df)
    with right:
        with st.container(border=True):
            section("Recent access decisions")
            log_table(df.sort_values("Timestamp").tail(5))
    section("System workflow")
    draw_pipeline()
    st.write("")
    a,b,c=st.columns(3)
    for col,t,v,desc in [(a,"Recognition","LBPH","Haar Cascade detection • 200 × 200 face ROI"),
                         (b,"Decision threshold","60","Lower LBPH distance = closer match"),
                         (c,"Hardware","ESP8266","9600 baud • A / U serial commands")]:
        with col.container(border=True):
            st.caption(t)
            st.subheader(v)
            st.caption(desc)

elif page=="Face verification":
    heading("Recognition lab","Face verification","Capture a webcam photo or upload an image to test the loaded LBPH model.")
    if model is None:
        st.warning("Load the real model and labels in Enrollment & model to enable real recognition. The interactive decision simulator below is not biometric verification.")
    else:
        st.success(f"Model ready • {model.details['people']} enrolled identity/identities • {model.details['samples']} samples")
    st.info("This is a single-image recognition check. It does not open the gate or produce a physical access event. The real gate requires consecutive frames.")
    method=st.radio("Image source",["Webcam snapshot","Upload image"],horizontal=True)
    consent=st.checkbox("I own this image or have permission from the person pictured.")
    with st.container(border=True):
        raw=st.camera_input("Take a photo",disabled=not consent or model is None) if method=="Webcam snapshot" else st.file_uploader("Select a JPG or PNG",type=["jpg","jpeg","png"],disabled=not consent or model is None)
        if st.button("Analyze face",type="primary",disabled=not (raw and model and consent)):
            try:
                result, preview=model.assess(decode_image(raw.getvalue()))
                st.session_state.last_check=(result,cv2.cvtColor(preview,cv2.COLOR_BGR2RGB))
                st.session_state.checks.append({"Timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"Result":result["state"],"Name":result["name"],"Distance":result["distance"]})
            except Exception as e:
                st.error(f"Image analysis failed: {e}")
    if st.session_state.get("last_check") is not None:
        result, preview=st.session_state.last_check
        a,b=st.columns([1.3,1])
        with a:
            st.image(preview,caption="Analyzed frame",width="stretch")
        with b:
            with st.container(border=True):
                section("Recognition result")
                state=result["state"]
                if state=="Match": st.success("Registered face match")
                elif state=="Unknown": st.error("Unrecognized face")
                else: st.warning("No face detected")
                st.metric("LBPH distance",f"{result['distance']:.2f}" if result["distance"] is not None else "—")
                st.write("**Identity:**",result["name"] or "—")
                st.write("**Faces detected:**",result["faces"])
                st.caption("A distance below 60 is treated as a match. Distance is not a confidence percentage.")
        if st.button("Clear recognition result"):
            st.session_state.pop("last_check",None)
            st.rerun()
    st.divider()
    section("Decision simulator","Explore the original frame-confirmation rules without executing the model or sending commands.")
    a,b=st.columns(2)
    decision=a.radio("Hypothetical LBPH result",["Registered face","Unknown face","No face"])
    frames=b.slider("Consecutive frames",0,12,5)
    logic=GateLogic()
    events=[]
    state={"Registered face":"Match","Unknown face":"Unknown","No face":"No face"}[decision]
    for i in range(frames):
        result=logic.step(state,"Demo User" if state=="Match" else "Unknown",i*.1)
        if result: events.append(result)
    end=events[-1] if events else None
    if end=="Granted": st.success("SIMULATED GRANT • A would be sent after 5 matching frames.")
    elif end=="Denied": st.error("SIMULATED DENIAL • U would be sent after 10 unknown frames.")
    else: st.info("SIMULATION • Pending or no decision; no command would be sent.")
    st.caption("Assumes no earlier action within the 6-second cooldown. These examples never actuate a device or enter the actual access log.")

elif page=="Live gate":
    heading("Recognition monitor","Live gate","Start and stop a live camera feed, validate consecutive recognition frames and view access decisions in real time.")
    if model is None:
        st.warning("No model loaded. Go to Enrollment & model, upload trainer.yml and labels.json, and click Load model.")
    else:
        st.success(f"LBPH model ready • {model.details['samples']} samples • {model.details['people']} enrolled identities")
    st.info("Choose your laptop webcam or DroidCam Video (mobile camera). For real biometric data, use a private, access-controlled app. The USB connection is handled by your browser only and is optional.")
    show_browser_gate(model)
    st.divider()
    section("Live access decision history")
    browser_live_table(download=True)
    if LOCAL:
        with st.expander("Original local laptop monitor (optional)"):
            st.caption("Run the local gate_monitor.py separately if your browser cannot use USB serial.")
            st.code("python gate_monitor.py --simulate",language="bash")
            st.code("python gate_monitor.py --port COM10",language="bash")
            @st.fragment(run_every="1s")
            def live_view():
                try:
                    status=json.loads((RUNTIME/"status.json").read_text())
                except (OSError, ValueError):
                    status={}
                fresh=bool(status.get("running")) and 0<=time.time()-status.get("heartbeat",0)<5
                a,b=st.columns([1.4,1])
                with a:
                    with st.container(border=True):
                        section("Live camera")
                        if fresh and (RUNTIME/"preview.jpg").exists():
                            try: st.image((RUNTIME/"preview.jpg").read_bytes(),width="stretch")
                            except OSError: st.info("Waiting for the next frame…")
                        else:
                            st.markdown('<div class="fg-live-empty">No active camera feed</div>',unsafe_allow_html=True)
                        st.caption("Updated "+status.get("updated_at","—") if fresh else "Monitor process is stopped or not connected.")
                with b:
                    with st.container(border=True):
                        section("System state")
                        if fresh: st.success("Live monitor connected")
                        else: st.warning("Monitor offline")
                        st.write("**Mode:**",status.get("mode","Not running"))
                        st.write("**Serial:**","Connected" if fresh and status.get("serial_connected") else "Not connected")
                        st.write("**Current result:**",status.get("state","—") if fresh else "—")
                        st.write("**Identity:**",status.get("name") or "—" if fresh else "—")
                        val=status.get("distance")
                        st.metric("LBPH distance",f"{val:.1f}" if fresh and val is not None else "—")
                        st.progress(min(status.get("good",0)/CONFIRM_FRAMES,1) if fresh else 0,text="Matching frames / 5")
                        st.progress(min(status.get("bad",0)/DENY_FRAMES,1) if fresh else 0,text="Unknown frames / 10")
                        if status.get("error"): st.error(status["error"])
                last=status.get("last_event")
                if last and fresh:
                    st.info(f"Last decision: {last['decision']} • {last['name']} • {last['time']} • "+("Serial command sent (physical position unverified)" if last["serial_command_sent"] else "Simulation only"))
                if fresh:
                    logfile=PRIVATE/("access_log.csv" if status.get("serial_connected") else "simulation_log.csv")
                    if logfile.exists():
                        section("Latest monitor decisions")
                        log_table(read_logs(logfile).tail(5))
            live_view()

    st.warning("Academic prototype: no liveness detection or physical position feedback. Actual serial commands are optional and require explicit arming in the browser.")

elif page=="Access records":
    heading("Audit trail","Access records","Filter, inspect and export decisions made by the original gate workflow.")
    st.write("**Source:**",source)
    if st.button("Refresh records"): st.rerun()
    metrics(df)
    with st.container(border=True):
        section("Filter access history")
        a,b=st.columns(2)
        query=a.text_input("Search name",placeholder="Name or Unknown")
        outcome=b.multiselect("Decision",["Granted","Denied"],default=["Granted","Denied"])
        result=df[df.Name.str.contains(query,case=False,regex=False,na=False) & df.Status.isin(outcome)]
        st.caption(f"Showing {len(result)} of {len(df)} entries")
        log_table(result)
        st.download_button("Export filtered CSV",result.to_csv(index=False).encode(),"faceguard_access_records.csv","text/csv")
    with st.expander("Import a private access log"):
        st.warning("Only import records you are permitted to process. On a hosted application, uploaded data is sent to the hosting server. Keep personal logs local whenever possible.")
        up=st.file_uploader("access_log.csv",type=["csv"])
        if st.button("Import access log",disabled=up is None):
            try:
                imported=read_logs(io.BytesIO(up.getvalue()))
                if imported.empty: st.error("No valid Granted/Denied rows found.")
                else:
                    st.session_state.imported_logs=imported
                    st.rerun()
            except Exception as e: st.error(f"Could not import: {e}")
        if st.button("Return to default records"):
            st.session_state.pop("imported_logs",None)
            st.rerun()
    if get_gate().events:
        section("Live browser access decisions","Recognition decisions and serial write status, separate from historical imported logs.")
        browser_live_table(download=True)
    if st.session_state.checks:
        section("Browser recognition checks","Session-only checks; not physical gate access records.")
        st.dataframe(pd.DataFrame(st.session_state.checks),hide_index=True,width="stretch")
        if st.button("Clear browser checks"):
            st.session_state.checks=[]
            st.rerun()

elif page=="Enrollment & model":
    heading("Model laboratory","Enrollment & model","Inspect trained identities and model parameters, load a model, or train a new one from consented photos.")
    if model:
        details=model.details
        st.success(st.session_state.model_source)
        a,b,c=st.columns(3)
        a.metric("Registered identities",details["people"])
        b.metric("Training samples",details["samples"])
        c.metric("Grid",f"{details['grid_x']} × {details['grid_y']}")
        section("Enrolled identities")
        st.dataframe(pd.DataFrame(details["enrollment"]),hide_index=True,width="stretch")
        st.write(f"**LBPH parameters:** radius {details['radius']} • {details['neighbors']} neighbors")
    else:
        st.info("No biometric model is bundled with the public demo. The original project uses 80 training samples for one enrolled identity.")
    section("Load trained model")
    st.caption("Upload the original trainer.yml and corresponding labels.json. The model exists in this browser session, not in public source control.")
    st.warning("A trained face model contains biometric-derived information. Prefer the private local package. Do not upload it to a public deployment; use an access-controlled environment.")
    with st.container(border=True):
        f1=st.file_uploader("Trained LBPH model (trainer.yml)",type=["yml","yaml"])
        f2=st.file_uploader("Label map (labels.json)",type=["json"])
        if st.button("Load model",type="primary",disabled=not (f1 and f2)):
            try:
                st.session_state.model=load_model_bytes(f1.getvalue(),f2.getvalue())
                st.session_state.model_source="Imported session model"
                st.session_state.pop("last_check",None)
                st.rerun()
            except Exception as e: st.error(f"Model could not be loaded: {e}")
        if st.button("Reset to default model / unload imported model"):
            st.session_state.model=local_model()
            st.session_state.model_source="Private local model" if st.session_state.model else "No model loaded"
            st.session_state.pop("last_check",None)
            st.session_state.pop("trained_files",None)
            st.rerun()
        if st.session_state.get("local_error"): st.warning(st.session_state.local_error)
    st.divider()
    section("Train a new session model")
    st.write("Add photos by identity. Only the largest detected face is cropped and resized to 200 × 200, consistent with the original enrollment. Training a new model does not change the supplied local model.")
    if not LOCAL:
        st.warning("For privacy, enrollment is disabled in the public-safe package. Use the private local version for training.")
    else:
        name=st.text_input("Enrollee name",placeholder="Enter a registered person's name",max_chars=60)
        permitted=st.checkbox("I have permission to process and train on these face photos.")
        photos=st.file_uploader("Upload several face photos",type=["jpg","jpeg","png"],accept_multiple_files=True,disabled=not permitted)
        snap=st.camera_input("Or capture a sample",disabled=not permitted)
        if st.button("Add valid face samples",disabled=not (name.strip() and permitted and (photos or snap))):
            detector=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
            good,bad=0,0
            for photo in list(photos or [])+([snap] if snap else []):
                raw=photo.getvalue()
                sha=hashlib.sha256(raw).hexdigest()
                if sha in st.session_state.sample_hashes: continue
                if sum(len(v) for v in st.session_state.samples.values())>=400:
                    break
                try:
                    fr=decode_image(raw)
                    gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
                    faces=detector.detectMultiScale(gray,1.3,5,minSize=(100,100))
                    if not len(faces): bad+=1; continue
                    x,y,w,h=max(faces,key=lambda r:r[2]*r[3])
                    st.session_state.samples.setdefault(name.strip(),[]).append(cv2.resize(gray[y:y+h,x:x+w],FACE_SIZE))
                    st.session_state.sample_hashes.add(sha)
                    good+=1
                except Exception: bad+=1
            st.write(f"Added {good} unique samples; {bad} unusable images. Maximum 400 samples per session.")
        counts={k:len(v) for k,v in st.session_state.samples.items()}
        if counts:
            st.dataframe(pd.DataFrame({"Identity":list(counts),"Samples":list(counts.values())}),hide_index=True,width="stretch")
        st.caption("Original capture workflow targets 80 images per identity. This UI allows training from at least 5 distinct samples per identity for a limited demo; more diverse samples are recommended.")
        if st.button("Train LBPH model",disabled=not counts or min(counts.values())<5,type="primary"):
            try:
                labels={str(i):k for i,k in enumerate(sorted(counts))}
                imgs, ids=[],[]
                for ident,n in labels.items():
                    imgs.extend(st.session_state.samples[n]); ids.extend([int(ident)]*len(st.session_state.samples[n]))
                with tempfile.TemporaryDirectory() as td:
                    p=Path(td)/"trainer.yml"
                    rec=cv2.face.LBPHFaceRecognizer_create()
                    rec.train(imgs,np.array(ids,dtype=np.int32)); rec.write(str(p))
                    model_bytes=p.read_bytes(); label_bytes=json.dumps(labels).encode()
                    st.session_state.model=FaceModel(p,labels)
                st.session_state.model_source="New session model"
                st.session_state.trained_files=(model_bytes,label_bytes)
                st.session_state.pop("last_check",None)
                st.rerun()
            except Exception as e: st.error(f"Training failed: {e}")
        if st.session_state.get("trained_files"):
            a,b=st.columns(2)
            a.download_button("Download new trainer.yml",st.session_state.trained_files[0],"trainer.yml",mime="application/yaml")
            b.download_button("Download new labels.json",st.session_state.trained_files[1],"labels.json",mime="application/json")
        if st.button("Clear enrollment samples"):
            st.session_state.samples={}; st.session_state.sample_hashes=set(); st.rerun()

else:
    heading("Technical documentation","Project details","Explain the full pipeline, implementation and limitations directly from the dashboard.")
    with st.container(border=True):
        section("Project objective")
        st.write("Automate access decisions by detecting and matching a person's face against enrolled identities, confirming repeated recognition across frames, issuing the appropriate command to an ESP8266 and recording the decision with a timestamp.")
        draw_pipeline()
    a,b=st.columns(2)
    with a.container(border=True):
        section("Software stack")
        st.markdown("- Python: application and processing logic\n- OpenCV Haar Cascade: frontal face detection\n- OpenCV LBPH: local binary pattern histograms\n- Streamlit: browser dashboard\n- PySerial / Web Serial: hardware interfaces\n- CSV and JSON: access history and ID mapping")
    with b.container(border=True):
        section("Decision policy")
        st.table(pd.DataFrame({"Parameter":["Face size","LBPH threshold","Match confirmation","Unknown confirmation","Cooldown","Serial rate"],"Setting":["200 × 200 pixels","distance < 60","5 consecutive same-identity frames","10 consecutive unknown frames","6 seconds","9600 baud"]}))
    section("Hardware interaction")
    a,b=st.columns(2)
    with a.container(border=True):
        st.success("A — Authorized")
        st.write("Sent after five qualifying frames and the cooldown; append a Granted record if the command was written.")
    with b.container(border=True):
        st.error("U — Unknown")
        st.write("Sent after ten unknown frames and the cooldown; append a Denied record if the command was written.")
    section("Project file responsibilities")
    st.table(pd.DataFrame([("capture.py","Original script: capture 80 cropped grayscale samples per person."),
                           ("train.py","Original script: train LBPH and export model and labels."),
                           ("run.py","Original script: recognize, validate frames, send A/U and log events."),
                           ("trainer.yml","Trained LBPH model, containing biometric-derived features."),
                           ("labels.json","Mapping from model IDs to enrolled names."),
                           ("access_log.csv","Name, timestamp and access decision."),
                           ("app.py / core.py","Dashboard and shared recognition logic."),
                           ("gate_monitor.py","Local live camera and serial monitoring."),
                           ("browser_gate.py","Browser camera, real session-based recognition, optional Web Serial hardware bridge.")],columns=["File","Purpose"]))
    section("Testing and limitations")
    st.markdown("- The supplied model contains 80 samples and one identity. Training samples alone are not a held-out test set.\n- The grant rate describes logged access outcomes; it is not recognition accuracy.\n- Single-face matching cannot prove liveness; printed images or replay attacks may fool this prototype.\n- Lighting, camera pose and distance can affect detection and LBPH distance.\n- The ESP8266 firmware and full wiring were not supplied. The project sends serial commands but does not verify physical gate position.\n- Keep enrolled images, labels, model, logs and live feed private. Deploy only demo assets publicly.")
    with st.expander("Examiner demonstration checklist",expanded=True):
        st.markdown("1. Open Overview and explain current data source.\n2. Open Enrollment & model and show real trained sample count.\n3. Capture a permitted face in Face verification, then explain threshold/distance.\n4. Explore both grant and deny cases in the decision simulator.\n5. Show Live gate with a browser camera. Optionally connect a supported USB serial device and explicitly arm it for a supervised prototype demonstration.\n6. Filter and export Access records; distinguish grant rate from accuracy.")

st.divider()
st.caption("FaceGuard • Academic prototype | Live browser recognition • optional USB • hardware state unverified.")
