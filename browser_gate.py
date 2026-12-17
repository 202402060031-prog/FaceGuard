"""Session-scoped browser camera monitor and optional Web Serial bridge.

No camera or USB access is attempted on the Streamlit server. The component
sends one compressed camera frame at a time, waits for a real LBPH result,
and optionally writes A/U from the user's own browser after explicit arming.
"""
import base64, math, time, tempfile
from pathlib import Path
from datetime import datetime
import streamlit as st
from streamlit.components.v1 import declare_component
from core import GateLogic, decode_image, THRESHOLD, CONFIRM_FRAMES, DENY_FRAMES, COOLDOWN

MAX_EVENTS=500
MAX_FRAME_CHARS=1_500_000
MAX_GAP=5.0

class BrowserGate:
    """One recognition state machine per Streamlit session, never shared."""
    def __init__(self):
        self.logic=GateLogic()
        self.run_id=None
        self.last_seq=-1
        self.last_frame=None
        self.model_id=None
        self.armed=False
        self.ack=None
        self.events=[]
        self.seen=set()
        self.seen_order=[]
    def reset(self):
        self.logic.good=self.logic.bad=0
        self.logic.last_name=None
        self.last_frame=None
    def process(self, msg, model, now=None):
        if not isinstance(msg,dict):
            return False
        ident=msg.get("id")
        if not isinstance(ident,str) or len(ident)>180 or ident in self.seen:
            return False
        self.seen.add(ident)
        self.seen_order.append(ident)
        if len(self.seen_order)>2000:
            self.seen.discard(self.seen_order.pop(0))
        self.ack={"id":ident, "kind":msg.get("kind")}
        kind=msg.get("kind")
        run=msg.get("run")
        if kind=="stop":
            self.reset()
            self.run_id=None
            return True
        if kind=="serial_report":
            event_id=msg.get("decision_id")
            status=msg.get("status")
            if status not in {"Command written","Write failed","Not sent (disarmed)"}:
                status="Write status unknown"
            for e in reversed(self.events):
                if e["id"]==event_id and e["Serial"]=="Pending browser write":
                    e["Serial"]=status
                    break
            return True
        if kind!="frame":
            self.ack["error"]="Invalid frame message."
            return True
        try:
            seq=msg.get("seq")
            if not isinstance(run,str) or len(run)>100 or not isinstance(seq,int) or seq<0:
                raise ValueError("Invalid camera session.")
            if model is None:
                raise ValueError("Load a model in Enrollment & model first.")
            now=time.monotonic() if now is None else now
            if run!=self.run_id or id(model)!=self.model_id:
                self.reset()
                self.run_id,self.last_seq,self.model_id=run,-1,id(model)
            if seq<=self.last_seq:
                raise ValueError("Duplicate or out-of-order camera frame.")
            if self.last_frame is not None and (now-self.last_frame>MAX_GAP or seq!=self.last_seq+1):
                self.reset()
            armed=msg.get("armed") is True
            if armed != self.armed:
                self.reset()
                self.armed=armed
            self.last_frame,self.last_seq=now,seq
            encoded=msg.get("jpeg")
            if not isinstance(encoded,str) or len(encoded)>MAX_FRAME_CHARS:
                raise ValueError("Invalid or oversized image frame.")
            raw=base64.b64decode(encoded,validate=True)
            result,_=model.assess(decode_image(raw))
            state=result["state"]
            name=result["name"]
            dist=result["distance"]
            dist=round(float(dist),2) if dist is not None and math.isfinite(float(dist)) else None
            faces=int(result["faces"])
            # Fail closed when more than one person is detected; do not authorize
            # based on the largest face in a group.
            if faces>1:
                self.reset()
                self.ack.update(state="Multiple faces",name=None,distance=None,faces=faces,
                                good=0,bad=0,decision=None,command=None)
                return True
            next_good=(self.logic.good+1 if self.logic.last_name==name else 1) if state=="Match" else 0
            next_bad=self.logic.bad+1 if state=="Unknown" else 0
            decision=self.logic.step(state,name,now)
            command=None
            event_id=None
            if decision:
                event_id=ident
                command=("A" if decision=="Granted" else "U") if armed else None
                event={"id":event_id,"Timestamp":datetime.now().astimezone().isoformat(timespec="seconds"),
                       "Name":name or "Unknown","Decision":decision,"LBPH distance":dist,
                       "Serial":"Pending browser write" if command else "Not sent (monitor only)"}
                self.events.append(event)
                self.events[:]=self.events[-MAX_EVENTS:]
            self.ack.update(state=state,name=name,distance=dist,faces=faces,
                            good=min(next_good,CONFIRM_FRAMES),bad=min(next_bad,DENY_FRAMES),
                            decision=decision,decision_id=event_id,command=command)
        except Exception as exc:
            self.reset()
            self.ack.update(error=str(exc)[:250],state="Paused",good=0,bad=0,command=None)
        return True

@st.cache_resource
def _component_path():
    p=Path(tempfile.mkdtemp(prefix="faceguard_live_ui_"))
    (p/"index.html").write_text(_HTML,encoding="utf-8")
    return str(p)

def get_gate():
    if "live_browser_engine" not in st.session_state:
        st.session_state.live_browser_engine=BrowserGate()
    return st.session_state.live_browser_engine

def show_browser_gate(model):
    engine=get_gate()
    comp=declare_component("faceguard_browser_camera",path=_component_path())
    msg=comp(ack=engine.ack, model_ready=model is not None,
             threshold=THRESHOLD, confirm=CONFIRM_FRAMES, deny=DENY_FRAMES,
             cooldown=COOLDOWN, key="faceguard_browser_camera_v2", default=None)
    if engine.process(msg,model):
        # Pass the response back to the same component instance. The browser
        # sends the next frame only after the matching acknowledgment.
        st.rerun()
    return engine

_HTML=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:14px system-ui,-apple-system,Segoe UI,sans-serif;color:#17283d} .shell{background:#fff;border:1px solid #dfe6ed;border-radius:15px;padding:18px}
h2,h3,p{margin:0}h2{font-size:20px}h3{font-size:15px}.muted{font-size:12px;color:#61758b;line-height:1.55}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:12px 0}.toolbar select{flex:1;min-width:170px;max-width:380px}
select,button{font:inherit;padding:10px 12px;border:1px solid #ced8e4;border-radius:8px;background:white;color:#14263c;font-weight:600}button{cursor:pointer}button:hover{background:#f0f7f8}button:disabled{opacity:.45;cursor:not-allowed}button.primary{color:white;background:#087f8c;border-color:#087f8c}button.primary:hover{background:#096a76}button.stop{color:#a33c36}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:16px;margin:14px 0}.camera{position:relative;overflow:hidden;aspect-ratio:4/3;background:#14263c;border-radius:12px;display:grid;place-items:center;color:#c5d3e1;text-align:center}
video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none} .camera.live video{display:block} .camera.live .empty{display:none}
.badge{font-size:11px;font-weight:700;letter-spacing:.04em;border-radius:99px;padding:5px 10px;display:inline-block;background:#eef2f6;color:#4b5f73}.badge.live{background:#dff3eb;color:#08734f}.badge.error{background:#fde8e7;color:#a73731}
.camera .badge{position:absolute;top:12px;left:12px;z-index:1}.camera .empty{padding:24px;max-width:280px}
.panel{border:1px solid #e4e9ef;border-radius:12px;padding:15px;display:flex;flex-direction:column;gap:12px}.panel p{line-height:1.3}
.state{font-size:22px;font-weight:750;line-height:1.1;word-break:break-word}.state.match{color:#08734f}.state.deny{color:#b0433c}
.stat{display:grid;grid-template-columns:1fr 1fr;gap:8px}.cell{padding:10px;background:#f4f7fb;border-radius:8px;min-width:0}.cell .val{font-size:18px;font-weight:730;overflow-wrap:anywhere}.label{font-size:11px;font-weight:650;color:#687d92;text-transform:uppercase;letter-spacing:.05em;margin-bottom:5px}
.bar{height:8px;background:#e7edf3;overflow:hidden;border-radius:4px;margin-top:5px}.bar b{display:block;height:100%;background:#0e9384;width:0;transition:width .2s}.bar.bad b{background:#d86a61}
.msg{padding:10px 12px;border-radius:9px;background:#f0f6f8;color:#31556a;font-size:13px;line-height:1.4;min-height:38px}.msg.err{background:#fce9e7;color:#9b3b35}.msg.ok{background:#e5f4eb;color:#126c4b}.serial{border-top:1px solid #e4e9ef;padding-top:13px}
label.check{display:flex;align-items:flex-start;gap:7px;font-size:13px;line-height:1.45}input[type=checkbox]{accent-color:#087f8c;width:16px;height:16px;flex:none;margin-top:2px}.serial .toolbar{margin:10px 0}.arm{border:1px solid #f3dcbc;background:#fff8e8;color:#714c14;border-radius:8px;padding:9px 10px}.hide{display:none}
@media(max-width:680px){.grid{grid-template-columns:1fr}.shell{padding:12px}.toolbar button{flex:1}.toolbar select{max-width:100%}.camera{aspect-ratio:4/3}}
</style></head><body>
<div class="shell">
<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap"><div><h2>Browser live recognition</h2><p class="muted">Real LBPH inference on successive camera frames</p></div><span class="badge" id="connection">WAITING</span></div>
<div style="margin-top:12px"><label class="check"><input id="consent" type="checkbox">I have permission to process the faces shown. Camera frames will be sent to the app server; only use a private, access-controlled deployment.</label></div>
<div class="toolbar">
<select id="cameras" aria-label="Camera"><option value="">Default camera</option></select>
<button class="primary" id="start" disabled>Start camera</button><button class="stop" id="stop" disabled>Stop camera</button>
</div>
<div class="grid">
<div class="camera" id="preview"><span id="camBadge" class="badge">OFFLINE</span><video id="video" muted playsinline autoplay></video><div class="empty">Camera is off. Select a camera and press Start.</div></div>
<div class="panel">
<p class="label">Recognition status</p><div class="state" id="state">Waiting for camera</div>
<div class="stat"><div class="cell"><div class="label">Identity</div><div class="val" id="name">—</div></div><div class="cell"><div class="label">LBPH distance</div><div class="val" id="distance">—</div></div></div>
<div><div class="muted" id="goodText">Matching frames 0 / 5</div><div class="bar"><b id="goodBar"></b></div></div>
<div><div class="muted" id="badText">Unknown frames 0 / 10</div><div class="bar bad"><b id="badBar"></b></div></div>
<div class="msg" id="decision">No decision yet.</div>
<p class="muted">A distance below 60 is a match. Access requires 5 matching or 10 unknown frames; 6-second cooldown.</p>
</div></div>
<p id="status" class="msg" role="status" aria-live="polite">Load your existing LBPH model to begin.</p>
<div class="serial">
<h3>ESP8266 USB connection (optional)</h3><p class="muted">Default: recognition monitoring only; no hardware command is sent. USB requires a compatible desktop Chromium browser and explicit device permission.</p>
<div class="toolbar"><button id="connect" disabled>Connect ESP8266</button><button id="disconnect" disabled>Disconnect</button><span id="serialStatus" class="badge">NOT CONNECTED</span></div>
<label class="check arm"><input id="arm" type="checkbox" disabled>I am testing a safe, supervised prototype and enable automatic A/U serial commands. No physical gate-position confirmation is available.</label>
<p id="serialMsg" class="muted" style="margin-top:8px">Do not leave the prototype unattended. No liveness detection or production security guarantees.</p>
</div>
</div>
<canvas id="canvas" hidden></canvas>
<script>
"use strict";
const $=id=>document.getElementById(id);
const video=$("video"), canvas=$("canvas");
const send=(type,payload={})=>window.parent.postMessage({isStreamlitMessage:true,type,...payload},"*");
const setValue=value=>send("streamlit:setComponentValue",{value,dataType:"json"});
const resize=()=>send("streamlit:setFrameHeight",{height:Math.ceil(document.body.scrollHeight)+4});
let ready=false, modelReady=false, stream=null, starting=false, running=false, run="",seq=0, pending=null, nextTimer=null, timeoutTimer=null;
let port=null,writer=null,connecting=false,confirmCount=5,denyCount=10,acked=new Set(), alive=true;
const uid=()=>globalThis.crypto?.randomUUID?.() || Date.now().toString(36)+"-"+Math.random().toString(36).slice(2);
const setMsg=(node,msg,mode="")=>{node.textContent=msg;node.className="msg"+(mode?" "+mode:"")};
const serialPossible=()=>{
 try{return window.isSecureContext && !!navigator.serial && (!document.featurePolicy || document.featurePolicy.allowsFeature("serial"))}
 catch{return false}
};
function updateControls(){
 $("start").disabled=!ready||!modelReady||!$("consent").checked||running||starting;
 $("stop").disabled=!running&&!starting;
 $("cameras").disabled=running||starting;
 $("connect").disabled=!serialPossible()||connecting||!!port||!modelReady;
 $("disconnect").disabled=!port;
 $("arm").disabled=!writer||!running||!$("consent").checked;
 if($("arm").disabled)$("arm").checked=false;
 if(!serialPossible())$("serialMsg").textContent="USB serial is unsupported or blocked by this page/browser. Use recognition-only mode, or the original local monitor for hardware.";
}
function gateArmed(){return !!writer && $("arm").checked && running && $("consent").checked && document.visibilityState==="visible"}
function showResult(a){
 const state=a.state||"Waiting";
 $("state").textContent=state==="Match"?"Registered face":state==="Unknown"?"Unknown face":state;
 $("state").className="state"+(state==="Match"?" match":state==="Unknown"?" deny":"");
 $("name").textContent=a.name||"—";
 $("distance").textContent=typeof a.distance==="number"?a.distance.toFixed(1):"—";
 const g=Math.min(a.good||0,confirmCount),b=Math.min(a.bad||0,denyCount);
 $("goodText").textContent="Matching frames "+g+" / "+confirmCount;
 $("badText").textContent="Unknown frames "+b+" / "+denyCount;
 $("goodBar").style.width=(100*g/confirmCount)+"%";$("badBar").style.width=(100*b/denyCount)+"%";
 if(a.decision)setMsg($("decision"),"Access "+a.decision.toLowerCase()+(a.command?" • serial pending":" • monitor only"),a.decision==="Granted"?"ok":"err");
}
async function listCameras(){
 try{
 const devices=await navigator.mediaDevices.enumerateDevices(), select=$("cameras"), old=select.value;
 select.replaceChildren(new Option("Default camera",""));
 devices.filter(d=>d.kind==="videoinput").forEach((d,i)=>select.add(new Option(d.label||"Camera "+(i+1),d.deviceId)));
 if([...select.options].some(x=>x.value===old))select.value=old;
 }catch{}
}
function cancelPending(){
 clearTimeout(nextTimer);clearTimeout(timeoutTimer);pending=null;
}
function sendMessage(msg){
 if(!alive)return;
 pending={id:msg.id, at:Date.now(), kind:msg.kind};
 setValue(msg);
 clearTimeout(timeoutTimer);
 timeoutTimer=setTimeout(()=>{
 if(pending?.id===msg.id){
   if(msg.kind==="stop"){pending=null;return}
   stopCamera(false);setMsg($("status"),"Server did not acknowledge a frame. Camera stopped; no further command will be sent. Start again.", "err")
 }
 },10000)
}
function schedule(){clearTimeout(nextTimer);if(running&&!pending)nextTimer=setTimeout(capture,450)}
function capture(){
 if(!running||pending||!stream)return;
 if(document.visibilityState!=="visible"){stopCamera(true);return}
 if(video.readyState<2||!video.videoWidth){schedule();return}
 const scale=Math.min(1,640/video.videoWidth);
 canvas.width=Math.max(1,Math.round(video.videoWidth*scale));canvas.height=Math.max(1,Math.round(video.videoHeight*scale));
 try{
 canvas.getContext("2d",{alpha:false}).drawImage(video,0,0,canvas.width,canvas.height);
 const jpeg=canvas.toDataURL("image/jpeg",.72).split(",")[1];
 sendMessage({kind:"frame",id:run+":"+seq,run,seq:seq++,jpeg,armed:gateArmed()});
 }catch(e){stopCamera(true);setMsg($("status"),"Could not read camera frame: "+e.message,"err")}
}
async function startCamera(){
 if(running||starting||!modelReady||!$("consent").checked)return;
 starting=true;updateControls();setMsg($("status"),"Requesting camera permission…");
 const token=uid();run=token;
 try{
 if(!navigator.mediaDevices?.getUserMedia)throw Error("Camera API unavailable in this browser.");
 const id=$("cameras").value;
 const s=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:640},height:{ideal:480},...(id?{deviceId:{exact:id}}:{})}});
 if(run!==token||!starting||!$("consent").checked){s.getTracks().forEach(t=>t.stop());return}
 stream=s;video.srcObject=s;await video.play();
 if(run!==token||!starting){s.getTracks().forEach(t=>t.stop());return}
 running=true;starting=false;seq=0;cancelPending();
 stream.getVideoTracks().forEach(t=>t.addEventListener("ended",()=>{if(running){stopCamera(true);setMsg($("status"),"Camera disconnected.","err")}}));
 $("preview").classList.add("live");$("camBadge").className="badge live";$("camBadge").textContent="LIVE";$("connection").className="badge live";$("connection").textContent="RUNNING";
 $("decision").className="msg";$("decision").textContent="Waiting for consecutive frames.";
 setMsg($("status"),"Camera running. Sending sampled frames for real recognition.");
 showResult({state:"Analyzing…"});listCameras();updateControls();schedule();
 }catch(e){if(run===token){stopCamera(true);setMsg($("status"),"Camera failed: "+e.message+". Check permissions and close other camera apps.","err")}}
}
function stopCamera(notify=true){
 const old=run;run=uid();running=false;starting=false;$("arm").checked=false;cancelPending();
 if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;canvas.width=canvas.height=1;
 $("preview").classList.remove("live");$("camBadge").className="badge";$("camBadge").textContent="OFFLINE";$("connection").className="badge";$("connection").textContent="STOPPED";
 showResult({state:"Camera stopped"});setMsg($("decision"),"No active decision.");setMsg($("status"),"Camera stopped. Hardware commands disabled.");updateControls();
 if(notify&&old)sendMessage({kind:"stop",id:uid(),run:old})
}
async function connectSerial(){
 if(!serialPossible()||port||connecting)return;
 connecting=true;updateControls();
 try{
 const selected=await navigator.serial.requestPort();
 await selected.open({baudRate:9600});
 if(!alive){try{await selected.close()}catch{}return}
 port=selected;writer=port.writable.getWriter();
 $("serialStatus").className="badge live";$("serialStatus").textContent="USB CONNECTED";
 $("serialMsg").textContent="9600 baud connection open. Hardware remains disarmed until you tick the checkbox.";
 }catch(e){if(port){try{await port.close()}catch{}port=null}writer=null;$("serialMsg").textContent="USB connection failed: "+e.message+". Close Arduino Serial Monitor or Python if it uses the port."}
 finally{connecting=false;updateControls()}
}
async function disconnectSerial(){
 $("arm").checked=false;const w=writer,p=port;writer=null;port=null;
 try{if(w)w.releaseLock()}catch{}
 try{if(p)await p.close()}catch{}
 $("serialStatus").className="badge";$("serialStatus").textContent="NOT CONNECTED";$("serialMsg").textContent="USB disconnected; recognition monitoring can continue.";updateControls();
}
async function handleAck(a){
 if(!a||!pending||a.id!==pending.id||acked.has(a.id))return;
 acked.add(a.id);if(acked.size>1200)acked.delete(acked.values().next().value);
 clearTimeout(timeoutTimer);const p=pending;pending=null;
 if(p.kind==="stop")return;
 if(p.kind==="serial_report"){schedule();return}
 if(!running)return;
 if(a.error){stopCamera(true);setMsg($("status"),"Recognition paused: "+a.error,"err");return}
 showResult(a);
 setMsg($("status"),"Recognition running • "+new Date().toLocaleTimeString());
 if(a.command&&a.decision_id){
 let report="Not sent (disarmed)";
 if((a.command==="A"||a.command==="U")&&gateArmed()&&Date.now()-p.at<5000){
 try{
 await writer.write(new TextEncoder().encode(a.command));
 report="Command written";
 $("serialMsg").textContent="Command "+a.command+" written successfully. Physical gate position is not confirmed.";
 }catch(e){report="Write failed";$("arm").checked=false;$("serialMsg").textContent="Write failed: "+e.message+". Hardware disarmed."}
 }
 if(running){setMsg($("decision"),"Access "+a.decision.toLowerCase()+" • "+report,a.decision==="Granted"?"ok":"err");
 sendMessage({kind:"serial_report",id:uid(),run,decision_id:a.decision_id,status:report});return}
 }
 schedule()
}
window.addEventListener("message",e=>{
 if(e.source!==window.parent||e.data?.type!=="streamlit:render")return;
 const a=e.data.args||{};
 ready=true;modelReady=!!a.model_ready;confirmCount=a.confirm||5;denyCount=a.deny||10;
 if(!modelReady){if(running||starting)stopCamera(true);setMsg($("status"),"Load trainer.yml and labels.json in Enrollment & model first.","err")}
 else if(!running&&!starting&&!pending)setMsg($("status"),"Model ready. Select your camera and grant consent to start.");
 updateControls();handleAck(a.ack);resize()
});
$("consent").addEventListener("change",()=>{if(!$("consent").checked&&(running||starting))stopCamera(true);updateControls()});
$("start").onclick=startCamera;$("stop").onclick=()=>stopCamera(true);
$("connect").onclick=connectSerial;$("disconnect").onclick=disconnectSerial;
$("arm").onchange=()=>{$("serialMsg").textContent=$("arm").checked?"ARMED: actual A/U commands may be sent after frame confirmation.":"Disarmed: no hardware commands."};
document.addEventListener("visibilitychange",()=>{if(document.visibilityState!=="visible"&&(running||starting))stopCamera(true)});
navigator.serial?.addEventListener?.("disconnect",()=>{if(port)disconnectSerial()});
window.addEventListener("pagehide",()=>{alive=false;stopCamera(false);disconnectSerial()});
if(navigator.mediaDevices){listCameras();navigator.mediaDevices.addEventListener?.("devicechange",listCameras)}
window.addEventListener("load",resize);new ResizeObserver(resize).observe(document.body);
send("streamlit:componentReady",{apiVersion:1});resize();updateControls();
</script></body></html>"""
