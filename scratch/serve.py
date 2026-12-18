"""The scratch vision service: one camera, shown in a page, with the people in it found.

ffmpeg reads the camera's RTSP stream and writes JPEG frames; this keeps the newest one and sends it to every open
page as an MJPEG stream (multipart/x-mixed-replace), which a plain <img> plays.

A second thread finds the people in the newest frame (YOLO, on the GPU) a few times a second, on its own clock, so a
slow look never holds the video back. `GET /people` gives the last result; the page draws it over the video.

Recording on movement is `record.py`: it watches the same live frames and records the camera's full stream;
`GET /record` gives its state, shown in the page's column.

    .venv/bin/python scratch/serve.py     (SCRATCH_CAMERA=rtsp://… in scratch/.env)  → http://<box>:8131/
"""
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import record

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.getenv("SCRATCH_PORT", "8131"))
CAMERA = os.environ["SCRATCH_CAMERA"]
FPS = os.getenv("SCRATCH_FPS", "10")
# Person finding. Model `s` because the smallest (`n`) found a seated person in 3 of 12 frames, `s` in 12 of 12
# (measured by the old service in the sala, at 960). HIP_VISIBLE_DEVICES=1 in the unit puts it on GPU 1.
MODEL = os.getenv("SCRATCH_MODEL", os.path.join(HERE, "..", "yolov8s.pt"))
SIZE = int(os.getenv("SCRATCH_SIZE", "960"))          # the width the model looks at
DETECT_FPS = float(os.getenv("SCRATCH_DETECT_FPS", "5"))
MIN_SCORE = float(os.getenv("SCRATCH_MIN_SCORE", "0.35"))
DEVICE = os.getenv("SCRATCH_DEVICE", "cuda")
# The camera's full stream (2304×1296) for recording; the live view uses the small one.
RECORD_STREAM = os.getenv("SCRATCH_RECORD_STREAM") or CAMERA.replace("/stream2", "/stream1")

PAGE = b"""<!doctype html><meta charset=utf-8><title>vision scratch</title>
<style>
body{margin:0;background:#111;color:#eee;font:14px system-ui;display:flex;gap:16px;align-items:center;justify-content:center;height:100vh}
#v{position:relative}img{display:block;max-width:calc(100vw - 240px);max-height:96vh}
canvas{position:absolute;inset:0;width:100%;height:100%}
#s{width:200px;align-self:center}#s div{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #333}
#s b{font-variant-numeric:tabular-nums}
</style>
<div id=v><img id=i src="/stream" alt="camera"><canvas id=c></canvas></div><div id=s></div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),s=document.getElementById('s');
const row=(k,v)=>`<div><span>${k}</span><b>${v}</b></div>`;
async function tick(){
  try{
    const [r,k]=await Promise.all([fetch('/people').then(x=>x.json()),fetch('/record').then(x=>x.json())]);
    c.width=r.width||1;c.height=r.height||1;x.clearRect(0,0,c.width,c.height);
    x.lineWidth=Math.max(2,c.width/400);x.font=(c.width/50|0)+'px system-ui';
    for(const p of r.people){const[a,b,e,f]=p.box;
      x.strokeStyle='#3f3';x.strokeRect(a,b,e-a,f-b);x.fillStyle='#3f3';x.fillText(p.score.toFixed(2),a+4,b+c.width/45);}
    s.innerHTML=row('personas',r.people.length)+row('ms por mirada',r.ms)+row('hace',(Date.now()/1000-r.at).toFixed(1)+' s')
      +row('seguridad',r.people.map(p=>p.score.toFixed(2)).join(' ')||'\\u2014')
      +row('movimiento',(k.share*100).toFixed(1)+'%'+(k.moving?' \\u25cf':''))
      +row('grabando',k.recording?'s\\u00ed':'no')+row('clips hoy',k.clips_today)
      +`<div${k.low_disk?' style="color:#f55"':''}><span>disco libre</span><b>${k.free_gb} GB</b></div>`;
  }catch(e){s.innerHTML=row('sin respuesta','');}
  setTimeout(tick,200);
}
tick();
</script>"""

frame = b""                       # the newest JPEG
seen = threading.Condition()      # pages wait here for the next one
found = {"at": 0, "ms": 0, "width": 0, "height": 0, "people": []}   # the last look


def camera():
    """Keep ffmpeg running and cut its output into JPEGs (each starts FFD8 and ends FFD9)."""
    global frame
    while True:
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", CAMERA,
                              "-an", "-r", FPS, "-f", "mjpeg", "-q:v", "5", "pipe:1"],
                             stdout=subprocess.PIPE)
        buf = b""
        while chunk := p.stdout.read(65536):
            buf += chunk
            while (start := buf.find(b"\xff\xd8")) >= 0 and (end := buf.find(b"\xff\xd9", start)) >= 0:
                with seen:
                    frame = buf[start:end + 2]
                    seen.notify_all()
                buf = buf[end + 2:]
        p.wait()
        print(f"[scratch] camera stream ended (ffmpeg {p.returncode}); again in 5 s", flush=True)
        time.sleep(5)


def people():
    """Find the people in the newest frame, DETECT_FPS times a second at most."""
    global found
    import cv2
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(MODEL)
    print(f"[scratch] people: {os.path.basename(MODEL)} at {SIZE} on {DEVICE}, {DETECT_FPS:g}/s", flush=True)
    last = b""
    while True:
        t0 = time.time()
        jpeg = frame
        if jpeg and jpeg is not last:
            last = jpeg
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            t = time.time()
            r = model.predict(img, imgsz=SIZE, classes=[0], conf=MIN_SCORE, device=DEVICE, verbose=False)[0]
            ms = round((time.time() - t) * 1000)
            found = {"at": t0, "ms": ms, "width": img.shape[1], "height": img.shape[0],
                     "people": [{"box": [round(v) for v in b.xyxy[0].tolist()], "score": round(float(b.conf[0]), 2)}
                                for b in r.boxes]}
        time.sleep(max(0.0, 1 / DETECT_FPS - (time.time() - t0)))


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/people":
            body = json.dumps(found).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/record":
            body = json.dumps(record.state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    with seen:
                        seen.wait(5)
                        jpeg = frame
                    if jpeg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                                         + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass   # the page was closed
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=camera, daemon=True).start()
    threading.Thread(target=people, daemon=True).start()
    record.start(lambda: frame, RECORD_STREAM)
    print(f"[scratch] one camera, page on :{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Page).serve_forever()
