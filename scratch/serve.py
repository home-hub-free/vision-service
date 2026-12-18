"""The scratch vision service: one camera, shown in a page, with the people in it found.

Its parts, each on its own clock, so none holds another back:

  camera   ffmpeg decodes the RTSP stream once and hands over raw frames; only the newest is kept.
  people   YOLO, on the GPU, looks at the newest frame a few times a second. GET /people gives the last look.
  page     GET / shows the video with the people drawn over it. A frame becomes a JPEG only when a page is
           watching, once, however many pages are open.
  record   recording when somebody is there or something moves (record.py): the camera's full stream, kept in clips.
           GET /record gives its state, shown in the page's column.

The recording's own parts (the recorder and the keeper) take the process down when they fail, and systemd starts it
again: never a page that looks alive over a dead recording. The parts that only watch (the live camera, the people
finder, the movement) start themselves again instead, 30 s later: while one is down nobody is watching, so the
recording keeps everything, and a broken GPU never stops the recording.

    .venv/bin/python scratch/serve.py     (SCRATCH_CAMERA=rtsp://… in scratch/.env)  → http://<box>:8131/
"""
import json
import os
import re
import select
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import record

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.getenv("SCRATCH_PORT", "8131"))
CAMERA = os.environ["SCRATCH_CAMERA"]
FPS = os.getenv("SCRATCH_FPS", "10")
WIDTH, HEIGHT = 1280, 720         # the sub-stream's own size; ffmpeg scales to it if the camera ever sends another
SILENCE_S = 10                    # a camera that sends nothing for this long is connected to again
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
    c.width=r.width;c.height=r.height;
    const live=r.age!==null&&r.age<3;
    x.lineWidth=Math.max(2,c.width/400);x.font=(c.width/50|0)+'px system-ui';
    if(live)for(const p of r.people){const[a,b,e,f]=p.box;
      x.strokeStyle='#3f3';x.strokeRect(a,b,e-a,f-b);x.fillStyle='#3f3';x.fillText(p.score.toFixed(2),a+4,b+c.width/45);}
    s.innerHTML=row('personas',live?r.people.length:'sin imagen')+row('ms por mirada',r.ms)
      +row('hace',r.age===null?'\\u2014':r.age.toFixed(1)+' s')
      +row('seguridad',live&&r.people.map(p=>p.score.toFixed(2)).join(' ')||'\\u2014')
      +row('movimiento',(k.share*100).toFixed(1)+'%'+(k.moving?' \\u25cf':''))
      +row('grabando',!k.writing?'sin se\\u00f1al':k.recording?'s\\u00ed':'no')+row('clips hoy',k.clips_today)
      +`<div${k.low_disk?' style="color:#f55"':''}><span>disco libre</span><b>${k.free_gb} GB</b></div>`;
  }catch(e){x.clearRect(0,0,c.width,c.height);s.innerHTML=row('sin respuesta','');}
  setTimeout(tick,200);
}
tick();
</script>"""


class Frame:
    """One picture from the camera, as ffmpeg decoded it (YUV 4:2:0), and when it arrived."""

    def __init__(self, yuv):
        self.at = time.time()
        self._yuv = yuv
        self._jpeg = None
        self._lock = threading.Lock()

    def image(self):
        """The picture as OpenCV and YOLO read it (BGR)."""
        return cv2.cvtColor(np.frombuffer(self._yuv, np.uint8).reshape(HEIGHT * 3 // 2, WIDTH), cv2.COLOR_YUV2BGR_I420)

    def grey(self):
        """The picture a quarter the size, in grey, for seeing movement: its brightness as it came, with no colour to undo."""
        y = np.frombuffer(self._yuv, np.uint8, WIDTH * HEIGHT).reshape(HEIGHT, WIDTH)
        small = cv2.resize(y, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        return cv2.convertScaleAbs(small, alpha=255 / 219, beta=-16 * 255 / 219)   # video's 16-235 to 0-255

    def jpeg(self):
        """The picture for a page: made for the first page that asks, shared with the rest."""
        with self._lock:
            if self._jpeg is None:
                self._jpeg = cv2.imencode(".jpg", self.image(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            return self._jpeg


newest = None                     # the newest Frame
arrived = threading.Condition()   # notified when there is another
found = {"at": None, "ms": 0, "width": WIDTH, "height": HEIGHT, "people": []}   # the last look; `at` is its frame's


def next_frame(after, timeout=None):
    """Wait for a frame newer than `after`, and give the newest; after `timeout` seconds, the newest there is."""
    with arrived:
        arrived.wait_for(lambda: newest is not after, timeout)
        return newest


def read_frame(pipe):
    """One whole raw frame from ffmpeg, or None when it ended or went silent."""
    buf = bytearray(WIDTH * HEIGHT * 3 // 2)
    view, got = memoryview(buf), 0
    while got < len(buf):
        if not select.select([pipe], [], [], SILENCE_S)[0]:
            return None
        n = pipe.readinto(view[got:])
        if not n:
            return None
        got += n
    return Frame(buf)


def log_ffmpeg(pipe):
    """ffmpeg names the camera's address in its errors: print them without its user and password."""
    for line in pipe:
        print("[scratch] ffmpeg: " + re.sub(r"://\S*@", "://", line.decode(errors="replace").rstrip()), flush=True)


def camera():
    """Keep ffmpeg running and keep the newest frame it gives."""
    global newest
    while True:
        p = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-rtsp_transport", "tcp",
                              "-i", CAMERA, "-an", "-r", FPS, "-s", f"{WIDTH}x{HEIGHT}",
                              "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        threading.Thread(target=log_ffmpeg, args=(p.stderr,), daemon=True).start()
        while f := read_frame(p.stdout):
            with arrived:
                newest = f
                arrived.notify_all()
        p.kill()
        p.wait()
        p.stdout.close()
        print("[scratch] the camera's stream ended or went silent; again in 5 s", flush=True)
        time.sleep(5)


def people():
    """Find the people in the newest frame, DETECT_FPS times a second at most."""
    global found
    from ultralytics import YOLO
    model = YOLO(MODEL)
    print(f"[scratch] people: {os.path.basename(MODEL)} at {SIZE} on {DEVICE}, {DETECT_FPS:g}/s", flush=True)
    f = None
    while True:
        f = next_frame(f)
        t = time.time()
        boxes = model.predict(f.image(), imgsz=SIZE, classes=[0], conf=MIN_SCORE, device=DEVICE, verbose=False)[0].boxes
        rows = boxes.data.tolist()   # one copy from the GPU for all of them: x1, y1, x2, y2, score, class
        found = {"at": f.at, "ms": round((time.time() - t) * 1000), "width": WIDTH, "height": HEIGHT,
                 "people": [{"box": [round(v) for v in r[:4]], "score": round(r[4], 2)} for r in rows]}
        record.saw("people", f.at, bool(rows))
        time.sleep(max(0.0, 1 / DETECT_FPS - (time.time() - t)))


class Page(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # the page asks for /people 5 times a second: on one connection, not a new one each

    def answer(self, kind, body):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.answer("text/html; charset=utf-8", PAGE)
        elif self.path == "/people":
            last = found
            age = None if last["at"] is None else round(time.time() - last["at"], 2)
            self.answer("application/json", json.dumps({**last, "age": age}).encode())
        elif self.path == "/record":
            self.answer("application/json", json.dumps(record.state).encode())
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Connection", "close")
            self.end_headers()
            f = None
            while True:
                # A camera gone quiet sends the last frame again every 5 s: a page that was closed meanwhile fails the
                # write and its thread ends, instead of waiting for the camera forever.
                f = next_frame(f, 5)
                if f is None:
                    continue
                jpeg = f.jpeg()
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                                 + jpeg + b"\r\n")
        else:
            self.send_error(404)

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass   # the page was closed

    def log_message(self, *a):
        pass


def part(work):
    """Run one part of the recording for good: if it ever fails, so does the process, and systemd starts it again."""
    def run():
        try:
            work()
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    threading.Thread(target=run, daemon=True).start()


def watcher(work):
    """Run one watching part for good: if it fails, it starts again 30 s later and the rest goes on."""
    def run():
        while True:
            try:
                work()
            except Exception:
                traceback.print_exc()
                print("[scratch] a watching part failed; again in 30 s, the recording keeps everything meanwhile",
                      flush=True)
                time.sleep(30)
    threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":
    watcher(camera)
    watcher(people)
    record.start(part, watcher, next_frame, RECORD_STREAM, log_ffmpeg)
    print(f"[scratch] one camera, page on :{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Page).serve_forever()
