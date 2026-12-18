"""The scratch vision service: one camera, shown in a page. Nothing else yet.

ffmpeg reads the camera's RTSP stream and writes JPEG frames; this keeps the newest one and sends it to every open
page as an MJPEG stream (multipart/x-mixed-replace), which a plain <img> plays.

    SCRATCH_CAMERA=rtsp://user:pass@ip:554/stream2 python3 scratch/serve.py     → http://<box>:8131/
"""
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.getenv("SCRATCH_PORT", "8131"))
CAMERA = os.environ["SCRATCH_CAMERA"]
FPS = os.getenv("SCRATCH_FPS", "10")

PAGE = b"""<!doctype html><meta charset=utf-8><title>vision scratch</title>
<style>body{margin:0;background:#111;display:grid;place-items:center;height:100vh}img{max-width:100vw;max-height:100vh}</style>
<img src="/stream" alt="camera">"""

frame = b""                       # the newest JPEG
seen = threading.Condition()      # pages wait here for the next one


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


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)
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
    print(f"[scratch] one camera, page on :{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Page).serve_forever()
