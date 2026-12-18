# vision scratch

The vision service started again from zero, beside the old one (`app/`), to be built a piece at a time.

Today it does one thing: it shows the kitchen camera (Tapo C110 `c110-6946`) in a page, `http://192.168.1.232:8131/`.
ffmpeg reads the camera's RTSP sub-stream and cuts it into JPEGs at 10 a second; `serve.py` sends the newest one to
every open page as an MJPEG stream, which a plain `<img>` plays.

| File | What |
|---|---|
| `serve.py` | the whole service: the camera thread and the page (Python standard library + ffmpeg) |
| `vision-scratch.service` | its user unit, `systemctl --user restart vision-scratch` |
| `.env` | `SCRATCH_CAMERA=rtsp://…` with the camera's password; never committed (write it on the box) |

Knobs: `SCRATCH_PORT` (8131), `SCRATCH_FPS` (10).
