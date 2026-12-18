# vision scratch

The vision service started again from zero, beside the old one (`app/`), to be built a piece at a time.

Today it shows the kitchen camera (Tapo C110 `c110-6946`) in a page, `http://192.168.1.232:8131/`, with a box around
each person in it.

- **The video:** ffmpeg reads the camera's RTSP sub-stream (1280×720) and cuts it into JPEGs at 10 a second;
  `serve.py` sends the newest one to every open page as an MJPEG stream, which a plain `<img>` plays.
- **The people:** a second thread gives the newest frame to YOLO `s` at 960 on GPU 1, 5 times a second, on its own
  clock so the video never waits for it. `GET /people` gives the last look: `{at, ms, width, height, people: [{box:
  [x1, y1, x2, y2], score}]}`; the page draws it over the video, with the count and the milliseconds a look took.
  Measured 2026-12-18: 17–22 ms a look. Model `s` and not `n`: the old service found a seated person in 3 of 12 frames
  with `n`, 12 of 12 with `s`.

| File | What |
|---|---|
| `serve.py` | the whole service: the camera thread, the people thread and the page |
| `vision-scratch.service` | its user unit, `systemctl --user restart vision-scratch`; GPU 1, and the old service's `.venv` for YOLO, torch and OpenCV |
| `.env` | `SCRATCH_CAMERA=rtsp://…` with the camera's password; never committed (write it on the box) |

Knobs: `SCRATCH_PORT` (8131), `SCRATCH_FPS` (10), `SCRATCH_MODEL` (`../yolov8s.pt`), `SCRATCH_SIZE` (960),
`SCRATCH_DETECT_FPS` (5), `SCRATCH_MIN_SCORE` (0.35), `SCRATCH_DEVICE` (cuda).
