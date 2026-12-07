# AI for Everyone — Computer Vision Experiments

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![OpenCV](https://img.shields.io/badge/OpenCV-webcam-5C3EE8)
![MediaPipe](https://img.shields.io/badge/MediaPipe-face%20mesh-0097A7)

Hands-on computer-vision experiments built while following **Paul McWhorter's AI for
Everyone** series. Each script opens the webcam and overlays a different vision model in
real time.

---

## Scripts

| Script | What it demonstrates |
|--------|----------------------|
| `AI_demo.py` | Minimal OpenCV webcam capture and display loop |
| `face_detection_mediapipe_oncam.py` | MediaPipe face detection (kept as a worked example; the active code is commented for experimentation) |
| `face_mesh_inbuilt_cam.py` | 468-point face mesh + hand landmarks on the built-in camera |
| `face_mesh_different_window.py` | Face mesh and hands rendered with custom drawing specs and window layout |

## What you learn

- Reading frames from a webcam with `cv2.VideoCapture`.
- Converting BGR → RGB for MediaPipe.
- Drawing landmarks, contours, and connections with custom styles.
- Running face detection, face mesh, and hand tracking in one loop.
- Handling the frame loop cleanly (`q` to quit, release the camera).

## Requirements

```bash
pip install opencv-python mediapipe numpy
```

A working webcam is required. On Linux, make sure your user has access to
`/dev/video0`.

## Run

```bash
python face_mesh_inbuilt_cam.py
# or
python face_mesh_different_window.py
```

Press `q` in the OpenCV window to stop.

## Notes

- These are learning scripts, not a packaged library.
- `face_detection_mediapipe_oncam.py` contains commented variants used while following
  the tutorials; uncomment the version you want to try.
- MediaPipe's API changes between versions; pin a known-good version if a solution
  attribute is missing.

## Credits

Based on the **AI for Everyone** playlist by Paul McWhorter:
<https://www.youtube.com/watch?v=I7GKSQeFGQs>

## Author

**Rohini Koli** — robotics, computer vision, and AI engineering.

- GitHub: [@Rohini341999](https://github.com/Rohini341999)
