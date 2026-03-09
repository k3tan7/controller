# Hand Gesture Game Controller

Control games like **Subway Surfers** using hand gestures detected through your webcam — no hardware required.

Wave your hand left, right, up, or down and the corresponding arrow key is sent to whatever game is in focus.

---

## How It Works

1. Your webcam feed is processed in real time using **MediaPipe Hand Landmarker**
2. The position of your wrist is tracked frame-by-frame
3. Per-frame velocity is calculated — only sharp, deliberate waves trigger a gesture
4. The detected gesture is mapped to an arrow key and sent to the active window via **pynput**

This means slow hand drifts and accidental movements are ignored. Only intentional waves register.

---

## Gesture Map

| Hand Wave | Key Sent | Game Action |
|---|---|---|
| Wave left | `←` Left Arrow | Move left |
| Wave right | `→` Right Arrow | Move right |
| Wave up | `↑` Up Arrow | Jump |
| Wave down | `↓` Down Arrow | Roll / slide |

---

## Requirements

- Python 3.9 or higher
- A working webcam
- macOS / Windows / Linux

### Python dependencies

```
mediapipe>=0.10.0
opencv-python>=4.8.0
pynput>=1.7.6
numpy>=1.24.0
```

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/k3tan7/controller.git
cd controller
```

**2. Create a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run**

```bash
python3 gesture_controller.py
```

On first run, the script automatically downloads the MediaPipe hand landmark model (~5 MB) and saves it locally. Subsequent runs use the cached file.

---

## macOS Setup (Required)

macOS requires explicit permissions for both the camera and keyboard control.

### Camera permission
The first time the script opens your webcam, macOS will prompt for camera access. Click **Allow**.

If the prompt never appears:
> System Settings → Privacy & Security → Camera → enable Terminal (or your IDE)

### Accessibility permission (for keyboard simulation)
The first time a gesture fires, macOS will block the keypress. Grant access at:
> System Settings → Privacy & Security → Accessibility → enable Terminal (or your IDE)

**Important:** After granting Accessibility permission, restart the script. The permission only applies to newly launched processes.

---

## Usage

1. Start the controller:
   ```bash
   python3 gesture_controller.py
   ```

2. A window opens showing your webcam feed with hand skeleton overlay.

3. Open your game in Chrome (or any window) and **click on it** to give it focus.

4. Wave your hand — the gesture label flashes on the controller window and the key fires into the game.

5. Press `Q` in the controller window to quit.

> **Tip:** The game window must be the active/focused window for keystrokes to reach it. Keep the controller window visible but don't click on it while playing.

---

## Visual Feedback

The controller window shows:

- **Green "HAND DETECTED"** — your hand is being tracked
- **Red "NO HAND"** — hand not in frame or lighting too low
- **Coloured trail** — shows recent wrist movement path
- **Gesture label flash** — confirms which gesture was detected (`<-- LEFT`, `RIGHT -->`, `^ UP`, `v DOWN`)
- **Green progress bar** — fills up as the cooldown resets, showing when the next gesture is ready

---

## Configuration

All tuning options are at the top of `gesture_controller.py`:

```python
VELOCITY_THRESHOLD = 1.0   # How fast the wave must be (normalised units/sec)
GESTURE_COOLDOWN   = 0.55  # Seconds to wait before accepting the next gesture
HISTORY_FRAMES     = 10    # How many frames of wrist history to analyse
CAMERA_INDEX       = 0     # Webcam index (try 1, 2... if wrong camera opens)
```

### Tuning the sensitivity

| Situation | Fix |
|---|---|
| Gestures not triggering | Lower `VELOCITY_THRESHOLD` (try `0.7`) |
| Accidental / too many triggers | Raise `VELOCITY_THRESHOLD` (try `1.5`) |
| Gestures firing too rapidly | Raise `GESTURE_COOLDOWN` (try `0.8`) |
| Detection feels sluggish | Lower `HISTORY_FRAMES` (try `6`) |

---

## Troubleshooting

**`AttributeError: module 'mediapipe' has no attribute 'solutions'`**
Your MediaPipe version is new and dropped the legacy API. This project uses the current Tasks API — make sure you installed from `requirements.txt` cleanly.

**Gestures detected in terminal but game doesn't respond**
The game window doesn't have focus. Click directly on the game, then wave.

**Wrong camera opens**
Change `CAMERA_INDEX = 0` to `1` or `2` at the top of the script.

**Hand not detected in good lighting**
Try moving your hand closer to the camera or improving room lighting. You can lower `min_hand_detection_confidence` in the `HandLandmarkerOptions` block inside `main()`.

**macOS: keys still not working after granting Accessibility**
Stop the script (`Ctrl+C`) and run it again — the permission applies to new processes only.

---

## Tech Stack

| Library | Purpose |
|---|---|
| [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Real-time hand landmark detection |
| [OpenCV](https://opencv.org/) | Webcam capture and visual overlay |
| [pynput](https://pynput.readthedocs.io/) | Cross-platform keyboard simulation |
| [NumPy](https://numpy.org/) | Velocity calculations |

---

## License

MIT
