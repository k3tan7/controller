#!/usr/bin/env python3
"""
Hand Gesture Game Controller
Controls games like Subway Surfers using hand gestures detected via webcam.

Gestures:
  Swipe Left  -> Left Arrow Key
  Swipe Right -> Right Arrow Key
  Swipe Up    -> Up Arrow Key
  Swipe Down  -> Down Arrow Key
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from pynput.keyboard import Key, Controller
import time
import urllib.request
import os
from collections import deque
from typing import Optional

# ── Configuration ────────────────────────────────────────────────────────────
CAMERA_INDEX       = 0
FRAME_WIDTH        = 640
FRAME_HEIGHT       = 480
VELOCITY_THRESHOLD = 1.0    # minimum wrist speed (normalised units/sec) for a gesture
GESTURE_COOLDOWN   = 0.55   # seconds to wait before accepting the next gesture
HISTORY_FRAMES     = 10     # sliding window of hand positions used for detection
MODEL_PATH         = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL          = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
# ─────────────────────────────────────────────────────────────────────────────

# Hand skeleton connections (index pairs into the 21-landmark list)
HAND_CONNECTIONS = [
    (0, 1),  (1, 2),  (2, 3),  (3, 4),          # thumb
    (0, 5),  (5, 6),  (6, 7),  (7, 8),          # index
    (0, 9),  (9, 10), (10, 11),(11, 12),         # middle
    (0, 13),(13, 14),(14, 15),(15, 16),          # ring
    (0, 17),(17, 18),(18, 19),(19, 20),          # pinky
    (5, 9), (9, 13),(13, 17),                    # palm
]


def download_model() -> None:
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading hand landmark model (~5 MB) …")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model saved to", MODEL_PATH)


def draw_hand(frame, landmarks, w: int, h: int) -> None:
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 60), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, (255, 255, 255), -1)
        cv2.circle(frame, pt, 5, (0, 140, 255), 1)


# ── Gesture engine ────────────────────────────────────────────────────────────

class GestureController:
    GESTURE_KEYS = {
        "LEFT":  Key.left,
        "RIGHT": Key.right,
        "UP":    Key.up,
        "DOWN":  Key.down,
    }
    GESTURE_LABELS = {
        "LEFT":  "<-- LEFT",
        "RIGHT": "RIGHT -->",
        "UP":    "  ^ UP",
        "DOWN":  "  v DOWN",
    }

    def __init__(self):
        self.keyboard              = Controller()
        self.position_history      = deque(maxlen=HISTORY_FRAMES)
        self.last_gesture_time     = 0.0
        self.last_gesture          = None
        self.gesture_display_until = 0.0

    def update(self, norm_x: float, norm_y: float) -> None:
        self.position_history.append((norm_x, norm_y, time.time()))
        gesture = self._detect_swipe()
        if gesture:
            self._trigger(gesture)

    def clear_history(self) -> None:
        self.position_history.clear()

    def _detect_swipe(self) -> Optional[str]:
        if len(self.position_history) < 3:
            return None
        if time.time() - self.last_gesture_time < GESTURE_COOLDOWN:
            return None

        positions = list(self.position_history)

        # Compute per-frame velocities (normalised units / second)
        vx_samples, vy_samples = [], []
        for i in range(1, len(positions)):
            x1, y1, t1 = positions[i - 1]
            x2, y2, t2 = positions[i]
            dt = t2 - t1
            if dt > 0:
                vx_samples.append((x2 - x1) / dt)
                vy_samples.append((y2 - y1) / dt)

        if not vx_samples:
            return None

        # Peak velocity in each axis
        peak_vx = max(vx_samples, key=abs)
        peak_vy = max(vy_samples, key=abs)

        # Require a sharp, fast motion — ignore slow drifts
        if abs(peak_vx) < VELOCITY_THRESHOLD and abs(peak_vy) < VELOCITY_THRESHOLD:
            return None

        # Dominant axis wins
        if abs(peak_vx) >= abs(peak_vy):
            return "RIGHT" if peak_vx > 0 else "LEFT"
        else:
            return "DOWN" if peak_vy > 0 else "UP"

    def _trigger(self, gesture: str) -> None:
        key = self.GESTURE_KEYS[gesture]
        self.keyboard.press(key)
        self.keyboard.release(key)
        self.last_gesture_time     = time.time()
        self.last_gesture          = gesture
        self.gesture_display_until = time.time() + 0.9
        self.position_history.clear()
        print(f"  [{gesture}]")


# ── Drawing helpers ───────────────────────────────────────────────────────────

def _draw_trail(frame, history, w: int, h: int) -> None:
    pts = [(int(x * w), int(y * h)) for x, y, _ in history]
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        color = (int(50 + 205 * alpha), int(255 * (1 - alpha)), 255)
        cv2.line(frame, pts[i - 1], pts[i], color, 2)


def _draw_ui(frame, controller: GestureController, hand_detected: bool) -> None:
    h, w = frame.shape[:2]

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    status_text  = "HAND DETECTED" if hand_detected else "NO HAND — show your hand"
    status_color = (0, 220, 0) if hand_detected else (0, 80, 220)
    cv2.putText(frame, status_text, (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)

    # Cooldown progress bar
    elapsed  = time.time() - controller.last_gesture_time
    progress = min(elapsed / GESTURE_COOLDOWN, 1.0)
    bar_w    = int((w - 24) * progress)
    cv2.rectangle(frame, (12, 46), (12 + bar_w, 52), (0, 200, 120), -1)

    # Gesture flash in the centre
    if time.time() < controller.gesture_display_until and controller.last_gesture:
        label = controller.GESTURE_LABELS[controller.last_gesture]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.8, 3)
        tx = (w - tw) // 2
        ty = h // 2 + th // 2
        cv2.putText(frame, label, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 5)
        cv2.putText(frame, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 240, 255), 3)

    # Bottom guide
    guide_y = h - 60
    cv2.rectangle(frame, (0, guide_y), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, "Wave hand: LEFT | RIGHT | UP | DOWN",
                (10, guide_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.putText(frame, "Press  Q  to quit",
                (10, guide_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 48)
    print("  Hand Gesture Game Controller")
    print("=" * 48)
    print("  Swipe Left  -> Left Arrow Key")
    print("  Swipe Right -> Right Arrow Key")
    print("  Swipe Up    -> Up Arrow Key")
    print("  Swipe Down  -> Down Arrow Key")
    print("=" * 48)
    print("  NOTE (macOS): Grant Accessibility permission")
    print("  to Terminal / your IDE when prompted.")
    print("=" * 48)

    download_model()

    controller = GestureController()
    cap        = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    print("Camera open. Move your hand in front of the webcam.")

    with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab frame — exiting.")
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_detected = bool(result.hand_landmarks)

            if hand_detected:
                landmarks = result.hand_landmarks[0]   # first hand
                draw_hand(frame, landmarks, w, h)

                wrist = landmarks[0]                   # landmark 0 = wrist
                controller.update(wrist.x, wrist.y)

                _draw_trail(frame, controller.position_history, w, h)
            else:
                controller.clear_history()

            _draw_ui(frame, controller, hand_detected)
            cv2.imshow("Hand Gesture Controller  |  Q = quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Controller stopped.")


if __name__ == "__main__":
    main()
