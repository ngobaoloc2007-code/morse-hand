"""MediaPipe video tracking and gesture extraction."""
import math
from pathlib import Path

import cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from gestures import FINGERS, THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP, GestureState

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# Màu cho từng ngón tay (BGR) - Bảng màu rực rỡ, dễ phân biệt
FINGER_COLORS = {
    INDEX_TIP: (255, 255, 0),    # Cyan sáng (Dot)
    MIDDLE_TIP: (255, 50, 230),  # Magenta / Hồng tím (Dash)
    RING_TIP: (50, 255, 50),     # Xanh lá neon (Confirm)
    PINKY_TIP: (50, 80, 255),    # Cam đỏ sáng (Delete)
}

# Màu skeleton cho từng ngón (nhạt hơn FINGER_COLORS)
FINGER_BONE_COLORS = {
    THUMB_TIP: (180, 200, 80),   # Vàng xanh nhạt cho Thumb
    INDEX_TIP: (180, 180, 0),    # Cyan nhạt
    MIDDLE_TIP: (180, 50, 160),  # Magenta nhạt
    RING_TIP: (50, 180, 50),     # Xanh lá nhạt
    PINKY_TIP: (50, 70, 180),    # Cam nhạt
}

# Màu mặc định khi không va chạm
DEFAULT_TIP_COLOR = (180, 160, 200)   # Lavender nhạt
THUMB_COLOR = (100, 230, 255)         # Vàng gold sáng


class HandDetector:
    def __init__(self, model_path=MODEL_PATH, hand="Right", pinch_threshold=0.30,
                 inference_width=640):
        self.hand = hand
        self.inference_width = inference_width
        self.gestures = GestureState(threshold=pinch_threshold)
        self.active_touches = dict.fromkeys(FINGERS, False)
        self.last_timestamp_ms = -1
        self.landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.7,
            )
        )

    def process_frame(self, frame, now):
        h, w = frame.shape[:2]
        image = frame
        if self.inference_width and w > self.inference_width:
            image = cv2.resize(frame, (self.inference_width, max(1, round(h * self.inference_width / w))),
                               interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        timestamp = max(self.last_timestamp_ms + 1, int(now * 1000))
        self.last_timestamp_ms = timestamp
        result = self.landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb), timestamp)

        points = None
        distances = None
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            if not handedness or (self.hand != "Any" and handedness[0].category_name != self.hand):
                continue
            scaled = [(lm.x * w, lm.y * h) for lm in landmarks]
            palm_size = max(math.dist(scaled[0], scaled[9]), math.dist(scaled[5], scaled[17]))
            if palm_size >= 8:
                distances = {finger: math.dist(scaled[THUMB_TIP], scaled[finger]) / palm_size
                             for finger in FINGERS}
                points = {i: (round(x), round(y)) for i, (x, y) in enumerate(scaled)}
            break

        events = self.gestures.update(distances, now)
        self.active_touches = {finger: self.gestures.active == finger for finger in FINGERS}
        return points, events

    def close(self):
        self.landmarker.close()
