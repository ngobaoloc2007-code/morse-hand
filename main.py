"""Morse Hand: camera gestures and keyboard shortcuts for Morse input."""
import argparse
from pathlib import Path
import sys
import time

from morse_engine import MorseEngine

WINDOW = "Morse Hand"
ACTIONS = {
    "dot": "add_dot", "dash": "add_dash", "confirm": "confirm",
    "space": "add_space", "backspace": "backspace", "clear_all": "clear_all",
}
KEY_ACTIONS = {
    ord("."): "dot", ord("-"): "dash", 10: "confirm", 13: "confirm",
    32: "space", 8: "backspace", 127: "backspace", ord("x"): "clear_all",
}


def apply_action(engine, kind):
    getattr(engine, ACTIONS[kind])()


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="webcam device index")
    parser.add_argument("--hand", choices=("Right", "Left", "Any"), default="Any",
                        help="accepted handedness label on mirrored input")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--inference-width", type=int, default=640,
                        help="maximum recognition width in pixels (0 disables shrinking)")
    parser.add_argument("--pinch-threshold", type=float, default=0.30,
                        help="pinch distance as a fraction of palm size")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("hand_landmarker.task"))
    parser.add_argument("--demo", action="store_true", help="decode SOS without camera or dependencies")
    args = parser.parse_args(argv)
    if not 0 < args.pinch_threshold < 1 or min(args.width, args.height) <= 0 or args.inference_width < 0:
        parser.error("use positive frame dimensions, nonnegative inference width, and 0 < pinch threshold < 1")
    if args.demo:
        engine = MorseEngine()
        for code in ("...", "---", "..."):
            for symbol in code:
                apply_action(engine, "dot" if symbol == "." else "dash")
            apply_action(engine, "confirm")
        print(engine.message)
        return 0
    if not args.model.is_file():
        print(f"Không tìm thấy model: {args.model}. Xem README hoặc dùng --model.", file=sys.stderr)
        return 1
    return run_camera(args)


def run_camera(args):
    try:
        import cv2
        from hand_detector import HandDetector
        from ui_renderer import UIRenderer
    except (ImportError, OSError) as exc:
        print(f"Không tải được thư viện camera: {exc}. Xem README.", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(args.camera)
    detector = None
    window_created = False
    try:
        if not cap.isOpened():
            print(f"Không mở được webcam {args.camera}. Kiểm tra quyền camera hoặc thử --camera 1.",
                  file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Không đọc được hình từ webcam.", file=sys.stderr)
            return 1

        engine = MorseEngine()
        detector = HandDetector(args.model, args.hand, args.pinch_threshold, args.inference_width)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        window_created = True
        ui = None
        fps, frame_count = 0.0, 0
        fps_start = time.monotonic()
        flash_event, flash_time = None, 0.0
        while ok and frame is not None:
            now = time.monotonic()
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w < 640 or h < 430:
                scale = max(640 / w, 430 / h)
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
                h, w = frame.shape[:2]
            if ui is None or (ui.fw, ui.fh) != (w, h):
                ui = UIRenderer(w, h)
            points, events = detector.process_frame(frame, now)
            for event in events:
                apply_action(engine, event.kind)
                flash_event, flash_time = event.kind, now

            view = ui.darken_frame(frame, factor=0.45)
            ui.draw_hand_landmarks(view, points, detector.active_touches)
            ui.draw_instructions(view, detector.active_touches)
            ui.draw_morse_table(view, engine.current_morse)
            ui.draw_input_status(view, engine.current_morse, engine.get_prediction(),
                                 engine.message, engine.last_action)
            if flash_event and now - flash_time < 0.3:
                ui.draw_event_flash(view, flash_event)
            frame_count += 1
            if now - fps_start >= 1.0:
                fps = frame_count / (now - fps_start)
                fps_start, frame_count = now, 0
            ui.draw_fps(view, fps)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in KEY_ACTIONS:
                flash_event, flash_time = KEY_ACTIONS[key], now
                apply_action(engine, flash_event)
            ok, frame = cap.read()
        print("Webcam đã ngừng gửi hình.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    except (cv2.error, RuntimeError, ValueError, OSError) as exc:
        print(f"Morse Hand không thể tiếp tục: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            if detector is not None:
                detector.close()
        finally:
            cap.release()
            if window_created:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(cli())
