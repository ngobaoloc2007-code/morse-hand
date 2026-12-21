# ===========================================================
# ui_renderer.py - Vẽ giao diện OpenCV (semi-transparent panels,
#                  hướng dẫn, bảng mã Morse, trạng thái nhập liệu)
#                  🎨 Phiên bản nâng cấp: Màu sắc rực rỡ, bắt mắt
# ===========================================================

from functools import lru_cache
import time
import cv2
import numpy as np

from morse_dict import CHAR_TO_MORSE
from hand_detector import (
    THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP,
    FINGER_COLORS, FINGER_BONE_COLORS, DEFAULT_TIP_COLOR, THUMB_COLOR,
)


# ───── Bảng màu giao diện nâng cấp ─────
BG_PANEL = (25, 22, 28)               # Nền tím đen sang trọng
BG_PANEL_ACCENT = (35, 30, 45)        # Nền panel nhấn
BORDER_GLOW = (200, 150, 50)          # Viền phát sáng amber

ACCENT_DOT = (255, 255, 0)            # Cyan sáng cho Dot (khớp Index)
ACCENT_DASH = (255, 50, 230)          # Magenta cho Dash (khớp Middle)
ACCENT_CONFIRM = (50, 255, 50)        # Xanh lá neon cho Confirm (khớp Ring)
ACCENT_DELETE = (50, 80, 255)         # Cam đỏ cho Delete (khớp Pinky)
ACCENT_SPACE = (255, 200, 50)         # Vàng amber cho Space

TEXT_WHITE = (255, 255, 255)
TEXT_LIGHT = (220, 215, 230)           # Trắng hơi tím
TEXT_GRAY = (170, 165, 180)
TEXT_DIM = (100, 95, 110)
MORSE_HIGHLIGHT = (0, 220, 255)        # Highlight vàng cam cho matched morse
TITLE_COLOR = (180, 130, 255)          # Tím sáng cho tiêu đề
LABEL_COLOR = (140, 200, 255)          # Xanh nhạt cho nhãn

# Gradient colors cho bảng Morse
MORSE_TABLE_LETTER = (160, 180, 220)   # Xanh nhạt cho chữ cái
MORSE_TABLE_DIGIT = (220, 180, 140)    # Cam nhạt cho chữ số


def _blended_rect(frame, x, y, w, h, color, alpha, radius=0):
    """Blend only the clipped rectangle, not a copy of the full frame."""
    if w <= 0 or h <= 0:
        return
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w + 1), min(fh, y + h + 1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    overlay = roi.copy()
    xx, yy = x - x0, y - y0
    r = min(radius, w // 2, h // 2)
    if r:
        for cx, cy, angle in ((xx + r, yy + r, 180), (xx + w - r, yy + r, 270),
                              (xx + r, yy + h - r, 90), (xx + w - r, yy + h - r, 0)):
            cv2.ellipse(overlay, (cx, cy), (r, r), angle, 0, 90, color, -1)
        cv2.rectangle(overlay, (xx + r, yy), (xx + w - r, yy + h), color, -1)
        cv2.rectangle(overlay, (xx, yy + r), (xx + w, yy + h - r), color, -1)
    else:
        cv2.rectangle(overlay, (xx, yy), (xx + w, yy + h), color, -1)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def draw_semi_transparent_rect(frame, x, y, w, h, color, alpha=0.65):
    _blended_rect(frame, x, y, w, h, color, alpha)


def draw_rounded_rect(frame, x, y, w, h, color, alpha=0.65, radius=12):
    _blended_rect(frame, x, y, w, h, color, alpha, radius)


@lru_cache(maxsize=8)
def _tint_lut(factor):
    steps = (np.arange(256) * factor).astype(np.uint8).astype(np.int16)
    return np.clip(steps[:, None] + np.array([8, 0, 5]), 0, 255).astype(np.uint8).reshape(256, 1, 3)


def draw_glowing_border(frame, x, y, w, h, color, radius=12, thickness=2):
    """Vẽ viền phát sáng nhẹ quanh panel."""
    # Viền ngoài mờ
    dim_color = tuple(c // 3 for c in color)
    cv2.rectangle(frame, (x - 1, y - 1), (x + w + 1, y + h + 1), dim_color, thickness, cv2.LINE_AA)
    # Viền trong sáng hơn
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)


def put_text(frame, text, pos, scale=0.5, color=TEXT_WHITE, thickness=1,
             font=cv2.FONT_HERSHEY_SIMPLEX):
    """Wrapper tiện ích cho cv2.putText."""
    cv2.putText(frame, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def put_text_with_shadow(frame, text, pos, scale=0.5, color=TEXT_WHITE,
                         thickness=1, shadow_color=(0, 0, 0), offset=2,
                         font=cv2.FONT_HERSHEY_SIMPLEX):
    """Text với bóng đổ cho dễ đọc hơn."""
    sx, sy = pos
    cv2.putText(frame, text, (sx + offset, sy + offset), font, scale,
                shadow_color, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_color_bar(frame, x, y, w, h, color, alpha=0.5):
    _blended_rect(frame, x, y, w, h, color, alpha)


class UIRenderer:
    """
    Lớp vẽ toàn bộ giao diện lên frame OpenCV.
    Phiên bản nâng cấp với màu sắc rực rỡ và ghi chú bắt mắt.
    """

    def __init__(self, frame_width: int, frame_height: int):
        self.fw = frame_width
        self.fh = frame_height

    # ─────────────────────────────────────────────────────────
    # 1. Vẽ bảng hướng dẫn (Góc trái trên) — MÀU SẮC NÂNG CẤP
    # ─────────────────────────────────────────────────────────
    def draw_instructions(self, frame, active_touches: dict):
        """Vẽ panel hướng dẫn cử chỉ ở góc trái trên."""
        px, py = 10, 10
        pw, ph = 310, 200
        draw_rounded_rect(frame, px, py, pw, ph, BG_PANEL, alpha=0.80, radius=10)

        # Viền gradient phía trên panel
        draw_color_bar(frame, px + 10, py + 2, pw - 20, 3, TITLE_COLOR, alpha=0.6)

        # Tiêu đề với biểu tượng
        put_text_with_shadow(frame, "MORSE HAND", (px + 15, py + 30),
                             scale=0.65, color=TITLE_COLOR, thickness=2)
        put_text(frame, "CONTROLS", (px + 175, py + 30),
                 scale=0.45, color=TEXT_GRAY, thickness=1)

        # Đường kẻ gradient
        for i in range(pw - 30):
            ratio = i / (pw - 30)
            # Gradient từ tím sang cyan
            c = (
                int(180 * (1 - ratio) + 255 * ratio),
                int(130 * (1 - ratio) + 220 * ratio),
                int(255 * (1 - ratio) + 0 * ratio),
            )
            cv2.line(frame, (px + 15 + i, py + 38), (px + 15 + i, py + 39), c, 1)

        instructions = [
            (INDEX_TIP,  "Index ",  " Dot (.)",        ACCENT_DOT,     "[.]"),
            (MIDDLE_TIP, "Middle",  " Dash (-)",       ACCENT_DASH,    "[-]"),
            (RING_TIP,   "Ring  ",  " Confirm / Spc",  ACCENT_CONFIRM, "[>]"),
            (PINKY_TIP,  "Pinky ",  " Del / Clear",    ACCENT_DELETE,  "[X]"),
        ]

        for i, (tip_id, name, desc, color, icon) in enumerate(instructions):
            yy = py + 65 + i * 34
            is_active = active_touches.get(tip_id, False)

            # Background highlight khi active
            if is_active:
                draw_semi_transparent_rect(frame, px + 8, yy - 16, pw - 16, 28,
                                           color, alpha=0.15)

            # Icon/indicator - hình tròn với viền
            indicator_color = color if is_active else TEXT_DIM
            cv2.circle(frame, (px + 28, yy - 4), 10, indicator_color,
                       -1 if is_active else 2, cv2.LINE_AA)
            if is_active:
                # Glow effect
                cv2.circle(frame, (px + 28, yy - 4), 15, color, 2, cv2.LINE_AA)
                cv2.circle(frame, (px + 28, yy - 4), 18, (*[c // 3 for c in color],), 1, cv2.LINE_AA)

            # Icon text bên trong circle
            if is_active:
                put_text(frame, icon[1], (px + 23, yy),
                         scale=0.4, color=(0, 0, 0), thickness=2)

            # Tên ngón tay — LUÔN có màu riêng
            put_text(frame, name, (px + 48, yy),
                     scale=0.50, color=color, thickness=2 if is_active else 1)

            # Mô tả — màu trắng khi active, xám khi không
            desc_color = TEXT_WHITE if is_active else TEXT_GRAY
            put_text(frame, desc, (px + 115, yy),
                     scale=0.45, color=desc_color, thickness=1)

    # ─────────────────────────────────────────────────────────
    # 2. Vẽ bảng mã Morse (Bên phải) — MÀU SẮC NÂNG CẤP
    # ─────────────────────────────────────────────────────────
    def draw_morse_table(self, frame, current_morse: str):
        """Vẽ bảng mã Morse A-Z ở bên phải màn hình."""
        pw = 215
        ph = self.fh - 20
        px = self.fw - pw - 10
        py = 10
        draw_rounded_rect(frame, px, py, pw, ph, BG_PANEL, alpha=0.78, radius=10)

        # Viền gradient phía trên
        draw_color_bar(frame, px + 10, py + 2, pw - 20, 3, MORSE_HIGHLIGHT, alpha=0.5)

        # Tiêu đề
        put_text_with_shadow(frame, "MORSE TABLE", (px + 40, py + 28),
                             scale=0.55, color=TITLE_COLOR, thickness=2)

        # Đường kẻ gradient
        for i in range(pw - 20):
            ratio = i / (pw - 20)
            c = (
                int(0 * (1 - ratio) + 255 * ratio),
                int(220 * (1 - ratio) + 150 * ratio),
                int(255 * (1 - ratio) + 50 * ratio),
            )
            cv2.line(frame, (px + 10 + i, py + 35), (px + 10 + i, py + 36), c, 1)

        # Subtitle
        put_text(frame, "A-Z  0-9", (px + 70, py + 50),
                 scale=0.35, color=TEXT_DIM, thickness=1)

        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        digits = "0123456789"

        col1_x = px + 14
        col2_x = px + 115
        start_y = py + 68
        line_h = 18

        for i, ch in enumerate(letters):
            morse = CHAR_TO_MORSE.get(ch, "")
            col_x = col1_x if i < 13 else col2_x
            row = i if i < 13 else i - 13
            yy = start_y + row * line_h

            # Highlight logic
            is_match = (morse == current_morse and current_morse)
            is_prefix = (morse.startswith(current_morse) and current_morse and not is_match)

            if is_match:
                # Highlight background cho matched
                draw_semi_transparent_rect(frame, col_x - 4, yy - 12,
                                           90, 16, MORSE_HIGHLIGHT, alpha=0.2)
                # Chữ cái màu highlight
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=MORSE_HIGHLIGHT, thickness=2)
                # Morse code màu trắng sáng
                put_text(frame, f" {morse}", (col_x + 14, yy),
                         scale=0.38, color=TEXT_WHITE, thickness=2)
            elif is_prefix:
                # Chữ cái màu xanh nhạt
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=MORSE_TABLE_LETTER, thickness=1)
                # Morse - highlight phần đã nhập, dim phần còn lại
                morse_x = col_x + 16
                for j, m in enumerate(morse):
                    if j < len(current_morse):
                        m_color = ACCENT_DOT if m == "." else ACCENT_DASH
                    else:
                        m_color = TEXT_DIM
                    put_text(frame, m, (morse_x, yy),
                             scale=0.38, color=m_color, thickness=1)
                    morse_x += 9
            else:
                # Mặc định — chữ cái nhạt, morse rất nhạt
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=TEXT_DIM, thickness=1)
                put_text(frame, f" {morse}", (col_x + 14, yy),
                         scale=0.38, color=(70, 65, 80), thickness=1)

        # ─── Chữ số ───
        digit_y = start_y + 13 * line_h + 10

        # Đường kẻ ngăn cách — gradient nhỏ
        for i in range(pw - 20):
            ratio = i / (pw - 20)
            c = (int(50 + 100 * ratio), int(70 + 80 * ratio), int(80 + 60 * ratio))
            cv2.line(frame, (px + 10 + i, digit_y - 5), (px + 10 + i, digit_y - 4), c, 1)

        put_text(frame, "DIGITS", (px + 75, digit_y + 6),
                 scale=0.3, color=MORSE_TABLE_DIGIT, thickness=1)
        digit_y += 14

        for i, ch in enumerate(digits):
            morse = CHAR_TO_MORSE.get(ch, "")
            col_x = col1_x if i < 5 else col2_x
            row = i if i < 5 else i - 5
            yy = digit_y + row * line_h

            is_match = (morse == current_morse and current_morse)
            is_prefix = (morse.startswith(current_morse) and current_morse and not is_match)

            if is_match:
                draw_semi_transparent_rect(frame, col_x - 4, yy - 12,
                                           90, 16, MORSE_HIGHLIGHT, alpha=0.2)
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=MORSE_HIGHLIGHT, thickness=2)
                put_text(frame, f" {morse}", (col_x + 14, yy),
                         scale=0.38, color=TEXT_WHITE, thickness=2)
            elif is_prefix:
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=MORSE_TABLE_DIGIT, thickness=1)
                morse_x = col_x + 16
                for j, m in enumerate(morse):
                    m_color = (ACCENT_DOT if m == "." else ACCENT_DASH) if j < len(current_morse) else TEXT_DIM
                    put_text(frame, m, (morse_x, yy),
                             scale=0.38, color=m_color, thickness=1)
                    morse_x += 9
            else:
                put_text(frame, ch, (col_x, yy),
                         scale=0.40, color=TEXT_DIM, thickness=1)
                put_text(frame, f" {morse}", (col_x + 14, yy),
                         scale=0.38, color=(70, 65, 80), thickness=1)

    # ─────────────────────────────────────────────────────────
    # 3. Vẽ trạng thái nhập liệu (Góc dưới) — MÀU SẮC NÂNG CẤP
    # ─────────────────────────────────────────────────────────
    def draw_input_status(self, frame, current_morse: str, prediction: str,
                          message: str, last_action: str):
        """Vẽ panel trạng thái nhập liệu ở phía dưới màn hình."""
        ph = 120
        pw = self.fw - 245
        px = 10
        py = self.fh - ph - 10
        draw_rounded_rect(frame, px, py, pw, ph, BG_PANEL, alpha=0.82, radius=10)

        # Viền gradient trái
        for i in range(ph - 20):
            ratio = i / (ph - 20)
            c = (
                int(180 * (1 - ratio) + 50 * ratio),
                int(130 * (1 - ratio) + 255 * ratio),
                int(255 * (1 - ratio) + 50 * ratio),
            )
            cv2.line(frame, (px + 3, py + 10 + i, ), (px + 5, py + 10 + i), c, 1)

        # ─── Dòng 1: Chuỗi Morse hiện tại + dự đoán ───
        put_text(frame, "Morse:", (px + 18, py + 28),
                 scale=0.5, color=LABEL_COLOR, thickness=1)

        # Vẽ từng ký tự morse với màu khác nhau + kích thước lớn
        morse_x = px + 100
        for ch in current_morse:
            color = ACCENT_DOT if ch == "." else ACCENT_DASH
            # Vẽ dot lớn hơn dash, dễ phân biệt
            if ch == ".":
                put_text_with_shadow(frame, ch, (morse_x, py + 30),
                                     scale=0.85, color=color, thickness=3,
                                     shadow_color=(100, 100, 0), offset=1)
            else:
                put_text_with_shadow(frame, ch, (morse_x, py + 30),
                                     scale=0.85, color=color, thickness=3,
                                     shadow_color=(100, 20, 90), offset=1)
            morse_x += 25

        if not current_morse:
            put_text(frame, "waiting...", (morse_x, py + 28),
                     scale=0.42, color=TEXT_DIM, thickness=1,
                     font=cv2.FONT_HERSHEY_SIMPLEX)

        if prediction:
            # Arrow indicator
            put_text(frame, "=>", (morse_x + 8, py + 28),
                     scale=0.5, color=TEXT_GRAY, thickness=1)
            # Ký tự dự đoán — to và nổi bật
            put_text_with_shadow(frame, prediction, (morse_x + 42, py + 32),
                                 scale=0.8, color=MORSE_HIGHLIGHT, thickness=2,
                                 shadow_color=(0, 80, 100), offset=2)

        # ─── Dòng 2: Message ───
        put_text(frame, "Message:", (px + 18, py + 65),
                 scale=0.5, color=LABEL_COLOR, thickness=1)

        # Truncate nếu message quá dài
        max_chars = (pw - 145) // 13
        display_msg = message if len(message) <= max_chars else "..." + message[-(max_chars - 3):]

        # Message text — trắng sáng, đậm hơn
        put_text_with_shadow(frame, display_msg, (px + 120, py + 65),
                             scale=0.58, color=TEXT_WHITE, thickness=1,
                             shadow_color=(15, 12, 18), offset=1)

        # Cursor nhấp nháy — đổi màu
        cursor_x = px + 120 + len(display_msg) * 14
        blink = int(time.monotonic() * 3) % 2 == 0
        if blink:
            cursor_color = MORSE_HIGHLIGHT if not current_morse else ACCENT_DOT
            cv2.line(frame, (cursor_x, py + 50), (cursor_x, py + 70),
                     cursor_color, 2, cv2.LINE_AA)

        # ─── Dòng 3: Last action — màu theo loại hành động ───
        action_color = TEXT_DIM
        if "DOT" in last_action:
            action_color = ACCENT_DOT
        elif "DASH" in last_action:
            action_color = ACCENT_DASH
        elif "Confirmed" in last_action:
            action_color = ACCENT_CONFIRM
        elif "SPACE" in last_action:
            action_color = ACCENT_SPACE
        elif "Removed" in last_action or "CLEAR" in last_action:
            action_color = ACCENT_DELETE

        # Dim xuống 1 chút
        action_color_dim = tuple(min(255, int(c * 0.7)) for c in action_color)
        put_text(frame, last_action, (px + 18, py + 100),
                 scale=0.38, color=action_color_dim, thickness=1)

    # ─────────────────────────────────────────────────────────
    # 4. Vẽ landmarks bàn tay — MÀU RIÊNG TỪNG NGÓN
    # ─────────────────────────────────────────────────────────
    def draw_hand_landmarks(self, frame, landmarks_px: dict, active_touches: dict):
        """Vẽ các điểm khớp bàn tay với màu riêng cho mỗi ngón."""
        if not landmarks_px:
            return

        # Mapping landmark -> thuộc ngón nào
        finger_groups = {
            THUMB_TIP: [0, 1, 2, 3, 4],
            INDEX_TIP: [5, 6, 7, 8],
            MIDDLE_TIP: [9, 10, 11, 12],
            RING_TIP: [13, 14, 15, 16],
            PINKY_TIP: [17, 18, 19, 20],
        }

        # Tạo reverse map: landmark_id -> finger_group
        lm_to_finger = {}
        for finger_tip, lm_ids in finger_groups.items():
            for lm_id in lm_ids:
                lm_to_finger[lm_id] = finger_tip

        # Vẽ các đường kết nối (skeleton) — MÀU RIÊNG TỪNG NGÓN
        connections = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index
            (5, 6), (6, 7), (7, 8),
            # Middle
            (9, 10), (10, 11), (11, 12),
            # Ring
            (13, 14), (14, 15), (15, 16),
            # Pinky
            (17, 18), (18, 19), (19, 20),
            # Palm connections
            (0, 5), (0, 9), (0, 13), (0, 17),
            (5, 9), (9, 13), (13, 17),
        ]

        for c1, c2 in connections:
            if c1 in landmarks_px and c2 in landmarks_px:
                # Xác định màu skeleton dựa trên ngón
                finger = lm_to_finger.get(c2, lm_to_finger.get(c1, THUMB_TIP))
                bone_color = FINGER_BONE_COLORS.get(finger, (120, 110, 130))

                # Palm connections dùng màu trung tính
                if c1 == 0 or (c1 in [5, 9, 13] and c2 in [9, 13, 17]):
                    bone_color = (100, 95, 120)

                is_active = active_touches.get(finger, False)
                line_thickness = 3 if is_active else 2
                if is_active:
                    bone_color = FINGER_COLORS.get(finger, bone_color)

                cv2.line(frame, landmarks_px[c1], landmarks_px[c2],
                         bone_color, line_thickness, cv2.LINE_AA)

        # Vẽ các điểm landmark
        tip_ids = {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP}

        for idx, pos in landmarks_px.items():
            finger = lm_to_finger.get(idx, THUMB_TIP)

            if idx in tip_ids:
                if idx == THUMB_TIP:
                    any_active = any(active_touches.values())
                    color = MORSE_HIGHLIGHT if any_active else THUMB_COLOR
                    radius = 12 if any_active else 9
                    # Outer glow
                    if any_active:
                        cv2.circle(frame, pos, radius + 8,
                                   (*[c // 4 for c in color],), 2, cv2.LINE_AA)
                    cv2.circle(frame, pos, radius, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, pos, radius + 3, color, 2, cv2.LINE_AA)
                else:
                    is_active = active_touches.get(idx, False)
                    # Luôn hiển thị màu riêng cho mỗi ngón, chỉ sáng hơn khi active
                    if is_active:
                        color = FINGER_COLORS[idx]
                        radius = 12
                    else:
                        # Màu nhạt hơn nhưng vẫn là màu riêng
                        base = FINGER_COLORS[idx]
                        color = tuple(max(60, c // 2) for c in base)
                        radius = 7

                    cv2.circle(frame, pos, radius, color, -1, cv2.LINE_AA)
                    if is_active:
                        # Multi-layer glow khi active
                        cv2.circle(frame, pos, radius + 4, color, 2, cv2.LINE_AA)
                        cv2.circle(frame, pos, radius + 8,
                                   tuple(c // 3 for c in color), 1, cv2.LINE_AA)
                        # Vẽ line nối thumb-finger khi chạm
                        if THUMB_TIP in landmarks_px:
                            cv2.line(frame, landmarks_px[THUMB_TIP], pos,
                                     color, 3, cv2.LINE_AA)
                    else:
                        cv2.circle(frame, pos, radius + 2, color, 1, cv2.LINE_AA)
            else:
                # Các landmark khác (khớp ngón) — màu theo ngón
                joint_color = FINGER_BONE_COLORS.get(finger, (130, 125, 140))
                # Nhạt hơn nếu không active
                if not active_touches.get(finger, False):
                    joint_color = tuple(max(50, c // 2) for c in joint_color)
                cv2.circle(frame, pos, 4, joint_color, -1, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────
    # 5. Darken background (làm tối video nền)
    # ─────────────────────────────────────────────────────────
    @staticmethod
    def darken_frame(frame, factor=0.4):
        """Làm tối frame video, thêm tint tím nhẹ để UI nổi bật."""
        return cv2.LUT(frame, _tint_lut(factor))

    # ─────────────────────────────────────────────────────────
    # 6. Vẽ FPS — nhỏ gọn hơn
    # ─────────────────────────────────────────────────────────
    @staticmethod
    def draw_fps(frame, fps: float):
        """Hiển thị FPS ở góc trên giữa."""
        h, w = frame.shape[:2]
        fps_color = (80, 200, 80) if fps >= 20 else (50, 180, 255) if fps >= 10 else (80, 80, 255)
        put_text(frame, f"FPS {fps:.0f}", (w // 2 - 25, 22),
                 scale=0.4, color=fps_color, thickness=1)

    # ─────────────────────────────────────────────────────────
    # 7. Vẽ hiệu ứng flash khi có sự kiện — NÂNG CẤP
    # ─────────────────────────────────────────────────────────
    @staticmethod
    def draw_event_flash(frame, event_type: str, alpha=0.15):
        """Vẽ hiệu ứng flash viền màn hình khi có sự kiện."""
        color_map = {
            "dot": ACCENT_DOT,
            "dash": ACCENT_DASH,
            "confirm": ACCENT_CONFIRM,
            "space": ACCENT_SPACE,
            "backspace": ACCENT_DELETE,
            "clear_all": ACCENT_DELETE,
        }
        color = color_map.get(event_type)
        if color is None:
            return

        h, w = frame.shape[:2]
        overlay = frame.copy()
        border = 8
        # Viền ngoài sáng
        cv2.rectangle(overlay, (0, 0), (w, h), color, border * 2)
        # Viền trong nhạt hơn
        dim_color = tuple(c // 2 for c in color)
        cv2.rectangle(overlay, (border, border), (w - border, h - border), dim_color, border)
        cv2.addWeighted(overlay, alpha * 1.5, frame, 1 - alpha * 1.5, 0, frame)

        # Thêm text indicator ở góc
        label_map = {
            "dot": "DOT .",
            "dash": "DASH -",
            "confirm": "CONFIRM",
            "space": "SPACE",
            "backspace": "DELETE",
            "clear_all": "CLEAR ALL",
        }
        label = label_map.get(event_type, "")
        if label:
            put_text_with_shadow(frame, label, (w // 2 - 50, h // 2 - 80),
                                 scale=0.7, color=color, thickness=2,
                                 shadow_color=(0, 0, 0), offset=2)
