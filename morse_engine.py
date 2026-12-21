# ===========================================================
# morse_engine.py - Bộ xử lý logic Morse (Thêm, Xóa, Dịch)
# ===========================================================

from morse_dict import MORSE_TO_CHAR, decode_morse, predict_candidates

MAX_SYMBOLS = max(map(len, MORSE_TO_CHAR))


class MorseEngine:
    """
    Quản lý trạng thái nhập liệu Morse:
    - current_morse: chuỗi dot/dash đang nhập cho ký tự hiện tại
    - message: câu văn bản đã hoàn thành
    """

    def __init__(self):
        self.current_morse: str = ""    # Chuỗi ".-" đang gõ
        self.message: str = ""          # Tin nhắn đã dịch

        # Feedback cho UI (reset mỗi frame)
        self.last_action: str = ""
        self.last_decoded_char: str = ""

    def add_dot(self):
        """Thêm 1 dấu chấm (.) vào chuỗi Morse hiện tại."""
        self._add_symbol(".", "DOT added")

    def add_dash(self):
        """Thêm 1 dấu gạch ngang (-) vào chuỗi Morse hiện tại."""
        self._add_symbol("-", "DASH added")

    def _add_symbol(self, symbol, action):
        if len(self.current_morse) >= MAX_SYMBOLS:
            self.last_action = "Max symbols: confirm or delete"
            return
        self.current_morse += symbol
        self.last_action = action

    def confirm(self) -> str:
        """
        Xác nhận chuỗi Morse hiện tại, dịch ra ký tự và thêm vào message.
        Trả về ký tự đã dịch (hoặc '?' nếu không hợp lệ).
        """
        if not self.current_morse:
            self.last_action = "Nothing to confirm"
            return ""

        char = decode_morse(self.current_morse)
        self.last_decoded_char = char
        self.message += char
        self.last_action = f"Confirmed: {self.current_morse} → {char}"
        self.current_morse = ""
        return char

    def add_space(self):
        """Thêm khoảng trắng vào message (double-tap Ring)."""
        # Nếu có chuỗi morse đang nhập dở, confirm trước
        if self.current_morse:
            self.confirm()
        self.message += " "
        self.last_action = "SPACE added"

    def backspace(self):
        """Xóa dấu Morse cuối cùng trong chuỗi đang nhập."""
        if self.current_morse:
            removed = self.current_morse[-1]
            self.current_morse = self.current_morse[:-1]
            self.last_action = f"Removed '{removed}'"
        elif self.message:
            # Nếu chuỗi morse trống, xóa ký tự cuối trong message
            removed = self.message[-1]
            self.message = self.message[:-1]
            self.last_action = f"Removed '{removed}' from message"
        else:
            self.last_action = "Nothing to delete"

    def clear_all(self):
        """Xóa toàn bộ (chuỗi Morse hiện tại + message)."""
        self.current_morse = ""
        self.message = ""
        self.last_decoded_char = ""
        self.last_action = "CLEARED ALL"

    def get_prediction(self) -> str:
        """
        Trả về ký tự được dự đoán (exact match) cho chuỗi Morse hiện tại.
        Nếu chưa có exact match, trả về chuỗi rỗng.
        """
        if not self.current_morse:
            return ""
        char = decode_morse(self.current_morse)
        return char if char != "?" else ""

    def get_candidates(self) -> list[str]:
        """Trả về danh sách ký tự có thể khớp tiếp."""
        return predict_candidates(self.current_morse)
