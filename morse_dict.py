# ===========================================================
# morse_dict.py - Bảng mã Morse tiêu chuẩn quốc tế (ITU)
# ===========================================================

MORSE_TO_CHAR = {
    # Chữ cái A-Z
    ".-":   "A",   "-...": "B",   "-.-.": "C",   "-..":  "D",
    ".":    "E",   "..-.": "F",   "--.":  "G",   "....": "H",
    "..":   "I",   ".---": "J",   "-.-":  "K",   ".-..": "L",
    "--":   "M",   "-.":   "N",   "---":  "O",   ".--.": "P",
    "--.-": "Q",   ".-.":  "R",   "...":  "S",   "-":    "T",
    "..-":  "U",   "...-": "V",   ".--":  "W",   "-..-": "X",
    "-.--": "Y",   "--..": "Z",

    # Chữ số 0-9
    "-----": "0",  ".----": "1",  "..---": "2",  "...--": "3",
    "....-": "4",  ".....": "5",  "-....": "6",  "--...": "7",
    "---..": "8",  "----.": "9",
}

# Bảng ngược: Ký tự -> Morse (dùng cho UI hiển thị)
CHAR_TO_MORSE = {v: k for k, v in MORSE_TO_CHAR.items()}


def decode_morse(morse_str: str) -> str:
    """Dịch chuỗi Morse sang ký tự. Trả về '?' nếu không hợp lệ."""
    return MORSE_TO_CHAR.get(morse_str, "?")


def predict_candidates(morse_str: str) -> list[str]:
    """
    Trả về danh sách ký tự có thể khớp nếu tiếp tục thêm dot/dash.
    Hữu ích để gợi ý (predictive) trên UI.
    """
    if not morse_str:
        return list(MORSE_TO_CHAR.values())
    return [
        MORSE_TO_CHAR[k]
        for k in MORSE_TO_CHAR
        if k.startswith(morse_str)
    ]
