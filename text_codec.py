"""ASCII text <-> 2-bit quantum packet codec."""
from __future__ import annotations


def text_to_bit_pairs(text: str) -> list[str]:
    if not text.isascii():
        raise ValueError("Only ASCII text is supported.")
    bits = "".join(f"{b:08b}" for b in text.encode("ascii"))
    return [bits[i : i + 2] for i in range(0, len(bits), 2)]


def bit_pairs_to_text(pairs: list[str]) -> str:
    bits = "".join(pairs)
    data = bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))
    return data.decode("ascii", errors="replace")


def text_to_char_breakdown(text: str) -> list[dict]:
    if not text.isascii():
        raise ValueError("Only ASCII text is supported.")
    items = []
    for idx, ch in enumerate(text):
        byte_val = ord(ch)
        binary = f"{byte_val:08b}"
        items.append(
            {
                "index": idx,
                "char": ch,
                "ascii": byte_val,
                "binary": binary,
                "packets": [binary[i : i + 2] for i in range(0, 8, 2)],
            }
        )
    return items
