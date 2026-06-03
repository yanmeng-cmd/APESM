#!/usr/bin/env python3
"""It covers four cases:
  - 5-bit / HP
  - 5-bit / LP
  - 6-bit / HP
  - 6-bit / LP

For 5-bit cases, f is fixed to 0.

Columns:
  a b c d e f | A B C Err | Carry Sum | Golden | ED | Flag
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output_dist" / "truth_table"


def preprocess(a: int, b: int, c: int, d: int, e: int, f: int) -> tuple[int, int, int, int]:
    A = a | b
    B = c | d
    C = e | f
    Err = a ^ b
    return A, B, C, Err


def hp_logic(A: int, B: int, C: int, Err: int) -> tuple[int, int]:
    carry = (C & (B | A)) | (A & (B | (1 - Err)))
    s = (C & B & A) | ((1 - C) & (B ^ Err)) | ((1 - Err) & (1 - B) & C)
    return carry, s


def lp_logic(A: int, B: int, C: int, Err: int) -> tuple[int, int]:
    carry = A | (C & B)
    s = (C & B & A) | ((1 - C) & (B ^ Err))
    return carry, s


def rows_for(width: int, mode: str):
    maxv = 1 << width
    for v in range(maxv):
        if width == 5:
            a = (v >> 4) & 1
            b = (v >> 3) & 1
            c = (v >> 2) & 1
            d = (v >> 1) & 1
            e = v & 1
            f = 0
        else:
            a = (v >> 5) & 1
            b = (v >> 4) & 1
            c = (v >> 3) & 1
            d = (v >> 2) & 1
            e = (v >> 1) & 1
            f = v & 1
        A, B, C, Err = preprocess(a, b, c, d, e, f)
        carry, s = hp_logic(A, B, C, Err) if mode == "hp" else lp_logic(A, B, C, Err)
        golden = a + b + c + d + e + f
        approx = carry * 2 + s
        ed = abs(golden - approx)
        flag = "OK" if ed == 0 else "ERR"
        yield [a, b, c, d, e, f, A, B, C, Err, carry, s, golden, ed, flag]


def write_txt(path: Path, width: int, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["a", "b", "c", "d", "e", "f", "A", "B", "C", "Err", "Carry", "Sum", "Golden", "ED", "Flag"]
    widths = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 5, 3, 6, 2, 4]

    def fmt(vals):
        return "  ".join(str(v).rjust(w) for v, w in zip(vals, widths))

    with path.open("w", encoding="utf-8") as f:
        f.write(fmt(headers) + "\n")
        f.write("-" * (sum(widths) + 2 * (len(widths) - 1)) + "\n")
        for row in rows_for(width, mode):
            f.write(fmt(row) + "\n")


def main() -> None:
    cases = [
        (5, "hp", "truth_table_5bit_hp.txt"),
        (5, "lp", "truth_table_5bit_lp.txt"),
        (6, "hp", "truth_table_6bit_hp.txt"),
        (6, "lp", "truth_table_6bit_lp.txt"),
    ]

    for width, mode, name in cases:
        path = OUT_DIR / name
        write_txt(path, width, mode)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
