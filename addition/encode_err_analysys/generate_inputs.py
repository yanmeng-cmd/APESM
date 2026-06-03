#!/usr/bin/env python3
"""It generates four standard datasets:
  - u5.txt
  - u6.txt
  - g5.txt
  - g6.txt
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_dist"
DEFAULT_SEED = 2026
DEFAULT_CENTER_5 = 15.5
DEFAULT_SIGMA_5 = 5.5
DEFAULT_CENTER_6 = 31.5
DEFAULT_SIGMA_6 = 10.5
GAUSSIAN_SIZE = 100_000

State = Tuple[int, ...]


def int_to_state(v: int, width: int) -> State:
    return tuple((v >> shift) & 1 for shift in range(width - 1, -1, -1))


def write_states(path: Path, states: Iterable[State]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in states:
            f.write(" ".join(str(x) for x in row) + "\n")


def exhaustive_uniform_states(width: int) -> List[State]:
    return [int_to_state(v, width) for v in range(1 << width)]


def gaussian_weights(width: int, center: float, sigma: float) -> List[float]:
    count = 1 << width
    weights = [math.exp(-((v - center) ** 2) / (2.0 * sigma * sigma)) for v in range(count)]
    total = sum(weights)
    return [w / total for w in weights]


def sample_weighted_states(width: int, n: int, weights: Sequence[float], rng: random.Random) -> List[State]:
    population = list(range(1 << width))
    sampled = rng.choices(population, weights=weights, k=n)
    return [int_to_state(v, width) for v in sampled]


def main() -> None:
    rng = random.Random(DEFAULT_SEED)

    configs = [
        (5, DEFAULT_CENTER_5, DEFAULT_SIGMA_5, "u5.txt", "g5.txt"),
        (6, DEFAULT_CENTER_6, DEFAULT_SIGMA_6, "u6.txt", "g6.txt"),
    ]

    for width, center, sigma, uniform_name, gaussian_name in configs:
        weights = gaussian_weights(width, center, sigma)

        uniform_states = exhaustive_uniform_states(width)
        write_states(INPUT_DIR / uniform_name, uniform_states)
        print(f"Wrote {len(uniform_states)} uniform states to {INPUT_DIR / uniform_name}")

        gaussian_states = sample_weighted_states(width, GAUSSIAN_SIZE, weights, rng)
        write_states(INPUT_DIR / gaussian_name, gaussian_states)
        print(f"Wrote {len(gaussian_states)} gaussian states to {INPUT_DIR / gaussian_name}")


if __name__ == "__main__":
    main()
