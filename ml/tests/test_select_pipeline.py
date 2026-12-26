"""Tests of the selection rule on made-up results."""

import numpy as np
import pandas as pd
import pytest

from ml.benchmark.select_pipeline import select


def results(**methods):
    """methods: name=(mean lpips, total_ms, peak_vram_mb), on 30 photos."""
    noise = np.random.default_rng(0).normal(0, 0.01, (len(methods), 30))
    return pd.DataFrame(
        [
            {
                "method": name,
                "image_id": photo,
                "test": "B",
                "prompt": "box",
                "hardware": "gpu",
                "lpips": lpips + noise[number, photo],
                "total_ms": ms,
                "peak_vram_mb": vram,
            }
            for number, (name, (lpips, ms, vram)) in enumerate(methods.items())
            for photo in range(30)
        ]
    )


def test_a_clearly_better_method_wins_even_if_slower():
    rows = results(mobilesam_telea=(0.3, 10, 300), mobilesam_lama=(0.1, 200, 500))
    assert select(rows)[0] == "mobilesam_lama"


def test_an_equal_and_faster_method_is_preferred():
    rows = results(mobilesam_lama=(0.1002, 200, 500), sam2_lama=(0.1, 300, 800))
    choice, table = select(rows)
    assert choice == "mobilesam_lama"
    assert table["p_vs_best"].max() == 1  # the best method against itself


def test_too_much_memory_is_refused():
    rows = results(mobilesam_lama=(0.2, 200, 500), mobilesam_sd=(0.1, 900, 9000))
    assert select(rows)[0] == "mobilesam_lama"


def test_two_machines_are_refused():
    rows = results(mobilesam_lama=(0.2, 200, 500))
    other = rows.assign(hardware="cpu")
    with pytest.raises(ValueError, match="one machine"):
        select(pd.concat([rows, other]))
