import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coins.counter import classify, count_coins, mm_per_pixel, summary  # noqa: E402
from coins.synth import render  # noqa: E402


def test_marker_gives_the_scale():
    img, _ = render({"1 EGP": 1}, px_per_mm=5.0)
    mm_px, _ = mm_per_pixel(img, 40.0)
    assert abs(mm_px - 0.2) < 0.005


def test_counts_and_total_on_a_rendered_photo():
    img, _ = render({"25 PT": 3, "50 PT": 2, "1 EGP": 4}, seed=3)
    coins, _, _ = count_coins(img)
    s = summary(coins)
    assert s["by_denomination"] == {"25 PT": 3, "50 PT": 2, "1 EGP": 4}
    assert s["total_egp"] == 5.75


def test_colour_breaks_a_size_tie():
    assert classify(24.0, "bimetal") == "1 EGP"
    assert classify(24.0, "brass") == "50 PT"
    assert classify(22.0, "silver") == "25 PT"
