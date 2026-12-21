"""End-to-end reading of grid images: size detection and letter recognition."""
import os
import random

import cv2 as cv
import pytest
from keras import models

from scripts.generate_grids import configurazione_casuale, disegna_griglia
from smart_vacuum.image_processing import leggi_griglia

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HANDWRITTEN = {
    "griglia1.jpg": "VXC" "SDV" "FCX",
    "griglia2.jpg": "VXCS" "DVXC" "XCFV" "DDVX",
    "griglia3.jpg": "XDCVX" "VCSFV" "DVCXX" "CXDVC" "DVXCV",
}


@pytest.fixture(scope="module")
def model():
    return models.load_model(os.path.join(ROOT, "models", "smart_vacuum.keras"), compile=False)


@pytest.mark.parametrize("name, expected", HANDWRITTEN.items())
def test_handwritten_examples(model, name, expected):
    reading = leggi_griglia(model, cv.imread(os.path.join(ROOT, "examples", name)))
    assert "".join(reading["lettere"]) == expected
    assert reading["correzioni"] == []


@pytest.mark.parametrize("n", range(3, 9))
def test_generated_grids(model, tmp_path, n):
    rng = random.Random(n)
    expected = configurazione_casuale(n, rng)
    path = str(tmp_path / "grid.png")
    disegna_griglia(expected, n, path, rng)
    reading = leggi_griglia(model, cv.imread(path))
    assert reading["n"] == n
    assert "".join(reading["lettere"]) == expected
