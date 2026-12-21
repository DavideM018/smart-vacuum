"""End-to-end reading of grid images: size detection and letter recognition."""
import os
import random

import cv2 as cv
import numpy as np
import pytest
from keras import models

from scripts.generate_grids import configurazione_casuale, disegna_griglia, fotografa
from smart_vacuum.config import LETTERE, VUOTA
from smart_vacuum.image_processing import celle_incerte, leggi_griglia

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HANDWRITTEN = {
    "griglia1.jpg": "VXC" "SDV" "FCX",
    "griglia2.jpg": "VXCS" "DVXC" "XCFV" "DDVX",
    "griglia3.jpg": "XDCVX" "VCSFV" "DVCXX" "CXDVC" "DVXCV",
}


# Phone photos of hand-drawn grids: crooked lines, cells of different sizes, and foto3 taken sideways
PHOTOS = {
    "foto1.jpg": ("SDDCV" "XVDDC" "DXVVD" "XCCDD" "DVCDF", 0),
    "foto2.jpg": ("SDCV" "XXDD" "VCVD" "XCDF", 0),
    "foto3.jpg": ("XVD" "DSC" "XVF", 90),
}


@pytest.fixture(scope="module")
def model():
    return models.load_model(os.path.join(ROOT, "models", "smart_vacuum.keras"), compile=False)


@pytest.mark.parametrize("name, expected", HANDWRITTEN.items())
def test_handwritten_examples(model, name, expected):
    reading = leggi_griglia(model, cv.imread(os.path.join(ROOT, "examples", name)))
    assert "".join(reading["lettere"]) == expected
    assert reading["correzioni"] == []


@pytest.mark.parametrize("name, expected", PHOTOS.items())
def test_real_photos(model, name, expected):
    letters, rotation = expected
    reading = leggi_griglia(model, cv.imread(os.path.join(ROOT, "examples", name)))
    assert "".join(reading["lettere"]) == letters
    assert reading["rotazione"] == rotation


@pytest.mark.parametrize("n", range(3, 9))
def test_generated_grids(model, tmp_path, n):
    rng = random.Random(n)
    expected = configurazione_casuale(n, rng)
    path = str(tmp_path / "grid.png")
    disegna_griglia(expected, n, path, rng)
    reading = leggi_griglia(model, cv.imread(path))
    assert reading["n"] == n
    assert "".join(reading["lettere"]) == expected


@pytest.mark.parametrize("seed", range(6))
def test_photo_of_a_sheet_on_a_dark_table(model, tmp_path, seed):
    # The edge of the sheet is a larger quadrilateral than the grid: it must not be taken for the grid.
    rng = random.Random(100 + seed)
    n = 3 + seed % 4
    expected = configurazione_casuale(n, rng)
    path = str(tmp_path / "grid.png")
    disegna_griglia(expected, n, path, rng)
    photo = fotografa(cv.imread(path), rng)
    reading = leggi_griglia(model, photo)
    assert reading["n"] == n
    assert "".join(reading["lettere"]) == expected


def test_empty_cell_is_reported_not_guessed(model):
    image = cv.imread(os.path.join(ROOT, "examples", "griglia2.jpg"))
    h, w = image.shape[:2]
    image[h // 2 + 20:3 * h // 4 - 15, w // 4 + 15:w // 2 - 15] = 255  # erase the C in row 3, column 2
    reading = leggi_griglia(model, image)
    assert reading["lettere"][9] == VUOTA
    assert [c["indice"] for c in reading["incerte"]] == [9]


def test_low_confidence_cells_are_reported():
    probabilities = np.zeros((3, len(LETTERE)))
    probabilities[0, LETTERE.index("C")] = 0.95
    probabilities[1, LETTERE.index("D")], probabilities[1, LETTERE.index("V")] = 0.55, 0.45
    uncertain = celle_incerte(["C", "D", VUOTA], probabilities)
    assert [c["indice"] for c in uncertain] == [1, 2]
    assert [letter for letter, _ in uncertain[0]["alternative"]] == ["D", "V"]


def test_start_and_finish_trust_the_one_cell_constraint():
    # A small F read with low probability is still reliable if no other cell looks like an F.
    probabilities = np.full((4, len(LETTERE)), 0.001)
    probabilities[:, LETTERE.index("C")] = 0.9
    probabilities[2, LETTERE.index("F")] = 0.2
    assert celle_incerte(["C", "C", "F", "C"], probabilities) == []
    probabilities[3, LETTERE.index("F")] = 0.15  # now a second cell looks almost as much like an F
    assert [c["indice"] for c in celle_incerte(["C", "C", "F", "C"], probabilities)] == [2]
