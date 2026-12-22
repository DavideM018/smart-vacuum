"""Command line: the program stops on cells it cannot read, and the user can correct them."""
import os
import subprocess
import sys

import cv2 as cv
import pytest

from smart_vacuum.__main__ import scegli_algoritmi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    return subprocess.run([sys.executable, "-m", "smart_vacuum", *args, "--simula", "nessuno"],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)


@pytest.fixture(scope="module")
def grid_with_empty_cell(tmp_path_factory):
    image = cv.imread(os.path.join(ROOT, "examples", "griglia1.jpg"))
    h, w = image.shape[:2]
    image[h // 3 + 15:2 * h // 3 - 15, w // 3 + 15:2 * w // 3 - 15] = 255  # erase the D in the centre
    path = str(tmp_path_factory.mktemp("cli") / "empty.png")
    cv.imwrite(path, image)
    return path


def test_stops_on_an_empty_cell(grid_with_empty_cell):
    result = run(grid_with_empty_cell)
    assert result.returncode != 0
    assert "riga 2, colonna 2: vuota" in result.stdout
    assert "--correggi 2,2=" in result.stderr


def test_accepting_uncertain_cells_does_not_skip_empty_ones(grid_with_empty_cell):
    assert run(grid_with_empty_cell, "--accetta-incerte").returncode != 0


def test_correction_lets_the_plan_run(grid_with_empty_cell):
    result = run(grid_with_empty_cell, "--correggi", "2,2=D")
    assert result.returncode == 0, result.stderr
    assert "Soluzione trovata con A*" in result.stdout


def test_rejects_an_invalid_correction(grid_with_empty_cell):
    result = run(grid_with_empty_cell, "--correggi", "2,2=Q")
    assert result.returncode != 0
    assert "non è una lettera valida" in result.stderr


ALL = ["BFS", "UCS", "Greedy", "A*"]


@pytest.mark.parametrize("algorithm, simulate, expected", [
    (None, None, (["A*"], ["A*"])),
    ("BFS", None, (["BFS"], ["BFS"])),
    ("BFS", "nessuno", (["BFS"], [])),
    ("tutti", None, (ALL, ["A*"])),
    ("tutti", "tutti", (ALL, ALL)),
    (None, "UCS", (["UCS"], ["UCS"])),
    (None, "tutti", (ALL, ALL)),
])
def test_which_algorithms_run(algorithm, simulate, expected):
    assert scegli_algoritmi(algorithm, simulate) == expected


def test_cannot_simulate_an_algorithm_that_does_not_run():
    with pytest.raises(ValueError, match="--algoritmo tutti"):
        scegli_algoritmi("A*", "BFS")


@pytest.mark.parametrize("option, runs", [([], "A*"), (["--algoritmo", "bfs"], "BFS")])
def test_only_the_chosen_algorithm_runs(option, runs):
    result = run(os.path.join(ROOT, "examples", "griglia1.jpg"), *option)
    assert result.returncode == 0, result.stderr
    assert [name for name in ALL if f"Soluzione trovata con {name} " in result.stdout] == [runs]
