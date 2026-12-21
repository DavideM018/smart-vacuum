# Smart Vacuum

[![tests](https://github.com/DavideM018/smart-vacuum/actions/workflows/tests.yml/badge.svg)](https://github.com/DavideM018/smart-vacuum/actions/workflows/tests.yml)

An AI robot vacuum that reads a hand-drawn map of a house, works out the cheapest cleaning plan, and carries it out in a 3D simulation.

![The robot cleaning a room in the 3D simulation](docs/simulation.webp)

## How it works

| Input image | 3D simulation |
|---|---|
| <img src="examples/griglia3.jpg" width="300" alt="Hand-drawn 5x5 grid of letters"> | <img src="docs/overview.jpg" width="520" alt="The same grid as a 3D house"> |

Each cell of the N×N grid is a room, and its letter gives the state of that room:

| Letter | Room |
|---|---|
| `S` / `F` | start / finish |
| `C` | clean |
| `D` | dirty (one cleaning action) |
| `V` | very dirty (two cleaning actions) |
| `X` | closed |

1. **Computer vision** (`smart_vacuum/image_processing.py`): OpenCV finds the grid, corrects its perspective and detects N from the grid lines.
2. **Letter recognition** (`scripts/train_model.py`): a small Keras CNN, trained on six letters of the EMNIST dataset, reads all cells in one call. If it finds two `S` or no `F`, the most likely cells win.
3. **Search** (`smart_vacuum/problem.py`, `smart_vacuum/algorithm.py`): BFS, uniform-cost search, greedy best-first and A* look for a plan. A move costs 1, a cleaning action costs 3.
4. **Simulation** (`web/`): the plan is exported to JSON and played in a Three.js scene.

## Results

**Search**, on 200 random grids, 188 of which have a solution:

| Algorithm | Optimal plans | Mean expanded nodes, 3×3 | Mean expanded nodes, 4×4 |
|---|---|---|---|
| BFS | 188 / 188 | 304 | 13,568 |
| Uniform-cost | 188 / 188 | 313 | 13,608 |
| Greedy best-first | 77 / 188 | 14 | 36 |
| **A\*** | **188 / 188** | **54** | **1,137** |
| A* with my first heuristic | 154 / 188 | 255 | 9,069 |

BFS is optimal on these grids, but unlike uniform-cost search and A* it does not guarantee it, because actions have different costs.

On the 5×5 grid shown above, A* expands 29,744 nodes and BFS 664,601, for the same optimal cost of 79.

**Vision**, on 60 generated grids with N from 3 to 8: N is correct on 60 of 60, and all 1,989 printed letters are read correctly. The three hand-drawn grids in `examples/` are also read without errors.

To reproduce these numbers:

```bash
python -m scripts.benchmark ricerca --n 3 4 --per-n 100
python -m scripts.generate_grids --quante 60 --min-n 3 --max-n 8 --cartella griglie_test
python -m scripts.benchmark immagini --cartella griglie_test
```

### The heuristic

My first heuristic added up the distances from the robot to every dirty room. It counted the same steps more than once, so it could overestimate, and A* missed the optimal plan on 34 of the 188 grids.

The current one adds two costs that no plan can avoid:

- **Remaining cleaning:** 3 for each `D`, 6 for each `V`.
- **Longest forced trip:** the maximum, over all dirty rooms *d*, of `dist(robot, d) + dist(d, F)`, going around closed rooms.

It never overestimates and it is consistent, so A* always returns an optimal plan. The tests check consistency on every reachable state of ten 3×3 grids.

## Quick start

Requires Python 3.12 or 3.13.

```bash
git clone https://github.com/DavideM018/smart-vacuum.git
cd smart-vacuum
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m smart_vacuum examples/griglia3.jpg --simula nessuno --esporta web/simulazione.json
python -m http.server 8000 -d web
```

Then open <http://localhost:8000>. The page loads Three.js from a CDN, so it needs an internet connection.

Use `--n 5` to set the grid size by hand. Without `--simula nessuno`, the plan also opens step by step in Matplotlib windows.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check that every plan reaches the goal at its declared cost, that A* matches uniform-cost search, and that the example grids are read correctly.

## Limitations

- Search grows quickly with the number of dirty rooms: A* is fast up to about 5×5, larger grids can take much longer.
- The network knows only the six capital letters used here.
- The hand-drawn examples were drawn on a computer. Photos of paper grids have not been measured.

## Background

I built this for the Introduction to Artificial Intelligence exam of my BSc in Computer Science, then extended it with automatic grid detection, the new heuristic, the benchmarks and the 3D simulation. Code comments, command-line options and the simulation interface are in Italian.

## Credits and license

My code is released under the [MIT License](LICENSE).

- `smart_vacuum/aima_search.py` is adapted from [aima-python](https://github.com/aimacode/aima-python), MIT ([license](licenses/AIMA.txt)).
- Floor textures in `web/materiali/` are from [Poly Haven](https://polyhaven.com), CC0.
- The network was trained on [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). The dataset is not included; to retrain, install `requirements-train.txt` and run `python scripts/train_model.py`.
- 3D rendering uses [Three.js](https://threejs.org), MIT.
