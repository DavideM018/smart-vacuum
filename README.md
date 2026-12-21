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
| BFS | 188 / 188 | 92 | 1,741 |
| Uniform-cost | 188 / 188 | 103 | 1,820 |
| Greedy best-first | 103 / 188 | 12 | 24 |
| **A\*** | **188 / 188** | **25** | **158** |

On the 5×5 grid shown above, A* finds the optimal plan (cost 79) after 1,593 nodes, in about 15 ms.

**Vision**, on 60 generated grids with N from 3 to 8: N is correct on 60 of 60, and all 1,989 printed letters are read correctly. The three hand-drawn grids in `examples/` are also read without errors.

To reproduce these numbers:

```bash
python -m scripts.benchmark ricerca --n 3 4 --per-n 100 --confronta --limite-nodi 1000000
python -m scripts.generate_grids --quante 60 --min-n 3 --max-n 8 --cartella griglie_test
python -m scripts.benchmark immagini --cartella griglie_test
```

### How the search got faster

The first version treated cleaning as something to plan. It is not: every valid plan contains the same cleaning actions, so their cost is fixed. Only the order in which the robot visits the dirty rooms matters, which makes this a travelling salesman problem that ends in `F`.

Two changes follow from that:

- **Clean immediately.** In a dirty room, cleaning is the only action. Moving a cleaning action to the first visit changes neither the moves nor the cost, so no optimal plan is lost, and the search skips every "pass now, clean later" variant.
- **A stronger heuristic.** Remaining cleaning cost, plus the distance to the nearest dirty room, plus the minimum spanning tree of the dirty rooms and `F`. It never overestimates and it is consistent, so A* stays optimal.

| A* version | Optimal plans | Nodes, 4×4 (mean) | Nodes, 5×5 example |
|---|---|---|---|
| 1. Sum of distances to all dirty rooms | 154 / 188 | 9,069 | – |
| 2. Longest forced trip | 188 / 188 | 1,137 | 29,744 |
| **3. Clean immediately + spanning tree** | **188 / 188** | **158** | **1,593** |

The proofs are in the comments of `smart_vacuum/problem.py`. The tests compare the plans with an independent dynamic programming solution, and check consistency on every reachable state of ten 3×3 grids.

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

## Project layout

| Folder | Contents |
|---|---|
| `smart_vacuum/` | vision, search and command line |
| `scripts/` | network training, grid generator, benchmarks |
| `models/` | trained network |
| `web/` | 3D simulation |
| `examples/` | hand-drawn grids |
| `tests/` | automated tests |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check that every plan reaches the goal at its declared cost, that BFS, uniform-cost search and A* are optimal, and that the example grids are read correctly.

## Limitations

- Search still grows quickly with the number of dirty rooms. In a small sample of 11 random 6×6 grids, A* expanded about 8,000 nodes on average; the command line also runs BFS and uniform-cost search, which can take much longer.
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
