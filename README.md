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

1. **Computer vision** (`smart_vacuum/image_processing.py`): OpenCV finds the grid, corrects its perspective and splits it into cells. Every quadrilateral in the image is a candidate, and the largest one divided into N×N cells wins, so the edge of a sheet of paper on a dark table is not mistaken for the grid. Cells are found as the closed spaces between the lines, which works with crooked hand-drawn lines and cells of different sizes. If the sheet was photographed sideways, the program tries all four rotations and keeps the one the network is most sure about.
2. **Letter recognition** (`scripts/train_model.py`): a small Keras CNN, trained on six letters of the EMNIST dataset, reads all cells in one call. If it finds two `S` or no `F`, the most likely cells win.
3. **Knowing when it doesn't know**: an empty cell is reported as empty instead of being guessed, and a letter read with less than 70% confidence stops the program. It shows its best guesses and asks for a fix (see [Correcting a reading](#correcting-a-reading)).
4. **Search** (`smart_vacuum/problem.py`, `smart_vacuum/algorithm.py`): BFS, uniform-cost search, greedy best-first and A* look for a plan. A move costs 1, a cleaning action costs 3.
5. **Simulation** (`web/`): the plan is exported to JSON and played in a Three.js scene.

## Results

**Search**, on 200 random grids, 188 of which have a solution:

| Algorithm | Optimal plans | Mean expanded nodes, 3×3 | Mean expanded nodes, 4×4 |
|---|---|---|---|
| BFS | 188 / 188 | 92 | 1,741 |
| Uniform-cost | 188 / 188 | 103 | 1,820 |
| Greedy best-first | 103 / 188 | 12 | 24 |
| **A\*** | **188 / 188** | **25** | **158** |

On the 5×5 grid shown above, A* finds the optimal plan (cost 79) after 1,593 nodes, in about 15 ms.

**Vision, real photos**: three phone photos of hand-drawn grids (`examples/foto1.jpg` to `foto3.jpg`, one of them sideways) are read correctly. In `foto1.jpg` two letters are read correctly but flagged as uncertain, because my `D` has a tail that looks like an `S`.

**Vision, generated grids**: on 60 generated grids with N from 3 to 8: N is correct on 60 of 60, and all 1,989 printed letters are read correctly. The three hand-drawn grids in `examples/` are also read without errors.

On 100 simulated photos of a printed sheet on a dark table (perspective, uneven light, shadows, noise and JPEG compression, N from 3 to 8), N is correct on 100 of 100 and all 3,201 letters are read correctly. The previous version found the grid in 3 of 30 such photos, because it took the edge of the sheet for the grid.

To reproduce these numbers:

```bash
python -m scripts.benchmark ricerca --n 3 4 --per-n 100 --confronta --limite-nodi 1000000
python -m scripts.generate_grids --quante 60 --min-n 3 --max-n 8 --cartella griglie_test
python -m scripts.benchmark immagini --cartella griglie_test
python -m scripts.generate_grids --foto --quante 100 --min-n 3 --max-n 8 --cartella foto_test
python -m scripts.benchmark immagini --cartella foto_test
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

### Correcting a reading

If a cell is empty or the network is not sure, the program stops before planning:

```
Non sono sicuro di queste celle:
   riga 2, colonna 1: forse X (55%) o D (40%)
Indica la lettera giusta con --correggi, ad esempio --correggi 2,1=X, oppure usa --accetta-incerte per tenere la lettera più probabile.
```

Fix it with `--correggi ROW,COLUMN=LETTER` (counting from 1, repeatable), or keep the best guesses with `--accetta-incerte`. Empty cells always need `--correggi`.

## Project layout

| Folder | Contents |
|---|---|
| `smart_vacuum/` | vision, search and command line |
| `scripts/` | network training, grid generator, benchmarks |
| `models/` | trained network |
| `web/` | 3D simulation |
| `examples/` | hand-drawn grids and phone photos |
| `tests/` | automated tests |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check that every plan reaches the goal at its declared cost, that BFS, uniform-cost search and A* are optimal, that the example grids and simulated photos are read correctly, that empty and uncertain cells stop the program, and that the training script refuses to save a model that fails its checks.

## Limitations

- Search still grows quickly with the number of dirty rooms. In a small sample of 11 random 6×6 grids, A* expanded about 8,000 nodes on average; the command line also runs BFS and uniform-cost search, which can take much longer.
- The network knows only the six capital letters used here, and a softmax is not a reliable detector of other letters: in a test with 19 other capital letters, about two thirds were read as one of the six with at least 70% confidence, so they were not flagged.
- Only three real photos have been tested, all with my handwriting and the same light. The larger measurements use simulated photos.
- The rule that trusts a low-confidence `S` or `F` when no other cell comes close was tuned on the same simulated photos it is measured on.

## Background

I built this for the Introduction to Artificial Intelligence exam of my BSc in Computer Science, then extended it with automatic grid detection, the new heuristic, the benchmarks and the 3D simulation. Code comments, command-line options and the simulation interface are in Italian.

## Credits and license

My code is released under the [MIT License](LICENSE).

- `smart_vacuum/aima_search.py` is adapted from [aima-python](https://github.com/aimacode/aima-python), MIT ([license](licenses/AIMA.txt)).
- Floor textures in `web/materiali/` are from [Poly Haven](https://polyhaven.com), CC0.
- The network was trained on [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). The dataset is not included; to retrain, install `requirements-train.txt` and run `python -m scripts.train_model`. Training uses a fixed seed, and the new model replaces the old one only if it reaches 97% accuracy on the test set, gives the same predictions after being reloaded from disk, and reads the three example grids correctly. A run from scratch reaches 98.96% on the test set, against 98.88% for the shipped model, and two runs on the same machine give identical models.
- 3D rendering uses [Three.js](https://threejs.org), MIT.
