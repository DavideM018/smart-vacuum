"""
Genera immagini di griglie di livello L1 (griglia e lettere stampate) con la loro etichetta.

Serve a produrre le statistiche della relazione su molte immagini mai viste dal sistema:
python -m scripts.generate_grids --quante 50 --cartella griglie_test

Per ogni immagine scrive una riga in <cartella>/etichette.csv: file;N;lettere
(le lettere sono lette riga per riga, es. "VXCSDVFCX"). Lo stesso formato si può usare
a mano per le griglie scritte a mano (livello L2).
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FONT = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"]


def configurazione_casuale(n, rng):

    # Una S, una F e le altre stanze scelte a caso tra C, D, V, X.
    celle = rng.choices("CDVX", weights=[3, 3, 2, 1.5], k=n * n - 2) + ["S", "F"]
    rng.shuffle(celle)
    return "".join(celle)


def disegna_griglia(lettere, n, percorso, rng):

    # Disegna la griglia come nelle immagini di esempio della consegna: bordo nero, lettere centrate.
    lato_cella = rng.uniform(0.9, 1.3)
    spessore = rng.uniform(1.0, 3.0)
    font = rng.choice(FONT)
    dimensione = rng.uniform(26, 40) * lato_cella * 3 / max(n, 3)

    fig, ax = plt.subplots(figsize=(n * lato_cella + 0.6, n * lato_cella + 0.6), dpi=100)
    ax.set_xlim(-0.3, n + 0.3)
    ax.set_ylim(n + 0.3, -0.3)
    ax.axis("off")
    for k in range(n + 1):
        ax.plot([0, n], [k, k], color="black", linewidth=spessore)
        ax.plot([k, k], [0, n], color="black", linewidth=spessore)
    for i, lettera in enumerate(lettere):
        riga, colonna = divmod(i, n)
        ax.text(colonna + 0.5 + rng.uniform(-0.08, 0.08), riga + 0.5 + rng.uniform(-0.08, 0.08), lettera,
                ha="center", va="center", fontsize=dimensione, family=font)
    fig.savefig(percorso, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Genera griglie L1 etichettate.")
    parser.add_argument("--quante", type=int, default=30, help="numero di immagini")
    parser.add_argument("--cartella", default="griglie_test", help="cartella di destinazione")
    parser.add_argument("--min-n", type=int, default=3)
    parser.add_argument("--max-n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.cartella, exist_ok=True)
    righe = []
    for k in range(args.quante):
        n = rng.randint(args.min_n, args.max_n)
        lettere = configurazione_casuale(n, rng)
        nome = f"l1_{k:03d}.png"
        disegna_griglia(lettere, n, os.path.join(args.cartella, nome), rng)
        righe.append(f"{nome};{n};{lettere}")
    with open(os.path.join(args.cartella, "etichette.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(righe) + "\n")
    print(f"Create {args.quante} immagini in {args.cartella}")


if __name__ == "__main__":
    main()
