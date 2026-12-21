"""
Genera immagini di griglie di livello L1 (griglia e lettere stampate) con la loro etichetta.

Serve a produrre le statistiche della relazione su molte immagini mai viste dal sistema:
python -m scripts.generate_grids --quante 50 --cartella griglie_test

Con --foto ogni griglia viene "fotografata": stampata su un foglio bianco appoggiato su un tavolo scuro,
in prospettiva, con luce non uniforme, ombra, rumore e compressione JPEG.
python -m scripts.generate_grids --foto --quante 50 --cartella foto_test

Per ogni immagine scrive una riga in <cartella>/etichette.csv: file;N;lettere
(le lettere sono lette riga per riga, es. "VXCSDVFCX"). Lo stesso formato si può usare
a mano per le griglie scritte a mano (livello L2).
"""

import argparse
import os
import random

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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


def fotografa(griglia, rng):

    # Simula la foto di un foglio con la griglia, appoggiato su un tavolo scuro.
    # Arguments:
    #     griglia: immagine BGR della griglia (sfondo bianco).
    #     rng: random.Random, per avere foto riproducibili.
    # Returns: immagine BGR 2000 x 1500.
    casuale = np.random.default_rng(rng.randrange(1 << 30))

    # Il foglio (proporzioni A4) con la griglia al centro, ritagliata sulle linee
    ys, xs = np.nonzero(griglia.min(axis=2) < 128)
    griglia = griglia[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    larghezza, altezza = 1000, 1414
    lato = int(larghezza * rng.uniform(0.6, 0.85))
    griglia = cv.resize(griglia, (lato, lato * griglia.shape[0] // griglia.shape[1]), interpolation=cv.INTER_AREA)
    foglio = np.full((altezza, larghezza, 3), 255, np.uint8)
    oy = (altezza - griglia.shape[0]) // 2 + rng.randint(-altezza // 10, altezza // 10)
    ox = (larghezza - griglia.shape[1]) // 2
    foglio[oy:oy + griglia.shape[0], ox:ox + griglia.shape[1]] = griglia

    # Il tavolo: scuro, leggermente colorato e con grana
    W, H = 2000, 1500
    tinta = rng.uniform(25, 80) * np.array([rng.uniform(0.7, 1.0), rng.uniform(0.8, 1.0), 1.0])
    tavolo = tinta + casuale.normal(0, 6, (H, W, 1))

    # Il foglio appoggiato storto e fotografato in prospettiva
    scala = rng.uniform(0.55, 0.8) * H / altezza
    angolo = np.radians(rng.uniform(-30, 30))
    centro = np.array([W / 2 + rng.uniform(-250, 250), H / 2 + rng.uniform(-100, 100)])
    angoli = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [larghezza / 2, altezza / 2] * scala
    rotazione = np.array([[np.cos(angolo), -np.sin(angolo)], [np.sin(angolo), np.cos(angolo)]])
    destinazione = angoli @ rotazione.T + centro + casuale.normal(0, 30, (4, 2))
    origine = np.float32([[0, 0], [larghezza, 0], [larghezza, altezza], [0, altezza]])
    matrice = cv.getPerspectiveTransform(origine, np.float32(destinazione))
    foglio = cv.warpPerspective(foglio, matrice, (W, H)).astype(np.float32) * rng.uniform(0.85, 0.97)
    maschera = cv.warpPerspective(np.full((altezza, larghezza), 255, np.uint8), matrice, (W, H))
    foto = np.where(maschera[..., None] > 127, foglio, tavolo)

    # Luce che cala da un lato, a volte un'ombra morbida, poi rumore, sfocatura e JPEG
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    direzione = rng.uniform(0, 2 * np.pi)
    luce = np.cos(direzione) * xx / W + np.sin(direzione) * yy / H
    luce = 1 - rng.uniform(0.1, 0.35) * (luce - luce.min()) / (luce.max() - luce.min())
    if rng.random() < 0.5:
        sx, sy, raggio = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(250, 500)
        luce *= 1 - rng.uniform(0.15, 0.35) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * raggio ** 2))
    foto = foto * luce[..., None] + casuale.normal(0, 4, foto.shape)
    foto = cv.GaussianBlur(foto.clip(0, 255).astype(np.uint8), (0, 0), rng.uniform(0.5, 1.3))
    _, jpeg = cv.imencode(".jpg", foto, [cv.IMWRITE_JPEG_QUALITY, rng.randint(70, 92)])
    return cv.imdecode(jpeg, cv.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description="Genera griglie L1 etichettate.")
    parser.add_argument("--quante", type=int, default=30, help="numero di immagini")
    parser.add_argument("--cartella", default="griglie_test", help="cartella di destinazione")
    parser.add_argument("--min-n", type=int, default=3)
    parser.add_argument("--max-n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--foto", action="store_true", help="simula la foto di un foglio su un tavolo scuro")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.cartella, exist_ok=True)
    righe = []
    for k in range(args.quante):
        n = rng.randint(args.min_n, args.max_n)
        lettere = configurazione_casuale(n, rng)
        nome = f"l1_{k:03d}.png"
        percorso = os.path.join(args.cartella, nome)
        disegna_griglia(lettere, n, percorso, rng)
        if args.foto:
            griglia = cv.imread(percorso)
            os.remove(percorso)
            nome = f"foto_{k:03d}.jpg"
            cv.imwrite(os.path.join(args.cartella, nome), fotografa(griglia, rng))
        righe.append(f"{nome};{n};{lettere}")
    with open(os.path.join(args.cartella, "etichette.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(righe) + "\n")
    print(f"Create {args.quante} immagini in {args.cartella}")


if __name__ == "__main__":
    main()
