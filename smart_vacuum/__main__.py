"""
Smart Vacuum: dall'immagine della griglia al piano di pulizia.

Esempi:
    python -m smart_vacuum                       # usa examples/griglia1.jpg e rileva N da solo
    python -m smart_vacuum examples/griglia3.jpg
    python -m smart_vacuum examples/griglia3.jpg --n 5    # N indicato a mano
    python -m smart_vacuum examples/griglia2.jpg --simula tutti
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # meno messaggi di TensorFlow

import cv2 as cv
from keras import models

from .algorithm import ALGORITMI, risolvi, show_solution
from .config import START, COSTO_MOVIMENTO, COSTO_PULIZIA
from .image_processing import leggi_griglia
from .problem import crea_problema, coordinate, find_position

RADICE = Path(__file__).resolve().parent.parent  # cartella del progetto

SOGLIA_CONFIDENZA = 0.6  # sotto questa probabilità la lettera viene segnalata come incerta


def stampa_griglia(lettere, n):
    for riga in range(n):
        print("   " + " ".join(lettere[riga * n:(riga + 1) * n]))


def esporta_json(percorso, immagine, n, lettere, lettura, risultati):

    # Salva griglia e piani trovati in un file JSON, letto dalla grafica web (cartella web/).
    dati = {
        "immagine": os.path.basename(immagine),
        "n": n,
        "griglia": list(lettere),
        "start": lettere.index("S"),
        "finish": lettere.index("F"),
        "confidenza": [round(float(p), 3) for p in lettura["probabilita"].max(axis=1)],
        "costi": {"movimento": COSTO_MOVIMENTO, "pulizia": COSTO_PULIZIA},
        "algoritmi": {
            nome: {
                "esito": r["esito"],
                "costo": r["costo"],
                "azioni": list(r["azioni"]) if r["azioni"] is not None else None,
                "nodi_espansi": int(r["nodi_espansi"]),
                "tempo": round(r["tempo"], 4),
            }
            for nome, r in risultati.items()
        },
    }
    cartella = os.path.dirname(percorso)
    if cartella:
        os.makedirs(cartella, exist_ok=True)
    with open(percorso, "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, indent=2)
    print(f"\nSimulazione esportata in {percorso}")


def main():
    parser = argparse.ArgumentParser(prog="python -m smart_vacuum", description="Smart Vacuum")
    parser.add_argument("immagine", nargs="?", default=str(RADICE / "examples" / "griglia1.jpg"), help="immagine della griglia")
    parser.add_argument("--n", type=int, default=None, help="dimensione N (se omessa viene rilevata)")
    parser.add_argument("--modello", default=str(RADICE / "models" / "smart_vacuum.keras"), help="file del modello addestrato")
    parser.add_argument("--simula", default="A*", choices=list(ALGORITMI) + ["tutti", "nessuno"],
                        help="piano da simulare (default: A*)")
    parser.add_argument("--esporta", default=None, metavar="FILE",
                        help="salva griglia e piani in un JSON per la grafica web (es. web/simulazione.json)")
    args = parser.parse_args()

    # Inizializzazione
    image = cv.imread(args.immagine)
    if image is None:
        raise SystemExit(f"Impossibile leggere l'immagine '{args.immagine}'.")
    model = models.load_model(args.modello, compile=False)

    # Sensori: lettura della griglia
    try:
        lettura = leggi_griglia(model, image, args.n)
    except ValueError as errore:
        raise SystemExit(str(errore))
    n, lettere = lettura["n"], lettura["lettere"]

    print(f"\nGriglia {n}x{n} " + ("(N rilevato automaticamente)" if args.n is None else "(N indicato)"))
    stampa_griglia(lettere, n)

    for indice, prima, dopo in lettura["correzioni"]:
        riga, colonna = coordinate(indice, n)
        print(f"Correzione: cella ({riga},{colonna}) letta come {prima}, assegnata a {dopo} "
              f"(serve esattamente una S e una F)")
    probabilita_max = lettura["probabilita"].max(axis=1)
    for indice, p in enumerate(probabilita_max):
        if p < SOGLIA_CONFIDENZA:
            riga, colonna = coordinate(indice, n)
            print(f"Attenzione: cella ({riga},{colonna}) riconosciuta come {lettere[indice]} "
                  f"con bassa confidenza ({p:.0%})")

    # Stato iniziale e goal
    smart_vacuum, array_goal = crea_problema(lettere, n)
    print("\nStato goal:")
    stampa_griglia(array_goal, n)

    # Controllo che il problema abbia soluzione
    irraggiungibili = smart_vacuum.stanze_irraggiungibili()
    if irraggiungibili:
        print("\nIl problema non ha soluzione: queste stanze non sono raggiungibili a causa delle X:")
        for indice, lettera in irraggiungibili:
            riga, colonna = coordinate(indice, n)
            print(f"   stanza {lettera} in riga {riga}, colonna {colonna}")
        return

    # Ragionamento: ricerca con algoritmi non informati e informati
    risultati = {}
    for nome, (_, tipo) in ALGORITMI.items():
        risultato = risolvi(smart_vacuum, nome)
        risultati[nome] = risultato
        print(f"\nSoluzione trovata con {nome} (ricerca {tipo}):")
        show_solution(risultato)

    print(f"\n{'Algoritmo':<10}{'Costo':>8}{'Azioni':>8}{'Nodi espansi':>15}{'Tempo (s)':>12}")
    for nome, r in risultati.items():
        azioni = len(r["azioni"]) if r["azioni"] is not None else "-"
        print(f"{nome:<10}{str(r['costo']):>8}{azioni:>8}{r['nodi_espansi']:>15}{r['tempo']:>12.4f}")

    # Esportazione per la grafica web
    if args.esporta:
        esporta_json(args.esporta, args.immagine, n, lettere, lettura, risultati)

    # Esecuzione: simulazione del piano
    if args.simula == "nessuno":
        return
    from .visualization import generate_grid_images  # importato qui: apre finestre grafiche
    da_simulare = list(ALGORITMI) if args.simula == "tutti" else [args.simula]
    for nome in da_simulare:
        if risultati[nome]["azioni"] is not None:
            generate_grid_images(lettere, risultati[nome]["azioni"], find_position(lettere, START))


if __name__ == "__main__":
    main()
