"""
Smart Vacuum: dall'immagine della griglia al piano di pulizia.

Esempi:
    python -m smart_vacuum                       # usa examples/griglia1.jpg e rileva N da solo
    python -m smart_vacuum examples/griglia3.jpg
    python -m smart_vacuum examples/griglia3.jpg --n 5    # N indicato a mano
    python -m smart_vacuum examples/griglia2.jpg --algoritmo BFS      # cerca il piano con BFS invece che con A*
    python -m smart_vacuum examples/griglia2.jpg --algoritmo tutti    # confronta i quattro algoritmi
    python -m smart_vacuum foto.jpg --correggi 2,3=D      # corregge a mano la cella in riga 2, colonna 3
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # meno messaggi di TensorFlow

import cv2 as cv
from keras import models

from .algorithm import ALGORITMI, risolvi, show_solution
from .config import START, FINISH, LETTERE, VUOTA, ESTRANEA, COSTO_MOVIMENTO, COSTO_PULIZIA
from .image_processing import leggi_griglia
from .problem import crea_problema, coordinate, find_position

RADICE = Path(__file__).resolve().parent.parent  # cartella del progetto


def stampa_griglia(lettere, n):
    for riga in range(n):
        print("   " + " ".join(lettere[riga * n:(riga + 1) * n]))


def correzione(testo):

    # Interpreta "riga,colonna=LETTERA" (numerate da 1), per l'opzione --correggi.
    try:
        posizione, lettera = testo.split("=")
        riga, colonna = (int(x) for x in posizione.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{testo}' non è nella forma riga,colonna=LETTERA (es. 2,3=D)")
    lettera = lettera.strip().upper()
    if lettera not in LETTERE:
        raise argparse.ArgumentTypeError(f"'{lettera}' non è una lettera valida ({', '.join(LETTERE)})")
    return riga, colonna, lettera


def applica_correzioni(lettere, n, correzioni):

    # Sostituisce le lettere indicate dall'utente. Returns: lettere corrette e insieme degli indici toccati.
    lettere = list(lettere)
    toccate = set()
    for riga, colonna, lettera in correzioni:
        if not (1 <= riga <= n and 1 <= colonna <= n):
            raise SystemExit(f"--correggi {riga},{colonna}: la griglia è {n}x{n}.")
        indice = (riga - 1) * n + (colonna - 1)
        lettere[indice] = lettera
        toccate.add(indice)
    return lettere, toccate


def descrivi_incerta(cella, n):
    riga, colonna = coordinate(cella["indice"], n)
    if cella["lettera"] == VUOTA:
        return f"   riga {riga}, colonna {colonna}: vuota"
    ipotesi = " o ".join(f"{lettera} ({p:.0%})" for lettera, p in cella["alternative"])
    if cella["lettera"] == ESTRANEA:
        lettera, p = cella["alternative"][0]
        somiglia = f" (la più simile è {lettera}, {p:.0%})" if p >= 0.1 else ""
        return f"   riga {riga}, colonna {colonna}: non sembra nessuna delle sei lettere{somiglia}"
    return f"   riga {riga}, colonna {colonna}: forse {ipotesi}"


def nome_algoritmo(testo):

    # Accetta i nomi senza distinguere maiuscole e minuscole, e "astar" per A*
    # (in alcune shell l'asterisco ha un significato speciale).
    nomi = {nome.lower(): nome for nome in ALGORITMI} | {"astar": "A*", "tutti": "tutti", "nessuno": "nessuno"}
    return nomi.get(testo.lower(), testo)


def scegli_algoritmi(algoritmo, simula):

    # Decide quali algoritmi eseguire e quali piani simulare.
    # Senza --algoritmo basta quello che serve a --simula, o A* se non è indicato neanche quello.
    # Returns: (algoritmi da eseguire, piani da simulare). ValueError se le due opzioni non sono compatibili.
    tutti = list(ALGORITMI)
    if algoritmo is None:
        algoritmo = simula if simula not in (None, "nessuno") else "A*"
    da_eseguire = tutti if algoritmo == "tutti" else [algoritmo]
    if simula is None:
        simula = "A*" if algoritmo == "tutti" else algoritmo
    da_simulare = {"nessuno": [], "tutti": da_eseguire}.get(simula, [simula])
    if not set(da_simulare) <= set(da_eseguire):
        raise ValueError(f"--simula {simula} richiede di eseguire anche {simula}: "
                         f"usa --algoritmo {simula} oppure --algoritmo tutti")
    return da_eseguire, da_simulare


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
    parser.add_argument("--algoritmo", type=nome_algoritmo, default=None, choices=list(ALGORITMI) + ["tutti"],
                        help="algoritmo di ricerca (default: A*, il più veloce tra quelli ottimi); "
                             "'tutti' li confronta, ma BFS e UCS sono lenti sulle griglie grandi")
    parser.add_argument("--simula", type=nome_algoritmo, default=None, choices=list(ALGORITMI) + ["tutti", "nessuno"],
                        help="piano da simulare (default: quello dell'algoritmo scelto)")
    parser.add_argument("--correggi", type=correzione, action="append", default=[], metavar="R,C=L",
                        help="corregge la lettera in riga R, colonna C (da 1); si può ripetere")
    parser.add_argument("--accetta-incerte", action="store_true",
                        help="prosegue con la lettera più probabile anche dove la lettura è incerta")
    parser.add_argument("--esporta", default=None, metavar="FILE",
                        help="salva griglia e piani in un JSON per la grafica web (es. web/simulazione.json)")
    args = parser.parse_args()
    try:
        da_eseguire, da_simulare = scegli_algoritmi(args.algoritmo, args.simula)
    except ValueError as errore:
        parser.error(str(errore))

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
    if lettura["rotazione"]:
        print(f"(il foglio era girato: l'ho ruotato di {lettura['rotazione']}° in senso antiorario)")
    stampa_griglia(lettere, n)

    for indice, prima, dopo in lettura["correzioni"]:
        riga, colonna = coordinate(indice, n)
        print(f"Correzione: cella ({riga},{colonna}) letta come {prima}, assegnata a {dopo} "
              f"(serve esattamente una S e una F)")

    # Correzioni dell'utente, poi controllo delle celle di cui la rete "non è sicura"
    lettere, corrette = applica_correzioni(lettere, n, args.correggi)
    if corrette:
        print("\nGriglia dopo le correzioni indicate:")
        stampa_griglia(lettere, n)
    incerte = [c for c in lettura["incerte"] if c["indice"] not in corrette]
    senza_ipotesi = [c for c in incerte if c["lettera"] in (VUOTA, ESTRANEA)]  # qui non c'è un'ipotesi da accettare
    if incerte and (senza_ipotesi or not args.accetta_incerte):
        print("\nNon sono sicuro di queste celle:")
        for cella in incerte:
            print(descrivi_incerta(cella, n))
        esempio = incerte[0]
        riga, colonna = coordinate(esempio["indice"], n)
        suggerita = esempio["alternative"][0][0] if esempio["alternative"] else "C"
        consiglio = (f"Indica la lettera giusta con --correggi, ad esempio --correggi {riga},{colonna}={suggerita}")
        if not senza_ipotesi:
            consiglio += ", oppure usa --accetta-incerte per tenere la lettera più probabile"
        raise SystemExit(consiglio + ".")
    for cella in incerte:
        riga, colonna = coordinate(cella["indice"], n)
        print(f"Attenzione: cella ({riga},{colonna}) letta come {cella['lettera']} "
              f"con bassa confidenza ({cella['confidenza']:.0%})")
    for speciale in (START, FINISH):
        if lettere.count(speciale) != 1:
            raise SystemExit(f"Dopo le correzioni la griglia ha {lettere.count(speciale)} celle {speciale}: "
                             f"ne serve esattamente una.")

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

    # Ragionamento: ricerca con l'algoritmo scelto (o con tutti, per confrontarli)
    risultati = {}
    for nome in da_eseguire:
        _, tipo = ALGORITMI[nome]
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
    if not da_simulare:
        return
    from .visualization import generate_grid_images  # importato qui: apre finestre grafiche
    for nome in da_simulare:
        if risultati[nome]["azioni"] is not None:
            generate_grid_images(lettere, risultati[nome]["azioni"], find_position(lettere, START))


if __name__ == "__main__":
    main()
