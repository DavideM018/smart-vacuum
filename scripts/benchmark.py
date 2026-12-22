"""
Statistiche per la relazione.

1) Prestazioni della ricerca su griglie casuali di dimensione crescente:
       python -m scripts.benchmark ricerca --n 3 4 5 --per-n 20 --limite-nodi 300000
   Per ogni N e ogni algoritmo riporta problemi risolti, senza soluzione, oltre il limite,
   quante volte il costo è ottimo, costo medio, nodi espansi e tempo.
   Il dettaglio di ogni esecuzione va in statistiche_ricerca.csv.

2) Classificazione delle lettere ed estrazione degli stati dalle immagini:
       python -m scripts.benchmark immagini --cartella griglie_test
   La cartella deve contenere etichette.csv con righe "file;N;lettere" (vedi scripts/generate_grids.py).
   Riporta N rilevato correttamente, accuratezza per lettera, matrice di confusione e
   griglie lette senza errori. Il dettaglio va in statistiche_immagini.csv.

3) Robustezza delle soglie della visione:
       python -m scripts.benchmark soglie --cartelle examples griglie_test foto_test
   Moltiplica ogni soglia per 0,5, 0,75, 1,25 e 1,5 e conta griglie lette senza errori
   ed errori non segnalati.
"""

import argparse
import csv
import os
import random
import statistics
from collections import Counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from smart_vacuum.algorithm import ALGORITMI, risolvi
from smart_vacuum.config import ESTRANEA, LETTERE, VUOTA
from smart_vacuum.problem import crea_problema, heuristic_originale, heuristic_tragitto


#################### RICERCA ####################

# Versioni precedenti di A*, senza pulizia immediata: servono solo come confronto.
A_STAR_PRECEDENTI = {
    "A* (prima versione)": heuristic_originale,
    "A* (seconda versione)": heuristic_tragitto,
}


def griglia_casuale(n, rng, pesi):

    # Una S, una F e le altre stanze estratte con i pesi indicati per C, D, V, X.
    celle = rng.choices("CDVX", weights=pesi, k=n * n - 2) + ["S", "F"]
    rng.shuffle(celle)
    return celle


def statistiche_ricerca(args):

    rng = random.Random(args.seed)
    pesi = [args.peso_c, args.peso_d, args.peso_v, args.peso_x]
    configurazioni = list(ALGORITMI) + (list(A_STAR_PRECEDENTI) if args.confronta else [])
    righe_csv = []

    print(f"Griglie per N: {args.per_n}, limite: {args.limite_nodi} nodi espansi, pesi C/D/V/X: {pesi}\n")
    intestazione = (f"{'N':>3} {'Algoritmo':<26}{'Risolti':>8}{'Senza sol.':>11}{'Oltre lim.':>11}"
                    f"{'Ottimi':>8}{'Costo medio':>13}{'Nodi medi':>12}{'Tempo medio (s)':>17}")
    print(intestazione)
    print("-" * len(intestazione))

    for n in args.n:
        esecuzioni = {nome: [] for nome in configurazioni}
        for k in range(args.per_n):
            celle = griglia_casuale(n, rng, pesi)
            problema, _ = crea_problema(celle, n)
            precedente, _ = crea_problema(celle, n, pulizia_immediata=False)
            risultati = {}
            for nome in configurazioni:
                if nome in A_STAR_PRECEDENTI:
                    r = risolvi(precedente, "A*", h=A_STAR_PRECEDENTI[nome](precedente),
                                limite_nodi=args.limite_nodi)
                else:
                    r = risolvi(problema, nome, limite_nodi=args.limite_nodi)
                risultati[nome] = r

            # Costo ottimo: quello di UCS o A* (entrambi ottimi), se almeno uno ha finito
            ottimi = [risultati[a]["costo"] for a in ("UCS", "A*") if risultati[a]["esito"] == "risolto"]
            costo_ottimo = min(ottimi) if ottimi else None

            for nome, r in risultati.items():
                r["ottimo"] = r["costo"] is not None and r["costo"] == costo_ottimo
                esecuzioni[nome].append(r)
                righe_csv.append({
                    "N": n, "griglia": "".join(celle), "algoritmo": nome, "esito": r["esito"],
                    "costo": r["costo"], "costo_ottimo": costo_ottimo, "ottimo": r["ottimo"],
                    "nodi_espansi": r["nodi_espansi"], "stati_generati": r["stati_generati"],
                    "tempo_s": round(r["tempo"], 6),
                    "stanze_sporche": sum(c in "DV" for c in celle),
                })

        for nome in configurazioni:
            rs = esecuzioni[nome]
            risolti = [r for r in rs if r["esito"] == "risolto"]
            conta = Counter(r["esito"] for r in rs)
            costo = statistics.mean(r["costo"] for r in risolti) if risolti else float("nan")
            nodi = statistics.mean(r["nodi_espansi"] for r in risolti) if risolti else float("nan")
            tempo = statistics.mean(r["tempo"] for r in risolti) if risolti else float("nan")
            print(f"{n:>3} {nome:<26}{conta['risolto']:>8}{conta['senza soluzione']:>11}"
                  f"{conta['limite raggiunto']:>11}{sum(r['ottimo'] for r in rs):>8}"
                  f"{costo:>13.1f}{nodi:>12.0f}{tempo:>17.4f}")
        print()

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(righe_csv[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(righe_csv)
    print(f"Dettaglio salvato in {args.csv}")


#################### IMMAGINI ####################

def statistiche_immagini(args):

    import cv2 as cv
    from keras import models
    from smart_vacuum.image_processing import leggi_griglia

    model = models.load_model(args.modello, compile=False)
    percorso_etichette = os.path.join(args.cartella, "etichette.csv")
    with open(percorso_etichette, encoding="utf-8") as f:
        voci = [riga.strip().split(";") for riga in f if riga.strip()]

    confusione = Counter()
    n_corretti = griglie_perfette = errori_rilevamento = 0
    incerte_giuste = incerte_sbagliate = errori_non_segnalati = 0
    righe_csv = []

    for nome_file, n_vero, lettere_vere in voci:
        n_vero = int(n_vero)
        image = cv.imread(os.path.join(args.cartella, nome_file))
        riga = {"file": nome_file, "N_vero": n_vero, "N_rilevato": None, "lettere_vere": lettere_vere,
                "lettere_lette": None, "errori_lettere": None, "correzioni_SF": None, "incerte": None}
        try:
            # Prima provo con N rilevato automaticamente; se è sbagliato valuto comunque le
            # lettere con N corretto, per separare gli errori su N da quelli della rete.
            lettura = leggi_griglia(model, image)
            riga["N_rilevato"] = lettura["n"]
            if lettura["n"] == n_vero:
                n_corretti += 1
            else:
                lettura = leggi_griglia(model, image, n_vero)
        except (ValueError, cv.error) as errore:
            errori_rilevamento += 1
            print(f"{nome_file}: {errore}")
            righe_csv.append(riga)
            continue

        lette = "".join(lettura["lettere"])
        for vera, letta in zip(lettere_vere, lette):
            confusione[(vera, letta)] += 1
        errori = sum(a != b for a, b in zip(lettere_vere, lette))
        segnalate = {c["indice"] for c in lettura["incerte"]}
        for i, (vera, letta) in enumerate(zip(lettere_vere, lette)):
            if i in segnalate:
                incerte_giuste += vera == letta
                incerte_sbagliate += vera != letta
            else:
                errori_non_segnalati += vera != letta
        griglie_perfette += errori == 0
        riga.update(lettere_lette=lette, errori_lettere=errori, correzioni_SF=len(lettura["correzioni"]),
                    incerte=len(segnalate))
        righe_csv.append(riga)

    totale = len(voci)
    totale_celle = sum(confusione.values())
    corrette = sum(v for (a, b), v in confusione.items() if a == b)
    print(f"Immagini: {totale}")
    print(f"Griglia non rilevata: {errori_rilevamento}")
    print(f"N rilevato correttamente: {n_corretti}/{totale} ({n_corretti / totale:.1%})")
    if totale_celle:
        print(f"Lettere riconosciute: {corrette}/{totale_celle} ({corrette / totale_celle:.1%})")
    print(f"Griglie lette senza errori: {griglie_perfette}/{totale} ({griglie_perfette / totale:.1%})")
    print(f"Celle segnalate come incerte: {incerte_giuste + incerte_sbagliate} "
          f"({incerte_sbagliate} lette male, {incerte_giuste} lette bene)")
    print(f"Celle lette male senza segnalazione: {errori_non_segnalati}")

    print("\nMatrice di confusione (righe = lettera vera, colonne = lettera letta)")
    colonne = LETTERE + [VUOTA, ESTRANEA]
    print("     " + "".join(f"{l:>6}" for l in colonne) + "  accuratezza")
    for vera in LETTERE:
        riga_conf = [confusione[(vera, letta)] for letta in colonne]
        somma = sum(riga_conf)
        acc = f"{confusione[(vera, vera)] / somma:.1%}" if somma else "-"
        print(f"  {vera}  " + "".join(f"{v:>6}" for v in riga_conf) + f"  {acc:>10}")

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(righe_csv[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(righe_csv)
    print(f"\nDettaglio salvato in {args.csv}")


#################### SOGLIE ####################

# Le soglie della visione (vedi la sezione SOGLIE di smart_vacuum/image_processing.py)
SOGLIE = ["BLOCCO_SOGLIA", "AREA_MINIMA_GRIGLIA", "CELLA_MINIMA", "COPERTURA_LINEA", "DERIVA_LINEA",
          "CELLA_STRETTA", "CELLA_LARGA", "ATTRAVERSA", "FASCIA_BORDO", "RESIDUO_LINEA",
          "SOGLIA_CONFIDENZA", "VANTAGGIO_ROTAZIONE"]
FATTORI = [0.5, 0.75, 1, 1.25, 1.5]


def statistiche_soglie(args):

    # Moltiplica una soglia alla volta per ciascun fattore e conta le griglie lette senza errori
    # e le celle lette male senza essere segnalate. Una soglia robusta dà gli stessi risultati in un
    # ampio intorno del suo valore; una soglia fragile cambia i risultati appena la si sposta.
    import cv2 as cv
    from keras import models
    from smart_vacuum import image_processing as ip

    model = models.load_model(args.modello, compile=False)
    immagini = []
    for cartella in args.cartelle:
        with open(os.path.join(cartella, "etichette.csv"), encoding="utf-8") as f:
            for riga in f:
                if riga.strip():
                    nome, _, lettere = riga.strip().split(";")
                    immagini.append((cv.imread(os.path.join(cartella, nome)), lettere))
    print(f"Immagini: {len(immagini)}. Per ogni fattore: griglie lette senza errori / errori non segnalati\n")
    print(f"{'Soglia':<22}{'Valore':>8}" + "".join(f"{'x' + str(f):>12}" for f in FATTORI))

    def misura():
        perfette = silenziosi = 0
        for immagine, attese in immagini:
            try:
                lettura = ip.leggi_griglia(model, immagine)
            except (ValueError, cv.error):
                continue
            lette = "".join(lettura["lettere"])
            perfette += lette == attese
            segnalate = {c["indice"] for c in lettura["incerte"]}
            silenziosi += sum(a != b and i not in segnalate for i, (a, b) in enumerate(zip(attese, lette)))
        return perfette, silenziosi

    base = misura()
    for nome in (args.soglie or SOGLIE):
        originale = getattr(ip, nome)
        risultati = []
        for fattore in FATTORI:
            setattr(ip, nome, originale * fattore)
            risultati.append(base if fattore == 1 else misura())
        setattr(ip, nome, originale)
        print(f"{nome:<22}{originale:>8.3g}" + "".join(f"{f'{p}/{e}':>12}" for p, e in risultati), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Statistiche per la relazione di Smart Vacuum")
    sotto = parser.add_subparsers(dest="comando", required=True)

    p_ricerca = sotto.add_parser("ricerca", help="prestazioni degli algoritmi di ricerca")
    p_ricerca.add_argument("--n", type=int, nargs="+", default=[3, 4, 5])
    p_ricerca.add_argument("--per-n", type=int, default=20, help="griglie casuali per ogni N")
    p_ricerca.add_argument("--limite-nodi", type=int, default=300000, help="nodi espansi massimi per esecuzione")
    p_ricerca.add_argument("--confronta", action="store_true", help="aggiunge le versioni precedenti di A*")
    p_ricerca.add_argument("--peso-c", type=float, default=4)
    p_ricerca.add_argument("--peso-d", type=float, default=3)
    p_ricerca.add_argument("--peso-v", type=float, default=2)
    p_ricerca.add_argument("--peso-x", type=float, default=1.5)
    p_ricerca.add_argument("--seed", type=int, default=0)
    p_ricerca.add_argument("--csv", default="statistiche_ricerca.csv")

    p_immagini = sotto.add_parser("immagini", help="classificazione ed estrazione degli stati")
    p_immagini.add_argument("--cartella", required=True, help="cartella con le immagini ed etichette.csv")
    p_immagini.add_argument("--modello", default="models/smart_vacuum.keras")
    p_immagini.add_argument("--csv", default="statistiche_immagini.csv")

    p_soglie = sotto.add_parser("soglie", help="robustezza delle soglie della visione")
    p_soglie.add_argument("--cartelle", nargs="+", required=True, help="cartelle con immagini ed etichette.csv")
    p_soglie.add_argument("--soglie", nargs="*", help="solo queste soglie (default: tutte)")
    p_soglie.add_argument("--modello", default="models/smart_vacuum.keras")

    args = parser.parse_args()
    if args.comando == "soglie":
        statistiche_soglie(args)
    elif args.comando == "ricerca":
        statistiche_ricerca(args)
    else:
        statistiche_immagini(args)


if __name__ == "__main__":
    main()
