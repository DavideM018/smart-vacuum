"""
Addestra la rete che riconosce le lettere C, D, F, S, V, X (più la classe "altro" per tutte le altre
lettere) e la salva solo se supera i controlli.

    python -m scripts.train_model                       # salva in models/smart_vacuum.keras
    python -m scripts.train_model --uscita prova.keras --epoche 3 --grafici grafici.png

Passi:
1. carica le sei lettere e un campione delle altre dal dataset EMNIST (letters), scritte a mano,
   e divide il test ufficiale in validazione e test;
2. aggiunge lettere stampate con caratteri inclusi in Matplotlib, e una copia ruotata e spostata
   di ogni campione;
3. addestra la rete con un seed fisso, così due esecuzioni sulla stessa macchina danno lo stesso modello;
4. salva il modello in un file temporaneo, lo ricarica da disco e controlla che:
   - l'accuratezza sul test sia almeno --accuratezza-minima;
   - il modello ricaricato dia le stesse previsioni di quello in memoria (un salvataggio difettoso non passa);
   - le griglie e le foto di esempio in examples/ vengano lette senza errori;
5. solo se tutti i controlli passano sostituisce il modello esistente.

Richiede le dipendenze di requirements-train.txt.
"""

import argparse
import gzip
import os
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from keras import layers, models, utils

RADICE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RADICE))

from smart_vacuum.config import LETTERE  # noqa: E402

# Etichette EMNIST (letters: 1 = A, 2 = B, ...) delle lettere C, D, F, S, V, X, nell'ordine di LETTERE
ETICHETTE_EMNIST = [ord(lettera) - ord("A") + 1 for lettera in LETTERE]

# Uscite della rete: le sei lettere più "altro" (qualsiasi altra lettera), che è l'ultima
CLASSI = LETTERE + ["altro"]
ALTRO = len(LETTERE)

# Griglie di esempio e foto vere con le lettere attese, per il controllo finale del modello
ESEMPI = {
    "foto1.jpg": "SDDCV" "XVDDC" "DXVVD" "XCCDD" "DVCDF",
    "foto2.jpg": "SDCV" "XXDD" "VCVD" "XCDF",
    "foto3.jpg": "XVD" "DSC" "XVF",
    "griglia1.jpg": "VXC" "SDV" "FCX",
    "griglia2.jpg": "VXCS" "DVXC" "XCFV" "DDVX",
    "griglia3.jpg": "XDCVX" "VCSFV" "DVCXX" "CXDVC" "DVXCV",
}


#################### DATI ####################

def _percorso_zip_emnist():

    # Il pacchetto `emnist` scarica il dataset, ma la sua funzione di parsing non è compatibile
    # con le versioni recenti di NumPy: qui leggo direttamente lo zip in cache.
    try:
        import emnist
        if hasattr(emnist, "ensure_cached_data"):
            emnist.ensure_cached_data()  # scarica il dataset se non è già presente
        if hasattr(emnist, "get_cached_data_path"):
            return emnist.get_cached_data_path()
    except ImportError:
        pass
    return os.path.join(os.path.expanduser("~"), ".cache", "emnist", "emnist.zip")


def _leggi_idx(dati):

    # Formato IDX: 2 byte a zero, 1 byte tipo dati, 1 byte numero dimensioni,
    # poi le dimensioni come interi big-endian a 32 bit, poi i dati (uint8).
    ndim = dati[3]
    dimensioni = struct.unpack(">" + "I" * ndim, dati[4:4 + 4 * ndim])
    return np.frombuffer(dati, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dimensioni)


def _estrai(uso, componente):
    n = 3 if componente == "images" else 1
    nome_file = f"emnist-letters-{uso}-{componente}-idx{n}-ubyte"
    with zipfile.ZipFile(_percorso_zip_emnist()) as archivio:
        nome = next(m for m in archivio.namelist() if m.endswith(nome_file + ".gz") or m.endswith(nome_file))
        dati = archivio.read(nome)
    if nome.endswith(".gz"):
        dati = gzip.decompress(dati)
    return _leggi_idx(dati)


def prepara(immagini, etichette, quota_altre=3, seed=0):

    # Tiene le sei lettere e un campione delle altre venti, che diventano la classe "altro";
    # normalizza i pixel in [0, 1] e rimappa le etichette su 0..6 (one-hot).
    # Il campione di "altro" vale `quota_altre` volte una lettera media: abbastanza perché la rete impari
    # a rifiutare, non tanto da farle dire "altro" anche davanti a una C scritta male.
    # Nei file IDX di EMNIST ogni immagine è trasposta (righe e colonne scambiate): la raddrizzo,
    # altrimenti la rete impara lettere specchiate e ruotate e sbaglia tutte le griglie vere.
    nostre = np.flatnonzero(np.isin(etichette, ETICHETTE_EMNIST))
    altre = np.flatnonzero(~np.isin(etichette, ETICHETTE_EMNIST))
    quante = min(len(altre), quota_altre * len(nostre) // len(LETTERE))
    altre = np.random.default_rng(seed).choice(altre, quante, replace=False)
    indici = np.concatenate([nostre, np.sort(altre)])
    x = (immagini[indici].transpose(0, 2, 1) / 255.0).astype("float32").reshape(-1, 28, 28, 1)
    y = np.array([ETICHETTE_EMNIST.index(e) if e in ETICHETTE_EMNIST else ALTRO for e in etichette[indici]])
    return x, utils.to_categorical(y, num_classes=len(CLASSI))


def carica_emnist(seed):

    # Returns: (x, y) di training, validazione e test.
    # Il test ufficiale di EMNIST viene diviso a metà, a caso ma sempre allo stesso modo (seed),
    # in validazione (per seguire l'addestramento) e test (per il controllo finale).
    x_train, y_train = prepara(_estrai("train", "images"), _estrai("train", "labels"), seed=seed)
    x_resto, y_resto = prepara(_estrai("test", "images"), _estrai("test", "labels"), seed=seed)
    ordine = np.random.default_rng(seed).permutation(len(x_resto))
    validazione, test = ordine[:len(ordine) // 2], ordine[len(ordine) // 2:]
    return (x_train, y_train), (x_resto[validazione], y_resto[validazione]), (x_resto[test], y_resto[test])


def aumenta(x, y):

    # Aggiunge una copia di ogni campione, ruotata (fino a 10°), spostata e ingrandita a caso:
    # le lettere nelle foto non sono mai dritte e centrate come in EMNIST.
    trasformazioni = models.Sequential([
        layers.RandomRotation(10 / 360),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.1),
    ])
    nuovi = np.asarray(trasformazioni(x, training=True))
    return np.concatenate([x, nuovi]), np.concatenate([y, y])


# Caratteri inclusi in Matplotlib, quindi uguali su ogni computer. DejaVu è escluso apposta:
# è il carattere delle griglie generate su cui il modello viene misurato.
CARATTERI = ["STIXGeneral.ttf", "STIXGeneralBol.ttf", "cmr10.ttf", "cmss10.ttf", "cmtt10.ttf"]


def lettere_stampate(per_lettera, seed):

    # EMNIST contiene solo lettere scritte a mano: senza esempi stampati, la rete con la classe "altro"
    # rifiuta molte lettere stampate valide. Disegno ogni lettera maiuscola con caratteri, dimensioni,
    # posizioni e inclinazioni casuali e la preparo esattamente come una cella vera (prepara_cella).
    # Le sei lettere hanno `per_lettera` esempi ciascuna, le altre venti un terzo, come classe "altro".
    # Returns: (x, y) one-hot.
    import string
    import cv2 as cv
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    from smart_vacuum.image_processing import prepara_cella

    cartella = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    caratteri = [str(cartella / nome) for nome in CARATTERI]
    casuale = np.random.default_rng(seed)
    x, y = [], []
    for lettera in string.ascii_uppercase:
        classe = LETTERE.index(lettera) if lettera in LETTERE else ALTRO
        for _ in range(per_lettera if classe != ALTRO else per_lettera // 3):
            lato = int(casuale.integers(40, 160))
            immagine = Image.new("L", (lato, lato), 255)
            disegno = ImageDraw.Draw(immagine)
            carattere = ImageFont.truetype(caratteri[casuale.integers(len(caratteri))],
                                           int(lato * casuale.uniform(0.35, 0.8)))
            x0, y0, x1, y1 = disegno.textbbox((0, 0), lettera, font=carattere)
            ox = (lato - (x1 - x0)) / 2 - x0 + casuale.uniform(-0.1, 0.1) * lato
            oy = (lato - (y1 - y0)) / 2 - y0 + casuale.uniform(-0.1, 0.1) * lato
            disegno.text((ox, oy), lettera, font=carattere, fill=int(casuale.integers(0, 80)))
            cella = np.array(immagine)
            rotazione = cv.getRotationMatrix2D((lato / 2, lato / 2), casuale.uniform(-10, 10), 1)
            cella = cv.warpAffine(cella, rotazione, (lato, lato), borderValue=255)
            if casuale.random() < 0.5:
                cella = cv.GaussianBlur(cella, (0, 0), casuale.uniform(0.5, 1.5))
            x.append(prepara_cella(cv.cvtColor(cella, cv.COLOR_GRAY2BGR)))
            y.append(classe)
    return np.array(x, dtype="float32"), utils.to_categorical(y, num_classes=len(CLASSI))


#################### MODELLO ####################

def crea_modello():

    # Due convoluzioni piccole al posto di una grande: ogni pooling dimezza l'immagine, così lo strato
    # denso riceve 5 x 5 x 32 = 800 valori invece di 13 x 13 x 64 = 10.816.
    # Circa 57.000 parametri contro gli 1,4 milioni della prima versione, quasi tutti in quello strato.
    modello = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),  # riduce l'overfitting
        layers.Dense(len(CLASSI), activation="softmax"),
    ])
    modello.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return modello


#################### CONTROLLI ####################

def verifica(percorso, modello, x_test, y_test, accuratezza_minima, esempi=True):

    # Ricarica il modello salvato e controlla che funzioni davvero.
    # Returns: (accuratezza sul test, lista dei problemi trovati; vuota se il modello è buono).
    problemi = []
    caricato = models.load_model(percorso, compile=False)

    previsioni = caricato.predict(x_test, verbose=0)
    previste, vere = previsioni.argmax(axis=1), y_test.argmax(axis=1)
    accuratezza = float((previste == vere).mean())
    altre = vere == ALTRO
    if altre.any() and (~altre).any():
        print(f"Sei lettere lette giuste: {(previste[~altre] == vere[~altre]).mean():.2%}, "
              f"rifiutate per errore: {(previste[~altre] == ALTRO).mean():.2%}. "
              f"Altre lettere rifiutate: {(previste[altre] == ALTRO).mean():.2%}")
    if accuratezza < accuratezza_minima:
        problemi.append(f"accuratezza sul test {accuratezza:.2%}, sotto il minimo di {accuratezza_minima:.2%}")

    originali = modello.predict(x_test[:256], verbose=0)
    if not np.allclose(originali, previsioni[:256], atol=1e-4):
        problemi.append("il modello ricaricato da disco non dà le stesse previsioni di quello addestrato")

    if esempi:
        import cv2 as cv
        from smart_vacuum.image_processing import leggi_griglia
        for nome, attese in ESEMPI.items():
            lettura = leggi_griglia(caricato, cv.imread(str(RADICE / "examples" / nome)))
            lette = "".join(lettura["lettere"])
            if lette != attese:
                problemi.append(f"{nome} letta come {lette} invece di {attese}")
    return accuratezza, problemi


def salva_grafici(storia, accuratezza_test, percorso):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figura, (sinistra, destra) = plt.subplots(1, 2, figsize=(11, 4))
    sinistra.plot(storia["accuracy"], label="training")
    sinistra.plot(storia["val_accuracy"], label="validazione")
    sinistra.axhline(accuratezza_test, color="green", linestyle="--", label=f"test: {accuratezza_test:.2%}")
    sinistra.set(title="Accuratezza", xlabel="epoca")
    destra.plot(storia["loss"], label="training")
    destra.plot(storia["val_loss"], label="validazione")
    destra.set(title="Loss", xlabel="epoca")
    for asse in (sinistra, destra):
        asse.legend()
    figura.tight_layout()
    figura.savefig(percorso)
    plt.close(figura)


#################### MAIN ####################

def addestra(dati, epoche, seed, uscita, accuratezza_minima=0.97, grafici=None, esempi=True):

    # Addestra, salva in un file temporaneo, verifica e solo alla fine sostituisce `uscita`.
    # Returns: accuratezza sul test. Solleva RuntimeError se il modello non supera i controlli.
    utils.set_random_seed(seed)  # seed di Python, NumPy e TensorFlow
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = dati
    x_train, y_train = aumenta(x_train, y_train)

    modello = crea_modello()
    storia = modello.fit(x_train, y_train, epochs=epoche, batch_size=64, verbose=2,
                         validation_data=(x_val, y_val))

    uscita = Path(uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cartella:
        temporaneo = os.path.join(cartella, "modello.keras")
        modello.save(temporaneo)
        accuratezza, problemi = verifica(temporaneo, modello, x_test, y_test, accuratezza_minima, esempi)
        if problemi:
            raise RuntimeError("Modello scartato, il file esistente non è stato toccato:\n- " + "\n- ".join(problemi))
        os.replace(temporaneo, uscita)

    if grafici:
        salva_grafici(storia.history, accuratezza, grafici)
    return accuratezza


def main():
    parser = argparse.ArgumentParser(prog="python -m scripts.train_model", description=__doc__.split("\n\n")[0])
    parser.add_argument("--uscita", default=str(RADICE / "models" / "smart_vacuum.keras"),
                        help="dove salvare il modello (default: models/smart_vacuum.keras)")
    parser.add_argument("--epoche", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accuratezza-minima", type=float, default=0.97,
                        help="sotto questa accuratezza sul test il modello viene scartato")
    parser.add_argument("--stampate", type=int, default=1000,
                        help="esempi stampati per ognuna delle sei lettere (le altre ne hanno un terzo)")
    parser.add_argument("--grafici", metavar="FILE.png", default=None,
                        help="salva i grafici di accuratezza e loss")
    args = parser.parse_args()

    (x_train, y_train), validazione, test = carica_emnist(args.seed)
    x_stampate, y_stampate = lettere_stampate(args.stampate, args.seed)
    dati = ((np.concatenate([x_train, x_stampate]), np.concatenate([y_train, y_stampate])), validazione, test)
    print(f"Campioni: {len(dati[0][0])} training, {len(dati[1][0])} validazione, {len(dati[2][0])} test")
    try:
        accuratezza = addestra(dati, args.epoche, args.seed, args.uscita, args.accuratezza_minima, args.grafici)
    except RuntimeError as errore:
        raise SystemExit(str(errore))
    print(f"\nAccuratezza sul test: {accuratezza:.2%}. Modello verificato e salvato in {args.uscita}")


if __name__ == "__main__":
    main()
