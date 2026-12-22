import cv2 as cv
import numpy as np

from .config import LETTERE, START, FINISH, VUOTA, ESTRANEA

# Lato in pixel dell'immagine raddrizzata della griglia (indipendente da N)
LATO_GRIGLIA = 900


#################### SOGLIE ####################
# Tutti i numeri "a occhio" della visione stanno qui. Le frazioni si riferiscono al lato
# dell'immagine raddrizzata (o della cella), così valgono a ogni risoluzione.
# La robustezza di ciascuna è misurata da `python -m scripts.benchmark soglie`, che la moltiplica
# per 0,5, 0,75, 1,25 e 1,5 e conta le griglie lette bene: vedi la sezione "Thresholds" del README.

# Binarizzazione: lato del blocco della soglia adattiva, in frazione del lato minore dell'immagine.
# Deve essere più grande di una lettera e più piccolo delle variazioni di luce.
BLOCCO_SOGLIA = 1 / 20

# Ricerca della griglia: quadrilateri più piccoli di questa frazione dell'immagine non sono candidati.
AREA_MINIMA_GRIGLIA = 0.01

# Celle come buchi tra le linee: un buco più piccolo di questa frazione della cella mediana
# non è una cella (es. l'interno di una D che tocca una linea).
CELLA_MINIMA = 0.25

# Linee (metodo di riserva): frazione del lato che una linea deve coprire, e deriva perpendicolare
# tollerata a una linea tracciata a mano.
COPERTURA_LINEA = 0.5
DERIVA_LINEA = 1 / 50
# Le celle trovate con le linee non possono essere meno di CELLA_STRETTA o più di CELLA_LARGA volte
# la cella media.
CELLA_STRETTA, CELLA_LARGA = 0.33, 2.5
# Una linea della griglia attraversa quasi tutto il quadrato raddrizzato; quelle di una griglia più
# piccola disegnata dentro un foglio coprono solo una parte del foglio raddrizzato.
ATTRAVERSA = 0.85

# Pulizia della cella: un pezzo di inchiostro che tocca il bordo ed è per più di RESIDUO_LINEA
# nella fascia esterna (FASCIA_BORDO del lato) è un residuo di linea, non parte della lettera.
FASCIA_BORDO = 0.15
RESIDUO_LINEA = 0.7

# Lettura: sotto SOGLIA_CONFIDENZA la rete "non lo sa" e la cella viene segnalata come incerta.
# Una rotazione del foglio sostituisce quella originale solo se la rete è più sicura di almeno
# VANTAGGIO_ROTAZIONE (in media per cella).
SOGLIA_CONFIDENZA = 0.7
VANTAGGIO_ROTAZIONE = 0.1


#################### RILEVAMENTO DELLA GRIGLIA ####################

def binarizza(gray):

    # Inchiostro bianco su sfondo nero. La soglia adattiva regge illuminazione non uniforme
    # (foto, scansioni), dove una soglia fissa sbaglierebbe.
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    blocco = max(15, int(min(gray.shape[:2]) * BLOCCO_SOGLIA) | 1)  # dimensione del blocco: dispari
    return cv.adaptiveThreshold(blurred, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY_INV, blocco, 10)


def ordina_vertici(points):

    # Ordina i 4 vertici: alto-sinistra, alto-destra, basso-destra, basso-sinistra.
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([points[np.argmin(s)], points[np.argmin(diff)],
                     points[np.argmax(s)], points[np.argmax(diff)]], dtype="float32")


def _quadrilateri(thresh, area_minima):

    # Tutti i contorni (anche quelli annidati) che si possono approssimare con un quadrilatero convesso,
    # dal più grande al più piccolo. Se il bordo è disegnato a mano provo tolleranze crescenti.
    contours, _ = cv.findContours(thresh, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    quadrilateri = []
    for contorno in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(contorno) < area_minima:
            break
        perimetro = cv.arcLength(contorno, True)
        for tolleranza in (0.02, 0.03, 0.04, 0.05):
            candidato = cv.approxPolyDP(contorno, tolleranza * perimetro, True)
            if len(candidato) == 4 and cv.isContourConvex(candidato):
                quadrilateri.append(candidato.reshape(4, 2).astype("float32"))
                break
    return quadrilateri


def _raddrizza(image, vertici):

    # Trasformazione prospettica del quadrilatero in un quadrato LATO_GRIGLIA x LATO_GRIGLIA.
    lato = LATO_GRIGLIA
    dst = np.array([[0, 0], [lato - 1, 0], [lato - 1, lato - 1], [0, lato - 1]], dtype="float32")
    matrix = cv.getPerspectiveTransform(ordina_vertici(vertici), dst)
    return cv.warpPerspective(image, matrix, (lato, lato))


def _sembra_griglia(warped):

    # Vero se il quadrato raddrizzato è diviso in N x N celle: come buchi tra le linee, oppure da linee
    # che lo attraversano da parte a parte. Le linee di una griglia disegnata dentro il foglio non
    # arrivano ai bordi del foglio, e il foglio intero è un solo grande buco.
    try:
        celle_da_contorni(warped)
        return True
    except ValueError:
        pass
    try:
        _, righe, colonne = detect_lines(warped)
    except ValueError:
        return False
    orizzontali, verticali = _maschere_linee(warped)
    return all(_attraversa(orizzontali[a:b + 1, :], asse=0) for a, b in righe[1:-1]) and \
        all(_attraversa(verticali[:, a:b + 1], asse=1) for a, b in colonne[1:-1])


def _attraversa(fascia, asse):

    # Una linea attraversa il quadrato se la sua fascia di pixel è coperta per almeno ATTRAVERSA della lunghezza.
    return (fascia > 0).any(axis=asse).mean() >= ATTRAVERSA


def detect_grid(image):

    # Rileva il bordo esterno della griglia e la raddrizza in un quadrato LATO_GRIGLIA x LATO_GRIGLIA.
    # Tra tutti i quadrilateri dell'immagine sceglie il più grande che, una volta raddrizzato,
    # è diviso da linee equidistanti in N x N celle. Il bordo di un foglio fotografato su un tavolo
    # scuro è anch'esso un quadrilatero, spesso il più grande, ma dentro ha i margini bianchi del foglio:
    # le sue linee non sono equidistanti e viene scartato.
    # Arguments:
    #     image: Immagine originale (BGR).
    # Returns:
    #     warped: Immagine della griglia raddrizzata (BGR).

    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    thresh = binarizza(gray)

    area_minima = AREA_MINIMA_GRIGLIA * gray.shape[0] * gray.shape[1]
    quadrilateri = _quadrilateri(thresh, area_minima)
    if not quadrilateri:
        raise ValueError("Griglia non rilevata: nell'immagine non c'è nessun quadrilatero abbastanza grande.")

    for vertici in quadrilateri[:15]:
        warped = _raddrizza(image, vertici)
        if _sembra_griglia(warped):
            return warped

    # Nessun candidato sembra una griglia regolare: uso il quadrilatero più grande, come prima.
    return _raddrizza(image, quadrilateri[0])


#################### RILEVAMENTO DI N E DELLE LINEE ####################

def _maschere_linee(warped):

    # Apertura morfologica con elementi lunghi e sottili: restano solo i tratti lunghi (le linee),
    # le lettere spariscono. Una lieve dilatazione unisce linee disegnate a mano non perfettamente dritte.
    # Returns: maschere delle linee orizzontali e verticali.
    thresh = binarizza(cv.cvtColor(warped, cv.COLOR_BGR2GRAY))
    lunghezza = thresh.shape[0] // 8
    orizzontali = cv.morphologyEx(thresh, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (lunghezza, 1)))
    verticali = cv.morphologyEx(thresh, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (1, lunghezza)))
    orizzontali = cv.dilate(orizzontali, cv.getStructuringElement(cv.MORPH_RECT, (1, 7)))
    verticali = cv.dilate(verticali, cv.getStructuringElement(cv.MORPH_RECT, (7, 1)))
    return orizzontali, verticali


def _posizioni_linee(maschera, asse):

    # Trova le linee (orizzontali se asse=1, verticali se asse=0) come gruppi di righe/colonne
    # in cui la maschera delle linee copre più di metà del lato.
    # Una linea tracciata a mano non è mai perfettamente dritta: prima di contare allargo la maschera
    # di `tolleranza` pixel in direzione perpendicolare, così una linea che sale o scende di qualche
    # pixel conta come una linea sola. Poi tolgo l'allargamento dai bordi del gruppo.
    # Returns: lista di (inizio, fine) di ogni linea, in pixel.
    lato = maschera.shape[asse]
    tolleranza = max(1, int(lato * DERIVA_LINEA))
    forma = (1, tolleranza) if asse == 1 else (tolleranza, 1)
    allargata = cv.dilate(maschera, cv.getStructuringElement(cv.MORPH_RECT, forma))
    sopra = (allargata > 0).sum(axis=asse) > COPERTURA_LINEA * lato

    gruppi, inizio = [], None
    for i, attivo in enumerate(sopra):
        if attivo and inizio is None:
            inizio = i
        elif not attivo and inizio is not None:
            gruppi.append([inizio, i - 1])
            inizio = None
    if inizio is not None:
        gruppi.append([inizio, len(sopra) - 1])

    # Unisco i gruppi quasi attaccati (la stessa linea spezzata in due)
    uniti = []
    for gruppo in gruppi:
        if uniti and gruppo[0] - uniti[-1][1] < lato // 40:
            uniti[-1][1] = gruppo[1]
        else:
            uniti.append(gruppo)
    margine = tolleranza // 2
    return [(min(a + margine, lato - 1), max(b - margine, 0)) if b - a > tolleranza else (a, b)
            for a, b in uniti]


def _incrocia(linee, trasversali, maschera):

    # Tiene solo le linee che attraversano le linee trasversali. In una griglia ogni linea verticale
    # incrocia tutte le orizzontali; le aste di lettere grandi incolonnate (D, F...) possono sommarsi
    # fino a sembrare una linea, ma restano dentro le celle e non toccano le linee orizzontali.
    # Arguments:
    #     linee: gruppi (inizio, fine) delle linee da controllare, lungo le colonne di `maschera`.
    #     trasversali: gruppi delle linee perpendicolari, lungo le righe di `maschera`.
    #     maschera: maschera delle linee da controllare (verticali; trasposta per le orizzontali).
    if len(trasversali) < 2:
        return linee
    tolleranza = int(maschera.shape[0] * DERIVA_LINEA)
    tenute = []
    for a, b in linee:
        fascia = maschera[:, max(a - tolleranza, 0):b + tolleranza + 1].any(axis=1)
        incroci = sum(fascia[max(c - tolleranza, 0):d + tolleranza + 1].any() for c, d in trasversali)
        if incroci >= len(trasversali) - 1:
            tenute.append((a, b))
    return tenute


def _completa_bordi(linee, lato):

    # Il raddrizzamento può tagliare il bordo esterno: se manca, lo aggiungo.
    margine = lato // 40
    if not linee or linee[0][0] > margine:
        linee = [(0, 0)] + linee
    if linee[-1][1] < lato - 1 - margine:
        linee = linee + [(lato - 1, lato - 1)]
    return linee


def _regolare(linee, lato):

    # Le celle di una griglia disegnata a mano non sono tutte uguali, ma nemmeno troppo diverse:
    # scarto i rilevamenti in cui una cella è meno di un terzo o più di due volte e mezzo la media.
    centri = [(a + b) / 2 for a, b in linee]
    passi = np.diff(centri)
    media = lato / max(len(passi), 1)
    return len(passi) > 0 and passi.min() > CELLA_STRETTA * media and passi.max() < CELLA_LARGA * media


def detect_lines(warped):

    # Rileva le linee interne della griglia raddrizzata, e quindi N.
    # Arguments:
    #     warped: Immagine della griglia raddrizzata.
    # Returns:
    #     n: Dimensione della griglia.
    #     righe, colonne: liste di (inizio, fine) in pixel delle N+1 linee orizzontali e verticali.

    lato = warped.shape[0]
    orizzontali, verticali = _maschere_linee(warped)

    righe = _posizioni_linee(orizzontali, 1)
    colonne = _posizioni_linee(verticali, 0)
    righe, colonne = (_incrocia(righe, colonne, orizzontali.T), _incrocia(colonne, righe, verticali))
    righe = _completa_bordi(righe, lato)
    colonne = _completa_bordi(colonne, lato)

    n_righe, n_colonne = len(righe) - 1, len(colonne) - 1
    if n_righe != n_colonne or n_righe < 2:
        raise ValueError(f"N non rilevato: trovate {n_righe} righe e {n_colonne} colonne. "
                         f"Indica N a mano con --n.")
    if not (_regolare(righe, lato) and _regolare(colonne, lato)):
        raise ValueError("N non rilevato: le linee trovate non sono equidistanti. Indica N a mano con --n.")
    return n_righe, righe, colonne


def celle_da_contorni(warped):

    # Trova le celle come "buchi" della rete di linee: funziona anche con linee storte o curve
    # e con celle di dimensioni diverse, come nelle griglie disegnate a mano.
    # Le linee della griglia formano un'unica componente (la più grande); le celle sono i suoi buchi.
    # Anche le lettere hanno buchi (D), ma appartengono alla componente della lettera e vengono ignorati.
    # Returns:
    #     n: dimensione della griglia.
    #     celle: lista di immagini BGR, riga per riga; fuori dal contorno della cella c'è il colore della carta.
    # Solleva ValueError se il numero di celle trovate non è un quadrato perfetto.
    thresh = binarizza(cv.cvtColor(warped, cv.COLOR_BGR2GRAY))
    # Chiudo i piccoli buchi nelle linee, dove la penna si è staccata dal foglio
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (7, 7)))
    # Il raddrizzamento può tagliare il bordo esterno: lo ridisegno, così le celle sul bordo restano chiuse
    cv.rectangle(thresh, (0, 0), (thresh.shape[1] - 1, thresh.shape[0] - 1), 255, 3)
    contorni, gerarchia = cv.findContours(thresh, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if gerarchia is None:
        raise ValueError("Celle non trovate.")
    gerarchia = gerarchia[0]
    esterni = [i for i in range(len(contorni)) if gerarchia[i][3] == -1]
    griglia = max(esterni, key=lambda i: cv.contourArea(contorni[i]))
    buchi = [i for i in range(len(contorni)) if gerarchia[i][3] == griglia]
    aree = np.array([cv.contourArea(contorni[i]) for i in buchi])
    if len(buchi) == 0:
        raise ValueError("Celle non trovate.")
    # Scarto i buchi minuscoli (es. dove una linea ripassata due volte lascia uno spiraglio)
    buchi = [i for i, area in zip(buchi, aree) if area > CELLA_MINIMA * np.median(aree) and area > 0.002 * thresh.size]
    n = int(round(np.sqrt(len(buchi))))
    if n < 2 or n * n != len(buchi):
        raise ValueError(f"Trovate {len(buchi)} celle: non sono N x N.")
    if sum(cv.contourArea(contorni[i]) for i in buchi) < 0.5 * thresh.size:
        raise ValueError("Le celle trovate coprono troppo poco della griglia.")

    # Ordino le celle per riga (dall'alto) e, dentro ogni riga, da sinistra
    centri = {i: cv.boundingRect(contorni[i]) for i in buchi}
    per_y = sorted(buchi, key=lambda i: centri[i][1] + centri[i][3] / 2)
    ordinate = [i for k in range(n) for i in sorted(per_y[k * n:(k + 1) * n], key=lambda i: centri[i][0])]

    celle = []
    for i in ordinate:
        x, y, w, h = centri[i]
        cella = warped[y:y + h, x:x + w].copy()
        maschera = np.zeros((h, w), np.uint8)
        cv.drawContours(maschera, contorni, i, 255, cv.FILLED, offset=(-x, -y))
        maschera = cv.erode(maschera, np.ones((3, 3), np.uint8))
        carta = np.median(cella[maschera > 0], axis=0) if (maschera > 0).any() else 255
        cella[maschera == 0] = carta
        celle.append(cella)
    return n, celle


def linee_uniformi(n, lato=LATO_GRIGLIA):

    # Linee equidistanti, per quando N è indicato a mano.
    passo = lato / n
    return [(round(k * passo), round(k * passo)) for k in range(n + 1)]


def split_grid(image, righe, colonne):

    # Divide la griglia raddrizzata nelle celle delimitate dalle linee rilevate (lette riga per riga).
    # Arguments:
    #     image: Immagine della griglia raddrizzata.
    #     righe, colonne: linee restituite da detect_lines (o linee_uniformi).
    # Returns:
    #     cells: Lista di immagini, una per cella.

    cells = []
    for (_, y1), (y2, _) in zip(righe[:-1], righe[1:]):
        for (_, x1), (x2, _) in zip(colonne[:-1], colonne[1:]):
            cells.append(image[y1 + 1:y2, x1 + 1:x2])
    return cells


#################### PREPARAZIONE DELLE CELLE ####################

def prepara_cella(cell_image, ritaglio=0.06, lato_lettera=20, spessore=0.06):

    # Prepara la cella nello stesso formato delle immagini EMNIST con cui è addestrata la rete:
    # lettera bianca su fondo nero, inscritta in un riquadro 20 x 20, centrata (per baricentro)
    # in un'immagine 28 x 28, con tratto abbastanza spesso.
    # Così la rete riconosce anche lettere stampate (livello L1), piccole o non centrate.
    # Arguments:
    #     cell_image: Cella BGR.
    #     ritaglio: frazione da togliere su ogni lato, dove possono restare pezzi delle linee.
    #     lato_lettera: lato del riquadro in cui viene inscritta la lettera (20 in EMNIST).
    #     spessore: ispessimento del tratto, in proporzione alla dimensione della lettera.
    # Returns:
    #     array (28, 28, 1) con valori in [0, 1]. Tutto nero se la cella è vuota.

    gray = cv.cvtColor(cell_image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = gray[int(ritaglio * h):h - int(ritaglio * h), int(ritaglio * w):w - int(ritaglio * w)]

    # Binarizzazione con soglia di Otsu (calcolata sulla singola cella)
    _, binaria = cv.threshold(cv.GaussianBlur(gray, (3, 3), 0), 0, 255,
                              cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    # Tengo solo le componenti che fanno parte della lettera: scarto i puntini e i residui
    # delle linee della griglia (componenti lunghe che toccano il bordo della cella)
    H, W = binaria.shape
    numero, etichette, statistiche, _ = cv.connectedComponentsWithStats(binaria)
    lettera = np.zeros_like(binaria)
    # Fascia lungo il bordo della cella: un residuo di linea sta quasi tutto lì dentro,
    # una lettera che tocca il bordo (perché scritta storta o grande) no.
    fascia = np.ones((H, W), bool)
    fascia[int(FASCIA_BORDO * H):H - int(FASCIA_BORDO * H), int(FASCIA_BORDO * W):W - int(FASCIA_BORDO * W)] = False
    for i in range(1, numero):
        x, y, larghezza, altezza, area = statistiche[i]
        tocca_bordo = x == 0 or y == 0 or x + larghezza >= W or y + altezza >= H
        if area < 0.001 * H * W:
            continue
        componente = etichette == i
        if tocca_bordo and (area < 0.002 * H * W or fascia[componente].mean() > RESIDUO_LINEA):
            continue
        lettera[componente] = 255

    ys, xs = np.nonzero(lettera)
    if len(xs) == 0:
        return np.zeros((28, 28, 1))

    # Ritaglio sulla lettera e ispessimento del tratto
    lettera = lettera[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    dimensione = max(lettera.shape)
    if spessore:
        k = max(1, round(dimensione * spessore))
        lettera = cv.dilate(lettera, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))

    # Inscrivo la lettera in un quadrato (mantenendo le proporzioni) e la riduco a lato_lettera
    dimensione = max(lettera.shape) + 2
    quadrato = np.zeros((dimensione, dimensione), np.uint8)
    oy, ox = (dimensione - lettera.shape[0]) // 2, (dimensione - lettera.shape[1]) // 2
    quadrato[oy:oy + lettera.shape[0], ox:ox + lettera.shape[1]] = lettera
    piccola = cv.resize(quadrato, (lato_lettera, lato_lettera), interpolation=cv.INTER_AREA)

    # Centro per baricentro in 28 x 28
    risultato = np.zeros((28, 28), np.uint8)
    o = (28 - lato_lettera) // 2
    risultato[o:o + lato_lettera, o:o + lato_lettera] = piccola
    momenti = cv.moments(risultato)
    if momenti["m00"] > 0:
        cx, cy = momenti["m10"] / momenti["m00"], momenti["m01"] / momenti["m00"]
        risultato = cv.warpAffine(risultato, np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]]), (28, 28))
    risultato = cv.GaussianBlur(risultato, (3, 3), 0)

    return (risultato / 255.0)[..., np.newaxis]


#################### RICONOSCIMENTO ####################

def recognize_letters(model, cells):

    # Riconosce tutte le celle con un'unica chiamata alla rete.
    # Una cella senza segni non viene passata alla rete: la rete risponderebbe comunque con una delle
    # sei lettere (di solito C, con alta probabilità), mentre la risposta giusta è "non c'è niente".
    # Se la rete ha la settima uscita "altro" e questa vince, la cella contiene una lettera estranea.
    # Returns:
    #     lettere: lista delle lettere riconosciute (VUOTA per le celle vuote, ESTRANEA per le altre lettere).
    #     probabilita: matrice (numero celle x 6 o 7) con le probabilità della softmax (zero per le celle vuote).

    batch = np.stack([prepara_cella(cell) for cell in cells])
    vuote = ~batch.reshape(len(batch), -1).any(axis=1)
    probabilita = model.predict(batch, verbose=0)
    probabilita[vuote] = 0
    classi = LETTERE + [ESTRANEA]
    lettere = [VUOTA if vuota else classi[i] for vuota, i in zip(vuote, probabilita.argmax(axis=1))]
    return lettere, probabilita


def correggi_start_finish(lettere, probabilita):

    # Vincolo del dominio: esattamente una S e una F.
    # Se la rete ne trova più di una (o nessuna), assegno S e F alle celle con la probabilità più alta
    # e alle altre do la lettera più probabile tra quelle rimanenti.
    # Returns:
    #     lettere corrette e lista delle correzioni fatte (indice, prima, dopo).

    lettere = list(lettere)
    correzioni = []
    indice = {lettera: k for k, lettera in enumerate(LETTERE)}
    assegnate = set()

    for speciale in (START, FINISH):
        candidate = [i for i in np.argsort(-probabilita[:, indice[speciale]], kind="stable")
                     if i not in assegnate and lettere[i] != VUOTA]
        if not candidate:
            continue
        scelta = candidate[0]
        assegnate.add(scelta)
        if lettere[scelta] != speciale:
            correzioni.append((scelta, lettere[scelta], speciale))
            lettere[scelta] = speciale

    for i, lettera in enumerate(lettere):
        if lettera in (START, FINISH) and i not in assegnate:
            ordine = [LETTERE[k] for k in np.argsort(-probabilita[i, :len(LETTERE)])
                      if LETTERE[k] not in (START, FINISH)]
            correzioni.append((i, lettera, ordine[0]))
            lettere[i] = ordine[0]

    return lettere, correzioni


def celle_incerte(lettere, probabilita, soglia=None):

    # Le celle su cui la lettura non è affidabile: vuote, con una lettera estranea,
    # oppure con la lettera scelta poco probabile.
    # Returns: lista di dizionari con indice, lettera, confidenza e le due lettere valide più probabili.
    soglia = SOGLIA_CONFIDENZA if soglia is None else soglia
    incerte = []
    for i, lettera in enumerate(lettere):
        if lettera == VUOTA:
            incerte.append({"indice": i, "lettera": VUOTA, "confidenza": 0.0, "alternative": []})
            continue
        ordine = np.argsort(-probabilita[i, :len(LETTERE)])[:2]
        alternative = [(LETTERE[k], float(probabilita[i, k])) for k in ordine]
        if lettera == ESTRANEA:
            incerte.append({"indice": i, "lettera": ESTRANEA, "confidenza": float(probabilita[i, -1]),
                            "alternative": alternative})
            continue
        confidenza = float(probabilita[i, LETTERE.index(lettera)])
        if confidenza >= soglia:
            continue
        incerte.append({"indice": i, "lettera": lettera, "confidenza": confidenza, "alternative": alternative})
    return incerte


def _leggi_celle(model, warped, n):

    # Divide la griglia in celle e riconosce le lettere.
    # Prima cerco le celle come buchi tra le linee (regge linee storte e celle irregolari);
    # se non torna un numero N x N di celle, cerco le linee per proiezione o, se N è indicato,
    # le metto equidistanti.
    try:
        n_trovato, celle = celle_da_contorni(warped)
        if n is not None and n_trovato != n:
            raise ValueError("N diverso da quello indicato")
        n = n_trovato
    except ValueError:
        if n is None:
            n, righe, colonne = detect_lines(warped)
        else:
            righe, colonne = linee_uniformi(n, warped.shape[0]), linee_uniformi(n, warped.shape[1])
        celle = split_grid(warped, righe, colonne)
    lettere, probabilita = recognize_letters(model, celle)
    return n, lettere, probabilita


def _punteggio(lettere, probabilita):

    # Quanto la rete è sicura, in media, che le celle non vuote contengano una delle sei lettere.
    # Conta solo la probabilità delle sei lettere: una lettera ruotata sembra spesso "altro".
    piene = [i for i, lettera in enumerate(lettere) if lettera != VUOTA]
    return float(probabilita[piene, :len(LETTERE)].max(axis=1).mean()) if piene else 0.0


def leggi_griglia(model, image, n=None, prova_rotazioni=True):

    # Pipeline completa: rileva la griglia, trova N (se non indicato), divide le celle e riconosce le lettere.
    # Il foglio può essere fotografato girato (o il telefono può perdere l'orientamento della foto):
    # provo le quattro rotazioni e tengo quella in cui la rete è più sicura delle lettere.
    # La rotazione originale vince a meno che un'altra sia nettamente migliore.
    # Arguments:
    #     model: rete addestrata.
    #     image: immagine BGR.
    #     n: dimensione della griglia; se None viene rilevata automaticamente.
    #     prova_rotazioni: se False legge la griglia solo così com'è.
    # Returns: dizionario con n, lettere, probabilità, correzioni S/F, celle incerte,
    #          rotazione applicata (in gradi, senso antiorario) e immagine raddrizzata.

    warped = detect_grid(image)
    migliore = None
    for quarti in (range(4) if prova_rotazioni else [0]):
        ruotata = np.ascontiguousarray(np.rot90(warped, quarti))
        try:
            lettura = _leggi_celle(model, ruotata, n)
        except ValueError:
            if quarti == 0:
                raise
            continue
        punteggio = _punteggio(lettura[1], lettura[2]) - (0 if quarti == 0 else VANTAGGIO_ROTAZIONE)
        if migliore is None or punteggio > migliore[0]:
            migliore = (punteggio, quarti, ruotata, lettura)

    _, quarti, warped, (n, lettere, probabilita) = migliore
    lettere, correzioni = correggi_start_finish(lettere, probabilita)
    return {"n": n, "lettere": lettere, "probabilita": probabilita, "correzioni": correzioni,
            "incerte": celle_incerte(lettere, probabilita), "rotazione": 90 * quarti, "warped": warped}
