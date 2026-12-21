// Coordinate locali in metri. Il margine include il paraurti e un po' di
// gioco per le svolte. Il bordo interno delle pareti occupa altri 10 cm.
const PASSO = 0.1;
const MARGINE = 0.39;
export const RAGGIO = 0.37;

function distanza(a, b) {
  return Math.hypot(b.x - a.x, b.z - a.z);
}

// Distanza percorsa quando il disco aspirante raggiunge p per la prima
// volta. Ogni segmento può incontrare il granello anche fra due fotogrammi.
export function primoContatto(via, p, raggio = RAGGIO) {
  if (distanza(via[0], p) <= raggio) return 0;
  for (let i = 1; i < via.length; i++) {
    const a = via[i - 1], b = via[i];
    const lunghezza = b.s - a.s;
    const dx = p.x - a.x, dz = p.z - a.z;
    const proiezione = (dx * (b.x - a.x) + dz * (b.z - a.z)) / lunghezza;
    const h2 = dx * dx + dz * dz - proiezione * proiezione;
    if (h2 > raggio * raggio) continue;
    const semicorda = Math.sqrt(raggio * raggio - h2);
    if (proiezione + semicorda >= 0 && proiezione - semicorda <= lunghezza) {
      return a.s + Math.max(0, proiezione - semicorda);
    }
  }
  return Infinity;
}

function libero(x, z, ingombri, margine = MARGINE) {
  return ingombri.every(({ min, max }) => {
    const dx = Math.max(min.x - x, 0, x - max.x);
    const dz = Math.max(min.z - z, 0, z - max.z);
    return dx * dx + dz * dz >= margine * margine;
  });
}

// Griglia per il centro del robot. Gli spazi isolati sotto i mobili non
// appartengono alla componente raggiungibile dal centro della stanza.
function mappaStanza(lato, ingombri, trasversale) {
  const limite = Math.floor((lato / 2 - 0.1 - MARGINE) / PASSO);
  const n = 2 * limite + 1;
  const righe = Array.from({ length: n }, (_, j) => Array.from({ length: n }, (_, i) => {
    const x = ((trasversale ? j : i) - limite) * PASSO;
    const z = ((trasversale ? i : j) - limite) * PASSO;
    return libero(x, z, ingombri) ? { x, z, vicini: [] } : null;
  }));
  righe.forEach((riga, j) => riga.forEach((p, i) => {
    if (!p) return;
    p.vicini = [riga[i - 1], riga[i + 1], righe[j - 1]?.[i], righe[j + 1]?.[i]].filter(Boolean);
  }));
  const centro = righe[limite][limite];
  const raggiungibili = new Set([centro]);
  for (const p of raggiungibili) {
    for (const vicino of p.vicini) raggiungibili.add(vicino);
  }
  return { centro, righe, raggiungibili };
}

// Raccorda due corsie. Se un angolo di un mobile blocca la diagonale,
// trova un passaggio sulla griglia e taglia solo le curve in vista.
function collega(da, a, visibile) {
  if (visibile(da, a)) return [a];
  const precedente = new Map([[da, null]]);
  for (const [p] of precedente) {
    if (p === a) break;
    for (const vicino of p.vicini) {
      if (!precedente.has(vicino)) precedente.set(vicino, p);
    }
  }
  const inverso = [];
  for (let p = a; p !== da; p = precedente.get(p)) inverso.push(p);
  const via = [];
  let ultimo = da;
  while (ultimo !== a) {
    const prossimo = inverso.find(p => visibile(ultimo, p)) ?? inverso.at(-1);
    via.push(prossimo);
    inverso.length = inverso.indexOf(prossimo);
    ultimo = prossimo;
  }
  return via;
}

export function creaPercorso(lato, ingombri, trasversale) {
  const { centro, righe, raggiungibili } = mappaStanza(lato, ingombri, trasversale);
  function visibile(a, b) {
    const n = Math.ceil(distanza(a, b) / (PASSO / 2));
    for (let i = 1; i < n; i++) {
      const t = i / n;
      if (!libero(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t, ingombri, MARGINE - 0.005)) return false;
    }
    return true;
  }

  // Corsie alternate, più vicine fra loro del diametro di aspirazione.
  // Ogni tratto libero ha due estremi, anche se la corsia è interrotta.
  const tappe = [];
  const ampiezza = riga => riga.filter(p => raggiungibili.has(p)).length;
  const passoCorsia = 5;
  for (let j = 0; j < righe.length; j += passoCorsia) {
    // Uno scarto di 10 cm permette di costeggiare un mobile invece di
    // spezzare la corsia. Anche così due passate vicine si sovrappongono.
    let riga = righe[j];
    if (j > 0 && j < righe.length - 1) {
      for (const vicina of [righe[j - 1], righe[j + 1]]) {
        if (ampiezza(vicina) > ampiezza(riga) + 3) riga = vicina;
      }
    }
    const estremi = riga.filter((p, i) => raggiungibili.has(p) &&
      (!raggiungibili.has(riga[i - 1]) || !raggiungibili.has(riga[i + 1])));
    tappe.push(...(j / passoCorsia % 2 ? estremi.reverse() : estremi));
  }
  tappe.push(centro);

  const via = [centro];
  for (const tappa of tappe) {
    if (via.at(-1) !== tappa) via.push(...collega(via.at(-1), tappa, visibile));
  }

  // Nei passaggi stretti basta procedere dritti, senza zigzag di pochi cm.
  const punti = [];
  for (let i = 0; i < via.length; i++) {
    const p = via[i];
    const a = punti.at(-1), b = via[i + 1];
    if (a && b && distanza(a, p) + distanza(p, b) - distanza(a, b) < 0.045 && visibile(a, b)) continue;
    punti.push(p);
  }

  return completaCopertura(punti, raggiungibili, visibile);
}

function completaCopertura(punti, raggiungibili, visibile) {
  // Controlliamo dai bordi verso l'interno. Ogni deviazione fissa una
  // nuova tappa e può modificare la copertura di una corsia vicina.
  const celle = [...raggiungibili].reverse();
  while (true) {
    let s = 0;
    const percorso = punti.map(({ x, z }, i) => {
      if (i) s += distanza(punti[i - 1], punti[i]);
      return { x, z, s };
    });
    const p = celle.find(c => primoContatto(percorso, c) === Infinity);
    if (!p) return percorso;

    let indice = -1, minimo = Infinity;
    for (let i = 1; i < punti.length; i++) {
      const a = punti[i - 1], b = punti[i];
      const extra = distanza(a, p) + distanza(p, b) - distanza(a, b);
      if (extra < minimo && visibile(a, p) && visibile(p, b)) {
        indice = i;
        minimo = extra;
      }
    }
    if (indice >= 0) {
      punti.splice(indice, 0, p);
    } else {
      // Rientranza senza uscita: torna alla stessa tappa dopo averla pulita.
      const vicino = punti.reduce((a, b) => distanza(a, p) < distanza(b, p) ? a : b);
      const deviazione = collega(vicino, p, visibile);
      const ritorno = deviazione.slice(0, -1).reverse();
      punti.splice(punti.indexOf(vicino) + 1, 0, ...deviazione, ...ritorno, vicino);
    }
  }
}

// Stessa scala temporale degli spostamenti fra stanze. Il robot rallenta
// prima di sterzare e alla fine recupera l'orientamento del piano di ricerca.
const VELOCITA = 3.7;
const RAMPA = 0.065;

export function programmaMovimento(percorso, angoloDa) {
  const fasi = [];
  let durata = 0, angolo = angoloDa;
  function aggiungi(da, a, delta, tempo) {
    fasi.push({ da, a, angolo, delta, inizio: durata, tempo });
    durata += tempo;
  }
  // Se c'è spazio solo per girarsi, aspira sul posto.
  if (percorso.length === 1) aggiungi(percorso[0], percorso[0], 2 * Math.PI, 1);
  percorso.forEach((p, i) => {
    const q = percorso[i + 1];
    const direzione = q ? Math.atan2(p.x - q.x, p.z - q.z) : angoloDa;
    const delta = Math.atan2(Math.sin(direzione - angolo), Math.cos(direzione - angolo));
    if (Math.abs(delta) > 0.001) aggiungi(p, p, delta, 0.06 + Math.abs(delta) * 0.095);
    angolo = direzione;
    if (q) aggiungi(p, q, 0, (q.s - p.s) / VELOCITA + RAMPA);
  });
  return { fasi, durata };
}

export function posizioneRobot(fasi, t) {
  const fase = fasi.find(f => t < f.inizio + f.tempo) ?? fasi.at(-1);
  const { da, a, angolo, delta, inizio, tempo } = fase;
  const u = Math.min(1, (t - inizio) / tempo);
  if (delta) return { ...da, angolo: angolo + delta * u * u * (3 - 2 * u) };

  // Velocità costante sul rettilineo, con accelerazione e frenata brevi.
  const r = Math.min(0.5, RAMPA / tempo);
  const tratto = u < r ? u * u / (2 * r * (1 - r))
    : u > 1 - r ? 1 - (1 - u) ** 2 / (2 * r * (1 - r)) : (u - r / 2) / (1 - r);
  return {
    x: da.x + (a.x - da.x) * tratto, z: da.z + (a.z - da.z) * tratto,
    s: da.s + (a.s - da.s) * tratto, angolo,
  };
}
