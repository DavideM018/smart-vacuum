// Smart Vacuum — grafica 3D: la casa e la simulazione del robot.
//
// Legge simulazione.json, scritto da:
//   python -m smart_vacuum examples/griglia1.jpg --simula nessuno --esporta web/simulazione.json
// e costruisce una casa vista dall'alto: ogni cella della griglia è una stanza.
// Poi anima il robot seguendo il piano scelto (BFS, UCS, Greedy o A*).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { LATO, centroStanza, costruisciStruttura } from './casa.js';
import { arreda } from './arredi.js?v=2';
import { creaRobot, creaBaseRicarica, creaArrivo } from './robot.js';
import { creaSporco, mostraSporco, preparaPulizia, animaPulizia } from './sporco.js?v=2';
import { creaOcclusione } from './occlusione.js';

const LIVELLO = { V: 2, D: 1 };

// Tipi di stanza assegnati, a giro, alle stanze accessibili che non sono S
const TIPI_STANZA = ['soggiorno', 'cucina', 'camera', 'bagno', 'studio', 'camera'];

const NOMI_STANZA = {
  ingresso: 'Ingresso', soggiorno: 'Soggiorno', cucina: 'Cucina',
  camera: 'Camera', bagno: 'Bagno', studio: 'Studio', ripostiglio: 'Ripostiglio',
};

// Griglia di esempio, usata solo se simulazione.json non si trova
const DATI_ESEMPIO = {
  immagine: 'esempio',
  n: 3,
  griglia: ['V', 'X', 'C', 'S', 'D', 'V', 'F', 'C', 'X'],
  start: 3,
  finish: 6,
  costi: { movimento: 1, pulizia: 3 },
  algoritmi: {
    'A*': {
      esito: 'risolto', costo: 22, nodi_espansi: 40, tempo: 0.0006,
      azioni: ['right', 'right', 'clean', 'clean', 'left', 'clean', 'left', 'up', 'clean', 'clean', 'down', 'down'],
    },
  },
};

// ==================== UTILITÀ ====================

// Generatore pseudo-casuale con seme: la stessa griglia produce sempre la stessa casa
function casuale(seme) {
  let a = seme >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function etichetta(tipo, lettera) {
  const etichetta = document.createElement('div');
  etichetta.className = 'etichetta';
  etichetta.dataset.stato = lettera;
  etichetta.textContent = NOMI_STANZA[tipo];
  const cartello = new CSS2DObject(etichetta);
  cartello.position.set(0, 1.26, -1.92);
  return cartello;
}

function costruisciCasa(scena, dati) {
  const casa = new THREE.Group();
  scena.add(casa);
  let contatore = 0;
  const stanze = dati.griglia.map((lettera, indice) => {
    const centro = centroStanza(indice, dati.n);
    const seme = 1000 + indice * 97 + dati.n * 13;
    const rnd = casuale(seme);

    let tipo;
    if (lettera === 'X') tipo = 'ripostiglio';
    else if (lettera === 'S') tipo = 'ingresso';
    else tipo = TIPI_STANZA[contatore++ % TIPI_STANZA.length];

    const gruppo = new THREE.Group();
    gruppo.position.copy(centro);
    casa.add(gruppo);
    const ingombri = arreda(gruppo, tipo, rnd);
    if (lettera === 'S') gruppo.add(creaBaseRicarica());
    if (lettera === 'F') gruppo.add(creaArrivo());

    const sporco = creaSporco(LIVELLO[lettera] ?? 0, rnd, ingombri);
    const cartello = etichetta(tipo, lettera);
    gruppo.add(sporco, cartello);
    return { indice, lettera, tipo, centro, gruppo, sporco, cartello };
  });
  costruisciStruttura(casa, stanze, dati.n);
  return stanze;
}

function illumina(scena, renderer, dimensione) {
  // Il riflesso delle finestre rende leggibili metallo, ceramica e vetro
  // anche nelle parti della casa fuori dalla luce diretta.
  const interno = new RoomEnvironment();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scena.environment = pmrem.fromScene(interno, 0.045).texture;
  scena.environmentIntensity = 0.37;
  interno.dispose();
  pmrem.dispose();

  scena.add(new THREE.HemisphereLight(0xdce9ff, 0xdfba97, 0.97));
  const sole = new THREE.DirectionalLight(0xffe6c6, 3.8);
  sole.position.set(-0.67, 1.12, -0.46).multiplyScalar(dimensione);
  sole.castShadow = true;
  const s = dimensione * 0.76;
  Object.assign(sole.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.5, far: dimensione * 3 });
  sole.shadow.camera.updateProjectionMatrix();
  const risoluzione = Math.min(renderer.capabilities.maxTextureSize, dimensione > 16 ? 3072 : 2048);
  sole.shadow.mapSize.set(risoluzione, risoluzione);
  sole.shadow.radius = 4;
  sole.shadow.bias = -0.00012;
  sole.shadow.normalBias = 0.012;
  scena.add(sole);
}

// Calcola l'ingombro prospettico degli otto vertici della casa. La vista
// iniziale deve contenere anche gli angoli più vicini alla telecamera.
function distanzaPanoramica(camera, centro, dimensione, aspetto) {
  const semilato = dimensione / 2 + 0.12;
  const inversa = camera.quaternion.clone().invert();
  const pendenza = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  let distanza = 0;
  for (const x of [-semilato, semilato]) {
    for (const z of [-semilato, semilato]) {
      for (const y of [-0.36, 1.75]) {
        const p = new THREE.Vector3(x, y, z).sub(centro).applyQuaternion(inversa);
        const ingombro = Math.max(Math.abs(p.y), Math.abs(p.x) / aspetto);
        distanza = Math.max(distanza, p.z + ingombro / (pendenza * 0.93));
      }
    }
  }
  return distanza;
}

function creaScena(dati) {
  const contenitore = document.getElementById('scena');
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.86;
  const cartelli = new CSS2DRenderer();
  cartelli.domElement.id = 'cartelli';
  contenitore.append(renderer.domElement, cartelli.domElement);

  const scena = new THREE.Scene();
  const dimensione = dati.n * LATO;
  illumina(scena, renderer, dimensione);
  const stanze = costruisciCasa(scena, dati);
  const robot = creaRobot();
  robot.position.copy(stanze[dati.start].centro);
  robot.position.y = 0.015;
  scena.add(robot);

  const camera = new THREE.PerspectiveCamera(29, 1, 0.2, dimensione * 12);
  const disegna = creaOcclusione(renderer, camera);
  const controlli = new OrbitControls(camera, renderer.domElement);
  controlli.enableDamping = true;
  controlli.dampingFactor = 0.12;
  controlli.maxPolarAngle = Math.PI * 0.43;
  controlli.minDistance = 2.8;
  controlli.maxDistance = dimensione * 7;
  const segui = document.getElementById('segui');
  const mostraLettere = document.getElementById('mostra-lettere');
  const area = document.getElementById('area-vista');
  const direzione = new THREE.Vector3(0.18, 0.82, 0.6).normalize();
  const direzioneSegui = new THREE.Vector3(0.1, 1, 0.36).normalize();
  const centro = new THREE.Vector3(0, 0.4, dimensione * 0.055);
  let transizione = false;
  let vistaCambiata = true;
  controlli.addEventListener('change', () => { vistaCambiata = true; });
  mostraLettere.addEventListener('change', () => { vistaCambiata = true; });

  function panoramica() {
    segui.checked = false;
    transizione = false;
    controlli.enablePan = true;
    controlli.target.copy(centro);
    camera.position.copy(centro).addScaledVector(direzione, 1);
    camera.lookAt(centro);
    const distanza = distanzaPanoramica(camera, centro, dimensione, area.clientWidth / area.clientHeight);
    controlli.maxDistance = Math.max(dimensione * 7, distanza * 1.5);
    camera.position.copy(centro).addScaledVector(direzione, distanza);
    controlli.update();
  }

  function ridimensiona() {
    const { clientWidth: w, clientHeight: h } = contenitore;
    const r = area.getBoundingClientRect();
    renderer.setSize(w, h);
    cartelli.setSize(w, h);
    camera.setViewOffset(w, h, (w - r.width) / 2 - r.x, (h - r.height) / 2 - r.y, w, h);
    camera.zoom = r.height / h;
    camera.updateProjectionMatrix();
    vistaCambiata = true;
    if (!segui.checked) panoramica();
  }

  ridimensiona();
  window.addEventListener('resize', ridimensiona);
  document.getElementById('panoramica').addEventListener('click', panoramica);
  segui.addEventListener('change', () => {
    if (!segui.checked) return panoramica();
    controlli.enablePan = false;
    transizione = true;
  });
  controlli.addEventListener('start', () => { transizione = false; });

  const contesto = { stanze, robot, aggiorna: null, statoCambiato: true };
  const timer = new THREE.Timer();
  const spostamento = new THREE.Vector3();
  let ultimoDisegno = 0;
  renderer.shadowMap.autoUpdate = false;
  renderer.setAnimationLoop((tempo) => {
    timer.update(tempo);
    const dt = Math.min(timer.getDelta(), 0.1);
    const velocita = contesto.aggiorna?.(dt) ?? 0;
    const { spazzola, led, centroPulizia } = robot.userData;
    spazzola.rotation.y += dt * velocita * (centroPulizia ? 30 : 6);

    if (segui.checked) {
      const fattore = 1 - Math.exp(-dt * 6 * Math.max(1, velocita));
      const distanzaAttuale = controlli.getDistance();
      spostamento.copy(robot.position);
      // Durante le passate teniamo la stanza in campo. Se si stringe lo
      // zoom manualmente, l'inquadratura torna a seguire da vicino il robot.
      if (centroPulizia) {
        const campo = distanzaAttuale * Math.min(1, area.clientWidth / area.clientHeight);
        spostamento.lerp(centroPulizia, 0.78 * THREE.MathUtils.smoothstep(campo, 4, 10));
      }
      spostamento.sub(controlli.target).multiplyScalar(fattore);
      controlli.target.add(spostamento);
      camera.position.add(spostamento);
      if (transizione) {
        const obiettivo = 10.6 * Math.max(1, area.clientHeight / area.clientWidth);
        camera.position.sub(controlli.target).normalize().lerp(direzioneSegui, fattore)
          .setLength(lerp(distanzaAttuale, obiettivo, fattore)).add(controlli.target);
        transizione = Math.abs(distanzaAttuale - obiettivo) > 0.01;
      }
    }
    controlli.update();
    // A robot fermo basta aggiornare il LED. La luce solare resta fissa
    // anche ruotando la telecamera, perciò possiamo riusare le ombre.
    const robotCambiato = velocita > 0 || contesto.statoCambiato;
    if (!robotCambiato && !vistaCambiata && tempo - ultimoDisegno < 180) return;
    ultimoDisegno = tempo;
    led.material.emissiveIntensity = 1.5 + Math.sin(timer.getElapsed() * 3);
    renderer.shadowMap.needsUpdate = robotCambiato;
    contesto.statoCambiato = false;
    vistaCambiata = false;
    if (disegna) disegna(scena);
    else renderer.render(scena, camera);
    cartelli.domElement.hidden = !mostraLettere.checked;
    if (mostraLettere.checked) {
      const pxStanza = LATO * area.clientHeight / (2 * controlli.getDistance() * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
      cartelli.domElement.classList.toggle('compatto', pxStanza < 109);
      cartelli.render(scena, camera);
    }
  });
  return contesto;
}

// ==================== SIMULAZIONE ====================
// Dal piano (lista di azioni) ricava lo stato dopo ogni passo, poi lo anima.

const SPOSTAMENTI = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };
const LETTERA_LIVELLO = ['C', 'D', 'V'];

// Durate in secondi a velocità 1
const DURATA_ROTAZIONE = 0.3;
const DURATA_MOVIMENTO = 1.35;

function calcolaStati(dati, azioni) {
  const { n, griglia, start, costi } = dati;
  let posizione = start;
  let livelli = griglia.map((l) => LIVELLO[l] ?? 0);
  let costo = 0;
  let angolo = 0;
  const stati = [{ posizione, livelli, costo, angolo }];
  for (const azione of azioni) {
    livelli = livelli.slice();
    if (azione === 'clean') {
      livelli[posizione] = Math.max(0, livelli[posizione] - 1);
      costo += costi.pulizia;
    } else {
      const [dx, dz] = SPOSTAMENTI[azione];
      posizione += dx + dz * n;
      angolo = Math.atan2(-dx, -dz);   // il "davanti" del robot è verso -z
      costo += costi.movimento;
    }
    stati.push({ posizione, livelli, costo, angolo });
  }
  return stati;
}

function lerp(a, b, t) { return a + (b - a) * t; }
function morbido(t) { return t * t * (3 - 2 * t); }
function differenzaAngolo(da, a) {
  let d = (a - da) % (Math.PI * 2);
  if (d > Math.PI) d -= Math.PI * 2;
  if (d < -Math.PI) d += Math.PI * 2;
  return d;
}

function creaSimulazione(dati, contesto) {
  const { stanze, robot } = contesto;
  const sim = {
    nome: null, azioni: [], stati: [],
    passo: 0,            // passi già completati
    inCorso: null,       // animazione del passo successivo
    play: false,
    velocita: 1,
    ascoltatori: [],
  };

  const notifica = () => sim.ascoltatori.forEach((f) => f(sim));

  function applicaStato(k) {
    const stato = sim.stati[k];
    contesto.statoCambiato = true;
    const centro = stanze[stato.posizione].centro;
    robot.position.set(centro.x, 0.015, centro.z);
    robot.rotation.y = stato.angolo;
    robot.userData.centroPulizia = null;
    for (const stanza of stanze) {
      if (!(stanza.lettera in LIVELLO)) continue;
      const livello = stato.livelli[stanza.indice];
      mostraSporco(stanza.sporco, livello);
      stanza.cartello.element.dataset.stato = LETTERA_LIVELLO[livello];
    }
  }

  function vaiA(k) {
    sim.inCorso = null;
    sim.passo = Math.max(0, Math.min(k, sim.azioni.length));
    applicaStato(sim.passo);
    if (sim.passo >= sim.azioni.length) sim.play = false;
    notifica();
  }

  function caricaPiano(nome) {
    sim.nome = nome;
    sim.azioni = dati.algoritmi[nome].azioni ?? [];
    sim.stati = calcolaStati(dati, sim.azioni);
    sim.play = false;
    vaiA(0);
  }

  function iniziaPasso() {
    const k = sim.passo;
    const azione = sim.azioni[k];
    const da = sim.stati[k], a = sim.stati[k + 1];
    if (azione === 'clean') {
      const pulizia = preparaPulizia(stanze[da.posizione].sporco, da.livelli[da.posizione], da.angolo);
      robot.userData.centroPulizia = pulizia.centro;
      sim.inCorso = { azione, t: 0, durata: pulizia.durata, pulizia };
    } else {
      const giro = Math.abs(differenzaAngolo(robot.rotation.y, a.angolo)) > 0.01 ? DURATA_ROTAZIONE : 0;
      sim.inCorso = { azione, t: 0, durata: giro + DURATA_MOVIMENTO, giro, da, a,
        angoloDa: robot.rotation.y, delta: differenzaAngolo(robot.rotation.y, a.angolo) };
    }
    notifica();
  }

  function animaPasso(p) {
    const u = Math.min(1, p.t / p.durata);
    if (p.azione === 'clean') {
      animaPulizia(p.pulizia, p.t, robot);
    } else {
      const tGiro = p.giro ? Math.min(1, p.t / p.giro) : 1;
      robot.rotation.y = p.angoloDa + p.delta * morbido(tGiro);
      const tMovimento = Math.max(0, (p.t - p.giro) / DURATA_MOVIMENTO);
      const da = stanze[p.da.posizione].centro, a = stanze[p.a.posizione].centro;
      const m = morbido(Math.min(1, tMovimento));
      robot.position.set(lerp(da.x, a.x, m), 0.015, lerp(da.z, a.z, m));
    }
    return u >= 1;
  }

  contesto.aggiorna = (dt) => {
    if (!sim.inCorso) {
      if (!sim.play || sim.passo >= sim.azioni.length) return 0;
      iniziaPasso();
    }
    if (sim.inCorso.inPausa) return 0;
    sim.inCorso.t += dt * sim.velocita;
    if (animaPasso(sim.inCorso)) vaiA(sim.passo + 1);
    return sim.velocita;
  };

  return {
    sim,
    caricaPiano,
    play() {
      if (!sim.azioni.length) return;
      if (sim.passo >= sim.azioni.length) vaiA(0);
      if (sim.inCorso) sim.inCorso.inPausa = false;
      sim.play = true;
      notifica();
    },
    pausa() {
      sim.play = false;
      if (sim.inCorso) sim.inCorso.inPausa = true;
      notifica();
    },
    avanti() {
      sim.play = false;
      if (sim.inCorso) vaiA(sim.passo + 1);          // completa subito il passo in corso
      else if (sim.passo < sim.azioni.length) iniziaPasso();
    },
    indietro() { sim.play = false; vaiA(sim.passo - (sim.inCorso ? 0 : 1)); },
    ricomincia() { sim.play = false; vaiA(0); },
    vaiA(k) { sim.play = false; vaiA(k); },
    onCambio(f) { sim.ascoltatori.push(f); },
  };
}

// ==================== PANNELLO ====================

const NOMI_AZIONE = { up: 'su', down: 'giù', left: 'sinistra', right: 'destra', clean: 'pulisci' };
const ICONE_AZIONE = { up: '↑', down: '↓', left: '←', right: '→', clean: '✦' };

function riempiPannello(dati, simulazione) {
  document.getElementById('info-griglia').textContent =
    `Griglia ${dati.n}×${dati.n} · immagine: ${dati.immagine}`;

  const select = document.getElementById('algoritmo');
  const tabella = document.getElementById('statistiche');
  const nomi = Object.keys(dati.algoritmi);
  for (const nome of nomi) {
    const opzione = document.createElement('option');
    opzione.value = opzione.textContent = nome;
    select.appendChild(opzione);
  }
  select.value = nomi.includes('A*') ? 'A*' : nomi[0];

  const elencoAzioni = document.getElementById('azioni');
  const stato = document.getElementById('stato-passo');
  const barra = document.getElementById('avanzamento');
  const bottonePlay = document.getElementById('play');

  const mostraAlgoritmo = () => {
    const r = dati.algoritmi[select.value];
    const righe = r.azioni
      ? [['Costo', r.costo], ['Azioni', r.azioni.length], ['Nodi espansi', r.nodi_espansi.toLocaleString('it-IT')],
         ['Tempo', `${r.tempo.toLocaleString('it-IT')} s`]]
      : [['Esito', r.esito]];
    tabella.innerHTML = righe.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');

    simulazione.caricaPiano(select.value);
    elencoAzioni.innerHTML = '';
    (r.azioni ?? []).forEach((azione, i) => {
      const chip = document.createElement('button');
      chip.className = 'azione';
      chip.title = `Passo ${i + 1}: ${NOMI_AZIONE[azione]}`;
      chip.textContent = ICONE_AZIONE[azione];
      chip.addEventListener('click', () => simulazione.vaiA(i + 1));
      elencoAzioni.appendChild(chip);
    });
    barra.max = Math.max(1, (r.azioni ?? []).length);
    aggiornaStato(simulazione.sim);
  };

  function aggiornaStato(sim) {
    const totale = sim.azioni.length;
    const k = sim.passo;
    const costo = sim.stati[k]?.costo ?? 0;
    let testo;
    if (totale === 0) testo = 'Nessun piano da mostrare.';
    else if (sim.inCorso) testo = `Passo ${k + 1}/${totale}: ${NOMI_AZIONE[sim.inCorso.azione]}`;
    else if (k === 0) testo = `Pronto: ${totale} azioni`;
    else if (k === totale) testo = `Completato! Tutte le stanze pulite`;
    else testo = `Passo ${k}/${totale}: ${NOMI_AZIONE[sim.azioni[k - 1]]}`;
    stato.innerHTML = `${testo}<span>costo ${costo}</span>`;
    barra.value = k;
    bottonePlay.textContent = sim.play ? '⏸' : '▶';
    bottonePlay.title = sim.play ? 'Pausa' : 'Avvia';
    [...elencoAzioni.children].forEach((chip, i) => {
      chip.classList.toggle('fatta', i < k);
      chip.classList.toggle('attuale', sim.inCorso ? i === k : i === k - 1);
    });
    const attuale = elencoAzioni.querySelector('.attuale');
    if (!attuale) elencoAzioni.scrollTop = 0;
    else if (attuale.offsetTop < elencoAzioni.scrollTop) elencoAzioni.scrollTop = attuale.offsetTop;
    else {
      const fondo = attuale.offsetTop + attuale.offsetHeight;
      if (fondo > elencoAzioni.scrollTop + elencoAzioni.clientHeight) {
        elencoAzioni.scrollTop = fondo - elencoAzioni.clientHeight;
      }
    }
  }

  simulazione.onCambio(aggiornaStato);
  select.addEventListener('change', mostraAlgoritmo);

  bottonePlay.addEventListener('click', () => (simulazione.sim.play ? simulazione.pausa() : simulazione.play()));
  document.getElementById('avanti').addEventListener('click', () => simulazione.avanti());
  document.getElementById('indietro').addEventListener('click', () => simulazione.indietro());
  document.getElementById('ricomincia').addEventListener('click', () => simulazione.ricomincia());
  barra.addEventListener('input', () => simulazione.vaiA(Number(barra.value)));

  const velocita = document.getElementById('velocita');
  const etichettaVelocita = document.getElementById('valore-velocita');
  const cambiaVelocita = () => {
    simulazione.sim.velocita = Number(velocita.value);
    etichettaVelocita.textContent = `${velocita.value}×`;
  };
  velocita.addEventListener('input', cambiaVelocita);
  cambiaVelocita();

  // tastiera: spazio = play/pausa, frecce = passo avanti/indietro
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') { e.preventDefault(); bottonePlay.click(); }
    if (e.code === 'ArrowRight') simulazione.avanti();
    if (e.code === 'ArrowLeft') simulazione.indietro();
  });

  mostraAlgoritmo();
}

// ==================== AVVIO ====================

async function caricaDati() {
  try {
    const risposta = await fetch('simulazione.json', { cache: 'no-store' });
    if (!risposta.ok) throw new Error(`HTTP ${risposta.status}`);
    return { dati: await risposta.json(), esempio: false };
  } catch (errore) {
    console.warn('simulazione.json non disponibile, uso la griglia di esempio:', errore);
    return { dati: DATI_ESEMPIO, esempio: true };
  }
}

const { dati, esempio } = await caricaDati();
if (esempio) {
  const avviso = document.getElementById('avviso');
  avviso.innerHTML = 'Non trovo <code>simulazione.json</code>: mostro una griglia di esempio. Crealo con ' +
    '<code>python -m smart_vacuum examples/griglia1.jpg --simula nessuno --esporta web/simulazione.json</code> ' +
    'e apri la pagina con <code>python -m http.server 8000 -d web</code>.';
  avviso.hidden = false;
}
const contesto = creaScena(dati);
const simulazione = creaSimulazione(dati, contesto);
riempiPannello(dati, simulazione);
window.__simulazione = simulazione;   // utile per provare dalla console del browser
window.__pronto = true;
