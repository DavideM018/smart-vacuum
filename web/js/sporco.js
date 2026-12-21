import * as THREE from 'three';
import { LATO } from './casa.js';
import { RAGGIO, creaPercorso, primoContatto, programmaMovimento, posizioneRobot } from './percorso.js';

const piano = new THREE.PlaneGeometry(LATO, LATO).rotateX(-Math.PI / 2);
const granello = new THREE.IcosahedronGeometry(1, 0);
const opaco = new THREE.MeshStandardMaterial({ roughness: 1, flatShading: true });
const colori = [0x49321f, 0x7d4923, 0xd79c50, 0x382815, 0xf1d29e].map(c => new THREE.Color(c));

function puntoVicino(centro, distanza, rnd) {
  const a = rnd() * 2 * Math.PI;
  const r = Math.sqrt(rnd()) * distanza;
  return { x: centro.x + r * Math.cos(a), z: centro.z + r * Math.sin(a) };
}

// Estraiamo sul pavimento, così le zone percorse più volte (come il centro)
// non ricevono più sporco. Lasciamo spazio per l'intera impronta di ogni segno.
function distribuisci(percorso, rnd, numero, raggio, separazione = 0) {
  const punti = [];
  for (let i = 0; punti.length < numero && i < numero * 80; i++) {
    const p = { x: (rnd() - 0.5) * LATO, z: (rnd() - 0.5) * LATO };
    if (primoContatto(percorso, p, RAGGIO - raggio) === Infinity) continue;
    if (separazione && punti.some(q => Math.hypot(p.x - q.x, p.z - q.z) < separazione)) continue;
    punti.push(p);
  }
  return punti;
}

function creaBriciole(ctx, rnd, percorso, cumuli, intenso) {
  const punti = distribuisci(percorso, rnd, intenso ? 100 : 70, 0.065, 0.14);
  for (const centro of cumuli) {
    for (let i = 0; i < (intenso ? 4 : 2); i++) punti.push(puntoVicino(centro, 0.17, rnd));
  }
  // Ordine inverso di raccolta: durante la pulizia cambia solo il numero
  // di istanze visibili. Tornando indietro si ripristinano tutte insieme.
  for (const p of punti) p.contatto = primoContatto(percorso, p);
  punti.sort((a, b) => b.contatto - a.contatto);
  const briciole = new THREE.InstancedMesh(granello, opaco, punti.length);
  const forma = new THREE.Object3D();
  punti.forEach((p, i) => {
    const r = 0.012 + rnd() ** 2 * 0.035;
    forma.position.set(p.x, 0.014 + r * 0.55, p.z);
    forma.scale.set(r * 1.28, r * 0.62, r);
    forma.rotation.y = rnd() * Math.PI;
    forma.updateMatrix();
    briciole.setMatrixAt(i, forma.matrix);
    briciole.setColorAt(i, colori[i % colori.length]);
    ellisse(ctx, p, r * 1.25, 'rgba(42, 27, 10, .4)', 0.9);
  });
  briciole.userData.contatti = punti.map(p => p.contatto);
  briciole.receiveShadow = true;
  return briciole;
}

function ellisse(ctx, punto, r, tinta, schiacciamento = 1, angolo = 0) {
  ctx.fillStyle = tinta;
  ctx.beginPath();
  ctx.ellipse(punto.x, punto.z, r, r * schiacciamento, angolo, 0, Math.PI * 2);
  ctx.fill();
}

// Aloni irregolari con bordo più scuro e piccoli schizzi separati.
function macchia(ctx, centro, rnd) {
  const r = 0.16 + rnd() * 0.11;
  ctx.beginPath();
  for (let i = 0; i < 48; i++) {
    const a = i * 2 * Math.PI / 48;
    const d = r * (0.89 + 0.1 * Math.sin(5 * a) + rnd() * 0.14);
    ctx.lineTo(centro.x + Math.cos(a) * d, centro.z + Math.sin(a) * d * 0.8);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(86, 45, 17, .46)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(73, 35, 10, .45)';
  ctx.lineWidth = 0.015;
  ctx.stroke();
  for (let i = 0; i < 20; i++) {
    ellisse(ctx, puntoVicino(centro, 0.3, rnd), 0.006 + rnd() ** 2 * 0.04, ctx.strokeStyle);
  }
}

function foglia(ctx, centro, rnd) {
  ctx.save();
  ctx.translate(centro.x, centro.z);
  ctx.rotate(rnd() * Math.PI * 2);
  const lunghezza = 0.075 + rnd() * 0.05;
  const colori = rnd() < 0.5 ? ['#845221', '#b57934'] : ['#5b5328', '#877537'];
  for (const lato of [-1, 1]) {
    ctx.fillStyle = colori[lato < 0 ? 0 : 1];
    ctx.beginPath();
    ctx.moveTo(-lunghezza, 0);
    ctx.quadraticCurveTo(0, lato * lunghezza * 0.82, lunghezza, 0);
    ctx.fill();
  }
  ctx.fillStyle = '#584221';
  ctx.fillRect(-lunghezza * 1.3, -0.004, lunghezza * 1.9, 0.008);
  ctx.restore();
}

function scalaPavimento(ctx) {
  const { width, height } = ctx.canvas;
  ctx.translate(width / 2, height / 2);
  ctx.scale(width / LATO, height / LATO);
}

function creaStrato(rnd, percorso, intenso, residuo) {
  const strato = new THREE.Group();
  const tela = document.createElement('canvas');
  tela.width = tela.height = 512;
  const ctx = tela.getContext('2d');
  scalaPavimento(ctx);

  // La prima passata in una stanza V raccoglie i detriti. Per la seconda
  // rimangono aloni e polvere fine, senza briciole ferme sotto la spazzola.
  if (residuo) {
    for (const p of distribuisci(percorso, rnd, 5, 0.345, 1.1)) macchia(ctx, p, rnd);
  }
  const cumuli = distribuisci(percorso, rnd, intenso ? 24 : 18, 0.28, 0.56);
  for (const centro of cumuli) {
    const r = 0.15 + rnd() * 0.12;
    const gradiente = ctx.createRadialGradient(centro.x, centro.z, 0, centro.x, centro.z, r);
    gradiente.addColorStop(0, 'rgba(74, 58, 38, .32)');
    gradiente.addColorStop(1, 'rgba(74, 58, 38, 0)');
    ellisse(ctx, centro, r, gradiente);
    for (let i = 0; i < 32; i++) {
      const punto = puntoVicino(centro, r - 0.02, rnd);
      ellisse(ctx, punto, 0.005 + rnd() ** 3 * 0.024, 'rgba(50, 37, 21, .76)', 0.7, rnd() * Math.PI);
    }
  }
  for (const p of distribuisci(percorso, rnd, intenso ? 450 : 320, 0.025)) {
    ellisse(ctx, p, 0.005 + rnd() ** 2 * 0.018, 'rgba(69, 49, 26, .72)', 0.65, rnd() * Math.PI);
  }

  let briciole = null;
  if (!residuo) {
    for (const p of distribuisci(percorso, rnd, intenso ? 9 : 4, 0.17, 0.68)) foglia(ctx, p, rnd);
    briciole = creaBriciole(ctx, rnd, percorso, cumuli, intenso);
    strato.add(briciole);
  }
  const trama = new THREE.CanvasTexture(tela);
  trama.colorSpace = THREE.SRGBColorSpace;
  const velo = new THREE.Mesh(piano, new THREE.MeshStandardMaterial({
    map: trama, transparent: true, depthWrite: false, roughness: 0.95,
  }));
  velo.position.y = intenso ? 0.016 : 0.015;
  velo.receiveShadow = true;
  strato.add(velo);
  strato.userData = { briciole, trama, tela, percorso };
  return strato;
}

export function creaSporco(livello, rnd, ingombri) {
  const gruppo = new THREE.Group();
  const trasversale = rnd() < 0.5;
  if (livello >= 1) {
    gruppo.add(creaStrato(rnd, creaPercorso(LATO, ingombri, trasversale), false, livello === 2));
  }
  if (livello === 2) {
    gruppo.add(creaStrato(rnd, creaPercorso(LATO, ingombri, !trasversale), true, false));
  }
  return gruppo;
}

export function mostraSporco(gruppo, livello) {
  gruppo.children.forEach((strato, i) => {
    strato.visible = i < livello;
    const { briciole, trama, tela } = strato.userData;
    if (strato.visible && trama.image !== tela) {
      trama.image = tela;
      trama.needsUpdate = true;
      if (briciole) briciole.count = briciole.userData.contatti.length;
    }
  });
}

export function preparaPulizia(gruppo, livello, angolo) {
  const strato = gruppo.children[livello - 1];
  const { percorso } = strato.userData;
  return {
    ...programmaMovimento(percorso, angolo),
    strato, centro: gruppo.getWorldPosition(new THREE.Vector3()), precedente: null,
  };
}

// La copia conserva le zone già pulite. Attraversiamo tutte le svolte
// fra i due fotogrammi, anche alla massima velocità della simulazione.
function aspira(strato, da, a) {
  const { briciole, trama, tela, percorso } = strato.userData;
  if (trama.image === tela) {
    trama.image = tela.cloneNode();
    const ctx = trama.image.getContext('2d');
    ctx.drawImage(tela, 0, 0);
    scalaPavimento(ctx);
    ctx.globalCompositeOperation = 'destination-out';
    ctx.lineWidth = 2 * RAGGIO;
    ctx.lineCap = ctx.lineJoin = 'round';
  }
  const ctx = trama.image.getContext('2d');
  ctx.beginPath();
  if (a.s === 0) {
    ctx.arc(a.x, a.z, RAGGIO, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.moveTo(da.x, da.z);
    for (const p of percorso) {
      if (p.s > da.s && p.s < a.s) ctx.lineTo(p.x, p.z);
    }
    ctx.lineTo(a.x, a.z);
    ctx.stroke();
  }
  trama.needsUpdate = true;
  if (briciole) {
    const { contatti } = briciole.userData;
    while (briciole.count && contatti[briciole.count - 1] <= a.s) briciole.count--;
  }
}

export function animaPulizia(pulizia, t, robot) {
  const { fasi, strato, centro, precedente } = pulizia;
  const p = posizioneRobot(fasi, t);
  robot.position.set(centro.x + p.x, 0.015, centro.z + p.z);
  robot.rotation.y = p.angolo;
  if (!precedente || p.s > precedente.s) aspira(strato, precedente ?? strato.userData.percorso[0], p);
  pulizia.precedente = p;
}
