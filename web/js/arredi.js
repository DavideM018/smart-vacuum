import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

// Superfici condivise fra tutte le stanze. I colori sono sui vertici, così
// anche i pezzi di colori diversi si disegnano insieme in un'unica passata.
function trama(legno) {
  const tela = document.createElement('canvas');
  tela.width = tela.height = 256;
  const ctx = tela.getContext('2d');
  const pixel = ctx.createImageData(256, 256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const i = (256 * y + x) * 4;
      const vena = y + 3 * Math.sin(x * 0.0245 + Math.sin(y * 0.049));
      const grana = Math.sin(x * 127.1 + y * 311.7) * 43758.54;
      const rumore = grana - Math.floor(grana);
      const filo = ((x + 2 * Math.floor(y / 2)) % 4) < 2;
      const tono = legno
        ? 221 + 11 * Math.sin(vena * 0.49) + 8 * Math.cos(vena * 2.45) + 14 * rumore
        : 169 + 48 * rumore + (filo ? 32 : 0);
      pixel.data.set([tono, tono, tono, 255], i);
    }
  }
  ctx.putImageData(pixel, 0, 0);
  const mappa = new THREE.CanvasTexture(tela);
  mappa.wrapS = mappa.wrapT = THREE.RepeatWrapping;
  mappa.anisotropy = 4;
  return mappa;
}

function superficie(roughness, opzioni = {}) {
  return new THREE.MeshStandardMaterial({ vertexColors: true, roughness, ...opzioni });
}

const opaco = superficie(0.7);
const legno = superficie(0.52, { map: trama(true) });
const tela = trama(false);
const lino = superficie(0.98, { map: tela, bumpMap: tela, bumpScale: 0.002 });
const smalto = superficie(0.24, { metalness: 0.18 });
const rovere = [0xd3a677, legno], noce = [0x815439, legno], teak = [0xb37a4d, legno];
const ottone = [0xd6aa65, smalto], acciaio = [0xbcc5c6, smalto], ceramica = [0xfffcf4, smalto];
const gesso = 0xf3ebdf, grafite = 0x303435, nero = 0x191d21;
const avorio = [0xf8f2e7, lino], sabbia = [0xd9c4a4, lino], cotto = [0xc96948, lino];
const salvia = [0x829780, lino], petrolio = [0x396262, lino], ocra = [0xe3aa54, lino];

function materialeOmbra() {
  const tela = document.createElement('canvas');
  tela.width = tela.height = 128;
  const ctx = tela.getContext('2d');
  const sfumatura = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  sfumatura.addColorStop(0, 'rgba(0,0,0,.49)');
  sfumatura.addColorStop(0.64, 'rgba(0,0,0,.28)');
  sfumatura.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = sfumatura;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.MeshBasicMaterial({
    map: new THREE.CanvasTexture(tela), transparent: true, depthWrite: false,
  });
}

const ombra = materialeOmbra();

function gruppo(padre, x = 0, y = 0, z = 0, angolo = 0) {
  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = angolo;
  padre.add(g);
  return g;
}

function pezzo(g, geometria, tinta, x, y, z, angolo = 0) {
  const [colore, materiale] = Array.isArray(tinta) ? tinta : [tinta, opaco];
  const mesh = new THREE.Mesh(geometria, materiale);
  mesh.userData.colore = colore;
  mesh.position.set(x, y, z);
  mesh.rotation.y = angolo;
  g.add(mesh);
  return mesh;
}

function contatto(g, x, z, larghezza, profondita, y = 0.002) {
  const piano = new THREE.PlaneGeometry(larghezza * 1.52, profondita * 1.52);
  piano.rotateX(-Math.PI / 2);
  pezzo(g, piano, [0xffffff, ombra], x, y, z);
}

// La quota è quella della base, tranne per gli ellissoidi (centro).
function blocco(g, tinta, x, y, z, l, h, p, r = 0, angolo = 0) {
  const forma = r ? new RoundedBoxGeometry(l, h, p, 1, r) : new THREE.BoxGeometry(l, h, p);
  return pezzo(g, forma, tinta, x, y + h / 2, z, angolo);
}

// Distribuisce i vertici su tutta la superficie del tessuto, con una
// densità maggiore vicino agli orli dove cambiano le curvature.
function imbottito(g, tinta, x, y, z, l, h, p, r) {
  const verticale = p < h;
  const spessore = verticale ? p : h;
  const profondita = verticale ? h : p;
  const cuscino = l < 1;
  const forma = new THREE.BoxGeometry(1, 1, 1, cuscino ? 18 : 40, 6, cuscino ? 16 : 24);
  const pos = forma.attributes.position;
  const punto = new THREE.Vector3();
  const bordo = new THREE.Vector3();
  const limite = new THREE.Vector3(l / 2 - r, spessore / 2 - r, profondita / 2 - r);
  const minimo = limite.clone().negate();
  for (let i = 0; i < pos.count; i++) {
    const u = Math.sin(Math.PI * pos.getX(i));
    const v = Math.sin(Math.PI * pos.getZ(i));
    const lato = pos.getY(i) * 2;
    punto.set(u * l / 2, lato * spessore / 2, v * profondita / 2);
    bordo.copy(punto).clamp(minimo, limite);
    punto.sub(bordo).setLength(r).add(bordo);

    const centro = (1 - u * u) * (1 - v * v);
    const piega = Math.sin(14 * u + 2 * Math.sin(5 * v)) + 0.6 * Math.cos(12 * v - 4 * u);
    if (cuscino) {
      punto.y *= 0.62 + 0.55 * centro;
      punto.x *= 1 - 0.08 * (1 - v * v);
      punto.z *= 1 - 0.09 * (1 - u * u);
    }
    punto.y += spessore * (cuscino ? 0.04 : 0.055) * (1 - centro) * piega;
    punto.x += 0.006 * u * Math.sin(8 * v + 1.8 * lato);
    pos.setXYZ(i, punto.x, punto.y, punto.z);
  }
  forma.computeVertexNormals();
  if (verticale) forma.rotateX(Math.PI / 2);
  return pezzo(g, forma, tinta, x, y + h / 2, z);
}

function tondo(g, tinta, x, y, z, r, h, base = r) {
  return pezzo(g, new THREE.CylinderGeometry(r, base, h, 24), tinta, x, y + h / 2, z);
}

function ovale(g, tinta, x, y, z, rx, ry, rz) {
  const forma = new THREE.SphereGeometry(1, 16, 10).scale(rx, ry, rz);
  return pezzo(g, forma, tinta, x, y, z);
}

function asta(g, tinta, da, a, r) {
  const inizio = new THREE.Vector3(...da);
  const delta = new THREE.Vector3(...a).sub(inizio);
  const centro = inizio.addScaledVector(delta, 0.5);
  const forma = new THREE.CylinderGeometry(r, r, delta.length(), 8);
  const oggetto = pezzo(g, forma, tinta, centro.x, centro.y, centro.z);
  oggetto.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.normalize());
}

function accorpa(modello) {
  modello.updateMatrixWorld(true);
  const superfici = new Map();
  const ingombri = [];
  modello.traverse((parte) => {
    if (!parte.isMesh) return;
    const { material, geometry } = parte;
    const forma = geometry.index ? geometry.toNonIndexed() : geometry;
    forma.applyMatrix4(parte.matrixWorld);
    if (material !== ombra) {
      // Prima di unire i pezzi conserviamo gli ostacoli all'altezza del robot.
      // Così può salire sui tappeti e passare fra le gambe di un tavolo.
      forma.computeBoundingBox();
      const box = forma.boundingBox;
      if (box.max.y > 0.02 && box.min.y < 0.25) ingombri.push(box);
      const pos = forma.attributes.position;
      const tinta = new THREE.Color(parte.userData.colore);
      const colori = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) {
        const luce = 1 - 0.28 * Math.exp(-pos.getY(i) * 6);
        colori[3 * i] = tinta.r * luce;
        colori[3 * i + 1] = tinta.g * luce;
        colori[3 * i + 2] = tinta.b * luce;
      }
      forma.setAttribute('color', new THREE.BufferAttribute(colori, 3));
    }
    if (!superfici.has(material)) superfici.set(material, []);
    superfici.get(material).push(forma);
  });
  const risultato = new THREE.Group();
  for (const [materiale, parti] of superfici) {
    const mesh = new THREE.Mesh(mergeGeometries(parti), materiale);
    mesh.castShadow = mesh.receiveShadow = materiale !== ombra;
    risultato.add(mesh);
  }
  return { modello: risultato, ingombri };
}

// Foglia piegata lungo la nervatura e ricurva in punta. Ogni piano ha
// due facce per restare visibile anche ruotando la telecamera sotto la chioma.
function foglia(lunghezza, larghezza, salita) {
  const punti = [], uv = [], indici = [];
  for (let i = 0; i <= 10; i++) {
    const t = i / 10;
    const apertura = larghezza * Math.sin(Math.PI * t) ** 0.7 * (1.2 - 0.4 * t);
    const quota = salita * t - 0.24 * t ** 3;
    for (let j = -1; j <= 1; j++) {
      punti.push(t * lunghezza, quota + Math.abs(j) * apertura * (0.34 + 0.12 * Math.sin(i * 2.5)) + j * apertura * 0.38 * t,
        j * apertura + 0.04 * Math.sin(t * Math.PI));
      uv.push((j + 1) / 2, t);
    }
    if (i === 0) continue;
    for (let j = 0; j < 2; j++) {
      const k = (i - 1) * 3 + j;
      indici.push(k, k + 1, k + 3, k + 1, k + 4, k + 3);
    }
  }
  const forma = new THREE.BufferGeometry();
  forma.setAttribute('position', new THREE.Float32BufferAttribute(punti, 3));
  forma.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  forma.setIndex(indici);
  forma.computeVertexNormals();
  return forma;
}

function nervature() {
  const foglia = document.createElement('canvas');
  foglia.width = 128;
  foglia.height = 256;
  const ctx = foglia.getContext('2d');
  const tono = ctx.createLinearGradient(0, 0, 0, 256);
  tono.addColorStop(0, '#f2f5da');
  tono.addColorStop(1, '#5e7660');
  ctx.fillStyle = tono;
  ctx.fillRect(0, 0, 128, 256);
  ctx.strokeStyle = '#e9ffb837';
  for (let i = 5; i < 256; i += 9) {
    ctx.beginPath();
    ctx.moveTo(0, i - 21);
    ctx.quadraticCurveTo(48, i - 7, 64, i);
    ctx.quadraticCurveTo(80, i - 7, 128, i - 21);
    ctx.stroke();
  }
  ctx.fillStyle = '#eaffb755';
  ctx.fillRect(63, 0, 2, 256);
  return new THREE.CanvasTexture(foglia);
}

const fogliame = superficie(0.53, { side: THREE.DoubleSide, map: nervature() });
function pianta(g, x, y, z, scala = 1, vaso = gesso) {
  const v = gruppo(g, x, y, z);
  v.scale.setScalar(scala);
  tondo(v, vaso, 0, 0, 0, 0.225, 0.4, 0.17);
  tondo(v, vaso, 0, 0.365, 0, 0.236, 0.055);
  tondo(v, 0x443329, 0, 0.415, 0, 0.207, 0.008);
  contatto(v, 0, 0, 0.49, 0.49);
  const verdi = [0x385d35, 0x507942, 0x6d924b, 0x3e734f, 0x85a854];
  for (let i = 0; i < 17; i++) {
    const t = i / 17;
    const ramo = gruppo(v, 0, 0.42, 0, i * 2.4);
    const altezza = 0.12 + t * 0.7;
    const r = 0.18 - t * 0.14;
    asta(ramo, 0x506f39, [0, 0, 0], [r, altezza, 0], 0.009);
    const forma = foglia(0.35 - t * 0.15, 0.093 + 0.026 * Math.sin(i), 0.15 + 0.38 * t);
    pezzo(ramo, forma, [verdi[i % verdi.length], fogliame], r, altezza, 0);
  }
}

function libri(g, x, y, z) {
  const colori = [petrolio, gesso, cotto];
  colori.forEach((tinta, i) => {
    const libro = gruppo(g, x, y + i * 0.04, z, i * 0.19 - 0.18);
    blocco(libro, tinta, 0, 0, 0, 0.26, 0.04, 0.19);
    blocco(libro, 0xeee3d2, 0, 0.006, 0.008, 0.253, 0.028, 0.178);
  });
}

function tappeto(g, x, z, l, p, tinta) {
  const t = gruppo(g, x, 0.003, z);
  blocco(t, tinta, 0, 0, 0, l, 0.009, p);
  for (const segno of [-1, 1]) {
    for (const distanza of [0.07, 0.105, 0.18]) {
      blocco(t, avorio, 0, 0.009, segno * (p / 2 - distanza), l, 0.001, 0.014);
    }
    for (let i = 0; i < 28; i++) {
      blocco(t, avorio, (i / 28 - 0.48) * l, 0, segno * (p / 2 + 0.024), 0.02, 0.006, 0.05);
    }
  }
}

function lampada(g, x, y, z, h) {
  tondo(g, ottone, x, y, z, 0.12, 0.023);
  tondo(g, ottone, x, y, z, 0.016, h - 0.09);
  tondo(g, [0xffe6bb, lino], x, y + h - 0.23, z, 0.13, 0.23, 0.19);
  tondo(g, ottone, x, y + h, z, 0.028, 0.017);
}

function seduta(g, x, z, angolo, l, tinta, accento) {
  const s = gruppo(g, x, 0, z, angolo);
  contatto(s, 0, 0, l, 0.88);
  for (const segno of [-1, 1]) {
    for (const dz of [-0.32, 0.32]) {
      tondo(s, noce, segno * (l / 2 - 0.12), 0, dz, 0.045, 0.17, 0.03);
    }
    blocco(s, tinta, segno * (l / 2 - 0.075), 0.14, 0, 0.15, 0.5, 0.88, 0.064);
  }
  blocco(s, tinta, 0, 0.13, 0, l, 0.2, 0.87, 0.055);
  blocco(s, tinta, 0, 0.28, -0.37, l, 0.53, 0.16, 0.075);
  const n = l > 1 ? 2 : 1;
  const w = (l - 0.3) / n;
  for (let i = 0; i < n; i++) {
    const cx = (i - (n - 1) / 2) * w;
    blocco(s, tinta, cx, 0.316, 0.07, w - 0.009, 0.16, 0.74, 0.07);
    blocco(s, tinta, cx, 0.44, -0.236, w - 0.009, 0.45, 0.206, 0.095).rotation.x = -0.16;
    const cuscino = imbottito(s, i ? avorio : accento, cx + (i ? 1 : -1) * w * 0.18,
      0.46, -0.052, 0.344, 0.34, 0.155, 0.074);
    cuscino.rotation.set(-0.3, i ? -0.16 : 0.16, i ? -0.19 : 0.18);
  }
}

function tavolino(g, x, z, r, y, tinta) {
  contatto(g, x, z, r * 2, r * 2);
  for (let i = 0; i < 3; i++) {
    const dx = Math.cos(2.094 * i) * r;
    const dz = Math.sin(2.094 * i) * r;
    asta(g, noce, [x + 0.85 * dx, 0, z + 0.85 * dz], [x + dx / 2, y - 0.04, z + dz / 2], 0.028);
  }
  tondo(g, tinta, x, y - 0.05, z, r, 0.05, r * 0.97);
}

function soggiorno(g, variante) {
  tappeto(g, -1.42, -1.46, 1.84, 1.75, variante ? petrolio : sabbia);
  seduta(g, -1.46, -1.92, 0, 1.78, variante ? sabbia : petrolio, cotto);
  tavolino(g, -1.35, -0.99, 0.39, 0.41, rovere);
  libri(g, -1.44, 0.41, -0.98);
  tondo(g, ceramica, -1.15, 0.41, -1.07, 0.065, 0.085, 0.049);
  tondo(g, 0x50332b, -1.15, 0.495, -1.07, 0.053, 0.002);
  pianta(g, 1.808, 0, -1.796, 1.04, 0xb36444);
  seduta(g, -1.67, 1.451, 2.55, 0.9, variante ? salvia : cotto, avorio);
  lampada(g, -2.16, 0, 2.105, 1.42);
  tavolino(g, -0.87, 1.74, 0.233, 0.49, noce);
  // Mobile TV a listelli e schermo su due supporti.
  contatto(g, 1.46, 2.09, 1.7, 0.49);
  blocco(g, noce, 1.46, 0.09, 2.09, 1.68, 0.39, 0.48, 0.024);
  for (let i = 0; i < 30; i++) blocco(g, teak, 0.677 + i * 0.054, 0.116, 1.844, 0.033, 0.32, 0.023);
  for (const dx of [-0.55, 0.55]) {
    blocco(g, grafite, 1.46 + dx, 0, 2.09, 0.045, 0.53, 0.275);
  }
  blocco(g, nero, 1.46, 0.53, 2.16, 1.31, 0.75, 0.053, 0.02);
  blocco(g, [0x192832, smalto], 1.46, 0.548, 2.132, 1.277, 0.716, 0.007);
}

function sedia(g, x, z, angolo, tessuto) {
  const s = gruppo(g, x, 0, z, angolo);
  contatto(s, 0, 0, 0.47, 0.45);
  for (const dx of [-0.16, 0.16]) {
    for (const dz of [-0.16, 0.16]) {
      asta(s, teak, [dx * 1.16, 0, dz * 1.16], [dx, 0.432, dz], 0.022);
    }
    asta(s, teak, [dx, 0.4, -0.16], [dx, 0.82, -0.22], 0.019);
  }
  blocco(s, tessuto, 0, 0.405, 0, 0.45, 0.073, 0.45, 0.034);
  blocco(s, teak, 0, 0.688, -0.221, 0.46, 0.169, 0.064, 0.028).rotation.x = -0.14;
}

function rubinetto(g, x, y, z) {
  tondo(g, ottone, x, y, z, 0.024, 0.29);
  asta(g, ottone, [x, y + 0.28, z], [x, y + 0.28, z + 0.173], 0.02);
  tondo(g, ottone, x, y + 0.224, z + 0.173, 0.019, 0.074);
}

function cucina(g, variante) {
  const anta = variante ? 0x52736b : 0xe9e3d5;
  for (const [angolo, lunghezza] of [[0, 1.8], [Math.PI / 2, 1.136]]) {
    const fila = gruppo(g, 0, 0, 0, angolo);
    const x = angolo ? 1.128 : -1.46;
    contatto(fila, x, -2.046, lunghezza, 0.659);
    blocco(fila, noce, x, 0, -2.046, lunghezza - 0.08, 0.12, 0.53);
    blocco(fila, grafite, x, 0.12, -2.046, lunghezza, 0.733, 0.601);
    const n = Math.round(lunghezza / 0.6);
    for (let i = 0; i < n; i++) {
      const cx = x + (i - (n - 1) / 2) * lunghezza / n;
      blocco(fila, anta, cx, 0.123, -1.735, lunghezza / n - 0.012, 0.726, 0.036);
      blocco(fila, ottone, cx, 0.78, -1.704, 0.26, 0.014, 0.03);
    }
    blocco(fila, variante ? gesso : rovere, x, 0.853, -2.03, lunghezza, 0.048, 0.668, 0.011);
  }
  blocco(g, acciaio, -1.103, 0.901, -2.015, 0.681, 0.016, 0.464, 0.007);
  blocco(g, [0x586365, smalto], -1.103, 0.917, -2.015, 0.611, 0.004, 0.398);
  tondo(g, acciaio, -1.18, 0.921, -2.049, 0.045, 0.002);
  rubinetto(g, -1.103, 0.9, -2.288);
  blocco(g, [0x1d2123, smalto], -2.04, 0.901, -1.092, 0.542, 0.017, 0.693);
  for (const dx of [-0.123, 0.123]) {
    for (const dz of [-0.16, 0.16]) {
      tondo(g, 0x9aa3a3, -2.04 + dx, 0.918, -1.092 + dz, 0.107, 0.004);
      tondo(g, 0x282e31, -2.04 + dx, 0.922, -1.092 + dz, 0.1, 0.003);
    }
  }
  pianta(g, -2.074, 0.901, -2.071, 0.38, 0xbe6849);
  blocco(g, teak, -1.663, 0.902, -1.963, 0.27, 0.034, 0.36, 0.015, 0.2);
  // Frigorifero con scomparto freezer e maniglie verticali.
  contatto(g, 1.934, -1.962, 0.82, 0.75);
  blocco(g, grafite, 1.934, 0, -1.962, 0.75, 1.64, 0.664, 0.035);
  for (const [y, h] of [[0.065, 0.46], [0.544, 1.09]]) {
    blocco(g, acciaio, 1.934, y, -1.605, 0.743, h, 0.095, 0.032);
    blocco(g, grafite, 1.674, y + 0.069, -1.536, 0.026, h - 0.14, 0.053);
  }
  const tavolo = gruppo(g, 1.474, 0, 1.474, Math.PI / 4);
  tavolino(tavolo, 0, 0, 0.568, 0.765, rovere);
  for (let i = 0; i < 4; i++) {
    const posto = gruppo(tavolo, 0, 0, 0, i * Math.PI / 2);
    sedia(posto, 0, -0.718, 0, variante ? avorio : salvia);
    tondo(posto, ceramica, 0, 0.766, -0.37, 0.134, 0.018, 0.099);
    tondo(posto, 0xe7ded2, 0, 0.784, -0.37, 0.097, 0.002);
    blocco(posto, acciaio, 0.168, 0.766, -0.354, 0.017, 0.011, 0.185);
  }
  tondo(tavolo, ceramica, 0, 0.766, 0, 0.197, 0.083, 0.118);
  for (let i = 0; i < 6; i++) {
    ovale(tavolo, i % 2 ? 0xc14a31 : 0xeba12a, 0.106 * Math.sin(i * 1.047), 0.85,
      0.106 * Math.cos(i * 1.047), 0.054, 0.059, 0.054);
  }
  pianta(g, -1.793, 0, 1.799, 1.045);
}

function camera(g, variante) {
  const coperta = variante ? salvia : cotto;
  const letto = gruppo(g, 1.45, 0, -1.433);
  contatto(letto, 0, 0, 1.74, 1.79);
  blocco(letto, noce, 0, 0, 0, 1.4, 0.22, 1.515);
  blocco(letto, rovere, 0, 0.14, 0, 1.65, 0.198, 1.784, 0.048);
  blocco(letto, sabbia, 0, 0.14, -0.849, 1.762, 0.869, 0.131, 0.062);
  blocco(letto, avorio, 0, 0.33, 0.043, 1.592, 0.193, 1.654, 0.083);
  imbottito(letto, avorio, 0, 0.343, 0.279, 1.692, 0.273, 1.245, 0.125);
  imbottito(letto, coperta, 0, 0.467, -0.245, 1.69, 0.176, 0.225, 0.079);
  imbottito(letto, coperta, 0, 0.412, 0.575, 1.723, 0.261, 0.431, 0.056).rotation.y = 0.041;
  for (const dx of [-0.401, 0.401]) {
    const guanciale = imbottito(letto, avorio, dx, 0.521, -0.59, 0.74, 0.203, 0.397, 0.1);
    guanciale.rotation.set(0.255, dx * 0.132, 0);
    const cuscino = imbottito(letto, variante ? ocra : petrolio, dx * 0.77, 0.623, -0.41,
      0.488, 0.135, 0.276, 0.062);
    cuscino.rotation.set(0.439, dx * 0.17, 0);
  }
  // Comò con cassetti, libri e lampada.
  contatto(g, -1.511, -2.08, 1.58, 0.483);
  blocco(g, noce, -1.511, 0.097, -2.08, 1.58, 0.724, 0.483, 0.022);
  for (const dx of [-0.6, 0.6]) blocco(g, noce, -1.511 + dx, 0, -2.08, 0.054, 0.115, 0.382);
  for (let i = 0; i < 3; i++) {
    const y = 0.123 + i * 0.226;
    blocco(g, rovere, -1.511, y, -1.829, 1.534, 0.216, 0.047);
    blocco(g, ottone, -1.511, y + 0.104, -1.793, 0.256, 0.017, 0.036);
  }
  lampada(g, -2.019, 0.821, -2.084, 0.532);
  libri(g, -1.151, 0.821, -2.027);
  tappeto(g, -1.46, 1.46, 1.725, 1.546, variante ? sabbia : salvia);
  seduta(g, -1.693, 1.642, 2.48, 0.92, avorio, coperta);
  tavolino(g, -0.864, 1.19, 0.242, 0.504, teak);
  pianta(g, 1.781, 0, 1.784, 1.04, variante ? 0xb86c50 : gesso);
}

function bacino(g, x, y, z, l, h, p) {
  const profilo = [
    [0, 0], [0.71, 0], [0.77, 0.04], [0.9, 0.42], [1, 0.935], [0.99, 1],
    [0.907, 1], [0.892, 0.974], [0.796, 0.49], [0.686, 0.26], [0.571, 0.19], [0, 0.19],
  ].map(([r, quota]) => new THREE.Vector2(r, quota));
  const forma = new THREE.LatheGeometry(profilo, 40).scale(l / 2, h, p / 2);
  pezzo(g, forma, ceramica, x, y, z);
  tondo(g, acciaio, x, y + h * 0.19, z, 0.036, 0.005);
}

function bagno(g, variante) {
  contatto(g, -1.44, -1.774, 1.74, 0.88);
  bacino(g, -1.44, 0, -1.774, 1.761, 0.59, 0.904);
  tondo(g, [0x93c6c8, smalto], -1.44, 0.402, -1.774, 0.744, 0.008).scale.z = 0.513;
  tondo(g, ottone, -1.56, 0, -2.302, 0.024, 0.59);
  rubinetto(g, -1.56, 0.59, -2.302);
  tappeto(g, -1.439, -0.934, 1.237, 0.611, variante ? petrolio : sabbia);
  // Mobile sospeso, lavabo da appoggio e specchio tondo.
  contatto(g, 1.508, -2.052, 1.468, 0.586);
  blocco(g, teak, 1.508, 0.239, -2.052, 1.468, 0.491, 0.586, 0.016);
  for (let i = 0; i < 29; i++) {
    blocco(g, rovere, 0.819 + i * 0.049, 0.256, -1.756, 0.033, 0.453, 0.024);
  }
  blocco(g, gesso, 1.508, 0.73, -2.052, 1.502, 0.047, 0.601, 0.012);
  bacino(g, 1.467, 0.777, -1.971, 0.652, 0.16, 0.415);
  rubinetto(g, 1.467, 0.777, -2.242);
  const specchio = gruppo(g, 1.467, 1.29, -2.33);
  specchio.rotation.x = Math.PI / 2;
  tondo(specchio, ottone, 0, 0, 0, 0.346, 0.037);
  tondo(specchio, [0xb4ccd1, smalto], 0, 0.037, 0, 0.323, 0.006);
  for (const dx of [-0.079, 0.079]) {
    tondo(g, variante ? salvia : avorio, 2.012 + dx, 0.777, -2.025, 0.071, 0.214);
  }
  // Sanitari e pianta nell'angolo opposto.
  contatto(g, 1.755, 1.935, 0.537, 0.747);
  blocco(g, ceramica, 1.755, 0.022, 2.202, 0.477, 0.781, 0.263, 0.044);
  tondo(g, acciaio, 1.755, 0.803, 2.202, 0.05, 0.007);
  tondo(g, ceramica, 1.755, 0, 1.84, 0.194, 0.366, 0.124).scale.z = 1.38;
  ovale(g, ceramica, 1.755, 0.346, 1.84, 0.218, 0.103, 0.296);
  ovale(g, gesso, 1.755, 0.43, 1.84, 0.218, 0.038, 0.296);
  pianta(g, -1.813, 0, 1.795, 1.01, 0x976842);
}

function scaffale(g, x, z, conLibri) {
  const s = gruppo(g, x, 0, z);
  contatto(s, 0, 0, 1.446, 0.407);
  blocco(s, noce, 0, 0.02, -0.176, 1.446, 1.186, 0.037);
  for (const dx of [-0.706, 0.706]) blocco(s, teak, dx, 0, 0, 0.037, 1.215, 0.389);
  const colori = [cotto, 0xddb777, petrolio, avorio, 0x984d36, 0x75889b, salvia];
  for (let i = 0; i < 4; i++) {
    const y = 0.044 + 0.375 * i;
    blocco(s, rovere, 0, y, 0, 1.387, 0.045, 0.378);
    if (i === 3) break;
    if (conLibri) {
      for (let k = 0; k < 15; k++) {
        const h = 0.221 + (k * 73 + 19 * i) % 93 / 1000;
        const cx = -0.631 + k * 0.086;
        blocco(s, colori[(k + 2 * i) % colori.length], cx, y + 0.045, 0.046, 0.079, h, 0.233);
        blocco(s, gesso, cx, y + 0.096, 0.164, 0.06, 0.013, 0.005);
      }
    } else {
      for (const dx of [-0.45, 0, 0.45]) blocco(s, sabbia, dx, y + 0.045, 0.017, 0.418, 0.266, 0.324);
    }
  }
}

function studio(g, variante) {
  const scrivania = gruppo(g, -1.467, 0, -1.895);
  contatto(scrivania, 0, 0, 1.716, 0.793);
  for (const dx of [-0.734, 0.734]) {
    for (const dz of [-0.29, 0.29]) blocco(scrivania, grafite, dx, 0, dz, 0.049, 0.743, 0.049);
    blocco(scrivania, grafite, dx, 0, 0, 0.049, 0.037, 0.61);
  }
  blocco(scrivania, rovere, 0, 0.724, 0, 1.717, 0.067, 0.802, 0.023);
  blocco(scrivania, grafite, 0, 0.791, -0.171, 0.321, 0.019, 0.223);
  blocco(scrivania, acciaio, 0, 0.81, -0.171, 0.096, 0.235, 0.041);
  blocco(scrivania, grafite, 0, 0.912, -0.135, 0.791, 0.462, 0.044, 0.015);
  blocco(scrivania, [0x2e4a5b, smalto], 0, 0.935, -0.111, 0.758, 0.419, 0.006);
  blocco(scrivania, grafite, 0, 0.791, 0.204, 0.47, 0.023, 0.158);
  for (let i = 0; i < 4; i++) blocco(scrivania, acciaio, 0, 0.815, 0.147 + 0.037 * i, 0.45, 0.006, 0.025);
  ovale(scrivania, gesso, 0.377, 0.804, 0.223, 0.044, 0.027, 0.071);
  libri(scrivania, -0.643, 0.791, 0.139);
  lampada(scrivania, 0.61, 0.791, -0.145, 0.449);
  sedia(g, -1.415, -1.144, Math.PI + 0.129, petrolio);
  const libreria = gruppo(g, 0, 0, 0, Math.PI / 2);
  scaffale(libreria, -1.487, -2.137, true);
  libri(libreria, -1.785, 1.214, -2.137);
  pianta(libreria, -1.071, 1.214, -2.137, 0.369, 0xab673e);
  seduta(g, 1.623, 1.635, 3.92, 0.918, variante ? petrolio : cotto, avorio);
  tavolino(g, 0.873, 1.022, 0.246, 0.538, noce);
  libri(g, 0.873, 0.538, 1.022);
  pianta(g, 1.75, 0, -1.794, 1.079, 0xbd674d);
}

function ingresso(g) {
  contatto(g, -1.467, -2.059, 1.604, 0.556);
  for (const dx of [-2.129, -0.804]) blocco(g, teak, dx, 0, -2.059, 0.074, 0.397, 0.473);
  blocco(g, rovere, -1.467, 0.101, -2.059, 1.276, 0.041, 0.427);
  blocco(g, rovere, -1.467, 0.387, -2.059, 1.604, 0.075, 0.55, 0.028);
  blocco(g, salvia, -1.66, 0.462, -2.059, 1.149, 0.104, 0.533, 0.049);
  libri(g, -0.876, 0.462, -2.059);
  tappeto(g, -1.463, -1.199, 1.536, 0.747, cotto);
  // Attaccapanni con piedistallo e pioli in legno.
  contatto(g, 1.584, -1.831, 0.645, 0.645);
  tondo(g, noce, 1.584, 0, -1.831, 0.266, 0.057);
  tondo(g, rovere, 1.584, 0.057, -1.831, 0.046, 1.548);
  for (let i = 0; i < 6; i++) {
    const piolo = gruppo(g, 1.584, 1.296 - i * 0.093, -1.831, i * 2.4);
    asta(piolo, teak, [0, 0, 0], [0.227, 0.21, 0], 0.027);
    ovale(piolo, ottone, 0.227, 0.21, 0, 0.04, 0.04, 0.04);
  }
  pianta(g, 1.749, 0, 1.731, 1.117, 0xb36242);
  tavolino(g, -1.752, 1.795, 0.47, 0.689, noce);
  pianta(g, -1.752, 0.689, 1.795, 0.62);
}

function ripostiglio(g) {
  scaffale(g, -1.45, -2.139, false);

  // Nelle stanze chiuse si può occupare anche il centro. Un trolley è
  // in piedi con la maniglia estratta, il più piccolo è appoggiato sul dorso.
  for (const [x, z, angolo, tinta, disteso] of [
    [-1.1, -0.75, 0.23, 0x346769, false], [-0.32, -0.28, -0.26, 0xb96846, true],
  ]) {
    const base = gruppo(g, x, 0, z, angolo);
    const borsa = gruppo(base);
    if (disteso) {
      contatto(base, 0, -0.356, 0.548, 0.747);
      borsa.scale.setScalar(0.84);
      borsa.rotation.x = -Math.PI / 2;
      borsa.position.y = 0.1512;
    } else {
      contatto(base, 0, 0, 0.685, 0.465);
    }
    blocco(borsa, [tinta, smalto], 0, 0.081, 0, 0.612, 0.795, 0.36, 0.068);
    blocco(borsa, grafite, 0, 0.079, 0, 0.617, 0.8, 0.025, 0.012);
    for (let i = -2; i <= 2; i++) {
      blocco(borsa, [tinta, smalto], i * 0.1, 0.171, 0.18, 0.044, 0.601, 0.022);
    }
    const presa = disteso ? 0.933 : 1.152;
    for (const segno of [-1, 1]) {
      blocco(borsa, acciaio, segno * 0.114, 0.871, -0.071, 0.027, presa - 0.871, 0.027);
      for (const dz of [-0.102, 0.102]) {
        const dx = segno * 0.224;
        asta(borsa, nero, [dx - 0.024, 0.043, dz], [dx + 0.024, 0.043, dz], 0.043);
      }
    }
    blocco(borsa, grafite, 0, presa, -0.071, 0.278, 0.045, 0.055, 0.02);
  }

  // Tappeto arrotolato, stretto da due cinghie, con anima di cartone.
  const rotolo = gruppo(g, 1.256, 0, -0.17, -0.194);
  contatto(rotolo, 0, 0, 1.896, 0.441);
  const asse = gruppo(rotolo, 0, 0.216, 0);
  asse.rotation.z = Math.PI / 2;
  tondo(asse, sabbia, 0, -0.924, 0, 0.211, 1.848);
  tondo(asse, noce, 0, -0.933, 0, 0.068, 1.866);
  tondo(asse, grafite, 0, -0.934, 0, 0.049, 1.868);
  for (const segno of [-1, 1]) {
    tondo(asse, petrolio, 0, segno * 0.55 - 0.042, 0, 0.216, 0.084);
    tondo(asse, cotto, 0, segno * 0.86 - 0.021, 0, 0.213, 0.042);
  }

  for (const [x, z, h, l, angolo] of [
    [-1.76, 1.675, 2, 0.842, 0.11], [-0.891, 1.903, 1, 0.599, -0.065],
    [1.71, -1.627, 2, 0.868, -0.097], [1.178, 1.23, 1, 0.921, 0.087],
    [2.002, 1.885, 2, 0.618, 0.01],
  ]) {
    const pila = gruppo(g, x, 0, z, angolo);
    contatto(pila, 0, 0, l, l * 0.877);
    for (let i = 0; i < h; i++) {
      const y = i * 0.56;
      blocco(pila, i ? 0xc49962 : 0xad8150, 0, y, 0, l, 0.558, l * 0.877, 0.012);
      blocco(pila, 0xccaa74, 0, y + 0.557, 0, 0.117, 0.003, l * 0.877);
      blocco(pila, gesso, l * 0.246, y + 0.559, 0.075, 0.164, 0.003, 0.112);
      blocco(pila, 0x615748, l * 0.246, y + 0.563, 0.055, 0.117, 0.002, 0.015);
    }
  }
}

const modelli = new Map();
const stanze = { ingresso, soggiorno, cucina, camera, bagno, studio, ripostiglio };

// Gli ingombri restano negli angoli. Una rotazione di 90° preserva sempre
// i passaggi nel mezzo delle quattro pareti e varia le stanze ripetute.
export function arreda(gruppo, tipo, rnd) {
  const variante = rnd() < 0.5 && tipo !== 'ingresso' && tipo !== 'ripostiglio';
  const chiave = tipo + Number(variante);
  if (!modelli.has(chiave)) {
    const modello = new THREE.Group();
    stanze[tipo](modello, variante);
    modelli.set(chiave, accorpa(modello));
  }
  const { modello, ingombri } = modelli.get(chiave);
  const arredi = modello.clone();
  arredi.rotation.y = Math.floor(rnd() * 4) * Math.PI / 2;
  gruppo.add(arredi);
  arredi.updateMatrix();
  return ingombri.map(box => box.clone().applyMatrix4(arredi.matrix));
}
