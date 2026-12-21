import * as THREE from 'three';

export const LATO = 5;
const META = LATO / 2;
const ALTEZZA = 1.15;
const SPESSORE = 0.16;
const PORTA = 1.2;

export function centroStanza(indice, n) {
  const origine = (n - 1) / 2;
  return new THREE.Vector3((indice % n - origine) * LATO, 0, (Math.floor(indice / n) - origine) * LATO);
}

// Scansioni CC0 di Poly Haven. Colore, normali in convenzione OpenGL e
// rugosità condividono le stesse coordinate in metri sul pavimento.
const loader = new THREE.TextureLoader();
function rivestimento(nome, rilievo) {
  function mappa(tipo) {
    const texture = loader.load(`./materiali/${nome}_${tipo}_1k.jpg`);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.anisotropy = 4;
    if (tipo === 'diff') texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  }
  return new THREE.MeshStandardMaterial({
    map: mappa('diff'), roughnessMap: mappa('rough'), normalMap: mappa('nor_gl'),
    normalScale: new THREE.Vector2(rilievo, rilievo), vertexColors: true,
  });
}

const rovere = rivestimento('wood_floor', 0.65);
const spina = rivestimento('herringbone_parquet', 0.72);
const gres = rivestimento('interior_tiles', 0.4);

// Tinte lineari: le camere hanno un rovere chiaro, lo studio un legno più scuro.
const finiture = {
  ingresso: [spina, 3.4, 1.25, 1.36, 1.5],
  soggiorno: [spina, 3.4, 1.1, 1.16, 1.2],
  camera: [rovere, 1.9, 1.5, 1.7, 1.95],
  studio: [rovere, 1.9, 1.04, 1.04, 1.08],
  bagno: [gres, 1.35, 0.58, 0.95, 1.26],
  cucina: [gres, 1.9, 1.09, 1.16, 1.23],
  ripostiglio: [gres, 2.4, 0.28, 0.32, 0.38],
};

function pavimento(tipo, indice, aperture) {
  const [materiale, metri, r, g, b] = finiture[tipo];
  const piano = new THREE.PlaneGeometry(LATO, LATO, 48, 48);
  const { position, uv } = piano.attributes;
  const colori = new Float32Array(position.count * 3);

  // Occlusione sfumata ai piedi dei muri, interrotta alla soglia delle porte.
  function ombra(distanza, laterale, aperto) {
    const varco = aperto ? Math.max(0, PORTA / 2 - Math.abs(laterale)) : 0;
    const d = Math.hypot(Math.max(0, distanza - SPESSORE / 2), varco);
    return 1 - 0.44 * Math.exp(-d * 14) - 0.24 * Math.exp(-d * 2.6);
  }
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i);
    const luce = ombra(META - y, x, aperture.nord) * ombra(META + y, x, aperture.sud)
      * ombra(META + x, y, aperture.ovest) * ombra(META - x, y, aperture.est);
    colori[i * 3] = r * luce;
    colori[i * 3 + 1] = g * luce;
    colori[i * 3 + 2] = b * luce;
    uv.setXY(i, x / metri + indice * 0.37, y / metri + indice * 0.21);
  }
  piano.setAttribute('color', new THREE.BufferAttribute(colori, 3));
  const mesh = new THREE.Mesh(piano, materiale);
  mesh.rotation.x = -Math.PI / 2;
  mesh.receiveShadow = true;
  return mesh;
}

const intonaco = new THREE.MeshStandardMaterial({ color: 0xede8de, roughness: 0.92, vertexColors: true });
const laccato = new THREE.MeshStandardMaterial({ color: 0xfffcf4, roughness: 0.42 });
const telaio = new THREE.MeshStandardMaterial({ color: 0x394244, roughness: 0.45, metalness: 0.4 });
const ottone = new THREE.MeshStandardMaterial({ color: 0xc59b63, roughness: 0.34, metalness: 0.72 });
const vetro = new THREE.MeshStandardMaterial({
  color: 0xafd9ed, roughness: 0.09, metalness: 0.26, opacity: 0.42, transparent: true, depthWrite: false,
});
const legno = new THREE.MeshStandardMaterial({ map: rovere.map, color: 0xe9c9ac, roughness: 0.48 });

// Ogni lato è costruito lungo l'asse X locale e poi orientato nella griglia.
// Anche su una casa grande tutti gli infissi dello stesso materiale usano un solo disegno.
function struttura(casa) {
  const elementi = new Map();
  const pezzo = new THREE.Object3D();
  function lato(x, z, verticale, tipo) {
    function sezione(mat, larghezza, altezza, spessore, u, base, v = 0) {
      pezzo.position.set(x + (verticale ? -v : u), base + altezza / 2, z + (verticale ? u : v));
      pezzo.scale.set(larghezza, altezza, spessore);
      pezzo.rotation.y = verticale ? -Math.PI / 2 : 0;
      pezzo.updateMatrix();
      if (!elementi.has(mat)) elementi.set(mat, []);
      elementi.get(mat).push(pezzo.matrix.clone());
    }

    function muro(centro, larghezza) {
      sezione(intonaco, larghezza, ALTEZZA, SPESSORE, centro, 0);
      sezione(laccato, larghezza, 0.11, SPESSORE + 0.046, centro, 0);
      sezione(laccato, larghezza, 0.025, SPESSORE + 0.012, centro, ALTEZZA);
    }

    const totale = LATO + (verticale ? -SPESSORE : SPESSORE);
    if (tipo === 'pieno') {
      muro(0, totale);
      return;
    }
    if (tipo === 'finestra') {
      const vano = 2.24;
      for (const segno of [-1, 1]) muro(segno * (totale + vano) / 4, (totale - vano) / 2);
      sezione(intonaco, vano, 0.42, SPESSORE, 0, 0);
      sezione(laccato, vano, 0.11, SPESSORE + 0.046, 0, 0);
      sezione(laccato, vano, 0.055, 0.26, 0, 0.42);
      sezione(vetro, vano - 0.1, 0.61, 0.012, 0, 0.52);
      for (const quota of [0.475, 1.13]) sezione(telaio, vano, 0.045, 0.09, 0, quota);
      for (const montante of [-1.095, -0.37, 0.37, 1.095]) {
        sezione(telaio, 0.05, 0.61, 0.085, montante, 0.52);
      }
      return;
    }

    for (const segno of [-1, 1]) {
      muro(segno * (totale + PORTA) / 4, (totale - PORTA) / 2);
      sezione(legno, 0.074, ALTEZZA + 0.03, SPESSORE + 0.055, segno * PORTA / 2, 0);
      sezione(laccato, 0.025, ALTEZZA, SPESSORE + 0.03, segno * (PORTA / 2 + 0.05), 0);
    }
    sezione(legno, PORTA, 0.006, SPESSORE, 0, 0);
    for (const segno of [-1, 1]) sezione(ottone, PORTA, 0.007, 0.014, 0, 0, segno * 0.08);
    // Interruttore a bilanciere accanto allo stipite.
    for (const segno of [-1, 1]) {
      sezione(laccato, 0.115, 0.095, 0.015, -0.81, 0.935, segno * 0.087);
      sezione(telaio, 0.051, 0.061, 0.015, -0.81, 0.952, segno * 0.099);
    }
    if (tipo === 'chiuso') {
      sezione(legno, PORTA - 0.08, ALTEZZA - 0.035, 0.065, 0, 0.012);
      for (const segno of [-1, 1]) {
        sezione(ottone, 0.058, 0.135, 0.035, 0.44, 0.84, segno * 0.046);
        sezione(ottone, 0.15, 0.028, 0.055, 0.39, 0.93, segno * 0.08);
      }
    }
  }

  function assembla() {
    const cubo = new THREE.BoxGeometry();
    const parete = new THREE.BoxGeometry(1, 1, 1, 6, 4, 1);
    const pos = parete.attributes.position;
    const colori = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const luce = 1 - 0.4 * (0.5 - pos.getY(i)) ** 3 - 0.09 * (2 * pos.getX(i)) ** 6;
      colori.fill(luce, i * 3, i * 3 + 3);
    }
    parete.setAttribute('color', new THREE.BufferAttribute(colori, 3));
    for (const [materiale, matrici] of elementi) {
      const mesh = new THREE.InstancedMesh(materiale === intonaco ? parete : cubo, materiale, matrici.length);
      matrici.forEach((matrice, i) => mesh.setMatrixAt(i, matrice));
      mesh.castShadow = mesh.receiveShadow = materiale !== vetro;
      casa.add(mesh);
    }
  }
  return { lato, assembla };
}

function basamento(casa, dimensione) {
  const lato = dimensione + SPESSORE;
  for (const [misura, quota, altezza, materiale] of [
    [lato, -0.105, 0.2, intonaco],
    [lato - 0.095, -0.28, 0.15, telaio],
  ]) {
    const strato = new THREE.Mesh(new THREE.BoxGeometry(misura, altezza, misura), materiale);
    strato.position.y = quota;
    strato.castShadow = strato.receiveShadow = true;
    casa.add(strato);
  }
  const terreno = new THREE.Mesh(new THREE.PlaneGeometry(lato * 5, lato * 5),
    new THREE.ShadowMaterial({ opacity: 0.22, color: 0x24282d, depthWrite: false }));
  terreno.rotation.x = -Math.PI / 2;
  terreno.position.y = -0.355;
  terreno.receiveShadow = true;
  casa.add(terreno);

  const tela = document.createElement('canvas');
  tela.width = tela.height = 512;
  const ctx = tela.getContext('2d');
  ctx.shadowColor = 'rgba(27,30,31,.54)';
  ctx.shadowBlur = 17;
  ctx.fillStyle = '#292c2c';
  ctx.fillRect(44, 44, 424, 424);
  const alone = new THREE.Mesh(new THREE.PlaneGeometry(lato * 512 / 432, lato * 512 / 432),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(tela), transparent: true, depthWrite: false }));
  alone.rotation.x = -Math.PI / 2;
  alone.position.y = -0.35;
  casa.add(alone);
}

export function costruisciStruttura(casa, stanze, n) {
  const muri = struttura(casa);
  function confine(a, b) {
    if (!b) return a.lettera === 'X' ? 'pieno' : 'finestra';
    if (a.lettera === 'X' && b.lettera === 'X') return 'pieno';
    if (a.lettera === 'X' || b.lettera === 'X') return 'chiuso';
    return 'aperto';
  }

  for (const stanza of stanze) {
    const { centro: { x, z }, indice: i, gruppo, tipo } = stanza;
    const nord = confine(stanza, stanze[i - n]);
    const ovest = confine(stanza, i % n === 0 ? null : stanze[i - 1]);
    const est = confine(stanza, i % n === n - 1 ? null : stanze[i + 1]);
    const sud = confine(stanza, stanze[i + n]);
    if (i < n) muri.lato(x, z - META, false, nord);
    if (i % n === 0) muri.lato(x - META, z, true, ovest);
    muri.lato(x + META, z, true, est);
    muri.lato(x, z + META, false, sud);
    gruppo.add(pavimento(tipo, i, {
      nord: nord === 'aperto', sud: sud === 'aperto', est: est === 'aperto', ovest: ovest === 'aperto',
    }));
  }
  muri.assembla();
  basamento(casa, n * LATO);
}
