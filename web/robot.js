import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const perla = new THREE.MeshPhysicalMaterial({
  color: '#f6f5f0', roughness: 0.32, clearcoat: 0.42, clearcoatRoughness: 0.22,
});
const gomma = new THREE.MeshStandardMaterial({ color: '#222529', roughness: 0.86 });
const vetro = new THREE.MeshPhysicalMaterial({
  color: '#101820', roughness: 0.14, metalness: 0.18, clearcoat: 1,
});
const alluminio = new THREE.MeshStandardMaterial({
  color: '#b2bdc3', roughness: 0.29, metalness: 0.72,
});
const rame = new THREE.MeshStandardMaterial({
  color: '#d1945e', roughness: 0.31, metalness: 0.65,
});

// Raggruppa i pezzi rigidi dello stesso materiale in una sola mesh.
function assembla(gruppo, materiale, ...parti) {
  const mesh = new THREE.Mesh(parti.length === 1 ? parti[0] : mergeGeometries(parti), materiale);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  gruppo.add(mesh);
  return mesh;
}

// Profilo in sezione (raggio, quota), dal basso verso l'alto.
function tornio(punti, inizio = 0, arco = 2 * Math.PI) {
  return new THREE.LatheGeometry(punti.map(([r, y]) => new THREE.Vector2(r, y)), 80, inizio, arco);
}

function anello(interno, esterno, quota, inizio = 0, arco = 2 * Math.PI) {
  return new THREE.RingGeometry(interno, esterno, 80, 1, inizio, arco)
    .rotateX(-Math.PI / 2).translate(0, quota, 0);
}

function ombraRobot(robot) {
  // Sfumatura di occlusione sotto la scocca, visibile anche sulle pedane.
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const gradiente = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradiente.addColorStop(0, 'rgba(0, 0, 0, .66)');
  gradiente.addColorStop(0.66, 'rgba(0, 0, 0, .5)');
  gradiente.addColorStop(0.82, 'rgba(0, 0, 0, .12)');
  gradiente.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = gradiente;
  ctx.fillRect(0, 0, 128, 128);
  const piano = new THREE.Mesh(
    new THREE.PlaneGeometry(0.92, 0.92),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true, depthWrite: false }),
  );
  piano.rotation.x = -Math.PI / 2;
  robot.add(piano);
}

function creaSpazzola() {
  const spazzola = new THREE.Group();
  spazzola.position.set(-0.2, 0, -0.18);
  const bracci = [];
  const setole = [];
  for (let i = 0; i < 3; i++) {
    const angolo = i * 2 * Math.PI / 3;
    bracci.push(new THREE.BoxGeometry(0.092, 0.01, 0.018).translate(0.046, 0.01, 0).rotateY(angolo));
    for (let j = -3; j <= 3; j++) {
      const curva = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0.085, 0.01, j * 0.002),
        new THREE.Vector3(0.13, 0.003, j * 0.004),
        new THREE.Vector3(0.166 - Math.abs(j) * 0.002, 0.002, 0.025 + j * 0.006),
      );
      setole.push(new THREE.TubeGeometry(curva, 5, 0.0019, 5).rotateY(angolo));
    }
  }
  assembla(spazzola, rame, ...bracci);
  assembla(spazzola, gomma, ...setole);
  return spazzola;
}

export function creaRobot() {
  const robot = new THREE.Group();
  ombraRobot(robot);

  // La fascia dei sensori guarda verso -Z. Le feritoie seguono la curvatura del retro.
  const feritoie = [];
  for (let i = -16; i <= 16; i++) {
    feritoie.push(new THREE.BoxGeometry(0.006, 0.042, 0.003)
      .translate(0, 0.078, 0.348).rotateY(i * 0.047));
  }
  const ruote = [-0.24, 0.24].map((x) =>
    new THREE.CylinderGeometry(0.044, 0.044, 0.059, 24)
      .rotateZ(Math.PI / 2).translate(x, 0.036, 0.025));
  assembla(robot, gomma,
    tornio([[0, 0.015], [0.304, 0.015], [0.34, 0.024], [0.354, 0.035], [0.354, 0.051]]),
    ...ruote, ...feritoie,
    anello(0.295, 0.302, 0.153),
    new THREE.BoxGeometry(0.574, 0.002, 0.003).translate(0, 0.154, 0.065),
  );
  assembla(robot, perla,
    tornio([[0.354, 0.051], [0.348, 0.053], [0.348, 0.125], [0.346, 0.137],
      [0.338, 0.146], [0.326, 0.151], [0.309, 0.153], [0.302, 0.153]]),
    tornio([[0.297, 0.152], [0.294, 0.154], [0.29, 0.154], [0, 0.154]]),
    tornio([[0.092, 0.198], [0.092, 0.207], [0.089, 0.213], [0.081, 0.216], [0, 0.216]])
      .translate(0, 0, -0.106),
  );
  assembla(robot, vetro,
    tornio([[0.349, 0.045], [0.356, 0.049], [0.356, 0.104], [0.352, 0.11], [0.346, 0.11]],
      Math.PI / 2, Math.PI),
    tornio([[0.108, 0.154], [0.103, 0.162], [0.085, 0.169], [0.085, 0.198], [0.092, 0.198]])
      .translate(0, 0, -0.106),
    tornio([[0.035, 0.154], [0.033, 0.157], [0, 0.157]]).scale(2.2, 1, 1).translate(0, 0, 0.172),
  );
  const lenti = [-0.38, 0, 0.38].map((angolo) =>
    new THREE.SphereGeometry(0.018, 20, 12).scale(1, 1, 0.46)
      .translate(0, 0.078, -0.355).rotateY(angolo));
  assembla(robot, new THREE.MeshStandardMaterial({
    color: '#2d5368', roughness: 0.12, metalness: 0.36,
  }), ...lenti);
  assembla(robot, alluminio,
    tornio([[0.348, 0.112], [0.35, 0.114], [0.35, 0.12], [0.348, 0.122]]),
    anello(0.072, 0.076, 0.217).translate(0, 0, -0.106),
    anello(0.014, 0.017, 0.158).translate(0.032, 0, 0.172),
    anello(0.014, 0.017, 0.158).translate(-0.032, 0, 0.172),
  );
  assembla(robot, rame,
    tornio([[0.095, 0.165], [0.095, 0.171], [0.085, 0.171]]).translate(0, 0, -0.106),
    tornio([[0.092, 0.195], [0.092, 0.198]]).translate(0, 0, -0.106),
  );
  const led = assembla(robot, new THREE.MeshStandardMaterial({
    color: '#a8fff4', emissive: '#32ebc0', emissiveIntensity: 1.5,
  }), anello(0.111, 0.121, 0.155, 0.16 * Math.PI, 0.68 * Math.PI).translate(0, 0, -0.106));
  const spazzola = creaSpazzola();
  robot.add(spazzola);
  robot.userData = { spazzola, led, centroPulizia: null };
  return robot;
}

// Piastre a filo pavimento, attraversabili da tutte le direzioni.
function creaPedana(colore, ...simboli) {
  const base = new THREE.Group();
  const luce = new THREE.MeshStandardMaterial({ color: colore, emissive: colore, emissiveIntensity: 0.72 });
  assembla(base, gomma,
    tornio([[0.568, 0], [0.548, 0.009], [0.54, 0.01]]),
    anello(0.511, 0.525, 0.01), anello(0.436, 0.462, 0.01), anello(0, 0.431, 0.01),
  );
  assembla(base, alluminio, anello(0.525, 0.54, 0.01), anello(0.431, 0.436, 0.01));
  assembla(base, luce, anello(0.462, 0.511, 0.01), ...simboli);
  return base;
}

export function creaBaseRicarica() {
  const fulmine = new THREE.Shape();
  fulmine.moveTo(0.045, 0.22);
  fulmine.lineTo(-0.127, -0.02);
  fulmine.lineTo(-0.02, -0.02);
  fulmine.lineTo(-0.055, -0.22);
  fulmine.lineTo(0.127, 0.036);
  fulmine.lineTo(0.018, 0.036);
  fulmine.closePath();
  const base = creaPedana('#29c480', new THREE.ShapeGeometry(fulmine).rotateX(-Math.PI / 2)
    .translate(0, 0.011, 0));
  const contatti = [-0.25, 0.25].map((x) =>
    new THREE.BoxGeometry(0.047, 0.003, 0.137).translate(x, 0.0115, 0));
  assembla(base, rame, ...contatti);
  return base;
}

export function creaArrivo() {
  return creaPedana('#419aff',
    anello(0.229, 0.269, 0.011),
    new THREE.CircleGeometry(0.085, 40).rotateX(-Math.PI / 2).translate(0, 0.011, 0),
  );
}
