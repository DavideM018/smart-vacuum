import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

// Occlusione ambientale nello spazio dello schermo. La profondità della
// scena basta per ricostruire i contatti, senza ridisegnare tutti i mobili.
export function creaOcclusione(renderer, camera) {
  const gl = renderer.getContext();
  if (!gl.getExtension('EXT_color_buffer_float')) return null;

  const buffer = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    samples: Math.min(4, renderer.capabilities.maxSamples),
    depthTexture: new THREE.DepthTexture(1, 1),
  });
  const dimensioni = new THREE.Vector2();
  const filtro = new THREE.ShaderMaterial({
    uniforms: {
      immagine: { value: buffer.texture },
      profondita: { value: buffer.depthTexture },
      dimensioni: { value: dimensioni },
      proiezioneInversa: { value: camera.projectionMatrixInverse },
    },
    depthTest: false,
    depthWrite: false,
    vertexShader: `
      varying vec2 coord;
      void main() {
        coord = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D immagine;
      uniform highp sampler2D profondita;
      uniform vec2 dimensioni;
      uniform mat4 proiezioneInversa;
      varying vec2 coord;

      vec3 posizione(vec2 uv) {
        float z = texture2D(profondita, uv).x;
        vec4 p = proiezioneInversa * vec4(vec3(uv, z) * 2.0 - 1.0, 1.0);
        return p.xyz / p.w;
      }

      // Sui bordi usa il lato più vicino alla superficie.
      vec3 tangente(vec3 p, vec2 passo) {
        vec3 a = posizione(coord + passo) - p;
        vec3 b = p - posizione(coord - passo);
        return abs(a.z) < abs(b.z) ? a : b;
      }

      float occlusione(vec3 p) {
        vec2 pixel = 1.0 / dimensioni;
        vec3 dx = tangente(p, vec2(pixel.x, 0.0));
        vec3 dy = tangente(p, vec2(0.0, pixel.y));
        vec3 normale = normalize(cross(dx, dy));
        float metriPerPixel = -2.0 * p.z * proiezioneInversa[1][1] * pixel.y;
        float raggio = clamp(0.62 / metriPerPixel, 3.0, 96.0);
        // Spirale con passo angolare aureo. La rotazione varia di pixel
        // in pixel, restando stabile nei fotogrammi successivi.
        float angolo = 6.283185 * fract(dot(gl_FragCoord.xy, vec2(0.75488, 0.56984)));
        vec2 direzione = vec2(cos(angolo), sin(angolo));
        float somma = 0.0;
        const int CAMPIONI = 20;
        for (int i = 0; i < CAMPIONI; ++i) {
          float t = (float(i) + 0.5) / float(CAMPIONI);
          vec2 offset = round(direzione * (1.0 + raggio * t * t)) * pixel;
          vec3 d = posizione(coord + offset) - p;
          float d2 = dot(d, d);
          float peso = max(0.0, 1.0 - d2 / (0.62 * 0.62));
          somma += max(0.0, dot(normale, d) - 0.002) * inversesqrt(d2 + 0.0001) * peso;
          direzione = mat2(-0.73737, 0.67549, -0.67549, -0.73737) * direzione;
        }
        return min(0.76, somma * (2.5 / float(CAMPIONI)));
      }

      void main() {
        vec4 colore = texture2D(immagine, coord);
        // Il piano trasparente su cui cade l'ombra esterna non scrive profondità.
        if (texture2D(profondita, coord).x < 1.0) {
          colore.rgb *= 1.0 - occlusione(posizione(coord));
        }
        gl_FragColor = vec4(colore.rgb / max(colore.a, 0.001), colore.a);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        gl_FragColor.rgb *= gl_FragColor.a;
      }
    `,
  });
  const quad = new FullScreenQuad(filtro);
  return function disegna(scena) {
    renderer.getDrawingBufferSize(dimensioni);
    buffer.setSize(dimensioni.x, dimensioni.y);
    renderer.setRenderTarget(buffer);
    renderer.render(scena, camera);
    renderer.setRenderTarget(null);
    quad.render(renderer);
  };
}
