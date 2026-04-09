// K-means color quantizer — demonstrates the stats readback loop
//
// Architecture:
//   pingPong: false   — textures[0] holds the fixed source image; textures[1] receives
//                       the quantized output every frame. readIdx never flips.
//   statsSize > 0     — enables the async loop: E-step → GPU readback → CPU M-step.
//
// Each frame (E-step, on GPU):
//   • Every pixel reads its color from the source image (src = textures[0]).
//   • Finds the nearest centroid (by RGB distance).
//   • Accumulates: sum_r, sum_g, sum_b, count for that centroid via atomicAdd.
//   • Writes the centroid's color to the output (dst = textures[1]).
//
// M-step (CPU, via readback):
//   • new_centroid[k] = sum[k].rgb / count[k]
//   • Dead centroids (count == 0) are randomly restarted.
//   • Updated centroids are written back to the GPU params buffer.
//
// Fixed-point accumulation:
//   Pixel channels are in [0,1] as f32. We multiply by 255 before atomicAdd so we
//   can use i32 atoms. Max possible sum per centroid: 512×512 × 255 = 67M, well
//   within i32 range (2.1B). Divide by 255 again in the M-step.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const MAX_K = 16;

// paramsSize: array<vec4<f32>, MAX_K> (256 bytes) + k:i32 + 3 padding floats (16 bytes) = 272 bytes
const PARAMS_SIZE = MAX_K * 16 + 16;

// statsSize: MAX_K × [sum_r, sum_g, sum_b, count] as i32 = MAX_K × 4 × 4 bytes
const STATS_SIZE = MAX_K * 4 * 4;

// ---------------------------------------------------------------------------
// Source image — procedural HSV color wheel
// ---------------------------------------------------------------------------
function hsvToRgb(h, s, v) {
  const c = v * s;
  const x = c * (1 - Math.abs((h * 6) % 2 - 1));
  const m = v - c;
  const sector = Math.floor(h * 6) % 6;
  const rgb = [[c,x,0],[x,c,0],[0,c,x],[0,x,c],[x,0,c],[c,0,x]][sector];
  return [rgb[0]+m, rgb[1]+m, rgb[2]+m];
}

function colorWheelState(N) {
  const data = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      // Polar coords from center, normalized so radius=1 at edge
      const dx = (x / N - 0.5) * 2;
      const dy = (y / N - 0.5) * 2;
      const r  = Math.hypot(dx, dy);
      const h  = ((Math.atan2(dy, dx) / (2 * Math.PI)) + 1) % 1;
      const s  = Math.min(r, 1.0);
      const v  = Math.max(0, 1 - Math.max(0, r - 1) * 4);  // fade to black outside circle
      const [rf, gf, bf] = hsvToRgb(h, s, v);
      const i = (y * N + x) * 4;
      data[i]   = rf * 255 | 0;
      data[i+1] = gf * 255 | 0;
      data[i+2] = bf * 255 | 0;
      data[i+3] = 255;
    }
  }
  return data;
}

// ---------------------------------------------------------------------------
// Param helpers
// ---------------------------------------------------------------------------

// Pack K random centroids (+ k value) into paramsAB.
// Centroids are spaced evenly around the HSV hue wheel for quick convergence.
function initKmeans(paramsAB, controls) {
  const k = Math.round(controls.k ?? 8);
  const f = new Float32Array(paramsAB);
  const I = new Int32Array(paramsAB);
  for (let i = 0; i < k; i++) {
    // Evenly spaced hues at full saturation, with random brightness jitter
    const [r, g, b] = hsvToRgb(i / k, 0.9, 0.7 + Math.random() * 0.3);
    f[i * 4 + 0] = r;
    f[i * 4 + 1] = g;
    f[i * 4 + 2] = b;
    f[i * 4 + 3] = 0;  // unused .w
  }
  // Store k as i32 at offset MAX_K*16 (= 256 bytes = float index 64)
  I[64] = k;
}

// ---------------------------------------------------------------------------
// M-step — called by framework after stats readback each frame
// ---------------------------------------------------------------------------
function mStep(statsData, paramsAB, controls) {
  const k        = Math.round(controls.k ?? 8);
  const stats    = new Int32Array(statsData);
  const f        = new Float32Array(paramsAB);
  const I        = new Int32Array(paramsAB);
  const prevK    = I[64];

  // If K changed: initialize newly needed centroids
  if (k !== prevK) {
    for (let i = prevK; i < k; i++) {
      f[i*4]   = Math.random();
      f[i*4+1] = Math.random();
      f[i*4+2] = Math.random();
      f[i*4+3] = 0;
    }
    I[64] = k;
  }

  // Update each active centroid from accumulated pixel sums
  for (let i = 0; i < k; i++) {
    const base  = i * 4;                // stats index (4 i32s per centroid)
    const count = stats[base + 3];
    if (count > 0) {
      // Divide by 255 to convert back from integer 0-255 scale to float 0-1
      f[i*4]   = (stats[base + 0] / count) / 255.0;
      f[i*4+1] = (stats[base + 1] / count) / 255.0;
      f[i*4+2] = (stats[base + 2] / count) / 255.0;
    } else {
      // Dead centroid (no pixels assigned) — random restart to avoid waste
      f[i*4]   = Math.random();
      f[i*4+1] = Math.random();
      f[i*4+2] = Math.random();
    }
  }
}

// ---------------------------------------------------------------------------
// K-means WGSL — E-step
// ---------------------------------------------------------------------------
const KMEANS_WGSL = /* wgsl */`
const MAX_K: i32 = 16;

struct SimParams {
  centroids: array<vec4<f32>, 16>,  // [k].rgb = centroid color, .w unused
  k:         i32,                   // number of active centroids
  _p0: i32, _p1: i32, _p2: i32,   // padding
}
@group(0) @binding(3) var<uniform>           params : SimParams;
@group(0) @binding(4) var<storage,read_write> stats : array<atomic<i32>>;

fn compute(coord: vec2<i32>) -> vec4<f32> {
  let pixel = read_src(coord).rgb;   // read from fixed source image

  // --- E-step: find nearest centroid ---
  var best_i: i32 = 0;
  var best_d: f32 = 1e30;
  for (var i = 0; i < params.k; i++) {
    let d = distance(pixel, params.centroids[i].rgb);
    if d < best_d {
      best_d = d;
      best_i = i;
    }
  }

  // --- Accumulate into stats (fixed-point: multiply by 255) ---
  // Stats layout: 4 × i32 per centroid: [sum_r, sum_g, sum_b, count]
  let base = best_i * 4;
  atomicAdd(&stats[base + 0], i32(pixel.r * 255.0 + 0.5));
  atomicAdd(&stats[base + 1], i32(pixel.g * 255.0 + 0.5));
  atomicAdd(&stats[base + 2], i32(pixel.b * 255.0 + 0.5));
  atomicAdd(&stats[base + 3], 1);

  // --- Output centroid color ---
  return vec4<f32>(params.centroids[best_i].rgb, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Exported descriptor
// ---------------------------------------------------------------------------
export const kmeans = {
  label:          'K-means',
  checkerboard:   false,
  pingPong:       false,   // textures[0] = fixed source; textures[1] = quantized output
  skipAutoParams: true,    // params managed by M-step, not by writeParams
  sweepsPerFrame: 1,       // one E-step per frame (readback takes ~1ms)
  paramsSize:     PARAMS_SIZE,
  statsSize:      STATS_SIZE,
  wgsl:           KMEANS_WGSL,

  initState:   (N) => colorWheelState(N),
  initParams:  initKmeans,
  onStatsReady: mStep,

  controls: [
    {
      id: 'k', default: 8, min: 2, max: 16, step: 1, width: 200,
      label: v => `K = ${Math.round(v)} colors`,
    },
  ],
};
