// Ising model sim descriptors — Metropolis (checkerboard) and Mean-field (synchronous)
//
// Both share the same controls (temperature T, interlayer coupling J⊥) and param layout.
// The 3-channel (R/G/B = three stacked Ising layers) model is used in both cases.
// Layers couple periodically: R↔G↔B↔R with coupling strength J⊥.

// ---------------------------------------------------------------------------
// Initial state generators
// ---------------------------------------------------------------------------
function hotState(N) {
  const data = new Uint8Array(N * N * 4);
  for (let i = 0; i < N * N; i++) {
    data[i*4]   = Math.random() * 256 | 0;
    data[i*4+1] = Math.random() * 256 | 0;
    data[i*4+2] = Math.random() * 256 | 0;
    data[i*4+3] = 255;
  }
  return data;
}

function coldState(N) {
  // Near-uniform state: each pixel randomly ±1 spin but packed near 0.5
  // sign(128/255 - 0.5) = +1, sign(126/255 - 0.5) = -1
  const data = new Uint8Array(N * N * 4);
  for (let i = 0; i < N * N; i++) {
    const v = Math.random() < 0.5 ? 128 : 126;
    data[i*4] = data[i*4+1] = data[i*4+2] = v;
    data[i*4+3] = 255;
  }
  return data;
}

// ---------------------------------------------------------------------------
// Shared controls and param serialization
// ---------------------------------------------------------------------------
const ISING_CONTROLS = [
  {
    id: 'temp', default: 2.27, min: 0.5, max: 5.0, step: 0.01, width: 200,
    label: v => `T = ${v.toFixed(2)} &nbsp;(T<sub>c</sub> ≈ 2.27)`,
  },
  {
    id: 'jperp', default: 0.50, min: -2.0, max: 2.0, step: 0.01, width: 160,
    label: v => `J<sub>⊥</sub> = ${v.toFixed(2)}`,
  },
];

// SimParams layout: temperature(f32), jperp(f32), _pad0(f32), _pad1(f32) = 16 bytes
function writeIsingParams(buf, controls) {
  const f = new Float32Array(buf);
  f[0] = controls.temp  ?? 2.27;
  f[1] = controls.jperp ?? 0.50;
  // f[2], f[3] are padding, left as 0
}

// ---------------------------------------------------------------------------
// Metropolis WGSL — checkerboard sublattice update, binary spins (±1 stored as 0/1)
// ---------------------------------------------------------------------------
const METROPOLIS_WGSL = /* wgsl */`
struct SimParams { temperature: f32, jperp: f32, _pad0: f32, _pad1: f32 }
@group(0) @binding(3) var<uniform> params: SimParams;

// Return ±1 spin vector from [0,1] stored pixel
fn spins_at(c: vec2<i32>) -> vec3<f32> {
  return sign(read_src(c).rgb - vec3<f32>(0.5));
}

fn compute(coord: vec2<i32>) -> vec4<f32> {
  // Paint overrides normal update
  if is_painting(coord) {
    var ns: vec3<f32>;
    if frame_uni.paint_type == 2 {
      // Right-click: randomize
      ns = vec3<f32>(
        select(-1.0, 1.0, rand(coord, frame_uni.frame + 9999, 0) > 0.5),
        select(-1.0, 1.0, rand(coord, frame_uni.frame + 9999, 1) > 0.5),
        select(-1.0, 1.0, rand(coord, frame_uni.frame + 9999, 2) > 0.5),
      );
    } else {
      // Left-click: all spin-up (paint_type == 0 → +1, else −1)
      ns = vec3<f32>(select(-1.0, 1.0, frame_uni.paint_type == 0));
    }
    return vec4<f32>((ns + 1.0) * 0.5, 1.0);
  }

  let parity = (coord.x + coord.y) & 1;
  let s = spins_at(coord);

  // Non-active sublattice: pass through unchanged (ping-pong requires writing all pixels)
  if parity != frame_uni.sublat {
    return vec4<f32>((s + 1.0) * 0.5, 1.0);
  }

  // In-plane neighbor sum
  let nb = spins_at(coord + vec2<i32>( 1,  0))
         + spins_at(coord + vec2<i32>(-1,  0))
         + spins_at(coord + vec2<i32>( 0,  1))
         + spins_at(coord + vec2<i32>( 0, -1));

  // Interlayer field: periodic in z (R↔G↔B↔R), each layer feels sum of its two neighbors
  let nb_perp = vec3<f32>(s.g + s.b, s.r + s.b, s.r + s.g);

  // ΔE = 2s·(Σ_in-plane + J⊥·Σ_interlayer)
  let dE = 2.0 * s * (nb + params.jperp * nb_perp);

  // Metropolis accept: flip if ΔE ≤ 0 or with probability exp(−ΔE/T)
  let ns = vec3<f32>(
    select(s.r, -s.r, dE.r <= 0.0 || rand(coord, frame_uni.frame, 0) < exp(-dE.r / params.temperature)),
    select(s.g, -s.g, dE.g <= 0.0 || rand(coord, frame_uni.frame, 1) < exp(-dE.g / params.temperature)),
    select(s.b, -s.b, dE.b <= 0.0 || rand(coord, frame_uni.frame, 2) < exp(-dE.b / params.temperature)),
  );
  return vec4<f32>((ns + 1.0) * 0.5, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Mean-field WGSL — synchronous sigmoid update, continuous [0,1] values
// ---------------------------------------------------------------------------
const MEANFIELD_WGSL = /* wgsl */`
struct SimParams { temperature: f32, jperp: f32, _pad0: f32, _pad1: f32 }
@group(0) @binding(3) var<uniform> params: SimParams;

fn vals_at(c: vec2<i32>) -> vec3<f32> { return read_src(c).rgb; }

fn compute(coord: vec2<i32>) -> vec4<f32> {
  if is_painting(coord) {
    // 0 = spin-down (0.0), 1 = spin-up (1.0), 2 = random (0.5)
    let v = select(select(0.0, 1.0, frame_uni.paint_type == 0), 0.5, frame_uni.paint_type == 2);
    return vec4<f32>(vec3<f32>(v), 1.0);
  }

  let v = vals_at(coord);
  let s = 2.0 * v - 1.0;   // [0,1] → [−1,+1]

  // In-plane neighbor sum (in [−1,+1] units)
  let nb = (2.0 * vals_at(coord + vec2<i32>( 1,  0)) - 1.0)
         + (2.0 * vals_at(coord + vec2<i32>(-1,  0)) - 1.0)
         + (2.0 * vals_at(coord + vec2<i32>( 0,  1)) - 1.0)
         + (2.0 * vals_at(coord + vec2<i32>( 0, -1)) - 1.0);

  let nb_perp = vec3<f32>(s.g + s.b, s.r + s.b, s.r + s.g);
  let h    = nb + params.jperp * nb_perp;

  // Set pixel to Boltzmann probability: sigmoid(2h/T)
  let newv = 1.0 / (1.0 + exp(-2.0 * h / params.temperature));
  return vec4<f32>(newv, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Exported descriptors
// ---------------------------------------------------------------------------
export const isingMetropolis = {
  label:          'Metropolis',
  checkerboard:   true,
  sweepsPerFrame: 10,
  paramsSize:     16,
  wgsl:           METROPOLIS_WGSL,
  initState:      (N, mode) => mode === 'cold' ? coldState(N) : hotState(N),
  writeParams:    writeIsingParams,
  controls:       ISING_CONTROLS,
};

export const isingMeanfield = {
  label:          'Mean-field',
  checkerboard:   false,
  sweepsPerFrame: 10,
  paramsSize:     16,
  wgsl:           MEANFIELD_WGSL,
  initState:      (N, mode) => mode === 'cold' ? coldState(N) : hotState(N),
  writeParams:    writeIsingParams,
  controls:       ISING_CONTROLS,
};
