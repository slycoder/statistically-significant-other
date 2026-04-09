// PixelSim — reusable WebGPU simulation framework
//
// A sim descriptor is a plain object with:
//   label           string       display name
//   wgsl            string       WGSL fragment; must define fn compute(coord: vec2<i32>) -> vec4<f32>
//                                May declare struct SimParams + @group(0) @binding(3) if paramsSize > 0
//                                May declare @group(0) @binding(4) stats if statsSize > 0
//   paramsSize      number       byte size of SimParams uniform (0 = no params binding)
//   statsSize       number       byte size of stats storage buffer (0 = none); enables async readback
//   writeParams     (buf: ArrayBuffer, controls: object) => void   called each frame (unless skipAutoParams)
//   initParams      (buf: ArrayBuffer, controls: object) => void   called once on setSim + resetState
//   onStatsReady    (statsData: ArrayBuffer, paramsAB: ArrayBuffer, controls: object) => void
//                                called after GPU readback; update paramsAB in place; framework re-uploads
//   initState       (N, mode?) => Uint8Array   initial texture data (mode = 'hot' | 'cold')
//   checkerboard    bool         run two half-sweeps (sublat 0 + 1) per sweep
//   pingPong        bool         default true; false = always read textures[0], write textures[1]
//   skipAutoParams  bool         skip per-frame writeParams (use when M-step owns params)
//   sweepsPerFrame  number
//   controls        array of { id, label(v)=>html, min, max, step, default, width? }
//
// Framework provides at @group(0):
//   binding 0: FrameUni uniform  (sublat, frame, paint_active, paint_type, paint_radius, paint_pos)
//   binding 1: src  texture_2d<f32>
//   binding 2: dst  texture_storage_2d<rgba8unorm, write>
//   binding 3: SimParams uniform       (only if paramsSize > 0)
//   binding 4: array<atomic<i32>>      (only if statsSize > 0)
//
// Framework WGSL helpers:
//   pcg(v: u32) -> u32
//   rand(coord, frame, ch) -> f32
//   read_src(coord) -> vec4<f32>    (wraps with periodic boundary)
//   is_painting(coord) -> bool

// ---------------------------------------------------------------------------
// WGSL: framework prefix — structs, bindings 0-2, helper fns
// ---------------------------------------------------------------------------
const FRAMEWORK_WGSL_PREFIX = /* wgsl */`
struct FrameUni {
  sublat      : i32,
  frame       : i32,
  paint_active: i32,
  paint_type  : i32,
  paint_radius: f32,
  _pad        : f32,
  paint_pos   : vec2<f32>,
}
@group(0) @binding(0) var<uniform> frame_uni : FrameUni;
@group(0) @binding(1) var src : texture_2d<f32>;
@group(0) @binding(2) var dst : texture_storage_2d<rgba8unorm, write>;

fn pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn rand(coord: vec2<i32>, frame: i32, ch: i32) -> f32 {
  let h = pcg(u32(coord.x) ^ pcg(u32(coord.y) ^ pcg(u32(frame * 3 + ch))));
  return f32(h) / 4294967295.0;
}
fn read_src(coord: vec2<i32>) -> vec4<f32> {
  let size = vec2<i32>(textureDimensions(src));
  let w    = ((coord % size) + size) % size;
  return textureLoad(src, w, 0);
}
fn is_painting(coord: vec2<i32>) -> bool {
  if frame_uni.paint_active == 0 { return false; }
  return distance(vec2<f32>(coord) + 0.5, frame_uni.paint_pos) <= frame_uni.paint_radius;
}
`;

// ---------------------------------------------------------------------------
// WGSL: framework entry point — calls sim's compute(coord)
// ---------------------------------------------------------------------------
const FRAMEWORK_WGSL_ENTRY = /* wgsl */`
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let coord = vec2<i32>(gid.xy);
  let size  = vec2<i32>(textureDimensions(src));
  if coord.x >= size.x || coord.y >= size.y { return; }
  textureStore(dst, coord, compute(coord));
}
`;

// ---------------------------------------------------------------------------
// WGSL: display pipeline (vertex + fragment, sim-independent)
// ---------------------------------------------------------------------------
const DISPLAY_WGSL = /* wgsl */`
@group(0) @binding(0) var state : texture_2d<f32>;
@group(0) @binding(1) var samp  : sampler;

struct Vout {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> Vout {
  var pts = array<vec2<f32>, 3>(vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
  let p = pts[vi];
  var o: Vout;
  o.pos = vec4<f32>(p, 0., 1.);
  o.uv  = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);  // Y-flip: NDC top = texture top
  return o;
}
@fragment fn fs(in: Vout) -> @location(0) vec4<f32> {
  return textureSample(state, samp, in.uv);
}
`;

// ---------------------------------------------------------------------------
// PixelSim
// ---------------------------------------------------------------------------
export class PixelSim {
  // canvas      — HTMLCanvasElement to render into
  // controlsEl  — HTMLElement where sim-specific sliders are injected
  // N           — grid side length (textures are N×N)
  constructor(canvas, controlsEl, N = 512) {
    this.canvas      = canvas;
    this.controlsEl  = controlsEl;
    this.N           = N;
    this.sim         = null;
    this.paused      = false;
    this.frameCount  = 0;
    this.readIdx     = 0;
    this.paint       = { active: false, x: 0, y: 0, type: 0, radius: 24 };
    this._ctrlVals   = {};
    this._rafId      = null;
    this.device      = null;
    // set by setSim:
    this._pingPong      = true;
    this._hasParams     = false;
    this._hasStats      = false;
    this._skipAutoParams = false;
  }

  // ------------------------------------------------------------------
  // init() — create device, textures, display pipeline (once)
  // ------------------------------------------------------------------
  async init() {
    if (!navigator.gpu) throw new Error('WebGPU not supported');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter found');
    this.device = await adapter.requestDevice();
    this.device.lost.then(i => console.error('WebGPU device lost:', i.message));

    const { canvas, N, device } = this;
    canvas.width = canvas.height = N;
    const sz = Math.min(window.innerWidth * 0.9, window.innerHeight * 0.72, 600);
    canvas.style.width = canvas.style.height = sz + 'px';

    this.gpuCtx    = canvas.getContext('webgpu');
    this.canvasFmt = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx.configure({ device, format: this.canvasFmt, alphaMode: 'opaque' });

    // Two ping-pong textures
    const texDesc = {
      size:   [N, N],
      format: 'rgba8unorm',
      usage:  GPUTextureUsage.TEXTURE_BINDING
            | GPUTextureUsage.STORAGE_BINDING
            | GPUTextureUsage.COPY_DST,
    };
    this.textures = [device.createTexture(texDesc), device.createTexture(texDesc)];

    // Frame uniform buffer — 32 bytes:
    //   [i32] sublat  [i32] frame  [i32] paint_active  [i32] paint_type
    //   [f32] paint_radius  [f32] _pad  [f32] paint_pos.x  [f32] paint_pos.y
    this._frameUniBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._frameUniAB  = new ArrayBuffer(32);
    this._frameUniI   = new Int32Array(this._frameUniAB);
    this._frameUniF   = new Float32Array(this._frameUniAB);

    this.sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

    // Display pipeline (same for all sims)
    const dispBGL = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    ]});
    const dispMod = device.createShaderModule({ code: DISPLAY_WGSL });
    this.displayPipeline = await device.createRenderPipelineAsync({
      layout:    device.createPipelineLayout({ bindGroupLayouts: [dispBGL] }),
      vertex:    { module: dispMod, entryPoint: 'vs' },
      fragment:  { module: dispMod, entryPoint: 'fs', targets: [{ format: this.canvasFmt }] },
      primitive: { topology: 'triangle-list' },
    });
    this.displayBGs = [0, 1].map(i => device.createBindGroup({ layout: dispBGL, entries: [
      { binding: 0, resource: this.textures[i].createView() },
      { binding: 1, resource: this.sampler },
    ]}));

    this._initPaint();
    return this;
  }

  // ------------------------------------------------------------------
  // setSim(sim) — compile compute pipeline and rebuild bind groups
  // ------------------------------------------------------------------
  async setSim(sim) {
    const wasPaused = this.paused;
    this.pause();

    this.sim             = sim;
    this.readIdx         = 0;
    this.frameCount      = 0;
    this._pingPong       = sim.pingPong !== false;
    this._skipAutoParams = !!sim.skipAutoParams;

    const { device, N } = this;

    // Upload initial state to both textures (ping-pong needs both primed)
    const initData = sim.initState(N, 'hot');
    for (const tex of this.textures) {
      device.queue.writeTexture({ texture: tex }, initData, { bytesPerRow: N * 4 }, [N, N]);
    }

    // ── Sim params uniform buffer ──────────────────────────────────────
    const paramsSize    = sim.paramsSize ?? 0;
    const alignedParams = paramsSize > 0 ? Math.max(16, Math.ceil(paramsSize / 16) * 16) : 16;
    this._paramsBuf  = device.createBuffer({ size: alignedParams, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._paramsAB   = new ArrayBuffer(alignedParams);
    this._hasParams  = paramsSize > 0;

    // ── Stats storage buffer + readback buffer ─────────────────────────
    const statsSize = sim.statsSize ?? 0;
    this._hasStats  = statsSize > 0;
    if (this._hasStats) {
      this._statsSize    = statsSize;
      this._statsZeros   = new Uint8Array(statsSize);   // reused for zeroing
      this._statsBuf     = device.createBuffer({
        size:  statsSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._statsReadBuf = device.createBuffer({
        size:  statsSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    // ── Compute bind group layout ──────────────────────────────────────
    const bglEntries = [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    ];
    if (this._hasParams) bglEntries.push(
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }
    );
    if (this._hasStats) bglEntries.push(
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
    );
    const computeBGL = device.createBindGroupLayout({ entries: bglEntries });

    // Compute bind groups (ping-pong: read textures[i], write textures[1-i])
    this.computeBGs = [0, 1].map(i => {
      const entries = [
        { binding: 0, resource: { buffer: this._frameUniBuf } },
        { binding: 1, resource: this.textures[i].createView() },
        { binding: 2, resource: this.textures[1 - i].createView() },
      ];
      if (this._hasParams) entries.push({ binding: 3, resource: { buffer: this._paramsBuf } });
      if (this._hasStats)  entries.push({ binding: 4, resource: { buffer: this._statsBuf } });
      return device.createBindGroup({ layout: computeBGL, entries });
    });

    // ── Compile compute pipeline ───────────────────────────────────────
    const fullWGSL = FRAMEWORK_WGSL_PREFIX + sim.wgsl + FRAMEWORK_WGSL_ENTRY;
    this.computePipeline = await device.createComputePipelineAsync({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [computeBGL] }),
      compute: { module: device.createShaderModule({ code: fullWGSL }), entryPoint: 'cs_main' },
    });

    // ── Initialize controls + params ───────────────────────────────────
    this._ctrlVals = {};
    for (const ctrl of (sim.controls ?? [])) {
      this._ctrlVals[ctrl.id] = ctrl.default;
    }
    this._buildControlsUI(sim);

    // initParams: one-time param initialization (overrides control defaults)
    if (sim.initParams) {
      sim.initParams(this._paramsAB, this._ctrlVals);
    }
    device.queue.writeBuffer(this._paramsBuf, 0, this._paramsAB);

    if (!wasPaused) this.start();
  }

  // ------------------------------------------------------------------
  // resetState — re-upload initial data; also re-runs initParams
  // ------------------------------------------------------------------
  resetState(mode = 'hot') {
    if (!this.sim) return;
    const data = this.sim.initState(this.N, mode);
    this.device.queue.writeTexture(
      { texture: this.textures[this.readIdx] },
      data,
      { bytesPerRow: this.N * 4 },
      [this.N, this.N],
    );
    // Re-init params (e.g. re-randomize centroids for k-means)
    if (this.sim.initParams) {
      this.sim.initParams(this._paramsAB, this._ctrlVals);
      this.device.queue.writeBuffer(this._paramsBuf, 0, this._paramsAB);
    }
  }

  // ------------------------------------------------------------------
  // Playback controls
  // ------------------------------------------------------------------
  start() {
    this.paused = false;
    if (this._hasStats) {
      // Async loop: readback → M-step each frame
      this._rafId = requestAnimationFrame(() => this._loopStats());
    } else {
      this._rafId = requestAnimationFrame(() => this._loop());
    }
  }

  pause() {
    this.paused = true;
    if (this._rafId != null) { cancelAnimationFrame(this._rafId); this._rafId = null; }
  }

  // Returns new paused state
  toggle() {
    this.paused ? this.start() : this.pause();
    return this.paused;
  }

  // ------------------------------------------------------------------
  // Internal: build sim-specific slider controls
  // ------------------------------------------------------------------
  _buildControlsUI(sim) {
    this.controlsEl.innerHTML = '';
    for (const ctrl of (sim.controls ?? [])) {
      const group = document.createElement('div');
      group.className = 'slider-group';

      const label = document.createElement('span');
      label.innerHTML = ctrl.label(ctrl.default);

      const input = document.createElement('input');
      input.type  = 'range';
      input.min   = ctrl.min;
      input.max   = ctrl.max;
      input.step  = ctrl.step;
      input.value = ctrl.default;
      input.style.width = (ctrl.width ?? 160) + 'px';

      input.addEventListener('input', () => {
        const v = parseFloat(input.value);
        this._ctrlVals[ctrl.id] = v;
        label.innerHTML = ctrl.label(v);
      });

      group.append(label, input);
      this.controlsEl.appendChild(group);
    }
  }

  // ------------------------------------------------------------------
  // Internal: GPU buffer writes
  // ------------------------------------------------------------------
  _flushFrameUni(sublat) {
    const { _frameUniI: I, _frameUniF: F, paint } = this;
    I[0] = sublat;
    I[1] = this.frameCount;
    I[2] = paint.active ? 1 : 0;
    I[3] = paint.type;
    F[4] = paint.radius;
    F[5] = 0;
    F[6] = paint.x;
    F[7] = paint.y;
    this.device.queue.writeBuffer(this._frameUniBuf, 0, this._frameUniAB);
  }

  _flushParams() {
    if (this._skipAutoParams || !this.sim?.writeParams) return;
    this.sim.writeParams(this._paramsAB, this._ctrlVals);
    this.device.queue.writeBuffer(this._paramsBuf, 0, this._paramsAB);
  }

  // ------------------------------------------------------------------
  // Internal: single compute dispatch
  // ------------------------------------------------------------------
  _doComputePass(sublat) {
    this._flushFrameUni(sublat);
    const enc = this.device.createCommandEncoder();
    const cp  = enc.beginComputePass();
    cp.setPipeline(this.computePipeline);
    cp.setBindGroup(0, this.computeBGs[this.readIdx]);
    cp.dispatchWorkgroups(Math.ceil(this.N / 8), Math.ceil(this.N / 8));
    cp.end();
    this.device.queue.submit([enc.finish()]);
    if (this._pingPong) this.readIdx = 1 - this.readIdx;
    this.frameCount++;
  }

  // ------------------------------------------------------------------
  // Internal: render to canvas
  // ------------------------------------------------------------------
  _doRenderPass() {
    // With pingPong: display textures[readIdx] (the freshest output).
    // Without pingPong: always display textures[1] (the dedicated dst).
    const dispIdx = this._pingPong ? this.readIdx : 1;
    const enc = this.device.createCommandEncoder();
    const rp  = enc.beginRenderPass({ colorAttachments: [{
      view:       this.gpuCtx.getCurrentTexture().createView(),
      loadOp:     'clear',
      clearValue: { r: 0.1, g: 0.1, b: 0.1, a: 1 },
      storeOp:    'store',
    }]});
    rp.setPipeline(this.displayPipeline);
    rp.setBindGroup(0, this.displayBGs[dispIdx]);
    rp.draw(3);
    rp.end();
    this.device.queue.submit([enc.finish()]);
  }

  // ------------------------------------------------------------------
  // Internal: standard synchronous RAF loop (no stats readback)
  // ------------------------------------------------------------------
  _loop() {
    if (!this.sim || this.paused) return;
    this._flushParams();
    const sweeps = this.sim.sweepsPerFrame ?? 10;
    for (let i = 0; i < sweeps; i++) {
      if (this.sim.checkerboard) {
        this._doComputePass(0);
        this._doComputePass(1);
      } else {
        this._doComputePass(0);
      }
    }
    this._doRenderPass();
    if (!this.paused) this._rafId = requestAnimationFrame(() => this._loop());
  }

  // ------------------------------------------------------------------
  // Internal: async RAF loop — runs E-step, reads back stats, runs M-step
  //
  // Flow per frame:
  //   1. Zero stats buffer
  //   2. E-step dispatch(es)  — pixels find nearest centroid, atomicAdd to stats
  //   3. copyBufferToBuffer   — stats → staging (MAP_READ) buffer
  //   4. await mapAsync        — blocks until GPU finishes step 3
  //   5. sim.onStatsReady     — CPU M-step: update centroids in paramsAB
  //   6. writeBuffer params   — upload new centroids for next frame
  //   7. Render
  // ------------------------------------------------------------------
  async _loopStats() {
    if (!this.sim || this.paused) return;

    const { device } = this;

    // 1. Zero the stats buffer before E-step
    device.queue.writeBuffer(this._statsBuf, 0, this._statsZeros);

    // 2. E-step — one or more sweeps
    const sweeps = this.sim.sweepsPerFrame ?? 1;
    for (let i = 0; i < sweeps; i++) {
      if (this.sim.checkerboard) {
        this._doComputePass(0);
        this._doComputePass(1);
      } else {
        this._doComputePass(0);
      }
    }

    // 3. Copy GPU stats → CPU-readable staging buffer
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(this._statsBuf, 0, this._statsReadBuf, 0, this._statsSize);
    device.queue.submit([enc.finish()]);

    // 4. Await GPU completion + map
    await this._statsReadBuf.mapAsync(GPUMapMode.READ);
    const statsData = this._statsReadBuf.getMappedRange().slice(0);  // copy before unmap
    this._statsReadBuf.unmap();

    // 5+6. M-step → write updated params
    if (this.sim.onStatsReady) {
      this.sim.onStatsReady(statsData, this._paramsAB, this._ctrlVals);
      device.queue.writeBuffer(this._paramsBuf, 0, this._paramsAB);
    }

    // 7. Render
    this._doRenderPass();

    if (!this.paused) this._rafId = requestAnimationFrame(() => this._loopStats());
  }

  // ------------------------------------------------------------------
  // Internal: mouse paint setup
  // ------------------------------------------------------------------
  _initPaint() {
    const { canvas } = this;
    const toTex = e => {
      const r = canvas.getBoundingClientRect();
      return {
        tx: (e.clientX - r.left) / r.width  * this.N,
        ty: (e.clientY - r.top)  / r.height * this.N,
      };
    };
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('mousedown', e => {
      const { tx, ty } = toTex(e);
      Object.assign(this.paint, { active: true, x: tx, y: ty, type: e.button === 2 ? 2 : 0 });
    });
    canvas.addEventListener('mousemove', e => {
      if (!this.paint.active) return;
      const { tx, ty } = toTex(e);
      this.paint.x = tx; this.paint.y = ty;
    });
    window.addEventListener('mouseup', () => { this.paint.active = false; });
  }
}
