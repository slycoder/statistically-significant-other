import { PixelSim }                       from './framework.js';
import { isingMetropolis, isingMeanfield } from './sims/ising.js';
import { kmeans }                          from './sims/kmeans.js';

async function main() {
  const canvas     = document.getElementById('canvas');
  const simCtrlsEl = document.getElementById('sim-controls');
  const spfEl      = document.getElementById('spf');

  if (!navigator.gpu) {
    document.body.innerHTML = `<p style="color:#f88;font-family:monospace;padding:2rem">
      WebGPU not available. Try Chrome 113+, Edge 113+, or Safari 18+.<br>
      On Chrome: chrome://flags/#enable-unsafe-webgpu
    </p>`;
    return;
  }

  const ps = new PixelSim(canvas, simCtrlsEl);
  try {
    await ps.init();
  } catch (e) {
    document.body.innerHTML = `<p style="color:#f88;font-family:monospace;padding:2rem">
      Error: ${e.message}
    </p>`;
    return;
  }

  // --- Sim selector ---
  const sims    = [isingMetropolis, isingMeanfield, kmeans];
  const simBtns = document.querySelectorAll('.sim-btn');

  async function selectSim(idx) {
    simBtns.forEach((b, i) => b.classList.toggle('active', i === idx));
    await ps.setSim(sims[idx]);
    spfEl.textContent = sims[idx].sweepsPerFrame;
  }

  simBtns.forEach((btn, i) => btn.addEventListener('click', () => selectSim(i)));

  // --- Global controls ---
  document.getElementById('resetHot').addEventListener('click',  () => ps.resetState('hot'));
  document.getElementById('resetCold').addEventListener('click', () => ps.resetState('cold'));

  const pauseBtn = document.getElementById('pauseBtn');
  pauseBtn.addEventListener('click', () => {
    const nowPaused = ps.toggle();
    pauseBtn.textContent = nowPaused ? 'Resume' : 'Pause';
  });

  // --- Start with Mean-field (index 1) ---
  await selectSim(1);
}

main();
