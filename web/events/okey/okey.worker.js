/* ==========================================================================
   YABBY — Okey Classic Web Worker (Off-Main-Thread ONNX WASM + Exact Endgame)
   Zero COEP/COOP required (numThreads = 1, proxy = false inside Worker).
   Supports Fast (0-ply) -> Deep (hybrid_deep) progressive responses.
   ========================================================================== */
'use strict';

importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js');

const HAND_LIMIT = 5;

function popcount(m) {
  let c = 0;
  while (m) { m &= m - 1; c++; }
  return c;
}

function maskToCards(m) {
  const out = [];
  let cur = m;
  while (cur) {
    const lsb = cur & -cur;
    out.push(31 - Math.clz32(lsb));
    cur ^= lsb;
  }
  return out;
}

function scoreComboCards(c0, c1, c2) {
  if (c0 === c1 || c1 === c2 || c0 === c2) return 0;
  const col0 = (c0 / 8) | 0, val0 = (c0 % 8) + 1;
  const col1 = (c1 / 8) | 0, val1 = (c1 % 8) + 1;
  const col2 = (c2 / 8) | 0, val2 = (c2 % 8) + 1;

  if (val0 === val1 && val1 === val2) return (val0 + 1) * 10;

  let a = val0, b = val1, c = val2;
  if (a > b) { const t = a; a = b; b = t; }
  if (b > c) { const t = b; b = c; c = t; }
  if (a > b) { const t = a; a = b; b = t; }

  if (b === a + 1 && c === a + 2) {
    return (col0 === col1 && col1 === col2) ? (a + 4) * 10 : a * 10;
  }
  return 0;
}

const COMBO_MAP = new Map();
for (let c0 = 0; c0 < 24; c0++) {
  for (let c1 = c0 + 1; c1 < 24; c1++) {
    for (let c2 = c1 + 1; c2 < 24; c2++) {
      const pts = scoreComboCards(c0, c1, c2);
      if (pts > 0) COMBO_MAP.set((1 << c0) | (1 << c1) | (1 << c2), pts);
    }
  }
}

function findCombosInHand(handMask) {
  const cards = maskToCards(handMask);
  const n = cards.length;
  if (n < 3) return [];
  const found = [];
  for (let i = 0; i < n - 2; i++) {
    const bi = 1 << cards[i];
    for (let j = i + 1; j < n - 1; j++) {
      const bij = bi | (1 << cards[j]);
      for (let k = j + 1; k < n; k++) {
        const m = bij | (1 << cards[k]);
        const pts = COMBO_MAP.get(m);
        if (pts) found.push({ mask: m, pts });
      }
    }
  }
  if (found.length > 1) found.sort((a, b) => (b.pts - a.pts) || (a.mask - b.mask));
  return found;
}

function legalActions(handMask, unseenMask) {
  const acts = [];
  for (const cb of findCombosInHand(handMask)) {
    acts.push({ kind: 'combo', mask: cb.mask, points: cb.pts });
  }
  if (unseenMask !== 0) {
    let m = handMask;
    while (m) {
      const lsb = m & -m;
      acts.push({ kind: 'discard', mask: lsb, points: 0 });
      m ^= lsb;
    }
  }
  return acts;
}

function canonicalizePair(maskA, maskB) {
  let p0 = ((maskA & 0xFF) << 8) | (maskB & 0xFF);
  let p1 = (((maskA >> 8) & 0xFF) << 8) | ((maskB >> 8) & 0xFF);
  let p2 = (((maskA >> 16) & 0xFF) << 8) | ((maskB >> 16) & 0xFF);
  if (p0 > p1) { const t = p0; p0 = p1; p1 = t; }
  if (p1 > p2) { const t = p1; p1 = p2; p2 = t; }
  if (p0 > p1) { const t = p0; p0 = p1; p1 = t; }
  return p0 * 4294967296 + p1 * 65536 + p2;
}

function iterDrawMasks(uCards, k) {
  const u = uCards.length;
  if (k <= 0) return [0];
  if (k >= u) {
    let m = 0;
    for (let i = 0; i < u; i++) m |= (1 << uCards[i]);
    return [m];
  }
  if (k === 1) return uCards.map(c => 1 << c);
  const out = [];
  if (k === 2) {
    for (let i = 0; i < u - 1; i++) {
      const bi = 1 << uCards[i];
      for (let j = i + 1; j < u; j++) out.push(bi | (1 << uCards[j]));
    }
    return out;
  }
  for (let i = 0; i < u - 2; i++) {
    const bi = 1 << uCards[i];
    for (let j = i + 1; j < u - 1; j++) {
      const bij = bi | (1 << uCards[j]);
      for (let m = j + 1; m < u; m++) out.push(bij | (1 << uCards[m]));
    }
  }
  return out;
}

function hierarchyCriteria(objective) {
  if (objective === 'p_gold') return [['p_gold', 1e-3], ['p_silver', 1e-3], ['e_rem', 0]];
  if (objective === 'p_silver') return [['p_silver', 1e-3], ['p_gold', 1e-3], ['e_rem', 0]];
  if (objective === 'p_500') return [['p_500', 1e-3], ['p_gold', 1e-3], ['p_silver', 1e-3], ['e_rem', 0]];
  if (objective === 'custom') return [['p_custom', 1e-3], ['e_rem', 0]];
  return [['e_rem', 0.05], ['p_gold', 1e-3], ['p_silver', 1e-3]];
}

function selectBestHierarchical(cands, objective) {
  let alive = cands.map((_, i) => i);
  const steps = hierarchyCriteria(objective);
  for (let s = 0; s < steps.length; s++) {
    const [field, tol] = steps[s];
    let bestV = -Infinity;
    for (let i = 0; i < alive.length; i++) {
      const v = cands[alive[i]][field];
      if (v > bestV) bestV = v;
    }
    const eps = tol > 0 ? tol : 1e-9;
    alive = alive.filter(idx => cands[idx][field] >= bestV - eps);
    if (alive.length === 1) return alive[0];
  }
  return alive[0];
}

function sortEvalsHierarchical(evals, objective) {
  const rem = evals.slice();
  const ordered = [];
  while (rem.length > 0) {
    ordered.push(rem.splice(selectBestHierarchical(rem, objective), 1)[0]);
  }
  return ordered;
}

class ExactEndgameSolver {
  constructor() {
    this.eState = new Map();
    this.eAfter = new Map();
    this.tState = new Map();
    this.tAfter = new Map();
  }
  clear() {
    this.eState.clear(); this.eAfter.clear();
    this.tState.clear(); this.tAfter.clear();
  }
  solveEState(handMask, unseenMask) {
    if (popcount(handMask) + popcount(unseenMask) < 3) return 0;
    const key = canonicalizePair(handMask, unseenMask);
    const cached = this.eState.get(key);
    if (cached !== undefined) return cached;

    let best = 0;
    const combos = findCombosInHand(handMask);
    for (let i = 0; i < combos.length; i++) {
      const val = combos[i].pts + this.solveEAfter(handMask ^ combos[i].mask, unseenMask);
      if (val > best) best = val;
    }
    if (unseenMask !== 0) {
      let m = handMask;
      while (m) {
        const lsb = m & -m;
        const val = this.solveEAfter(handMask ^ lsb, unseenMask);
        if (val > best) best = val;
        m ^= lsb;
      }
    }
    this.eState.set(key, best);
    return best;
  }
  solveEAfter(keptMask, unseenMask) {
    if (unseenMask === 0) return popcount(keptMask) < 3 ? 0 : this.solveEState(keptMask, 0);
    const key = canonicalizePair(keptMask, unseenMask);
    const cached = this.eAfter.get(key);
    if (cached !== undefined) return cached;

    const need = HAND_LIMIT - popcount(keptMask);
    const uCards = maskToCards(unseenMask);
    const u = uCards.length;
    const drawK = need < u ? need : u;

    let res = 0;
    if (drawK <= 0) res = this.solveEState(keptMask, unseenMask);
    else if (drawK === u) res = this.solveEState(keptMask | unseenMask, 0);
    else {
      const draws = iterDrawMasks(uCards, drawK);
      let total = 0;
      for (let i = 0; i < draws.length; i++) total += this.solveEState(keptMask | draws[i], unseenMask ^ draws[i]);
      res = total / draws.length;
    }
    this.eAfter.set(key, res);
    return res;
  }
  solveTState(handMask, unseenMask, remNeeded) {
    if (remNeeded <= 0) return 1.0;
    const nAlive = popcount(handMask) + popcount(unseenMask);
    if (remNeeded > ((nAlive / 3) | 0) * 100) return 0.0;

    const ckey = canonicalizePair(handMask, unseenMask);
    let inner = this.tState.get(remNeeded);
    if (inner !== undefined) {
      const cached = inner.get(ckey);
      if (cached !== undefined) return cached;
    } else {
      inner = new Map();
      this.tState.set(remNeeded, inner);
    }

    let best = 0.0;
    const combos = findCombosInHand(handMask);
    for (let i = 0; i < combos.length; i++) {
      const nextRem = remNeeded - combos[i].pts;
      if (nextRem <= 0) { best = 1.0; break; }
      const val = this.solveTAfter(handMask ^ combos[i].mask, unseenMask, nextRem);
      if (val > best) { best = val; if (best >= 1.0 - 1e-12) { best = 1.0; break; } }
    }
    if (best < 1.0 && unseenMask !== 0 && remNeeded <= (((nAlive - 1) / 3) | 0) * 100) {
      let m = handMask;
      while (m) {
        const lsb = m & -m;
        const val = this.solveTAfter(handMask ^ lsb, unseenMask, remNeeded);
        if (val > best) { best = val; if (best >= 1.0 - 1e-12) { best = 1.0; break; } }
        m ^= lsb;
      }
    }
    inner.set(ckey, best);
    return best;
  }
  solveTAfter(keptMask, unseenMask, remNeeded) {
    if (remNeeded <= 0) return 1.0;
    const nAlive = popcount(keptMask) + popcount(unseenMask);
    if (remNeeded > ((nAlive / 3) | 0) * 100) return 0.0;
    if (unseenMask === 0) return this.solveTState(keptMask, 0, remNeeded);

    const ckey = canonicalizePair(keptMask, unseenMask);
    let inner = this.tAfter.get(remNeeded);
    if (inner !== undefined) {
      const cached = inner.get(ckey);
      if (cached !== undefined) return cached;
    } else {
      inner = new Map();
      this.tAfter.set(remNeeded, inner);
    }

    const need = HAND_LIMIT - popcount(keptMask);
    const uCards = maskToCards(unseenMask);
    const u = uCards.length;
    const drawK = need < u ? need : u;

    let res = 0.0;
    if (drawK <= 0) res = this.solveTState(keptMask, unseenMask, remNeeded);
    else if (drawK === u) res = this.solveTState(keptMask | unseenMask, 0, remNeeded);
    else {
      const draws = iterDrawMasks(uCards, drawK);
      let total = 0.0;
      for (let i = 0; i < draws.length; i++) total += this.solveTState(keptMask | draws[i], unseenMask ^ draws[i], remNeeded);
      res = total / draws.length;
    }
    inner.set(ckey, res);
    return res;
  }
  rankActions(handMask, unseenMask, currentScore, objective, customTarget) {
    if (this.eState.size > 60000 || this.tState.size > 40) this.clear();
    const acts = legalActions(handMask, unseenMask);
    const evals = acts.map(act => {
      const kept = handMask ^ act.mask;
      const ns = currentScore + act.points;
      const e_rem = act.points + this.solveEAfter(kept, unseenMask);
      const p_gold = this.solveTAfter(kept, unseenMask, Math.max(0, 400 - ns));
      const p_silver = this.solveTAfter(kept, unseenMask, Math.max(0, 300 - ns));
      const p_500 = objective === 'p_500' ? this.solveTAfter(kept, unseenMask, Math.max(0, 500 - ns)) : 0.0;
      const p_custom = objective === 'custom' ? this.solveTAfter(kept, unseenMask, Math.max(0, customTarget - ns)) : p_gold;
      const primary =
        objective === 'e_rem' ? e_rem :
        objective === 'p_gold' ? p_gold :
        objective === 'p_silver' ? p_silver :
        objective === 'p_500' ? p_500 : p_custom;
      return { action: act, primary, e_rem, p_gold, p_silver, p_500, p_custom };
    });
    return sortEvalsHierarchical(evals, objective);
  }
}

const exactSolver = new ExactEndgameSolver();
let session = null;

function lookupThresh(out57, off, rem) {
  if (rem <= 0) return 1.0;
  if (rem > 560) return 0.0;
  return Math.min(1.0, Math.max(0.0, out57[off + Math.ceil(rem / 10) - 1]));
}

async function runBatch(pairs) {
  const N = pairs.length;
  if (N === 0) return new Float32Array(0);
  const input = new Float32Array(N * 48);
  for (let i = 0; i < N; i++) {
    const kept = pairs[i][0], unseen = pairs[i][1], off = i * 48;
    for (let b = 0; b < 24; b++) {
      if ((kept >> b) & 1) input[off + b] = 1.0;
      if ((unseen >> b) & 1) input[off + 24 + b] = 1.0;
    }
  }
  const res = await session.run({ state: new ort.Tensor('float32', input, [N, 48]) });
  return res.values.data;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleCrn3Draws(uCards, count, seed) {
  const u = uCards.length;
  const rng = mulberry32(seed);
  const seen = new Set();
  const out = [];
  let guard = 0;
  const maxAttempts = count * 12;
  while (out.length < count && guard++ < maxAttempts) {
    const i = Math.floor(rng() * u);
    let j = Math.floor(rng() * (u - 1));
    if (j >= i) j++;
    let k = Math.floor(rng() * (u - 2));
    const a = Math.min(i, j), b = Math.max(i, j);
    if (k >= a) k++;
    if (k >= b) k++;
    const m = (1 << uCards[i]) | (1 << uCards[j]) | (1 << uCards[k]);
    if (!seen.has(m)) {
      seen.add(m);
      out.push(m);
    }
  }
  return out;
}

async function rankActionsNeural(handMask, unseenMask, currentScore, objective, customTarget, deepMode) {
  const acts = legalActions(handMask, unseenMask);
  if (acts.length === 0) return [];

  let evals = [];
  if (!deepMode) {
    const out = await runBatch(acts.map(a => [handMask ^ a.mask, unseenMask]));
    evals = acts.map((act, i) => {
      const ns = currentScore + act.points, off = i * 57;
      const p_gold = lookupThresh(out, off, 400 - ns);
      const p_silver = lookupThresh(out, off, 300 - ns);
      const p_500 = lookupThresh(out, off, 500 - ns);
      const p_custom = lookupThresh(out, off, customTarget - ns);
      const e_rem = act.points + Math.max(0.0, out[off + 56]);
      const primary =
        objective === 'e_rem' ? e_rem :
        objective === 'p_gold' ? p_gold :
        objective === 'p_silver' ? p_silver :
        objective === 'p_500' ? p_500 : p_custom;
      return { action: act, primary, e_rem, p_gold, p_silver, p_500, p_custom };
    });
  } else {
    const uCards = maskToCards(unseenMask);
    const u = uCards.length;
    const flatPairs = [];
    const dedupMap = new Map();
    const actBranches = [];

    const crnSeed = (handMask ^ Math.imul(unseenMask, 2654435761)) >>> 0;
    const sharedComboDraws = u > 9 ? sampleCrn3Draws(uCards, 48, crnSeed) : null;

    for (let a = 0; a < acts.length; a++) {
      const act = acts[a];
      const kept = handMask ^ act.mask;
      const ns = currentScore + act.points;
      const drawK = Math.min(HAND_LIMIT - popcount(kept), u);
      let draws;
      if (drawK <= 0) {
        draws = [0];
      } else if (act.kind === 'discard' || drawK < 3 || u <= 9 || drawK >= u) {
        draws = iterDrawMasks(uCards, drawK);
      } else {
        draws = sharedComboDraws;
      }

      const branches = [];
      for (let d = 0; d < draws.length; d++) {
        const nh = kept | draws[d], nu = unseenMask ^ draws[d];
        const nActs = legalActions(nh, nu);
        const refs = [];
        for (let na = 0; na < nActs.length; na++) {
          const kept2 = nh ^ nActs[na].mask;
          const ckey = canonicalizePair(kept2, nu);
          let idx = dedupMap.get(ckey);
          if (idx === undefined) {
            idx = flatPairs.length;
            dedupMap.set(ckey, idx);
            flatPairs.push([kept2, nu]);
          }
          refs.push({ pts: nActs[na].points, idx });
        }
        branches.push({ ns, refs });
      }
      actBranches.push({ act, branches });
    }

    const out = await runBatch(flatPairs);
    evals = actBranches.map(({ act, branches }) => {
      let sG = 0, sS = 0, s5 = 0, sC = 0, sE = 0;
      for (let b = 0; b < branches.length; b++) {
        const { ns, refs } = branches[b];
        if (refs.length === 0) {
          sG += ns >= 400 ? 1 : 0; sS += ns >= 300 ? 1 : 0;
          s5 += ns >= 500 ? 1 : 0; sC += ns >= customTarget ? 1 : 0;
          continue;
        }
        let bG = 0, bS = 0, b5 = 0, bC = 0, bE = 0;
        for (let r = 0; r < refs.length; r++) {
          const off = refs[r].idx * 57, ns2 = ns + refs[r].pts;
          const g = lookupThresh(out, off, 400 - ns2);
          const s = lookupThresh(out, off, 300 - ns2);
          const f = lookupThresh(out, off, 500 - ns2);
          const c = lookupThresh(out, off, customTarget - ns2);
          const e = refs[r].pts + Math.max(0.0, out[off + 56]);
          if (g > bG) bG = g; if (s > bS) bS = s; if (f > b5) b5 = f;
          if (c > bC) bC = c; if (e > bE) bE = e;
        }
        sG += bG; sS += bS; s5 += b5; sC += bC; sE += bE;
      }
      const nb = branches.length;
      const p_gold = sG / nb, p_silver = sS / nb, p_500 = s5 / nb, p_custom = sC / nb;
      const e_rem = act.points + sE / nb;
      const primary =
        objective === 'e_rem' ? e_rem :
        objective === 'p_gold' ? p_gold :
        objective === 'p_silver' ? p_silver :
        objective === 'p_500' ? p_500 : p_custom;
      return { action: act, primary, e_rem, p_gold, p_silver, p_500, p_custom };
    });
  }
  return sortEvalsHierarchical(evals, objective);
}

let latestRequestId = 0;

self.onmessage = async (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === 'init') {
    try {
      const cdnBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
      ort.env.wasm.wasmPaths = {
        mjs: cdnBase + 'ort-wasm-simd-threaded.mjs',
        wasm: cdnBase + 'ort-wasm-simd-threaded.wasm',
      };
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      session = await ort.InferenceSession.create(msg.modelUrl || './yabby_okey.onnx', {
        executionProviders: ['wasm'],
      });
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
    }
    return;
  }

  if (msg.type === 'rank') {
    const reqId = msg.requestId;
    latestRequestId = reqId;
    const t0 = performance.now();
    try {
      const u = popcount(msg.unseenMask);
      if (u <= msg.exactLimit) {
        const ranked = exactSolver.rankActions(
          msg.handMask, msg.unseenMask, msg.currentScore, msg.objective, msg.customTarget
        );
        if (reqId === latestRequestId) {
          self.postMessage({
            type: 'result',
            requestId: reqId,
            ranked,
            isExact: true,
            phase: 'final',
            dt: performance.now() - t0,
          });
        }
        return;
      }

      if (!session) {
        self.postMessage({ type: 'result', requestId: reqId, ranked: [], isExact: false, phase: 'final', dt: 0 });
        return;
      }

      if (msg.deepMode) {
        // Phase 1: Instant 0-ply recommendation (~3 ms)
        const fastRanked = await rankActionsNeural(
          msg.handMask, msg.unseenMask, msg.currentScore, msg.objective, msg.customTarget, false
        );
        if (reqId !== latestRequestId) return;
        self.postMessage({
          type: 'result',
          requestId: reqId,
          ranked: fastRanked,
          isExact: false,
          phase: 'fast',
          dt: performance.now() - t0,
        });

        // Phase 2: Deep hybrid_deep refinement
        const deepRanked = await rankActionsNeural(
          msg.handMask, msg.unseenMask, msg.currentScore, msg.objective, msg.customTarget, true
        );
        if (reqId !== latestRequestId) return;
        self.postMessage({
          type: 'result',
          requestId: reqId,
          ranked: deepRanked,
          isExact: false,
          phase: 'final',
          dt: performance.now() - t0,
        });
      } else {
        const ranked = await rankActionsNeural(
          msg.handMask, msg.unseenMask, msg.currentScore, msg.objective, msg.customTarget, false
        );
        if (reqId !== latestRequestId) return;
        self.postMessage({
          type: 'result',
          requestId: reqId,
          ranked,
          isExact: false,
          phase: 'final',
          dt: performance.now() - t0,
        });
      }
    } catch (err) {
      if (reqId === latestRequestId) {
        self.postMessage({ type: 'rank_error', requestId: reqId, message: String(err && err.message ? err.message : err) });
      }
    }
  }
};
