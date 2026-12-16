/* ==========================================================================
   YABBY // 倚天2 — Kralı Yakala Pure Rules, Bayes & CRN Rollout Engine
   Shared by index.html (main thread) and krali-yakala.worker.js (Worker).
   Expects global WEIGHTS object (synced 1:1 from index.html).
   ========================================================================== */
const KING_VAL = 6;
const CARD_COUNTS = [0, 7, 4, 5, 5, 3, 1];
const CARD_POINTS = [0, 10, 20, 30, 40, 50, 100];
const NON5_VALUES = [1, 2, 3, 4, 6];
const HAND_SEQUENCE = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6];
const ROW_LABELS = ["A", "B", "C", "D", "E"];

const NBR8 = new Int32Array(25);
for (let c = 0; c < 25; c++) {
  const r = (c / 5) | 0, col = c % 5;
  let m = 0;
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      if (dr === 0 && dc === 0) continue;
      const nr = r + dr, nc = col + dc;
      if (nr >= 0 && nr < 5 && nc >= 0 && nc < 5) m |= 1 << (nr * 5 + nc);
    }
  }
  NBR8[c] = m;
}

const BINGO_LINES = new Int32Array(12);
for (let r = 0; r < 5; r++) {
  let m = 0;
  for (let col = 0; col < 5; col++) m |= 1 << (r * 5 + col);
  BINGO_LINES[r] = m;
}
for (let col = 0; col < 5; col++) {
  let m = 0;
  for (let r = 0; r < 5; r++) m |= 1 << (r * 5 + col);
  BINGO_LINES[5 + col] = m;
}
let md = 0, ad = 0;
for (let i = 0; i < 5; i++) {
  md |= 1 << (i * 5 + i);
  ad |= 1 << (i * 5 + (4 - i));
}
BINGO_LINES[10] = md;
BINGO_LINES[11] = ad;

const CELL_LINES = Array.from({ length: 25 }, (_, c) => {
  const arr = [];
  for (let li = 0; li < 12; li++) if ((BINGO_LINES[li] >> c) & 1) arr.push(li);
  return arr;
});

const ALL_TRIPLES = new Int32Array(2300);
{
  let idx = 0;
  for (let i = 0; i < 23; i++) {
    const bi = 1 << i;
    for (let j = i + 1; j < 24; j++) {
      const bij = bi | (1 << j);
      for (let k = j + 1; k < 25; k++) {
        ALL_TRIPLES[idx++] = bij | (1 << k);
      }
    }
  }
}

function cellCoord(c) {
  return `${ROW_LABELS[(c / 5) | 0]}${(c % 5) + 1}`;
}
function cellDesc(c) {
  return `${cellCoord(c)} (Satır ${((c / 5) | 0) + 1}, Sütun ${(c % 5) + 1})`;
}
function valLabel(v) {
  return v === KING_VAL ? "K" : String(v);
}
function popcount(m) {
  let c = 0;
  while (m) { m &= m - 1; c++; }
  return c;
}
function bingoLinesCompleted(cap, cell) {
  if ((cap >> cell) & 1) return 0;
  const nm = cap | (1 << cell);
  let cnt = 0;
  const lines = CELL_LINES[cell];
  for (let i = 0; i < lines.length; i++) {
    const lm = BINGO_LINES[lines[i]];
    if ((nm & lm) === lm) cnt++;
  }
  return cnt;
}
function bingoBonus(cap, cell) {
  return 10 * bingoLinesCompleted(cap, cell);
}
function nearBingoCount(cap, cell) {
  let cnt = 0;
  const lines = CELL_LINES[cell];
  for (let i = 0; i < lines.length; i++) {
    if (popcount(cap & BINGO_LINES[lines[i]]) === 3) cnt++;
  }
  return cnt;
}
function chestTier(score) {
  if (score <= 0) return { label: "Ödülsüz", cls: "tier-Odulsuz" };
  if (score < 400) return { label: "Bronz", cls: "tier-Bronz" };
  if (score < 550) return { label: "Gümüş", cls: "tier-Gumus" };
  return { label: score >= 650 ? "Altın ★" : "Altın", cls: "tier-Altin" };
}

// Mulberry32 PRNG (exact 32-bit match with Python)
function createMulberry32(seed) {
  let s = seed >>> 0;
  return {
    nextU32() {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), s | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0);
    },
    nextFloat() {
      return this.nextU32() / 4294967296;
    },
    randrange(n) {
      return Math.floor(this.nextFloat() * n);
    },
    shuffle(arr) {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = this.randrange(i + 1);
        const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
      }
    }
  };
}

function generateRandomBoard(seed) {
  const rng = createMulberry32(seed);
  const deck = [];
  for (let v = 1; v <= 6; v++) {
    for (let k = 0; k < CARD_COUNTS[v]; k++) deck.push(v);
  }
  rng.shuffle(deck);
  return deck;
}

function stateHash(st) {
  let h = (0x9E3779B9 ^ Math.imul(st.handIdx, 0x85EBCA6B) ^ Math.imul(st.score, 0xC2B2AE35)) >>> 0;
  h = Math.imul(h ^ st.capturedMask, 0x27D4EB2D) >>> 0;
  for (let c = 0; c < 25; c++) {
    const kv = st.knownVal[c];
    const fl = st.flash[c];
    const code = (kv === null ? 0 : kv) | ((fl === null ? 0 : (fl ? 2 : 1)) << 3);
    if (code) h = ((((h << 5) | (h >>> 27)) ^ (code + c * 31)) >>> 0);
  }
  return h >>> 0;
}

function applyObs(st, cell, val, hasFlash) {
  if (st.done || st.handIdx >= HAND_SEQUENCE.length) return { pts: 0, captured: false, burned: false };
  if ((st.capturedMask >> cell) & 1) return { pts: 0, captured: false, burned: false };
  const hand = HAND_SEQUENCE[st.handIdx];
  st.knownVal[cell] = val;
  st.flash[cell] = !!hasFlash;

  if (hand === KING_VAL) {
    if (val === KING_VAL) {
      const pts = 100 + bingoBonus(st.capturedMask, cell);
      st.capturedMask |= 1 << cell;
      st.score += pts;
      st.handIdx++;
      st.done = true;
      return { pts, captured: true, burned: true };
    }
    st.handIdx++;
    st.done = true;
    return { pts: 0, captured: false, burned: true };
  }

  if (hand === 5 && hasFlash) {
    st.handIdx++;
    if (st.handIdx >= HAND_SEQUENCE.length) st.done = true;
    return { pts: 0, captured: false, burned: true };
  }

  if (hand > val) {
    const pts = CARD_POINTS[val] + bingoBonus(st.capturedMask, cell);
    st.capturedMask |= 1 << cell;
    st.score += pts;
    return { pts, captured: true, burned: false };
  } else if (hand === val) {
    const pts = CARD_POINTS[val] + bingoBonus(st.capturedMask, cell);
    st.capturedMask |= 1 << cell;
    st.score += pts;
    st.handIdx++;
    if (st.handIdx >= HAND_SEQUENCE.length) st.done = true;
    return { pts, captured: true, burned: true };
  } else {
    st.handIdx++;
    if (st.handIdx >= HAND_SEQUENCE.length) st.done = true;
    return { pts: 0, captured: false, burned: true };
  }
}

function filterTriples(knownVal, flash, prevTriples) {
  const src = prevTriples || ALL_TRIPLES;
  let must5 = 0, forbid5 = 0;
  const flTrue = [];
  for (let c = 0; c < 25; c++) {
    const kv = knownVal[c];
    if (kv !== null) {
      if (kv === 5) must5 |= 1 << c;
      else forbid5 |= 1 << c;
    }
    const fl = flash[c];
    if (fl === false) forbid5 |= NBR8[c];
    else if (fl === true) flTrue.push(NBR8[c]);
  }
  const out = [];
  const flLen = flTrue.length;
  for (let i = 0; i < src.length; i++) {
    const t = src[i];
    if ((t & must5) !== must5 || (t & forbid5) !== 0) continue;
    let ok = true;
    for (let k = 0; k < flLen; k++) {
      if ((t & flTrue[k]) === 0) { ok = false; break; }
    }
    if (ok) out.push(t);
  }
  return out;
}

function computeBelief(knownVal, flash, prevTriples) {
  const valid = filterTriples(knownVal, flash, prevTriples);
  const nValid = valid.length;
  const remNon5 = [0, 7, 4, 5, 5, 0, 1];
  const unknownCells = [];
  let kingCell = -1;
  for (let c = 0; c < 25; c++) {
    const kv = knownVal[c];
    if (kv === null) unknownCells.push(c);
    else {
      if (kv === KING_VAL) kingCell = c;
      if (kv !== 5 && remNon5[kv] > 0) remNon5[kv]--;
    }
  }
  const totalRemNon5 = remNon5[1] + remNon5[2] + remNon5[3] + remNon5[4] + remNon5[6];

  const pFive = new Float64Array(25);
  const pIso5 = new Float64Array(25);
  const pTrap5 = new Float64Array(25);
  const pSafeNon5 = new Float64Array(25);

  if (nValid > 0) {
    const invN = 1 / nValid;
    for (let i = 0; i < nValid; i++) {
      const t = valid[i];
      for (let c = 0; c < 25; c++) {
        const is5 = (t >> c) & 1;
        const tr = (t & NBR8[c]) !== 0;
        if (is5) {
          pFive[c]++;
          if (!tr) pIso5[c]++;
        }
        if (tr) pTrap5[c]++;
        else if (!is5) pSafeNon5[c]++;
      }
    }
    for (let c = 0; c < 25; c++) {
      pFive[c] *= invN;
      pIso5[c] *= invN;
      pTrap5[c] *= invN;
      pSafeNon5[c] *= invN;
    }
  }

  const pVal = Array.from({ length: 25 }, () => new Float64Array(7));
  const pValSafe = Array.from({ length: 25 }, () => new Float64Array(7));
  const pValTrap = Array.from({ length: 25 }, () => new Float64Array(7));
  const invNon5 = totalRemNon5 > 0 ? 1 / totalRemNon5 : 0;

  for (let c = 0; c < 25; c++) {
    const kv = knownVal[c];
    if (kv !== null) {
      pVal[c][kv] = 1;
      if (kv === 5) {
        pValSafe[c][5] = pIso5[c];
        pValTrap[c][5] = Math.max(0, pFive[c] - pIso5[c]);
      } else {
        pValSafe[c][kv] = 1 - pTrap5[c];
        pValTrap[c][kv] = pTrap5[c];
      }
    } else {
      const pf = pFive[c], ps = pSafeNon5[c];
      const ptNon5 = Math.max(0, 1 - pf - ps);
      const non5Prob = 1 - pf;
      pVal[c][5] = pf;
      pValSafe[c][5] = pIso5[c];
      pValTrap[c][5] = Math.max(0, pf - pIso5[c]);
      for (let k = 0; k < NON5_VALUES.length; k++) {
        const v = NON5_VALUES[k];
        const frac = remNon5[v] * invNon5;
        pVal[c][v] = non5Prob * frac;
        pValSafe[c][v] = ps * frac;
        pValTrap[c][v] = ptNon5 * frac;
      }
    }
  }

  return {
    valid, nValid, pFive, pIso5, pTrap5, pSafeNon5,
    pVal, pValSafe, pValTrap, remNon5, totalRemNon5, unknownCells, kingCell
  };
}

function entropyGainsAll(valid) {
  const out = new Float64Array(25);
  const n = valid.length;
  if (n <= 1) return out;
  const invN = 1 / n;
  const log2 = Math.log2;
  for (let c = 0; c < 25; c++) {
    const bit = 1 << c, nm = NBR8[c];
    let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (let i = 0; i < n; i++) {
      const t = valid[i];
      const is5 = (t & bit) !== 0;
      const fl = (t & nm) !== 0;
      if (is5) { if (fl) c3++; else c2++; }
      else { if (fl) c1++; else c0++; }
    }
    let g = 0;
    if (c0) { const p = c0 * invN; g -= p * log2(p); }
    if (c1) { const p = c1 * invN; g -= p * log2(p); }
    if (c2) { const p = c2 * invN; g -= p * log2(p); }
    if (c3) { const p = c3 * invN; g -= p * log2(p); }
    out[c] = g;
  }
  return out;
}

// =========================================================================
// 3. EXACT 5->K OPTIMAL STOPPING DP + FAST BELIEF + NON-PEEKING CRN ROLLOUT
// =========================================================================
function cmpKey(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}
function objKey(obj, pg, ps, p65, es, tie = 0) {
  if (obj === "p_gold") return [pg, ps, es, tie];
  if (obj === "p_silver") return [ps, pg, es, tie];
  return [es, p65, pg, tie];
}

function nCr(n, k) {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let res = 1;
  const kk = Math.min(k, n - k);
  for (let i = 1; i <= kk; i++) res = (res * (n - kk + i)) / i;
  return res;
}

function exactKnapsack1234(pool, maxK) {
  const n = pool.length;
  const limit = Math.min(maxK, n);
  const dp = Array.from({ length: limit + 1 }, () => new Map());
  dp[0].set(0, 1);
  for (let idx = 0; idx < n; idx++) {
    const val = pool[idx];
    const hi = Math.min(idx + 1, limit);
    for (let j = hi; j >= 1; j--) {
      const prev = dp[j - 1], cur = dp[j];
      for (const [s, cnt] of prev.entries()) {
        const ns = s + val;
        cur.set(ns, (cur.get(ns) || 0) + cnt);
      }
    }
  }
  const out = [];
  for (let k = 0; k <= limit; k++) {
    const denom = nCr(n, k);
    const inv = denom > 0 ? 1 / denom : 0;
    const m = new Map();
    for (const [s, cnt] of dp[k].entries()) m.set(s, cnt * inv);
    out.push(m);
  }
  return out;
}

function bestKingMetrics(score, cap, bel, obj) {
  if (bel.kingCell !== -1 && !((cap >> bel.kingCell) & 1)) {
    const kc = bel.kingCell;
    const fin = score + 100 + bingoBonus(cap, kc);
    return {
      cell: kc, pGold: fin >= 550 ? 1 : 0, pSilver: fin >= 400 ? 1 : 0,
      p650: fin >= 650 ? 1 : 0, eScore: fin, reason: "Kesin K"
    };
  }
  let best = null, bestK = null;
  for (let u = 0; u < 25; u++) {
    if ((cap >> u) & 1) continue;
    const pk = bel.pVal[u][KING_VAL];
    const win = score + 100 + bingoBonus(cap, u);
    const pg = pk * (win >= 550 ? 1 : 0) + (1 - pk) * (score >= 550 ? 1 : 0);
    const ps = pk * (win >= 400 ? 1 : 0) + (1 - pk) * (score >= 400 ? 1 : 0);
    const p65 = pk * (win >= 650 ? 1 : 0) + (1 - pk) * (score >= 650 ? 1 : 0);
    const es = score + pk * (win - score);
    const key = objKey(obj, pg, ps, p65, es, pk);
    if (!bestK || cmpKey(key, bestK) > 0) {
      bestK = key;
      best = { cell: u, pGold: pg, pSilver: ps, p650: p65, eScore: es, reason: "K Tahmini" };
    }
  }
  return best;
}

function evalHand5KKnownRisky(u, score, cap, bel, iso5Cells, kc) {
  const pTrap = bel.pTrap5[u], pIso = bel.pIso5[u];
  let pg = 0, ps = 0, p65 = 0, es = 0;
  if (pTrap > 0) {
    const st = score + 100 + bingoBonus(cap, kc);
    if (st >= 550) pg += pTrap;
    if (st >= 400) ps += pTrap;
    if (st >= 650) p65 += pTrap;
    es += pTrap * st;
  }
  const bU = bingoBonus(cap, u);
  const mU = cap | (1 << u);
  if (pIso > 0) {
    const si = score + 50 + bU + 100 + bingoBonus(mU, kc);
    if (si >= 550) pg += pIso;
    if (si >= 400) ps += pIso;
    if (si >= 650) p65 += pIso;
    es += pIso * si;
  }
  let bestIsoGain = 0;
  for (const ic of iso5Cells) {
    if (ic === u) continue;
    const g = 50 + bingoBonus(mU, ic) + bingoBonus(mU | (1 << ic), kc);
    if (g > bestIsoGain) bestIsoGain = g;
  }
  const follow = bestIsoGain > 0 ? bestIsoGain + 100 : 100 + bingoBonus(mU, kc);
  for (let v = 1; v <= 4; v++) {
    const pv = bel.pValSafe[u][v];
    if (pv <= 0) continue;
    const sv = score + CARD_POINTS[v] + bU + follow;
    if (sv >= 550) pg += pv;
    if (sv >= 400) ps += pv;
    if (sv >= 650) p65 += pv;
    es += pv * sv;
  }
  return { pg, ps, p65, es };
}

function solveHand5Exact(st, bel, obj) {
  const score = st.score, cap = st.capturedMask;
  // 1. Free sweeps
  let bestFree = -1, bestFreeScore = -1;
  for (let c = 0; c < 25; c++) {
    if ((cap >> c) & 1) continue;
    const kv = st.knownVal[c];
    if (kv !== null && kv <= 4 && bel.pTrap5[c] === 0) {
      const sc = bingoBonus(cap, c) * 100 + kv * 10 + CELL_LINES[c].length;
      if (sc > bestFreeScore) { bestFreeScore = sc; bestFree = c; }
    }
  }
  if (bestFree !== -1) {
    const pts = CARD_POINTS[st.knownVal[bestFree]] + bingoBonus(cap, bestFree);
    return {
      cell: bestFree, pGold: score + pts >= 550 ? 1 : 0, pSilver: score + pts >= 400 ? 1 : 0,
      p650: score + pts >= 650 ? 1 : 0, eScore: score + pts, reason: "5-Bedava Süpürme"
    };
  }

  const safeUnk = [], iso5Known = [];
  for (let c = 0; c < 25; c++) {
    if ((cap >> c) & 1) continue;
    if (bel.pIso5[c] >= 0.999999) iso5Known.push(c);
    else if (st.knownVal[c] === null && bel.pTrap5[c] === 0 && bel.pFive[c] === 0) safeUnk.push(c);
  }
  iso5Known.sort((a, b) => (bingoBonus(cap, b) - bingoBonus(cap, a)) || (CELL_LINES[b].length - CELL_LINES[a].length));

  // 2. K known
  if (bel.kingCell !== -1 && !((cap >> bel.kingCell) & 1)) {
    const kc = bel.kingCell;
    if (safeUnk.length > 0) {
      const ent = safeUnk.length > 1 && bel.nValid > 1 ? entropyGainsAll(bel.valid) : new Float64Array(25);
      safeUnk.sort((a, b) => (bingoBonus(cap, b) - bingoBonus(cap, a)) || (ent[b] - ent[a]) || (CELL_LINES[b].length - CELL_LINES[a].length));
      const u = safeUnk[0];
      let expU = 0;
      for (let v = 1; v <= 4; v++) expU += bel.pVal[u][v] * CARD_POINTS[v];
      const base = score + expU + bingoBonus(cap, u) + 100 + (iso5Known.length ? 50 : 0);
      return {
        cell: u, pGold: base >= 550 ? 1 : 0, pSilver: base >= 400 ? 1 : 0,
        p650: base >= 650 ? 1 : 0, eScore: base, reason: "5-Güvenli Süpürme (K Biliniyor)"
      };
    }
    let best = null, bestK = null;
    if (iso5Known.length > 0) {
      const ic = iso5Known[0];
      const fin = score + 50 + bingoBonus(cap, ic) + 100 + bingoBonus(cap | (1 << ic), kc);
      const pg = fin >= 550 ? 1 : 0, ps = fin >= 400 ? 1 : 0, p65 = fin >= 650 ? 1 : 0;
      bestK = objKey(obj, pg, ps, p65, fin, 1);
      best = { cell: ic, pGold: pg, pSilver: ps, p650: p65, eScore: fin, reason: "İzole 5 + Kesin K" };
    }
    for (let u = 0; u < 25; u++) {
      if (((cap >> u) & 1) || u === kc || iso5Known.includes(u)) continue;
      const r = evalHand5KKnownRisky(u, score, cap, bel, iso5Known, kc);
      const key = objKey(obj, r.pg, r.ps, r.p65, r.es, 1 - bel.pTrap5[u]);
      if (!bestK || cmpKey(key, bestK) > 0) {
        bestK = key;
        best = { cell: u, pGold: r.pg, pSilver: r.ps, p650: r.p65, eScore: r.es, reason: "5-Riskli Değerlendirme" };
      }
    }
    if (best) return best;
    const fin = score + 100 + bingoBonus(cap, kc);
    return { cell: kc, pGold: fin >= 550 ? 1 : 0, pSilver: fin >= 400 ? 1 : 0, p650: fin >= 650 ? 1 : 0, eScore: fin, reason: "Son Kare K" };
  }

  // 3. K unknown: Exact Optimal Stopping + 1D Knapsack DP
  const ent = safeUnk.length > 1 && bel.nValid > 1 ? entropyGainsAll(bel.valid) : new Float64Array(25);
  const ordered = [], rem = safeUnk.slice();
  let simMask = cap;
  const cumBingo = [0], stepKBingo = [], masksAfter = [cap];
  while (rem.length > 0) {
    rem.sort((a, b) => (bingoBonus(simMask, b) - bingoBonus(simMask, a)) || (CELL_LINES[b].length - CELL_LINES[a].length) || (ent[b] - ent[a]));
    const u = rem.shift();
    const b = bingoBonus(simMask, u);
    stepKBingo.push(b);
    simMask |= 1 << u;
    ordered.push(u);
    cumBingo.push(cumBingo[cumBingo.length - 1] + b);
    masksAfter.push(simMask);
  }
  const S = ordered.length, mNon5 = bel.totalRemNon5;
  const pool = [];
  for (let v = 1; v <= 4; v++) for (let c = 0; c < bel.remNon5[v]; c++) pool.push(v);
  const dpDist = exactKnapsack1234(pool, S);
  const bestIso = iso5Known.length ? iso5Known[0] : -1;

  let bestStopK = 0, bestStopKey = null, bestStopStats = { pg: 0, ps: 0, p65: 0, es: score };
  const kMin = bestIso !== -1 ? 0 : (S > 0 ? S : 0);
  const kMax = S;

  for (let k = kMin; k <= kMax; k++) {
    let pg = 0, ps = 0, p65 = 0, es = 0;
    if (mNon5 <= 0) break;
    for (let j = 1; j <= k; j++) {
      const pHit = 1 / mNon5;
      const fixed = score + cumBingo[j - 1] + 100 + stepKBingo[j - 1];
      const distPrev = dpDist[j - 1] || new Map([[0, 1]]);
      for (const [s10, prob] of distPrev.entries()) {
        const w = pHit * prob, tot = fixed + s10 * 10;
        if (tot >= 550) pg += w;
        if (tot >= 400) ps += w;
        if (tot >= 650) p65 += w;
        es += w * tot;
      }
    }
    const pSurv = Math.max(0, (mNon5 - k) / mNon5);
    if (pSurv > 0 && k < dpDist.length) {
      const maskK = masksAfter[k];
      let isoPts = 0, maskAfterIso = maskK;
      if (bestIso !== -1) {
        isoPts = 50 + bingoBonus(maskK, bestIso);
        maskAfterIso = maskK | (1 << bestIso);
      }
      const remAfter = mNon5 - k;
      let pCatchK = 0, bestKB = 0;
      if (remAfter > 0) {
        const opened = new Set(ordered.slice(0, k));
        if (bestIso !== -1) opened.add(bestIso);
        let minPf = 1.0;
        for (const u of bel.unknownCells) {
          if (opened.has(u)) continue;
          const pf = bel.pFive[u];
          if (pf < minPf - 1e-9) { minPf = pf; bestKB = bingoBonus(maskAfterIso, u); }
          else if (Math.abs(pf - minPf) <= 1e-9) bestKB = Math.max(bestKB, bingoBonus(maskAfterIso, u));
        }
        pCatchK = Math.min(1, (1 - minPf) / remAfter);
      }
      const basePts = score + cumBingo[k] + isoPts;
      const winK = 100 + bestKB;
      for (const [s10, prob] of dpDist[k].entries()) {
        const w = pSurv * prob;
        const totMiss = basePts + s10 * 10, totHit = totMiss + winK;
        const wm = w * (1 - pCatchK), wh = w * pCatchK;
        if (totMiss >= 550) pg += wm;
        if (totMiss >= 400) ps += wm;
        if (totMiss >= 650) p65 += wm;
        es += wm * totMiss;
        if (totHit >= 550) pg += wh;
        if (totHit >= 400) ps += wh;
        if (totHit >= 650) p65 += wh;
        es += wh * totHit;
      }
    }
    const key = objKey(obj, pg, ps, p65, es, -0.0001 * k);
    if (!bestStopKey || cmpKey(key, bestStopKey) > 0) {
      bestStopKey = key; bestStopK = k; bestStopStats = { pg, ps, p65, es };
    }
  }

  if (S > 0 && bestStopK >= 1) {
    return {
      cell: ordered[0], pGold: bestStopStats.pg, pSilver: bestStopStats.ps,
      p650: bestStopStats.p65, eScore: bestStopStats.es, reason: `5-DP Devam (k*=${bestStopK}/${S})`
    };
  }

  let best = null, bestK = null;
  if (bestIso !== -1) {
    bestK = bestStopKey || objKey(obj, bestStopStats.pg, bestStopStats.ps, bestStopStats.p65, bestStopStats.es);
    best = {
      cell: bestIso, pGold: bestStopStats.pg, pSilver: bestStopStats.ps,
      p650: bestStopStats.p65, eScore: bestStopStats.es, reason: "5-DP Dur & İzole 5 Al"
    };
  }
  for (let u = 0; u < 25; u++) {
    if (((cap >> u) & 1) || u === bestIso) continue;
    const pTrap = bel.pTrap5[u], pIso = bel.pIso5[u], pKSafe = bel.pValSafe[u][KING_VAL];
    let pg = 0, ps = 0, p65 = 0, es = 0;
    if (pTrap > 0) {
      const pKTrap = bel.pValTrap[u][KING_VAL];
      const pTrapOther = Math.max(0, pTrap - pKTrap);
      if (pKTrap > 0) {
        const totK = score + 100 + bingoBonus(cap, u);
        if (totK >= 550) pg += pKTrap;
        if (totK >= 400) ps += pKTrap;
        if (totK >= 650) p65 += pKTrap;
        es += pKTrap * totK;
      }
      if (pTrapOther > 0) {
        const km = bestKingMetrics(score, cap, bel, obj);
        pg += pTrapOther * km.pGold; ps += pTrapOther * km.pSilver; p65 += pTrapOther * km.p650; es += pTrapOther * km.eScore;
      }
    }
    if (pKSafe > 0) {
      const tot = score + 100 + bingoBonus(cap, u);
      if (tot >= 550) pg += pKSafe;
      if (tot >= 400) ps += pKSafe;
      if (tot >= 650) p65 += pKSafe;
      es += pKSafe * tot;
    }
    const bU = bingoBonus(cap, u), mU = cap | (1 << u);
    if (pIso > 0) {
      const km = bestKingMetrics(score + 50 + bU, mU, bel, obj);
      pg += pIso * km.pGold; ps += pIso * km.pSilver; p65 += pIso * km.p650; es += pIso * km.eScore;
    }
    const isoGain = bestIso !== -1 ? 50 + bingoBonus(mU, bestIso) : 0;
    const mAfter = bestIso !== -1 ? (mU | (1 << bestIso)) : mU;
    for (let v = 1; v <= 4; v++) {
      const pv = bel.pValSafe[u][v];
      if (pv <= 0) continue;
      const km = bestKingMetrics(score + CARD_POINTS[v] + bU + isoGain, mAfter, bel, obj);
      pg += pv * km.pGold; ps += pv * km.pSilver; p65 += pv * km.p650; es += pv * km.eScore;
    }
    const key = objKey(obj, pg, ps, p65, es, 1 - pTrap);
    if (!bestK || cmpKey(key, bestK) > 0) {
      bestK = key;
      best = { cell: u, pGold: pg, pSilver: ps, p650: p65, eScore: es, reason: "5-Riskli Değerlendirme" };
    }
  }
  return best;
}

function rankFastMoves(st, bel, obj) {
  const hand = HAND_SEQUENCE[st.handIdx];
  const cap = st.capturedMask;

  const freeSweeps = [];
  for (let c = 0; c < 25; c++) {
    if ((cap >> c) & 1) continue;
    const kv = st.knownVal[c];
    if (kv !== null && kv < hand) {
      const sc = 10000 + bingoBonus(cap, c) * 20 + kv * 10 + CELL_LINES[c].length;
      freeSweeps.push({ sc, cell: c, reason: "Bedava Süpürme" });
    }
  }
  if (freeSweeps.length > 0) {
    freeSweeps.sort((a, b) => b.sc - a.sc);
    return { ranked: freeSweeps, isFreeSweep: true };
  }

  const prefix = `h${hand}_`;
  const wEnt = WEIGHTS[prefix + "ent"] || 0;
  const entAll = (wEnt !== 0 && bel.nValid > 1) ? entropyGainsAll(bel.valid) : new Float64Array(25);

  let dangerExists = false;
  if (hand === 4) {
    for (let c = 0; c < 25; c++) {
      if ((cap >> c) & 1) continue;
      const kv = st.knownVal[c];
      if (kv === null) {
        if (bel.pTrap5[c] > 0.05 && bel.pFive[c] < 0.999) { dangerExists = true; break; }
      } else if (kv === 4 && bel.pTrap5[c] > 0.05) { dangerExists = true; break; }
    }
  }
  const huntK = hand === 4 && !dangerExists && bel.kingCell === -1;

  const wPts = WEIGHTS[prefix + "pts"] || 0;
  const wKeep = WEIGHTS[prefix + "keep"] || 0;
  const wTrap = WEIGHTS[prefix + "trap_harvest"] ?? WEIGHTS.h1_trap_bonus;
  const wFive = WEIGHTS[prefix + "five_pen"] || 0;
  const wNear = WEIGHTS[prefix + "bingo_near"] || 0;
  const wFindK = hand === 1 ? WEIGHTS.h1_find_k : (huntK ? WEIGHTS.h4_hunt_k_bonus : 0);
  const ptsMult = obj === "max_score" ? 1.10 : 1.0;

  const scored = [];
  for (let c = 0; c < 25; c++) {
    if ((cap >> c) & 1) continue;
    const kv = st.knownVal[c];
    const bPts = bingoBonus(cap, c);
    const nearB = nearBingoCount(cap, c);

    if (kv !== null) {
      if (kv === hand) {
        if (hand === 2 || hand === 3) {
          const sc = (CARD_POINTS[hand] + bPts) * 0.5 - WEIGHTS[prefix + "known_pen"];
          scored.push({ sc, cell: c, reason: "Bilinen Eşleşme (Beklet)" });
        } else {
          const pt = bel.pTrap5[c];
          const sc = (40 + bPts) * wPts * ptsMult + nearB * wNear + pt * WEIGHTS.h4_known_danger - (1 - pt) * WEIGHTS.h4_known_safe_pen;
          scored.push({ sc, cell: c, reason: pt > 0.05 ? "Tehlike Bölgesi Bilinen 4" : "Güvenli Bilinen 4" });
        }
      } else {
        scored.push({ sc: -1000 - kv, cell: c, reason: "Yüksek Bilinen Kart" });
      }
      continue;
    }

    const pv = bel.pVal[c], pvt = bel.pValTrap[c];
    let pKeep = 0, expPts = 0, pTrapCap = 0;
    for (let v = 1; v < hand; v++) pKeep += pv[v];
    for (let v = 1; v <= hand; v++) {
      expPts += pv[v] * (CARD_POINTS[v] + bPts);
      pTrapCap += pvt[v];
    }
    const pf = bel.pFive[c], pk = pv[KING_VAL], ent = entAll[c];
    let sc = expPts * wPts * ptsMult + pKeep * wKeep + ent * wEnt + pTrapCap * wTrap - pf * wFive + pk * wFindK + nearB * wNear * (pKeep + pv[hand]);
    let reason = "Dengeli Keşif";
    if (huntK) { sc += (1 - pf) * 25; reason = "4→K Avı"; }
    else if (hand >= 2 && pTrapCap > 0.15) reason = "Tehlike Bölgesi Hasadı";
    else if (ent > 0.5) reason = "Yüksek Bilgi Kazancı";
    scored.push({ sc, cell: c, reason });
  }
  scored.sort((a, b) => b.sc - a.sc);
  return { ranked: scored, isFreeSweep: false };
}

function chooseFastMove(st, bel, obj) {
  const hand = HAND_SEQUENCE[st.handIdx];
  if (hand === KING_VAL) return bestKingMetrics(st.score, st.capturedMask, bel, obj);
  if (hand === 5) return solveHand5Exact(st, bel, obj);
  const { ranked } = rankFastMoves(st, bel, obj);
  return { cell: ranked[0].cell, pGold: 0, pSilver: 0, p650: 0, eScore: st.score, reason: ranked[0].reason, ranked };
}

function sampleConsistentBoard(st, bel, rng) {
  const board = new Int8Array(25);
  for (let c = 0; c < 25; c++) if (st.knownVal[c] !== null) board[c] = st.knownVal[c];
  const t = bel.nValid > 0 ? bel.valid[rng.randrange(bel.nValid)] : ALL_TRIPLES[rng.randrange(2300)];
  const non5Slots = [];
  for (const c of bel.unknownCells) {
    if ((t >> c) & 1) board[c] = 5;
    else non5Slots.push(c);
  }
  const pool = [];
  for (const v of NON5_VALUES) for (let k = 0; k < bel.remNon5[v]; k++) pool.push(v);
  rng.shuffle(pool);
  for (let i = 0; i < non5Slots.length; i++) board[non5Slots[i]] = i < pool.length ? pool[i] : 1;
  return { board, fivesMask: t };
}

function simulatePlayout(sim, board, fivesMask, validTriples, obj) {
  let triples = validTriples;
  while (!sim.done) {
    const hand = HAND_SEQUENCE[sim.handIdx];
    if (hand >= 2 && hand <= 4) {
      let bestC = -1, bestSc = -1;
      for (let c = 0; c < 25; c++) {
        if ((sim.capturedMask >> c) & 1) continue;
        const kv = sim.knownVal[c];
        if (kv !== null && kv < hand) {
          const sc = bingoBonus(sim.capturedMask, c) * 100 + kv * 10 + CELL_LINES[c].length;
          if (sc > bestSc) { bestSc = sc; bestC = c; }
        }
      }
      if (bestC !== -1) {
        const val = board[bestC];
        const fl = ((fivesMask & (~sim.capturedMask)) & NBR8[bestC]) !== 0;
        applyObs(sim, bestC, val, fl);
        continue;
      }
    }
    const bel = computeBelief(sim.knownVal, sim.flash, triples);
    triples = bel.valid;
    const mv = chooseFastMove(sim, bel, obj);
    const val = board[mv.cell];
    const fl = ((fivesMask & (~sim.capturedMask)) & NBR8[mv.cell]) !== 0;
    applyObs(sim, mv.cell, val, fl);
  }
  return sim.score;
}

function evaluateBoardDecision(st, bel, obj, deepMode) {
  const t0 = performance.now();
  const hand = HAND_SEQUENCE[st.handIdx];

  if (hand === KING_VAL || hand === 5) {
    const best = chooseFastMove(st, bel, obj);
    // Also collect top-5 alternatives for display
    const alts = [best];
    const ms = performance.now() - t0;
    return { best, alts, ms };
  }

  const { ranked, isFreeSweep } = rankFastMoves(st, bel, obj);
  if (!deepMode) {
    // Fast mode: < 1 ms decision, plus lightweight 20-board rollout ONLY for displaying live Gold%/Silver%/E[score] of top move
    const bestFast = ranked[0];
    const ms = performance.now() - t0;
    const rng = createMulberry32((stateHash(st) ^ 0x5A5A5A5A) >>> 0);
    const M = 24;
    let cg = 0, cs = 0, c65 = 0, sumSc = 0;
    for (let m = 0; m < M; m++) {
      const { board, fivesMask } = sampleConsistentBoard(st, bel, rng);
      const sim = {
        handIdx: st.handIdx, score: st.score, capturedMask: st.capturedMask,
        knownVal: st.knownVal.slice(), flash: st.flash.slice(), done: false
      };
      const val = board[bestFast.cell];
      const fl = ((fivesMask & (~sim.capturedMask)) & NBR8[bestFast.cell]) !== 0;
      applyObs(sim, bestFast.cell, val, fl);
      const fin = simulatePlayout(sim, board, fivesMask, bel.valid, obj);
      sumSc += fin;
      if (fin >= 550) cg++;
      if (fin >= 400) cs++;
      if (fin >= 650) c65++;
    }
    const best = {
      cell: bestFast.cell, reason: bestFast.reason,
      pGold: cg / M, pSilver: cs / M, p650: c65 / M, eScore: sumSc / M
    };
    const alts = ranked.slice(0, 5).map((r, i) => ({
      cell: r.cell, reason: r.reason,
      pGold: i === 0 ? best.pGold : null,
      eScore: i === 0 ? best.eScore : null,
      heur: r.sc
    }));
    return { best, alts, ms };
  }

  // Deep Mode: Top-6 (+ danger known v==hand) Non-Peeking CRN Rollout (M = 64)
  if (isFreeSweep || ranked.length <= 1) {
    const r0 = ranked[0];
    const ms = performance.now() - t0;
    return {
      best: { cell: r0.cell, reason: r0.reason, pGold: null, pSilver: null, p650: null, eScore: null },
      alts: [{ cell: r0.cell, reason: r0.reason, heur: r0.sc }],
      ms
    };
  }

  const cands = [];
  const seen = new Set();
  for (let i = 0; i < Math.min(6, ranked.length); i++) {
    cands.push(ranked[i]);
    seen.add(ranked[i].cell);
  }
  for (let i = 6; i < ranked.length; i++) {
    const c = ranked[i].cell;
    if (st.knownVal[c] === hand && bel.pTrap5[c] > 0.05 && !seen.has(c)) {
      cands.push(ranked[i]);
      seen.add(c);
    }
  }

  const M = 64;
  const rng = createMulberry32((stateHash(st) ^ 0xA5A5A5A5) >>> 0);
  const boards = [];
  for (let m = 0; m < M; m++) boards.push(sampleConsistentBoard(st, bel, rng));

  const evals = [];
  for (const cand of cands) {
    let cg = 0, cs = 0, c65 = 0, sumSc = 0;
    for (let m = 0; m < M; m++) {
      const { board, fivesMask } = boards[m];
      const sim = {
        handIdx: st.handIdx, score: st.score, capturedMask: st.capturedMask,
        knownVal: st.knownVal.slice(), flash: st.flash.slice(), done: false
      };
      const val = board[cand.cell];
      const fl = ((fivesMask & (~sim.capturedMask)) & NBR8[cand.cell]) !== 0;
      applyObs(sim, cand.cell, val, fl);
      const fin = simulatePlayout(sim, board, fivesMask, bel.valid, obj);
      sumSc += fin;
      if (fin >= 550) cg++;
      if (fin >= 400) cs++;
      if (fin >= 650) c65++;
    }
    const pg = cg / M, ps = cs / M, p65 = c65 / M, es = sumSc / M;
    evals.push({
      cell: cand.cell, reason: cand.reason,
      pGold: pg, pSilver: ps, p650: p65, eScore: es,
      key: objKey(obj, pg, ps, p65, es)
    });
  }
  evals.sort((a, b) => cmpKey(b.key, a.key));
  const ms = performance.now() - t0;
  return { best: evals[0], alts: evals.slice(0, 5), ms };
}
