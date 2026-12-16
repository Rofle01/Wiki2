/* ==========================================================================
   YABBY // 倚天2 — Kahin Yarışması Exact Bayes + Exact Expectimax Engine
   Zero DOM dependencies. Classic IIFE exposing window.KahinEngine.
   ========================================================================== */
(() => {
  'use strict';

  const BLACK = 'black';
  const WHITE = 'white';
  const BLACK_CARDS = [0, 2, 4, 6, 8];
  const WHITE_CARDS = [1, 3, 5, 7];
  const ALL_CARDS = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  const FULL_MASK = 511; // (1 << 9) - 1

  // Precompute popcount and card lists for all 9-bit masks (0..511)
  const POPCOUNT = new Uint8Array(512);
  const MASK_CARDS = new Array(512);
  for (let m = 0; m < 512; m++) {
    const arr = [];
    for (let c = 0; c < 9; c++) {
      if ((m >> c) & 1) arr.push(c);
    }
    POPCOUNT[m] = arr.length;
    MASK_CARDS[m] = arr;
  }

  function cardColor(card) {
    return (card & 1) === 0 ? BLACK : WHITE;
  }

  function roundOutcome(playerCard, npcCard) {
    if (playerCard > npcCard) return 1;
    if (playerCard < npcCard) return -1;
    return 0;
  }

  function coins(pScore, cScore) {
    return pScore + Math.max(0, pScore - cScore);
  }

  function gcd2(a, b) {
    a = Math.abs(a);
    b = Math.abs(b);
    while (b !== 0) {
      const t = a % b;
      a = b;
      b = t;
    }
    return a;
  }

  function initialBlackBelief() {
    return [[31, 1]]; // 0b11111
  }

  function initialWhiteBelief() {
    return [[15, 1]]; // 0b1111
  }

  function remainingCount(belief) {
    if (!belief || belief.length === 0) return 0;
    return POPCOUNT[belief[0][0]];
  }

  function beliefKey(belief) {
    if (!belief || belief.length === 0) return '';
    let s = '';
    for (let i = 0; i < belief.length; i++) {
      if (i > 0) s += ',';
      s += belief[i][0] + ':' + belief[i][1];
    }
    return s;
  }

  function updateColorBelief(belief, color, playerCard, outcome) {
    if (!belief || belief.length === 0) return { prob: 0.0, belief: [] };
    const cards = color === BLACK ? BLACK_CARDS : WHITE_CARDS;
    const nRem = POPCOUNT[belief[0][0]];
    if (nRem === 0) return { prob: 0.0, belief: [] };

    let totalW = 0;
    for (let i = 0; i < belief.length; i++) {
      totalW += belief[i][1];
    }

    const matchingBits = [];
    for (let idx = 0; idx < cards.length; idx++) {
      const diff = playerCard - cards[idx];
      const sgn = diff > 0 ? 1 : diff < 0 ? -1 : 0;
      if (sgn === outcome) {
        matchingBits.push(1 << idx);
      }
    }
    if (matchingBits.length === 0) return { prob: 0.0, belief: [] };

    const nextMap = new Map();
    for (let i = 0; i < belief.length; i++) {
      const mask = belief[i][0];
      const w = belief[i][1];
      for (let j = 0; j < matchingBits.length; j++) {
        const bit = matchingBits[j];
        if (mask & bit) {
          const nxt = mask ^ bit;
          nextMap.set(nxt, (nextMap.get(nxt) || 0) + w);
        }
      }
    }

    if (nextMap.size === 0) return { prob: 0.0, belief: [] };

    let mass = 0;
    let g = 0;
    nextMap.forEach((w) => {
      mass += w;
      g = g === 0 ? w : gcd2(g, w);
    });

    const prob = mass / (totalW * nRem);
    const entries = Array.from(nextMap.entries()).sort((a, b) => a[0] - b[0]);
    if (g > 1) {
      for (let i = 0; i < entries.length; i++) {
        entries[i][1] = entries[i][1] / g;
      }
    }
    return { prob, belief: entries };
  }

  function marginalCardProbs(belief, color) {
    const cards = color === BLACK ? BLACK_CARDS : WHITE_CARDS;
    const probs = {};
    for (let i = 0; i < cards.length; i++) probs[cards[i]] = 0.0;
    if (!belief || belief.length === 0) return probs;

    let totalW = 0;
    for (let i = 0; i < belief.length; i++) totalW += belief[i][1];
    if (totalW <= 0) return probs;

    for (let i = 0; i < belief.length; i++) {
      const mask = belief[i][0];
      const w = belief[i][1];
      for (let idx = 0; idx < cards.length; idx++) {
        if ((mask >> idx) & 1) {
          probs[cards[idx]] += w / totalW;
        }
      }
    }
    return probs;
  }

  function currentDrawProbs(belief, color) {
    const cards = color === BLACK ? BLACK_CARDS : WHITE_CARDS;
    const nRem = remainingCount(belief);
    if (nRem === 0) {
      const z = {};
      for (let i = 0; i < cards.length; i++) z[cards[i]] = 0.0;
      return z;
    }
    const marg = marginalCardProbs(belief, color);
    const out = {};
    for (let i = 0; i < cards.length; i++) {
      const c = cards[i];
      out[c] = marg[c] / nRem;
    }
    return out;
  }

  function validOutcomes(belief, color, playerCard) {
    const out = [];
    const outcomes = [1, 0, -1];
    for (let i = 0; i < 3; i++) {
      const o = outcomes[i];
      const res = updateColorBelief(belief, color, playerCard, o);
      if (res.prob > 0.0) out.push(o);
    }
    return out;
  }

  function clampD(d, r) {
    if (d >= r) return r;
    if (d <= -r) return -r;
    return d;
  }

  function isBetterTarget(candP, candE, bestP, bestE) {
    if (bestP < 0.0) return true;
    if (candP > bestP + 1e-12) return true;
    if (Math.abs(candP - bestP) <= 1e-12 && candE > bestE + 1e-12) return true;
    return false;
  }

  class KahinSolver {
    constructor() {
      this._memoMax = new Map();
      this._memoTarget = new Map();
      this._beliefToId = new Map();
      this._idToBelief = [];
      this._idRemCount = [];
      this._transCache = new Map();
      this._openingTable = null;
    }

    setOpeningTable(table) {
      this._openingTable = table || null;
    }

    clearCache() {
      this._memoMax.clear();
      this._memoTarget.clear();
      this._beliefToId.clear();
      this._idToBelief = [];
      this._idRemCount = [];
      this._transCache.clear();
    }

    _intern(bel) {
      const k = beliefKey(bel);
      let id = this._beliefToId.get(k);
      if (id === undefined) {
        id = this._idToBelief.length;
        this._beliefToId.set(k, id);
        this._idToBelief.push(bel);
        this._idRemCount.push(remainingCount(bel));
      }
      return id;
    }

    _transId(bid, cidx, playerCard, outcome) {
      // Pack (bid, cidx, playerCard, outcome+1) into unique integer key
      const key = ((bid * 2 + cidx) * 9 + playerCard) * 3 + (outcome + 1);
      let res = this._transCache.get(key);
      if (res !== undefined) return res;
      const color = cidx === 0 ? BLACK : WHITE;
      const upd = updateColorBelief(this._idToBelief[bid], color, playerCard, outcome);
      const nextBid = upd.prob > 0.0 ? this._intern(upd.belief) : -1;
      res = { prob: upd.prob, nextBid };
      this._transCache.set(key, res);
      return res;
    }

    // ------------------------------------------------------------------
    // Mode A: max_coins
    // ------------------------------------------------------------------

    solveValueNpc(pmask, bBel, wBel, d) {
      const bid = this._intern(bBel);
      const wid = this._intern(wBel);
      return this._solveValueNpcId(pmask, bid, wid, d);
    }

    _solveValueNpcId(pmask, bid, wid, d) {
      const r = POPCOUNT[pmask];
      if (r === 0) return d > 0 ? d : 0.0;
      if (d > r) return (d - r) + this._solveValueNpcId(pmask, bid, wid, r);
      const dc = d <= -r ? -r : d;

      // Numeric bit-packed key (<= 2^42, zero string GC)
      const key = (((pmask * 16384 + bid) * 16384 + wid) * 32) + (dc + 9);
      const cached = this._memoMax.get(key);
      if (cached !== undefined) return cached;

      const nB = this._idRemCount[bid];
      const nW = this._idRemCount[wid];
      const tot = nB + nW;
      let val = 0.0;
      if (nB > 0) {
        const resB = this._bestActionNpcId(pmask, bid, wid, dc, 0);
        val += (nB / tot) * resB.bestQ;
      }
      if (nW > 0) {
        const resW = this._bestActionNpcId(pmask, bid, wid, dc, 1);
        val += (nW / tot) * resW.bestQ;
      }
      this._memoMax.set(key, val);
      return val;
    }

    _bestActionNpcId(pmask, bid, wid, d, cidx) {
      const r = POPCOUNT[pmask];
      const dc = clampD(d, r);
      const offset = d > r ? (d - r) : 0.0;

      const qValues = {};
      let bestCard = -1;
      let bestQ = -1.0;
      const targetBid = cidx === 0 ? bid : wid;
      const cards = MASK_CARDS[pmask];

      for (let i = 0; i < cards.length; i++) {
        const a = cards[i];
        const nextPmask = pmask ^ (1 << a);
        let q = 0.0;
        for (let oi = 0; oi < 3; oi++) {
          const o = oi === 0 ? 1 : oi === 1 ? 0 : -1;
          const tr = this._transId(targetBid, cidx, a, o);
          if (tr.prob === 0.0) continue;
          const nb = cidx === 0 ? tr.nextBid : bid;
          const nw = cidx === 0 ? wid : tr.nextBid;
          const immP = o === 1 ? 1.0 : 0.0;
          q += tr.prob * (immP + this._solveValueNpcId(nextPmask, nb, nw, dc + o));
        }
        const qTotal = q + offset;
        qValues[a] = qTotal;
        if (bestCard === -1 || qTotal > bestQ + 1e-12) {
          bestCard = a;
          bestQ = qTotal;
        }
      }
      return { bestCard, bestQ, qValues };
    }

    bestActionNpc(pmask, bBel, wBel, d, observedColor) {
      const r = POPCOUNT[pmask];
      const dc = clampD(d, r);
      if (r >= 8 && this._openingTable && this._openingTable.npc_max_coins) {
        const k = `${pmask}|${beliefKey(bBel)}|${beliefKey(wBel)}|${dc}|${observedColor}`;
        const hit = this._openingTable.npc_max_coins[k];
        if (hit) {
          const offset = d > r ? (d - r) : 0.0;
          const qValues = {};
          const keys = Object.keys(hit.q);
          for (let i = 0; i < keys.length; i++) {
            qValues[Number(keys[i])] = hit.q[keys[i]] + offset;
          }
          return {
            bestCard: hit.card,
            bestQ: hit.v + offset,
            qValues,
            fromTable: true,
          };
        }
      }
      const bid = this._intern(bBel);
      const wid = this._intern(wBel);
      const cidx = observedColor === BLACK ? 0 : 1;
      const res = this._bestActionNpcId(pmask, bid, wid, d, cidx);
      res.fromTable = false;
      return res;
    }

    // ------------------------------------------------------------------
    // Mode B: target_coins
    // ------------------------------------------------------------------

    _solveTargetNpcId(pmask, bid, wid, pScore, cScore, targetK) {
      const r = POPCOUNT[pmask];
      if (r === 0) {
        const cf = coins(pScore, cScore);
        return { p: cf >= targetK ? 1.0 : 0.0, e: cf };
      }
      if (pScore >= targetK) {
        const ec = pScore + this._solveValueNpcId(pmask, bid, wid, pScore - cScore);
        return { p: 1.0, e: ec };
      }
      const maxReachable = (pScore + r) + Math.max(0, (pScore + r) - cScore);
      if (maxReachable < targetK) {
        const ec = pScore + this._solveValueNpcId(pmask, bid, wid, pScore - cScore);
        return { p: 0.0, e: ec };
      }

      // Numeric bit-packed key (<= 2.75e14 < MAX_SAFE_INTEGER, zero string GC)
      const key = (((((pmask * 16384 + bid) * 16384 + wid) * 10 + pScore) * 10 + cScore) * 20) + targetK;
      const cached = this._memoTarget.get(key);
      if (cached !== undefined) return cached;

      const nB = this._idRemCount[bid];
      const nW = this._idRemCount[wid];
      const tot = nB + nW;
      let probSum = 0.0;
      let expSum = 0.0;
      if (nB > 0) {
        const rb = this._bestActionTargetNpcId(pmask, bid, wid, pScore, cScore, 0, targetK);
        probSum += (nB / tot) * rb.bestP;
        expSum += (nB / tot) * rb.bestE;
      }
      if (nW > 0) {
        const rw = this._bestActionTargetNpcId(pmask, bid, wid, pScore, cScore, 1, targetK);
        probSum += (nW / tot) * rw.bestP;
        expSum += (nW / tot) * rw.bestE;
      }
      const res = { p: probSum, e: expSum };
      this._memoTarget.set(key, res);
      return res;
    }

    _bestActionTargetNpcId(pmask, bid, wid, pScore, cScore, cidx, targetK) {
      const r = POPCOUNT[pmask];
      const maxReachable = (pScore + r) + Math.max(0, (pScore + r) - cScore);
      if (pScore >= targetK || maxReachable < targetK) {
        const res = this._bestActionNpcId(pmask, bid, wid, pScore - cScore, cidx);
        const pVal = pScore >= targetK ? 1.0 : 0.0;
        const qValues = {};
        const cards = MASK_CARDS[pmask];
        for (let i = 0; i < cards.length; i++) {
          const c = cards[i];
          qValues[c] = { p: pVal, e: pScore + res.qValues[c] };
        }
        return {
          bestCard: res.bestCard,
          bestP: pVal,
          bestE: pScore + res.bestQ,
          qValues,
        };
      }

      let bestCard = -1;
      let bestP = -1.0;
      let bestE = -1.0;
      const qValues = {};
      const targetBid = cidx === 0 ? bid : wid;
      const cards = MASK_CARDS[pmask];

      for (let i = 0; i < cards.length; i++) {
        const a = cards[i];
        const nextPmask = pmask ^ (1 << a);
        let pReach = 0.0;
        let eCoins = 0.0;
        for (let oi = 0; oi < 3; oi++) {
          const o = oi === 0 ? 1 : oi === 1 ? 0 : -1;
          const tr = this._transId(targetBid, cidx, a, o);
          if (tr.prob === 0.0) continue;
          const nb = cidx === 0 ? tr.nextBid : bid;
          const nw = cidx === 0 ? wid : tr.nextBid;
          const npScore = pScore + (o === 1 ? 1 : 0);
          const ncScore = cScore + (o === -1 ? 1 : 0);
          const sub = this._solveTargetNpcId(nextPmask, nb, nw, npScore, ncScore, targetK);
          pReach += tr.prob * sub.p;
          eCoins += tr.prob * sub.e;
        }
        qValues[a] = { p: pReach, e: eCoins };
        if (isBetterTarget(pReach, eCoins, bestP, bestE)) {
          bestCard = a;
          bestP = pReach;
          bestE = eCoins;
        }
      }
      return { bestCard, bestP, bestE, qValues };
    }

    bestActionTargetNpc(pmask, bBel, wBel, pScore, cScore, observedColor, targetK) {
      const r = POPCOUNT[pmask];
      if (
        r >= 8 &&
        this._openingTable &&
        this._openingTable.npc_target_coins &&
        this._openingTable.npc_target_coins[String(targetK)]
      ) {
        const k = `${pmask}|${beliefKey(bBel)}|${beliefKey(wBel)}|${pScore}|${cScore}|${observedColor}`;
        const hit = this._openingTable.npc_target_coins[String(targetK)][k];
        if (hit) {
          const qValues = {};
          const keys = Object.keys(hit.q);
          for (let i = 0; i < keys.length; i++) {
            const c = Number(keys[i]);
            qValues[c] = { p: hit.q[keys[i]][0], e: hit.q[keys[i]][1] };
          }
          return {
            bestCard: hit.card,
            bestP: hit.p,
            bestE: hit.e,
            qValues,
            fromTable: true,
          };
        }
      }
      const bid = this._intern(bBel);
      const wid = this._intern(wBel);
      const cidx = observedColor === BLACK ? 0 : 1;
      const res = this._bestActionTargetNpcId(pmask, bid, wid, pScore, cScore, cidx, targetK);
      res.fromTable = false;
      return res;
    }

    // ------------------------------------------------------------------
    // Unified recommendation entry point for UI
    // ------------------------------------------------------------------

    recommend({ starter, playerMask, blackBelief, whiteBelief, playerScore, npcScore, observedColor, mode, targetK }) {
      const cards = MASK_CARDS[playerMask];
      if (!cards || cards.length === 0) return null;

      if (starter === 'player') {
        // Exchangeability theorem: all legal cards yield identical E[coins] when player starts
        return {
          exchangeable: true,
          bestCard: cards[0],
          cards,
          mode,
          targetK,
        };
      }

      if (mode === 'target_coins') {
        const res = this.bestActionTargetNpc(
          playerMask,
          blackBelief,
          whiteBelief,
          playerScore,
          npcScore,
          observedColor,
          targetK
        );
        const ranked = cards
          .map((c) => ({
            card: c,
            p: res.qValues[c].p,
            e: res.qValues[c].e,
          }))
          .sort((a, b) => {
            if (Math.abs(b.p - a.p) > 1e-12) return b.p - a.p;
            if (Math.abs(b.e - a.e) > 1e-12) return b.e - a.e;
            return a.card - b.card;
          });
        return {
          exchangeable: false,
          bestCard: res.bestCard,
          bestP: res.bestP,
          bestE: res.bestE,
          ranked,
          fromTable: res.fromTable,
          mode,
          targetK,
        };
      }

      const d = playerScore - npcScore;
      const res = this.bestActionNpc(playerMask, blackBelief, whiteBelief, d, observedColor);
      const ranked = cards
        .map((c) => ({
          card: c,
          e: playerScore + res.qValues[c],
          q: res.qValues[c],
        }))
        .sort((a, b) => {
          if (Math.abs(b.q - a.q) > 1e-12) return b.q - a.q;
          return a.card - b.card;
        });
      return {
        exchangeable: false,
        bestCard: res.bestCard,
        bestE: playerScore + res.bestQ,
        bestQ: res.bestQ,
        ranked,
        fromTable: res.fromTable,
        mode,
        targetK,
      };
    }
  }

  const api = {
    BLACK,
    WHITE,
    BLACK_CARDS,
    WHITE_CARDS,
    ALL_CARDS,
    FULL_MASK,
    POPCOUNT,
    MASK_CARDS,
    cardColor,
    roundOutcome,
    coins,
    initialBlackBelief,
    initialWhiteBelief,
    remainingCount,
    beliefKey,
    updateColorBelief,
    marginalCardProbs,
    currentDrawProbs,
    validOutcomes,
    KahinSolver,
  };

  if (typeof window !== 'undefined') {
    window.KahinEngine = api;
  }
  if (typeof globalThis !== 'undefined') {
    globalThis.KahinEngine = api;
  }
})();
