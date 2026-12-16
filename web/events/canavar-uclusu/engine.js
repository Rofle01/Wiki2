/* ==========================================================================
   YABBY // Canavar Üçlüsü — Exact Canonical Bellman DP Engine (Zero-DOM)
   ========================================================================== */
((root) => {
  'use strict';

  const NUM_SPECIES = 9;
  const COPIES_PER_SPECIES = 3;
  const DECK_SIZE = 27;
  const GOLD_MAX_TURNS = 16;
  const SILVER_MAX_TURNS = 24;
  const TIE_TOL = 1e-12;
  const INF_TURNS = 1e9;

  function classifyTier(turns) {
    if (turns <= GOLD_MAX_TURNS) return 'gold';
    if (turns <= SILVER_MAX_TURNS) return 'silver';
    return 'bronze';
  }

  function addSpecies(u, s1, s2, s3, knownTotal) {
    if (knownTotal === 0) return [u + 1, s1, s2, s3];
    if (knownTotal === 1) return [u, s1 + 1, s2, s3];
    if (knownTotal === 2) return [u, s1, s2 + 1, s3];
    if (knownTotal === 3) return [u, s1, s2, s3 + 1];
    throw new Error('Invalid knownTotal: ' + knownTotal);
  }

  function iterAllCounts(maxSpecies) {
    const out = [];
    for (let total = 0; total <= maxSpecies; total++) {
      for (let u = 0; u <= total; u++) {
        for (let s1 = 0; s1 <= total - u; s1++) {
          for (let s2 = 0; s2 <= total - u - s1; s2++) {
            const s3 = total - u - s1 - s2;
            out.push([u, s1, s2, s3]);
          }
        }
      }
    }
    return out;
  }

  function countKey(u, s1, s2, s3) {
    return ((u * 10 + s1) * 10 + s2) * 10 + s3;
  }

  function unknownCount(u, s1, s2) {
    return 3 * u + 2 * s1 + s2;
  }

  function betterGold(pA, neA, pB, neB) {
    if (Math.abs(pA - pB) > TIE_TOL) return pA > pB;
    return neA > neB + TIE_TOL;
  }

  class CanavarSolver {
    constructor() {
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

      this.allCounts = iterAllCounts(NUM_SPECIES);
      this.numTurnStates = this.allCounts.length; // 715
      this.sidLookup = new Int32Array(10000);
      this.sidLookup.fill(-1);
      for (let i = 0; i < this.numTurnStates; i++) {
        const [u, s1, s2, s3] = this.allCounts[i];
        this.sidLookup[countKey(u, s1, s2, s3)] = i;
      }

      // Precompile intra-turn nodes
      this._step2SameNodes = new Map();
      this._step2DiffNodes = new Map();
      this._step1Nodes = new Map();
      this._step0Nodes = new Array(this.numTurnStates);

      this._precompileIntraTurn();

      // TypedArrays for fast DP
      this.vMinTurns = new Float64Array(this.numTurnStates);
      this._solveMinTurns();

      this.vGoldP = new Array(GOLD_MAX_TURNS + 1);
      this.vGoldNE = new Array(GOLD_MAX_TURNS + 1);
      for (let t = 0; t <= GOLD_MAX_TURNS; t++) {
        this.vGoldP[t] = new Float64Array(this.numTurnStates);
        this.vGoldNE[t] = new Float64Array(this.numTurnStates);
      }
      this._solveGold();

      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      this.solveMs = t1 - t0;
    }

    sidOf(u, s1, s2, s3) {
      return this.sidLookup[countKey(u, s1, s2, s3)];
    }

    _genStep0Actions(u, s1, s2, s3) {
      if (u + s1 + s2 + s3 === 0) return [];
      const acts = [];
      const nUnk = unknownCount(u, s1, s2);
      if (nUnk > 0) {
        const trans = [];
        if (u > 0) trans.push([(3 * u) / nUnk, this.sidOf(u - 1, s1, s2, s3), 0]);
        if (s1 > 0) trans.push([(2 * s1) / nUnk, this.sidOf(u, s1 - 1, s2, s3), 1]);
        if (s2 > 0) trans.push([s2 / nUnk, this.sidOf(u, s1, s2 - 1, s3), 2]);
        acts.push(['FLIP_UNKNOWN', trans]);
      }
      if (s1 > 0) acts.push(['PICK_KNOWN_S1', [[1.0, this.sidOf(u, s1 - 1, s2, s3), 0]]]);
      if (s2 > 0) acts.push(['PICK_KNOWN_S2', [[1.0, this.sidOf(u, s1, s2 - 1, s3), 1]]]);
      if (s3 > 0) acts.push(['PICK_KNOWN_S3', [[1.0, this.sidOf(u, s1, s2, s3 - 1), 2]]]);
      return acts;
    }

    _genStep1Actions(u, s1, s2, s3, kcA) {
      const unkA = 2 - kcA;
      const nUnkRem = unknownCount(u, s1, s2) + unkA;
      const acts = [];
      if (nUnkRem > 0) {
        const trans = [];
        if (u > 0) trans.push([(3 * u) / nUnkRem, 0, this.sidOf(u - 1, s1, s2, s3), kcA, 0]);
        if (s1 > 0) trans.push([(2 * s1) / nUnkRem, 0, this.sidOf(u, s1 - 1, s2, s3), kcA, 1]);
        if (s2 > 0) trans.push([s2 / nUnkRem, 0, this.sidOf(u, s1, s2 - 1, s3), kcA, 2]);
        if (unkA > 0) trans.push([unkA / nUnkRem, 1, this.sidOf(u, s1, s2, s3), kcA, 0]);
        acts.push(['FLIP_UNKNOWN', trans]);
      }
      if (kcA > 0) {
        acts.push(['PICK_KNOWN_A', [[1.0, 1, this.sidOf(u, s1, s2, s3), kcA - 1, 0]]]);
      }
      if (s1 > 0) acts.push(['PICK_KNOWN_OTHER_S1', [[1.0, 0, this.sidOf(u, s1 - 1, s2, s3), kcA, 0]]]);
      if (s2 > 0) acts.push(['PICK_KNOWN_OTHER_S2', [[1.0, 0, this.sidOf(u, s1, s2 - 1, s3), kcA, 1]]]);
      if (s3 > 0) acts.push(['PICK_KNOWN_OTHER_S3', [[1.0, 0, this.sidOf(u, s1, s2, s3 - 1), kcA, 2]]]);
      return acts;
    }

    _genStep2SameActions(u, s1, s2, s3, kcA) {
      const unkA = 1 - kcA;
      const nUnkRem = unknownCount(u, s1, s2) + unkA;
      const aFailKnown = 2 + kcA;
      const remSid = this.sidOf(u, s1, s2, s3);
      const acts = [];

      if (nUnkRem > 0) {
        const trans = [];
        if (unkA > 0) trans.push([unkA / nUnkRem, remSid]);
        if (u > 0) {
          const nxt = addSpecies(u - 1, s1 + 1, s2, s3, aFailKnown);
          trans.push([(3 * u) / nUnkRem, this.sidOf(nxt[0], nxt[1], nxt[2], nxt[3])]);
        }
        if (s1 > 0) {
          const nxt = addSpecies(u, s1 - 1, s2 + 1, s3, aFailKnown);
          trans.push([(2 * s1) / nUnkRem, this.sidOf(nxt[0], nxt[1], nxt[2], nxt[3])]);
        }
        if (s2 > 0) {
          const nxt = addSpecies(u, s1, s2 - 1, s3 + 1, aFailKnown);
          trans.push([s2 / nUnkRem, this.sidOf(nxt[0], nxt[1], nxt[2], nxt[3])]);
        }
        acts.push(['FLIP_UNKNOWN', trans]);
      }
      if (kcA > 0) acts.push(['PICK_KNOWN_A', [[1.0, remSid]]]);
      const failNxt = addSpecies(u, s1, s2, s3, aFailKnown);
      const failSid = this.sidOf(failNxt[0], failNxt[1], failNxt[2], failNxt[3]);
      if (s1 > 0) acts.push(['PICK_KNOWN_OTHER_S1', [[1.0, failSid]]]);
      if (s2 > 0) acts.push(['PICK_KNOWN_OTHER_S2', [[1.0, failSid]]]);
      if (s3 > 0) acts.push(['PICK_KNOWN_OTHER_S3', [[1.0, failSid]]]);
      return acts;
    }

    _genStep2DiffActions(u, s1, s2, s3, kcA, kcB) {
      const unkA = 2 - kcA;
      const unkB = 2 - kcB;
      const nUnkRem = unknownCount(u, s1, s2) + unkA + unkB;
      const aBase = 1 + kcA;
      const bBase = 1 + kcB;
      const acts = [];

      if (nUnkRem > 0) {
        const trans = [];
        if (u > 0) {
          const n1 = addSpecies(u - 1, s1 + 1, s2, s3, aBase);
          const n2 = addSpecies(n1[0], n1[1], n1[2], n1[3], bBase);
          trans.push([(3 * u) / nUnkRem, this.sidOf(n2[0], n2[1], n2[2], n2[3])]);
        }
        if (s1 > 0) {
          const n1 = addSpecies(u, s1 - 1, s2 + 1, s3, aBase);
          const n2 = addSpecies(n1[0], n1[1], n1[2], n1[3], bBase);
          trans.push([(2 * s1) / nUnkRem, this.sidOf(n2[0], n2[1], n2[2], n2[3])]);
        }
        if (s2 > 0) {
          const n1 = addSpecies(u, s1, s2 - 1, s3 + 1, aBase);
          const n2 = addSpecies(n1[0], n1[1], n1[2], n1[3], bBase);
          trans.push([s2 / nUnkRem, this.sidOf(n2[0], n2[1], n2[2], n2[3])]);
        }
        if (unkA > 0) {
          const n1 = addSpecies(u, s1, s2, s3, aBase + 1);
          const n2 = addSpecies(n1[0], n1[1], n1[2], n1[3], bBase);
          trans.push([unkA / nUnkRem, this.sidOf(n2[0], n2[1], n2[2], n2[3])]);
        }
        if (unkB > 0) {
          const n1 = addSpecies(u, s1, s2, s3, aBase);
          const n2 = addSpecies(n1[0], n1[1], n1[2], n1[3], bBase + 1);
          trans.push([unkB / nUnkRem, this.sidOf(n2[0], n2[1], n2[2], n2[3])]);
        }
        acts.push(['FLIP_UNKNOWN', trans]);
      }

      const b1 = addSpecies(u, s1, s2, s3, aBase);
      const b2 = addSpecies(b1[0], b1[1], b1[2], b1[3], bBase);
      const baseSid = this.sidOf(b2[0], b2[1], b2[2], b2[3]);
      if (kcA > 0) acts.push(['PICK_KNOWN_A', [[1.0, baseSid]]]);
      if (kcB > 0) acts.push(['PICK_KNOWN_B', [[1.0, baseSid]]]);
      if (s1 > 0) acts.push(['PICK_KNOWN_OTHER_S1', [[1.0, baseSid]]]);
      if (s2 > 0) acts.push(['PICK_KNOWN_OTHER_S2', [[1.0, baseSid]]]);
      if (s3 > 0) acts.push(['PICK_KNOWN_OTHER_S3', [[1.0, baseSid]]]);
      return acts;
    }

    _precompileIntraTurn() {
      for (const [u, s1, s2, s3] of iterAllCounts(NUM_SPECIES - 1)) {
        const sid = this.sidOf(u, s1, s2, s3);
        for (let kcA = 0; kcA <= 1; kcA++) {
          this._step2SameNodes.set(sid * 2 + kcA, this._genStep2SameActions(u, s1, s2, s3, kcA));
        }
        for (let kcA = 0; kcA <= 2; kcA++) {
          this._step1Nodes.set(sid * 3 + kcA, this._genStep1Actions(u, s1, s2, s3, kcA));
        }
      }
      for (const [u, s1, s2, s3] of iterAllCounts(NUM_SPECIES - 2)) {
        const sid = this.sidOf(u, s1, s2, s3);
        for (let kcA = 0; kcA <= 2; kcA++) {
          for (let kcB = 0; kcB <= 2; kcB++) {
            this._step2DiffNodes.set(
              (sid * 3 + kcA) * 3 + kcB,
              this._genStep2DiffActions(u, s1, s2, s3, kcA, kcB)
            );
          }
        }
      }
      for (let sid = 0; sid < this.numTurnStates; sid++) {
        const [u, s1, s2, s3] = this.allCounts[sid];
        this._step0Nodes[sid] = this._genStep0Actions(u, s1, s2, s3);
      }
    }

    _solveMinTurns() {
      const order = new Array(this.numTurnStates);
      for (let i = 0; i < this.numTurnStates; i++) order[i] = i;
      order.sort((a, b) => {
        const ca = this.allCounts[a];
        const cb = this.allCounts[b];
        const ra = ca[0] + ca[1] + ca[2] + ca[3];
        const rb = cb[0] + cb[1] + cb[2] + cb[3];
        if (ra !== rb) return ra - rb;
        return unknownCount(ca[0], ca[1], ca[2]) - unknownCount(cb[0], cb[1], cb[2]);
      });

      const v = this.vMinTurns;
      v[0] = 0.0;

      const s2SameCache = new Map();
      const s2DiffCache = new Map();
      const s1Cache = new Map();

      for (let idx = 0; idx < order.length; idx++) {
        const sid = order[idx];
        if (sid === 0) continue;

        let bestS0 = INF_TURNS;
        const s0Acts = this._step0Nodes[sid];
        for (let a0 = 0; a0 < s0Acts.length; a0++) {
          const trans0 = s0Acts[a0][1];
          let q0 = 0.0;
          for (let i0 = 0; i0 < trans0.length; i0++) {
            const p0 = trans0[i0][0];
            const sid1 = trans0[i0][1];
            const kcA1 = trans0[i0][2];
            const k1 = sid1 * 3 + kcA1;
            let valS1 = s1Cache.get(k1);
            if (valS1 === undefined) {
              let bestS1 = INF_TURNS;
              const s1Acts = this._step1Nodes.get(k1);
              for (let a1 = 0; a1 < s1Acts.length; a1++) {
                const trans1 = s1Acts[a1][1];
                let q1 = 0.0;
                for (let i1 = 0; i1 < trans1.length; i1++) {
                  const p1 = trans1[i1][0];
                  const isSame = trans1[i1][1];
                  const sid2 = trans1[i1][2];
                  const kcA2 = trans1[i1][3];
                  const kcB2 = trans1[i1][4];
                  let valS2;
                  if (isSame === 1) {
                    const k2 = sid2 * 2 + kcA2;
                    valS2 = s2SameCache.get(k2);
                    if (valS2 === undefined) {
                      let bestS2 = INF_TURNS;
                      const s2Acts = this._step2SameNodes.get(k2);
                      for (let a2 = 0; a2 < s2Acts.length; a2++) {
                        const trans2 = s2Acts[a2][1];
                        let q2 = 0.0;
                        for (let i2 = 0; i2 < trans2.length; i2++) {
                          const p2 = trans2[i2][0];
                          const nxtSid = trans2[i2][1];
                          q2 += p2 * (nxtSid === sid ? INF_TURNS : v[nxtSid]);
                        }
                        if (q2 < bestS2) bestS2 = q2;
                      }
                      valS2 = bestS2;
                      s2SameCache.set(k2, valS2);
                    }
                  } else {
                    const k2d = (sid2 * 3 + kcA2) * 3 + kcB2;
                    valS2 = s2DiffCache.get(k2d);
                    if (valS2 === undefined) {
                      let bestS2 = INF_TURNS;
                      const s2Acts = this._step2DiffNodes.get(k2d);
                      for (let a2 = 0; a2 < s2Acts.length; a2++) {
                        const trans2 = s2Acts[a2][1];
                        let q2 = 0.0;
                        for (let i2 = 0; i2 < trans2.length; i2++) {
                          const p2 = trans2[i2][0];
                          const nxtSid = trans2[i2][1];
                          q2 += p2 * (nxtSid === sid ? INF_TURNS : v[nxtSid]);
                        }
                        if (q2 < bestS2) bestS2 = q2;
                      }
                      valS2 = bestS2;
                      if (valS2 < INF_TURNS * 0.5) s2DiffCache.set(k2d, valS2);
                    }
                  }
                  q1 += p1 * valS2;
                }
                if (q1 < bestS1) bestS1 = q1;
              }
              valS1 = bestS1;
              if (valS1 < INF_TURNS * 0.5) s1Cache.set(k1, valS1);
            }
            q0 += p0 * valS1;
          }
          if (q0 < bestS0) bestS0 = q0;
        }
        v[sid] = 1.0 + bestS0;
      }
    }

    _solveGold() {
      // Base at t = 16
      this.vGoldP[GOLD_MAX_TURNS][0] = 1.0;
      this.vGoldNE[GOLD_MAX_TURNS][0] = 0.0;
      for (let sid = 1; sid < this.numTurnStates; sid++) {
        this.vGoldP[GOLD_MAX_TURNS][sid] = 0.0;
        this.vGoldNE[GOLD_MAX_TURNS][sid] = -this.vMinTurns[sid];
      }

      const s2SameP = new Map();
      const s2SameNE = new Map();
      const s2DiffP = new Map();
      const s2DiffNE = new Map();
      const s1P = new Map();
      const s1NE = new Map();

      for (let t = GOLD_MAX_TURNS - 1; t >= 0; t--) {
        const nextP = this.vGoldP[t + 1];
        const nextNE = this.vGoldNE[t + 1];
        const curP = this.vGoldP[t];
        const curNE = this.vGoldNE[t];

        for (const [key, acts] of this._step2SameNodes.entries()) {
          let bp = -1.0;
          let bne = -INF_TURNS;
          for (let a = 0; a < acts.length; a++) {
            const trans = acts[a][1];
            let ps = 0.0;
            let nes = 0.0;
            for (let i = 0; i < trans.length; i++) {
              const p = trans[i][0];
              const nxt = trans[i][1];
              ps += p * nextP[nxt];
              nes += p * nextNE[nxt];
            }
            if (betterGold(ps, nes, bp, bne)) {
              bp = ps;
              bne = nes;
            }
          }
          s2SameP.set(key, bp);
          s2SameNE.set(key, bne);
        }

        for (const [key, acts] of this._step2DiffNodes.entries()) {
          let bp = -1.0;
          let bne = -INF_TURNS;
          for (let a = 0; a < acts.length; a++) {
            const trans = acts[a][1];
            let ps = 0.0;
            let nes = 0.0;
            for (let i = 0; i < trans.length; i++) {
              const p = trans[i][0];
              const nxt = trans[i][1];
              ps += p * nextP[nxt];
              nes += p * nextNE[nxt];
            }
            if (betterGold(ps, nes, bp, bne)) {
              bp = ps;
              bne = nes;
            }
          }
          s2DiffP.set(key, bp);
          s2DiffNE.set(key, bne);
        }

        for (const [key, acts] of this._step1Nodes.entries()) {
          let bp = -1.0;
          let bne = -INF_TURNS;
          for (let a = 0; a < acts.length; a++) {
            const trans = acts[a][1];
            let ps = 0.0;
            let nes = 0.0;
            for (let i = 0; i < trans.length; i++) {
              const p = trans[i][0];
              const isSame = trans[i][1];
              const sid2 = trans[i][2];
              const kcA2 = trans[i][3];
              const kcB2 = trans[i][4];
              const k2 = isSame === 1 ? sid2 * 2 + kcA2 : (sid2 * 3 + kcA2) * 3 + kcB2;
              const vp = isSame === 1 ? s2SameP.get(k2) : s2DiffP.get(k2);
              const vne = isSame === 1 ? s2SameNE.get(k2) : s2DiffNE.get(k2);
              ps += p * vp;
              nes += p * vne;
            }
            if (betterGold(ps, nes, bp, bne)) {
              bp = ps;
              bne = nes;
            }
          }
          s1P.set(key, bp);
          s1NE.set(key, bne);
        }

        curP[0] = 1.0;
        curNE[0] = 0.0;
        for (let sid = 1; sid < this.numTurnStates; sid++) {
          const acts = this._step0Nodes[sid];
          let bp = -1.0;
          let bne = -INF_TURNS;
          for (let a = 0; a < acts.length; a++) {
            const trans = acts[a][1];
            let ps = 0.0;
            let nes = 0.0;
            for (let i = 0; i < trans.length; i++) {
              const p = trans[i][0];
              const k1 = trans[i][1] * 3 + trans[i][2];
              ps += p * s1P.get(k1);
              nes += p * s1NE.get(k1);
            }
            const candNE = -1.0 + nes;
            if (betterGold(ps, candNE, bp, bne)) {
              bp = ps;
              bne = candNE;
            }
          }
          curP[sid] = bp;
          curNE[sid] = bne;
        }
      }
    }

    rootValues() {
      const rootSid = this.sidOf(NUM_SPECIES, 0, 0, 0);
      return {
        expectedTurnsMinTurns: this.vMinTurns[rootSid],
        goldProb: this.vGoldP[0][rootSid],
        expectedTurnsGold: -this.vGoldNE[0][rootSid],
      };
    }

    _turnStartVal(sid, nextTurnsUsed, objective) {
      if (objective === 'min_turns') {
        const gp = nextTurnsUsed > GOLD_MAX_TURNS
          ? (sid === 0 ? 1.0 : 0.0)
          : this.vGoldP[nextTurnsUsed][sid];
        return [gp, -this.vMinTurns[sid]];
      }
      if (nextTurnsUsed > GOLD_MAX_TURNS) {
        return sid === 0 ? [1.0, 0.0] : [0.0, -this.vMinTurns[sid]];
      }
      return [this.vGoldP[nextTurnsUsed][sid], this.vGoldNE[nextTurnsUsed][sid]];
    }

    _evalStep2(isSame, sidRem, kcA, kcB, nextTurnsUsed, objective, cache) {
      const key = isSame ? '2s:' + sidRem + ':' + kcA : '2d:' + sidRem + ':' + kcA + ':' + kcB;
      if (cache.has(key)) return cache.get(key);
      const acts = isSame
        ? this._step2SameNodes.get(sidRem * 2 + kcA)
        : this._step2DiffNodes.get((sidRem * 3 + kcA) * 3 + kcB);
      let bp = -1.0;
      let bne = -INF_TURNS;
      for (let a = 0; a < acts.length; a++) {
        const trans = acts[a][1];
        let ps = 0.0;
        let nes = 0.0;
        for (let i = 0; i < trans.length; i++) {
          const p = trans[i][0];
          const [vp, vne] = this._turnStartVal(trans[i][1], nextTurnsUsed, objective);
          ps += p * vp;
          nes += p * vne;
        }
        const candNE = -1.0 + nes;
        if (this._isBetter(ps, candNE, bp, bne, objective)) {
          bp = ps;
          bne = candNE;
        }
      }
      const res = [bp, bne];
      cache.set(key, res);
      return res;
    }

    _evalStep1(sidRem, kcA, turnsUsed, objective, cache) {
      const key = '1:' + sidRem + ':' + kcA;
      if (cache.has(key)) return cache.get(key);
      const acts = this._step1Nodes.get(sidRem * 3 + kcA);
      let bp = -1.0;
      let bne = -INF_TURNS;
      for (let a = 0; a < acts.length; a++) {
        const trans = acts[a][1];
        let ps = 0.0;
        let nes = 0.0;
        for (let i = 0; i < trans.length; i++) {
          const p = trans[i][0];
          const isSame = trans[i][1];
          const sid2 = trans[i][2];
          const kcA2 = trans[i][3];
          const kcB2 = trans[i][4];
          const [vp, vne] = this._evalStep2(isSame === 1, sid2, kcA2, kcB2, turnsUsed + 1, objective, cache);
          ps += p * vp;
          nes += p * vne;
        }
        if (this._isBetter(ps, nes, bp, bne, objective)) {
          bp = ps;
          bne = nes;
        }
      }
      const res = [bp, bne];
      cache.set(key, res);
      return res;
    }

    _isBetter(pA, neA, pB, neB, objective) {
      if (objective === 'min_turns') return neA > neB + TIE_TOL;
      return betterGold(pA, neA, pB, neB);
    }

    bestAction(boardState, objective = 'gold') {
      if (objective !== 'gold' && objective !== 'min_turns') {
        throw new Error('Unsupported objective: ' + objective);
      }

      const canonical = isCanonicalInput(boardState)
        ? boardState
        : extractCanonicalBoard(boardState);

      const {
        step,
        turnsUsed,
        counts,
        kcA,
        kcB,
        same,
        otherGroups,
        openedSpecies,
        unknownIndices,
        knownClosedBySpecies,
      } = canonical;

      const sidRem = this.sidOf(counts[0], counts[1], counts[2], counts[3]);
      if (sidRem < 0) throw new Error('Invalid counts: ' + counts.join(','));

      const cache = new Map();
      const evaluated = [];

      if (step === 0) {
        const acts = this._step0Nodes[sidRem];
        if (!acts || acts.length === 0) return null;
        for (let a = 0; a < acts.length; a++) {
          const [name, trans] = acts[a];
          let ps = 0.0;
          let nes = 0.0;
          for (let i = 0; i < trans.length; i++) {
            const p = trans[i][0];
            const [vp, vne] = this._evalStep1(trans[i][1], trans[i][2], turnsUsed, objective, cache);
            ps += p * vp;
            nes += p * vne;
          }
          evaluated.push(
            this._buildActionRecord(name, ps, nes, turnsUsed, otherGroups, openedSpecies, unknownIndices, knownClosedBySpecies)
          );
        }
      } else if (step === 1) {
        const acts = this._step1Nodes.get(sidRem * 3 + kcA);
        for (let a = 0; a < acts.length; a++) {
          const [name, trans] = acts[a];
          let ps = 0.0;
          let nes = 0.0;
          for (let i = 0; i < trans.length; i++) {
            const p = trans[i][0];
            const [vp, vne] = this._evalStep2(
              trans[i][1] === 1,
              trans[i][2],
              trans[i][3],
              trans[i][4],
              turnsUsed + 1,
              objective,
              cache
            );
            ps += p * vp;
            nes += p * vne;
          }
          evaluated.push(
            this._buildActionRecord(name, ps, nes, turnsUsed, otherGroups, openedSpecies, unknownIndices, knownClosedBySpecies)
          );
        }
      } else if (step === 2) {
        const acts = same
          ? this._step2SameNodes.get(sidRem * 2 + kcA)
          : this._step2DiffNodes.get((sidRem * 3 + kcA) * 3 + kcB);
        for (let a = 0; a < acts.length; a++) {
          const [name, trans] = acts[a];
          let ps = 0.0;
          let nes = 0.0;
          for (let i = 0; i < trans.length; i++) {
            const p = trans[i][0];
            const [vp, vne] = this._turnStartVal(trans[i][1], turnsUsed + 1, objective);
            ps += p * vp;
            nes += p * vne;
          }
          evaluated.push(
            this._buildActionRecord(
              name,
              ps,
              -1.0 + nes,
              turnsUsed,
              otherGroups,
              openedSpecies,
              unknownIndices,
              knownClosedBySpecies
            )
          );
        }
      } else {
        throw new Error('Invalid step: ' + step);
      }

      evaluated.sort((a, b) => {
        if (objective === 'min_turns') {
          return a.expectedRemainingTurns - b.expectedRemainingTurns;
        }
        if (Math.abs(b.goldProb - a.goldProb) > TIE_TOL) return b.goldProb - a.goldProb;
        return a.expectedRemainingTurns - b.expectedRemainingTurns;
      });

      const best = evaluated[0];
      return {
        action: best.action,
        kind: best.kind,
        targetSpecies: best.targetSpecies,
        targetSlots: best.targetSlots,
        recommendedSlot: best.recommendedSlot,
        goldProb: best.goldProb,
        expectedTurns: best.expectedTurns,
        expectedRemainingTurns: best.expectedRemainingTurns,
        actions: evaluated,
      };
    }

    _buildActionRecord(
      name,
      goldProb,
      negExpectedRem,
      turnsUsed,
      otherGroups,
      openedSpecies,
      unknownIndices,
      knownBySp
    ) {
      const kind = name === 'FLIP_UNKNOWN' ? 'FLIP_UNKNOWN' : 'PICK_KNOWN';
      let targetSpecies = null;
      let targetSlots = [];

      if (kind === 'FLIP_UNKNOWN') {
        targetSlots = unknownIndices ? unknownIndices.slice() : [];
      } else {
        if ((name === 'PICK_KNOWN_S1' || name === 'PICK_KNOWN_OTHER_S1') && otherGroups && otherGroups.s1.length) {
          targetSpecies = otherGroups.s1[0];
        } else if ((name === 'PICK_KNOWN_S2' || name === 'PICK_KNOWN_OTHER_S2') && otherGroups && otherGroups.s2.length) {
          targetSpecies = otherGroups.s2[0];
        } else if ((name === 'PICK_KNOWN_S3' || name === 'PICK_KNOWN_OTHER_S3') && otherGroups && otherGroups.s3.length) {
          targetSpecies = otherGroups.s3[0];
        } else if (name === 'PICK_KNOWN_A' && openedSpecies && openedSpecies.length >= 1) {
          targetSpecies = openedSpecies[0];
        } else if (name === 'PICK_KNOWN_B' && openedSpecies && openedSpecies.length >= 2) {
          targetSpecies = openedSpecies[1];
        }
        if (targetSpecies !== null && knownBySp && knownBySp[targetSpecies]) {
          targetSlots = knownBySp[targetSpecies].slice();
        }
      }

      const expRem = -negExpectedRem;
      return {
        action: name,
        kind,
        targetSpecies,
        targetSlots,
        recommendedSlot: targetSlots.length ? targetSlots[0] : null,
        goldProb: goldProb,
        expectedRemainingTurns: expRem,
        expectedTurns: turnsUsed + expRem,
      };
    }
  }

  function isCanonicalInput(boardState) {
    return (
      boardState &&
      Array.isArray(boardState.counts) &&
      typeof boardState.step === 'number' &&
      !Array.isArray(boardState.knownSpecies)
    );
  }

  function deduceBoard(boardState) {
    const cleared = boardState.cleared;
    const knownSpecies = boardState.knownSpecies.slice();
    const unknownSlots = [];
    const seenCount = new Int32Array(NUM_SPECIES);

    for (let i = 0; i < DECK_SIZE; i++) {
      if (cleared[i]) {
        if (knownSpecies[i] !== null && knownSpecies[i] !== undefined) {
          seenCount[knownSpecies[i]]++;
        }
      } else if (knownSpecies[i] !== null && knownSpecies[i] !== undefined) {
        seenCount[knownSpecies[i]]++;
      } else {
        unknownSlots.push(i);
      }
    }

    const deducedIndices = [];
    if (unknownSlots.length > 0) {
      let remSpeciesCount = 0;
      let onlySp = -1;
      for (let sp = 0; sp < NUM_SPECIES; sp++) {
        if (COPIES_PER_SPECIES - seenCount[sp] > 0) {
          remSpeciesCount++;
          onlySp = sp;
        }
      }
      if (remSpeciesCount === 1 && onlySp >= 0) {
        for (const idx of unknownSlots) {
          knownSpecies[idx] = onlySp;
          deducedIndices.push(idx);
        }
      }
    }

    return { knownSpecies, deducedIndices };
  }

  function extractCanonicalBoard(boardState) {
    const cleared = boardState.cleared;
    const { knownSpecies } = deduceBoard(boardState);
    const opened = boardState.opened || [];
    const openedSet = new Set(opened);
    const openedSpecies = opened.map((idx) => knownSpecies[idx]);
    const openedUnique = new Set(openedSpecies.filter((s) => s !== null && s !== undefined));

    const clearedPerSp = new Int32Array(NUM_SPECIES);
    const kcPerSp = new Int32Array(NUM_SPECIES);
    const knownClosedBySpecies = {};
    const unknownIndices = [];

    for (let i = 0; i < DECK_SIZE; i++) {
      const sp = knownSpecies[i];
      if (cleared[i]) {
        if (sp !== null && sp !== undefined) clearedPerSp[sp]++;
      } else if (!openedSet.has(i)) {
        if (sp !== null && sp !== undefined) {
          kcPerSp[sp]++;
          if (!knownClosedBySpecies[sp]) knownClosedBySpecies[sp] = [];
          knownClosedBySpecies[sp].push(i);
        } else {
          unknownIndices.push(i);
        }
      }
    }

    let u = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const otherGroups = { s1: [], s2: [], s3: [] };

    for (let sp = 0; sp < NUM_SPECIES; sp++) {
      if (clearedPerSp[sp] === COPIES_PER_SPECIES) continue;
      const kc = kcPerSp[sp];
      if (openedUnique.has(sp)) continue;
      if (kc === 0) u++;
      else if (kc === 1) {
        s1++;
        otherGroups.s1.push(sp);
      } else if (kc === 2) {
        s2++;
        otherGroups.s2.push(sp);
      } else if (kc === 3) {
        s3++;
        otherGroups.s3.push(sp);
      }
    }

    const step = opened.length;
    let kcA = 0;
    let kcB = 0;
    let same = false;
    let openedMeta = [];

    if (step === 1) {
      const spA = openedSpecies[0];
      kcA = kcPerSp[spA];
      openedMeta = [spA];
    } else if (step === 2) {
      const spA = openedSpecies[0];
      const spB = openedSpecies[1];
      if (spA === spB) {
        same = true;
        kcA = kcPerSp[spA];
        openedMeta = [spA];
      } else {
        same = false;
        kcA = kcPerSp[spA];
        kcB = kcPerSp[spB];
        openedMeta = [spA, spB];
      }
    }

    return {
      step,
      turnsUsed: boardState.turnsUsed || 0,
      counts: [u, s1, s2, s3],
      kcA,
      kcB,
      same,
      otherGroups,
      openedSpecies: openedMeta,
      unknownIndices,
      knownClosedBySpecies,
    };
  }

  function remainingDistribution(boardState) {
    const cleared = boardState.cleared;
    const { knownSpecies } = deduceBoard(boardState);
    const opened = boardState.opened || [];
    const openedSet = new Set(opened);

    const clearedCount = new Int32Array(NUM_SPECIES);
    const knownClosed = new Int32Array(NUM_SPECIES);
    const openedInTurn = new Int32Array(NUM_SPECIES);
    let unknownCountTotal = 0;

    for (let i = 0; i < DECK_SIZE; i++) {
      const sp = knownSpecies[i];
      if (cleared[i]) {
        if (sp !== null && sp !== undefined) clearedCount[sp]++;
      } else if (openedSet.has(i)) {
        if (sp !== null && sp !== undefined) openedInTurn[sp]++;
      } else if (sp !== null && sp !== undefined) {
        knownClosed[sp]++;
      } else {
        unknownCountTotal++;
      }
    }

    const species = [];
    for (let sp = 0; sp < NUM_SPECIES; sp++) {
      const remUnk = Math.max(
        0,
        COPIES_PER_SPECIES - clearedCount[sp] - knownClosed[sp] - openedInTurn[sp]
      );
      species.push({
        id: sp,
        remainingUnknown: remUnk,
        knownClosed: knownClosed[sp],
        openedInTurn: openedInTurn[sp],
        cleared: clearedCount[sp] === COPIES_PER_SPECIES,
        prob: unknownCountTotal > 0 ? remUnk / unknownCountTotal : 0.0,
      });
    }

    return {
      unknownCount: unknownCountTotal,
      species,
    };
  }

  let _singleton = null;
  function getSolver() {
    if (!_singleton) _singleton = new CanavarSolver();
    return _singleton;
  }

  root.CanavarEngine = {
    NUM_SPECIES,
    COPIES_PER_SPECIES,
    DECK_SIZE,
    GOLD_MAX_TURNS,
    SILVER_MAX_TURNS,
    classifyTier,
    CanavarSolver,
    getSolver,
    bestAction: (boardState, objective) => getSolver().bestAction(boardState, objective),
    deduceBoard,
    extractCanonicalBoard,
    remainingDistribution,
  };
})(typeof window !== 'undefined' ? window : globalThis);
