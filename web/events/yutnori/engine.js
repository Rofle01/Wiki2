/* ==========================================================================
   YABBY // 倚天2 — Pure JS Yutnori Engine (1:1 Port of rules.py, pc_ai.py, model.py, onnx_eval.py)
   Zero DOM dependencies; works in Browser (window.YutnoriEngine) & Node.js.
   ========================================================================== */
((root) => {
  'use strict';

  const NUM_ROLLS = 6;
  const NUM_POSITIONS = 30;
  const HOME = 0;
  const FINISH = 29;

  const ROLL_DO = 0;
  const ROLL_GAE = 1;
  const ROLL_GEOL = 2;
  const ROLL_YUT = 3;
  const ROLL_MO = 4;
  const ROLL_BACKDO = 5;

  const EXTRA_ROLLS = new Set([ROLL_YUT, ROLL_MO]);
  const ROLL_NAMES = ['Do', 'Gae', 'Geol', 'Yut', 'Mo', 'Back-do'];
  const ROLL_NAMES_TR = ['Do (+1)', 'Gae (+2)', 'Geol (+3)', 'Yut (+4)', 'Mo (+5)', 'Back-do (-1)'];
  const OPENING_RANK = { 5: 0, 0: 1, 1: 2, 2: 3, 3: 4, 4: 5 };

  // 1:1 synced with engines/yutnori/prob_config.json
  const PROB_CONFIG = {
    roll_names: ['Do', 'Gae', 'Geol', 'Yut', 'Mo', 'Back-do'],
    roll_steps: [1, 2, 3, 4, 5, -1],
    extra_rolls: [3, 4],
    base_normal: [0.20, 0.35, 0.24, 0.08, 0.08, 0.05],
    boost_normal: 0.15,
    base_extra: [0.18, 0.32, 0.28, 0.09, 0.08, 0.05],
    boost_extra: 0.30,
    pc_normal: [0.20, 0.35, 0.24, 0.08, 0.08, 0.05],
    pc_extra: [0.18, 0.32, 0.28, 0.09, 0.08, 0.05],
  };

  // 1:1 synced with artifacts/yutnori/opening_meta.json
  const OPENING_META = {
    gold: {
      V_p_norm_20_25_b_init: 0.34913790225982666,
      V_c_norm_20_25_b_init: 0.37020090222358704,
      optimal_opening_menu_idx: 4,
      optimal_opening_menu_name: 'Mo',
      opening_menu_evs: {
        Do: 0.3606963551336899,
        Gae: 0.36206248308374334,
        Geol: 0.36307265646085146,
        Yut: 0.36318667139543787,
        Mo: 0.3634614061775739,
        'Back-do': 0.3602604965354267,
      },
      theoretical_rate: 0.3634614061775739,
    },
    silver: {
      V_p_norm_20_25_b_init: 0.800209105014801,
      V_c_norm_20_25_b_init: 0.7866335511207581,
      optimal_opening_menu_idx: 5,
      optimal_opening_menu_name: 'Back-do',
      opening_menu_evs: {
        Do: 0.7927594349682331,
        Gae: 0.791878936290741,
        Geol: 0.7912278579473495,
        Yut: 0.7911543728838795,
        Mo: 0.7909773004417834,
        'Back-do': 0.7930403551553425,
      },
      theoretical_rate: 0.7930403551553425,
    },
  };

  function getPlayerProbs(menu, isExtra) {
    const base = isExtra ? PROB_CONFIG.base_extra : PROB_CONFIG.base_normal;
    const boost = isExtra ? PROB_CONFIG.boost_extra : PROB_CONFIG.boost_normal;
    const pM = base[menu];
    const pMNew = pM + boost;
    const scale = (1.0 - pMNew) / (1.0 - pM);
    const out = new Float64Array(NUM_ROLLS);
    let sum = 0;
    for (let r = 0; r < NUM_ROLLS; r++) {
      out[r] = r === menu ? pMNew : base[r] * scale;
      sum += out[r];
    }
    for (let r = 0; r < NUM_ROLLS; r++) out[r] /= sum;
    return out;
  }

  function getPcProbs(isExtra) {
    return Float64Array.from(isExtra ? PROB_CONFIG.pc_extra : PROB_CONFIG.pc_normal);
  }

  const P_NORM = Array.from({ length: NUM_ROLLS }, (_, m) => getPlayerProbs(m, false));
  const P_EXTRA = Array.from({ length: NUM_ROLLS }, (_, m) => getPlayerProbs(m, true));

  function playerStartsOpening(pRoll, cRoll) {
    return OPENING_RANK[pRoll] < OPENING_RANK[cRoll];
  }

  // Build exact 30x6 NEXT_POS table
  const NEXT_POS = (() => {
    const table = Array.from({ length: NUM_POSITIONS }, () => new Int32Array(NUM_ROLLS));
    const pathFrom5 = [20, 21, 22, 23, 24, 15, 16, 17, 18, 19, 29];
    const pathFrom10 = [25, 26, 22, 27, 28, 29];
    const pathFrom22 = [27, 28, 29];
    const adv = (path, idx, steps) => (idx + steps < path.length ? path[idx + steps] : FINISH);

    for (let pos = 0; pos < NUM_POSITIONS; pos++) {
      for (let roll = 0; roll < 5; roll++) {
        const steps = roll + 1;
        if (pos === FINISH) table[pos][roll] = FINISH;
        else if (pos === HOME) table[pos][roll] = steps;
        else if (pos === 5) table[pos][roll] = adv(pathFrom5, -1, steps);
        else if (pos === 10) table[pos][roll] = adv(pathFrom10, -1, steps);
        else if (pos === 22) table[pos][roll] = adv(pathFrom22, -1, steps);
        else if (pos === 20 || pos === 21 || pos === 23 || pos === 24) {
          table[pos][roll] = adv(pathFrom5, pathFrom5.indexOf(pos), steps);
        } else if (pos === 25 || pos === 26) {
          table[pos][roll] = adv(pathFrom10, pathFrom10.indexOf(pos), steps);
        } else if (pos === 27 || pos === 28) {
          table[pos][roll] = adv(pathFrom22, pathFrom22.indexOf(pos), steps);
        } else {
          const nxt = pos + steps;
          table[pos][roll] = nxt >= 20 ? FINISH : nxt;
        }
      }

      if (pos === HOME) table[pos][ROLL_BACKDO] = HOME;
      else if (pos === FINISH || pos === 1) table[pos][ROLL_BACKDO] = FINISH;
      else if (pos >= 2 && pos <= 19) table[pos][ROLL_BACKDO] = pos - 1;
      else if (pos === 20) table[pos][ROLL_BACKDO] = 5;
      else if (pos === 21) table[pos][ROLL_BACKDO] = 20;
      else if (pos === 22) table[pos][ROLL_BACKDO] = 21;
      else if (pos === 23) table[pos][ROLL_BACKDO] = 22;
      else if (pos === 24) table[pos][ROLL_BACKDO] = 23;
      else if (pos === 25) table[pos][ROLL_BACKDO] = 10;
      else if (pos === 26) table[pos][ROLL_BACKDO] = 25;
      else if (pos === 27) table[pos][ROLL_BACKDO] = 22;
      else if (pos === 28) table[pos][ROLL_BACKDO] = 27;
    }
    return table;
  })();

  function getLegalActions(moverPair, roll) {
    const [a, b] = moverPair;
    if (a === FINISH && b === FINISH) return [];
    if (a >= 1 && a <= 28 && a === b) return [0];
    if (b === FINISH) return [0];
    if (a === HOME && b === HOME) return [0];
    if (a === HOME) return roll === ROLL_BACKDO ? [0] : [0, 1];
    return [0, 1];
  }

  function actionSrcDst(moverPair, actionIdx, roll) {
    const [a, b] = moverPair;
    if (a >= 1 && a <= 28 && a === b) return [a, NEXT_POS[a][roll]];
    if (b === FINISH) return [a, NEXT_POS[a][roll]];
    if (a === HOME && b === HOME) return [HOME, NEXT_POS[HOME][roll]];
    if (a === HOME && roll === ROLL_BACKDO) return [b, NEXT_POS[b][roll]];
    return actionIdx === 0 ? [a, NEXT_POS[a][roll]] : [b, NEXT_POS[b][roll]];
  }

  function applyMove(moverPair, oppPair, actionIdx, roll) {
    const [a, b] = moverPair;
    const [oa, ob] = oppPair;
    let dst = 0;
    let newMover;
    let finishedCount = 0;

    if (a >= 1 && a <= 28 && a === b) {
      dst = NEXT_POS[a][roll];
      newMover = [dst, dst];
      finishedCount = dst === FINISH ? 2 : 0;
    } else if (a === HOME && b === HOME) {
      if (roll === ROLL_BACKDO) {
        return { newMover: [a, b], newOpp: [oa, ob], capturedCount: 0, finishedCount: 0, src: 0, dst: 0 };
      }
      dst = NEXT_POS[HOME][roll];
      newMover = [HOME, dst];
    } else if (b === FINISH) {
      if (a === HOME && roll === ROLL_BACKDO) {
        return { newMover: [a, b], newOpp: [oa, ob], capturedCount: 0, finishedCount: 0, src: 0, dst: 0 };
      }
      dst = NEXT_POS[a][roll];
      newMover = dst <= FINISH ? [dst, FINISH] : [FINISH, dst];
      if (newMover[0] > newMover[1]) newMover = [newMover[1], newMover[0]];
      finishedCount = dst === FINISH ? 1 : 0;
    } else if (a === HOME && roll === ROLL_BACKDO) {
      dst = NEXT_POS[b][roll];
      newMover = dst <= HOME ? [dst, HOME] : [HOME, dst];
      if (newMover[0] > newMover[1]) newMover = [newMover[1], newMover[0]];
      finishedCount = dst === FINISH ? 1 : 0;
    } else {
      let p0, p1;
      if (actionIdx === 0) {
        dst = NEXT_POS[a][roll];
        p0 = dst;
        p1 = b;
      } else {
        dst = NEXT_POS[b][roll];
        p0 = a;
        p1 = dst;
      }
      newMover = p0 <= p1 ? [p0, p1] : [p1, p0];
      finishedCount = dst === FINISH ? 1 : 0;
    }

    let capturedCount = 0;
    let newOpp = [oa, ob];
    if (dst >= 1 && dst <= 28) {
      let noa = oa;
      let nob = ob;
      if (oa === dst) {
        noa = HOME;
        capturedCount += 1;
      }
      if (ob === dst) {
        nob = HOME;
        capturedCount += 1;
      }
      newOpp = noa <= nob ? [noa, nob] : [nob, noa];
    }

    const [src] = actionSrcDst(moverPair, actionIdx, roll);
    return { newMover, newOpp, capturedCount, finishedCount, src, dst };
  }

  // PC AI deterministic priority (1:1 with pc_ai.py)
  const DIST_TO_FINISH = {
    29: 0,
    19: 1, 18: 2, 17: 3, 16: 4, 15: 5,
    28: 1, 27: 2, 22: 3,
    26: 4, 25: 5,
    24: 6, 23: 7,
    21: 8, 20: 9,
    14: 6, 13: 7, 12: 8, 11: 9,
    10: 6,
    9: 11, 8: 12, 7: 13, 6: 14,
    5: 9,
    4: 16, 3: 17, 2: 18, 1: 19,
    0: 20,
  };
  const SHORTCUT_RANK = { 22: 3, 10: 2, 5: 1 };

  function cmpTuple(a, b) {
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return a[i] - b[i];
    }
    return 0;
  }

  function choosePcAction(pcPair, playerPair, roll) {
    const actions = getLegalActions(pcPair, roll);
    if (actions.length <= 1) return actions[0] ?? 0;

    let bestAct = actions[0];
    let bestKey = null;

    for (const act of actions) {
      const [src, dst] = actionSrcDst(pcPair, act, roll);
      const res = applyMove(pcPair, playerPair, act, roll);
      const other = src === pcPair[0] ? pcPair[1] : pcPair[0];
      const isUpgi =
        dst >= 1 &&
        dst <= 28 &&
        other === dst &&
        !(pcPair[0] >= 1 && pcPair[0] <= 28 && pcPair[0] === pcPair[1]);
      const upgiProg = isUpgi ? -DIST_TO_FINISH[dst] : -999;
      const shortcut = SHORTCUT_RANK[dst] || 0;
      const moveProg = src > HOME ? -DIST_TO_FINISH[dst] : -100 - DIST_TO_FINISH[dst];
      const key = [res.capturedCount, res.finishedCount, upgiProg, shortcut, moveProg];

      if (bestKey === null || cmpTuple(key, bestKey) > 0) {
        bestKey = key;
        bestAct = act;
      }
    }
    return bestAct;
  }

  // 128-dim Feature Encoder (1:1 with model.py)
  const FEATURE_DIM = 128;

  function encodeStateInto(buf, offset, t, s, pa, pb, ca, cb) {
    buf.fill(0, offset, offset + FEATURE_DIM);
    buf[offset + pa] = 1.0;
    buf[offset + 30 + pb] = 1.0;
    buf[offset + 60 + ca] = 1.0;
    buf[offset + 90 + cb] = 1.0;
    buf[offset + 120] = t / 20.0;
    buf[offset + 121] = s / 30.0;
    buf[offset + 122] = (s - 22.0) / 10.0;
    buf[offset + 123] = (s - 15.0) / 10.0;
    buf[offset + 124] = pa >= 1 && pa <= 28 && pa === pb ? 1.0 : 0.0;
    buf[offset + 125] = ca >= 1 && ca <= 28 && ca === cb ? 1.0 : 0.0;
    buf[offset + 126] = s >= 22 ? 1.0 : 0.0;
    buf[offset + 127] = s >= 15 ? 1.0 : 0.0;
  }

  function encodeState(t, s, pa, pb, ca, cb) {
    const out = new Float32Array(FEATURE_DIM);
    encodeStateInto(out, 0, t, s, pa, pb, ca, cb);
    return out;
  }

  // ONNX Session Manager
  let session = null;
  let ortRef = null;

  async function init(ortObj, modelUrl = './yabby_yutnori.onnx') {
    if (session) return session;
    ortRef = ortObj || root.ort;
    if (!ortRef) throw new Error('onnxruntime (ort) is not loaded');
    if (ortRef.env && ortRef.env.wasm) {
      ortRef.env.wasm.numThreads = 1;
      ortRef.env.wasm.proxy = false;
    }
    const providers = typeof window === 'undefined' ? ['cpu'] : ['wasm'];
    session = await ortRef.InferenceSession.create(modelUrl, { executionProviders: providers });
    return session;
  }

  async function predictBatch(featuresFloat32, batchSize) {
    if (!session) throw new Error('YutnoriEngine.init() must be called first');
    const tensor = new ortRef.Tensor('float32', featuresFloat32, [batchSize, FEATURE_DIM]);
    const out = await session.run({ features: tensor });
    return out.values.data;
  }

  function terminalValue(sNext, objective) {
    if (objective === 'gold') return sNext >= 22 ? 1.0 : 0.0;
    if (objective === 'silver') return sNext >= 15 ? 1.0 : 0.0;
    throw new Error(`Unsupported objective: ${objective}`);
  }

  function colIndex(roll, objective) {
    const isExt = EXTRA_ROLLS.has(roll);
    if (objective === 'gold') return isExt ? 1 : 0;
    if (objective === 'silver') return isExt ? 3 : 2;
    throw new Error(`Unsupported objective: ${objective}`);
  }

  async function evalLeaves(state, rolls, objective) {
    const { t, s, pPair, cPair, isExtra } = state;
    const cost = isExtra ? 0 : 1;
    const tNext = isExtra ? t : t - 1;

    const results = {};
    const queryMeta = [];
    const queries = [];

    for (const r of rolls) {
      const actions = getLegalActions(pPair, r);
      const vals = new Array(actions.length).fill(0.0);
      for (let slot = 0; slot < actions.length; slot++) {
        const act = actions[slot];
        const res = applyMove(pPair, cPair, act, r);
        const sNext = Math.max(0, Math.min(30, s - cost + res.capturedCount + res.finishedCount));

        if (res.newMover[0] === FINISH && res.newMover[1] === FINISH) {
          vals[slot] = terminalValue(sNext, objective);
        } else if (!EXTRA_ROLLS.has(r) && tNext === 0) {
          vals[slot] = 0.0;
        } else {
          queryMeta.push([r, slot, colIndex(r, objective)]);
          queries.push([tNext, sNext, res.newMover[0], res.newMover[1], res.newOpp[0], res.newOpp[1]]);
        }
      }
      results[r] = vals;
    }

    if (queries.length > 0) {
      const buf = new Float32Array(queries.length * FEATURE_DIM);
      for (let i = 0; i < queries.length; i++) {
        const [qt, qs, pa, pb, ca, cb] = queries[i];
        encodeStateInto(buf, i * FEATURE_DIM, qt, qs, pa, pb, ca, cb);
      }
      const preds = await predictBatch(buf, queries.length);
      for (let i = 0; i < queryMeta.length; i++) {
        const [r, slot, col] = queryMeta[i];
        results[r][slot] = preds[i * 4 + col];
      }
    }

    return results;
  }

  async function bestMenu(state, objective = 'gold') {
    const allRolls = [0, 1, 2, 3, 4, 5];
    const leaves = await evalLeaves(state, allRolls, objective);
    const qRolls = new Float64Array(NUM_ROLLS);
    for (let r = 0; r < NUM_ROLLS; r++) {
      qRolls[r] = Math.max(...leaves[r]);
    }
    const pMat = state.isExtra ? P_EXTRA : P_NORM;
    const menuValues = new Float64Array(NUM_ROLLS);
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let m = 0; m < NUM_ROLLS; m++) {
      let ev = 0;
      for (let r = 0; r < NUM_ROLLS; r++) {
        ev += pMat[m][r] * qRolls[r];
      }
      menuValues[m] = ev;
      if (ev > bestVal) {
        bestVal = ev;
        bestIdx = m;
      }
    }
    return { bestMenu: bestIdx, menuValues, rollBestValues: qRolls };
  }

  async function bestPieceAction(state, roll, objective = 'gold') {
    const actions = getLegalActions(state.pPair, roll);
    if (actions.length <= 1) {
      const leaves = await evalLeaves(state, [roll], objective);
      return { bestAction: actions[0] ?? 0, actionValues: leaves[roll], actions };
    }
    const leaves = await evalLeaves(state, [roll], objective);
    const vals = leaves[roll];
    let bestSlot = 0;
    for (let i = 1; i < vals.length; i++) {
      if (vals[i] > vals[bestSlot]) bestSlot = i;
    }
    return { bestAction: actions[bestSlot], actionValues: vals, actions };
  }

  function openingAdvice(objective = 'gold') {
    return OPENING_META[objective] || OPENING_META.gold;
  }

  const api = {
    NUM_ROLLS,
    NUM_POSITIONS,
    HOME,
    FINISH,
    ROLL_DO,
    ROLL_GAE,
    ROLL_GEOL,
    ROLL_YUT,
    ROLL_MO,
    ROLL_BACKDO,
    EXTRA_ROLLS,
    ROLL_NAMES,
    ROLL_NAMES_TR,
    OPENING_RANK,
    PROB_CONFIG,
    OPENING_META,
    NEXT_POS,
    FEATURE_DIM,
    getPlayerProbs,
    getPcProbs,
    playerStartsOpening,
    getLegalActions,
    actionSrcDst,
    applyMove,
    choosePcAction,
    encodeState,
    encodeStateInto,
    init,
    predictBatch,
    bestMenu,
    bestPieceAction,
    openingAdvice,
  };

  root.YutnoriEngine = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
