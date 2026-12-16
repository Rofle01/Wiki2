/* ==========================================================================
   YABBY — Kralı Yakala Classic Web Worker (Off-Main-Thread Deep CRN Rollout)
   Receives WEIGHTS from index.html on init (single source of truth).
   ========================================================================== */
'use strict';

var WEIGHTS = null;
importScripts('./engine.js');

let latestRequestId = 0;

self.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === 'init') {
    WEIGHTS = msg.weights;
    self.postMessage({ type: 'ready' });
    return;
  }

  if (msg.type === 'evaluate') {
    const reqId = msg.requestId;
    latestRequestId = reqId;
    if (!WEIGHTS) return;
    try {
      const bel = computeBelief(msg.state.knownVal, msg.state.flash, null);
      const rec = evaluateBoardDecision(msg.state, bel, msg.obj, Boolean(msg.deepMode));
      if (reqId === latestRequestId) {
        self.postMessage({
          type: 'result',
          requestId: reqId,
          rec,
        });
      }
    } catch (err) {
      if (reqId === latestRequestId) {
        self.postMessage({
          type: 'error',
          requestId: reqId,
          message: String(err && err.message ? err.message : err),
        });
      }
    }
  }
};
