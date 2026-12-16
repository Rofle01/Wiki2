/* ==========================================================================
   YABBY — Kahin Yarışması Classic Web Worker (Off-Main-Thread Expectimax)
   Reuses engine.js directly via importScripts with persistent memoization.
   ========================================================================== */
'use strict';

importScripts('./engine.js');

const solver = new globalThis.KahinEngine.KahinSolver();
let latestRequestId = 0;

self.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === 'set_table') {
    solver.setOpeningTable(msg.table || null);
    return;
  }

  if (msg.type === 'recommend') {
    const reqId = msg.requestId;
    latestRequestId = reqId;
    const t0 = performance.now();
    try {
      const rec = solver.recommend(msg.params);
      if (reqId === latestRequestId) {
        self.postMessage({
          type: 'result',
          requestId: reqId,
          rec,
          dt: performance.now() - t0,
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
