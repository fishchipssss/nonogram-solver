// Nonogram solver for make.fun bounty "Build the best nonogram solver, 2 December 2026".
//
// Entry point per the competition harness (program/v1): Node 22 runs `node /bot/main.ts`.
// Plain JavaScript in a .ts file (no TypeScript-only syntax, no dependencies), so
// Node's type stripping runs it as-is.
//
// Input : $MAKEFUN_INPUT_DIR/<id>/puzzle.txt   (default /input)
//           line 1: "<width> <height>", then <height> row-clue lines, then
//           <width> column-clue lines; a clue is space-separated block
//           lengths, "0" for an empty line.
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
//           one line per row, '#' filled, '.' empty.
//
// Method:
//  1. Exact line deduction: for each line, a forward/backward DP over a block
//     automaton finds every cell that takes the same value in all completions
//     of that line consistent with the cells already known.
//  2. Worklist propagation: deductions are applied to rows/columns, and only
//     lines crossing a changed cell are re-examined, to a fixed point.
//  3. CDCL SAT fallback (block-start encoding, deterministic conflict
//     budget by puzzle size): cracks the dense random instances where line
//     deduction fixes almost nothing.
//  4. Probing / depth-first search on single cells (most constrained line
//     first), kept only as a cheap fallback for small puzzles.
// All limits are deterministic step/conflict budgets (no wall clock, no
// randomness), so two runs on the same input write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import v8 from 'node:v8';

// The harness allows 512 MB; without a cap V8 sizes its heap from the host
// (several GB here) and the process RSS grows past 512 MB on the big
// puzzles. Cap the old space so the heap stays small and GC runs early;
// measured no slowdown on the practice set (52.3 s with the cap vs 52.2 s
// without) and peak RSS drops from ~780 MB to ~495 MB.
v8.setFlagsFromString('--max-old-space-size=400');

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------------------------------------------------------------------------
// Line automaton helpers. State (b, r) encoded b * stride + r, stride = L + 1
// where L = the line's longest block; r = 0: not inside a block, next block
// is b; r > 0: inside block b, r filled cells so far.
// ---------------------------------------------------------------------------
function makeLine(clue) {
  const k = clue.length;
  let L = 1;
  for (const c of clue) if (c > L) L = c;
  const stride = L + 1;
  const states = (k + 1) * stride;
  const fNext = new Int32Array(states).fill(-1); // place a filled cell
  const eNext = new Int32Array(states).fill(-1); // place an empty cell
  for (let b = 0; b <= k; b++) {
    for (let r = 0; r <= L; r++) {
      const s = b * stride + r;
      if (r === 0) {
        eNext[s] = s;
        if (b < k) fNext[s] = b * stride + 1;
      } else if (b < k) {
        if (r < clue[b]) fNext[s] = b * stride + r + 1;
        if (r === clue[b]) eNext[s] = (b + 1) * stride;
      }
    }
  }
  const accept = new Uint8Array(states);
  accept[k * stride] = 1;
  if (k > 0) accept[(k - 1) * stride + clue[k - 1]] = 1;
  return { clue, k, stride, states, fNext, eNext, accept };
}

// For the line's current cells, compute [canF, canE] (scratch arrays reused by
// the caller) or return false on contradiction.
function linePossibilities(line, cells, n, scratch) {
  const { states, fNext, eNext, accept } = line;
  const { fwd, bwd, canF, canE } = scratch;
  // fwd[p * states + s]
  fwd.fill(0, 0, (n + 1) * states);
  fwd[0] = 1;
  for (let p = 0; p < n; p++) {
    const base = p * states, nb = (p + 1) * states;
    const cell = cells[p];
    let any = false;
    for (let s = 0; s < states; s++) {
      if (!fwd[base + s]) continue;
      if (cell !== FILLED) { const t = eNext[s]; if (t >= 0) { fwd[nb + t] = 1; any = true; } }
      if (cell !== EMPTY) { const t = fNext[s]; if (t >= 0) { fwd[nb + t] = 1; any = true; } }
    }
    if (!any) return false;
  }
  let anyAccept = false;
  for (let s = 0; s < states; s++) if (fwd[n * states + s] && accept[s]) { anyAccept = true; break; }
  if (!anyAccept) return false;
  bwd.fill(0, 0, (n + 1) * states);
  for (let s = 0; s < states; s++) if (accept[s]) bwd[n * states + s] = fwd[n * states + s];
  for (let p = n - 1; p >= 0; p--) {
    const base = p * states, nb = (p + 1) * states;
    const cell = cells[p];
    for (let s = 0; s < states; s++) {
      if (!fwd[base + s]) continue;
      if (cell !== FILLED) { const t = eNext[s]; if (t >= 0 && bwd[nb + t]) { bwd[base + s] = 1; continue; } }
      if (cell !== EMPTY) { const t = fNext[s]; if (t >= 0 && bwd[nb + t]) bwd[base + s] = 1; }
    }
  }
  for (let p = 0; p < n; p++) {
    const base = p * states, nb = (p + 1) * states;
    const cell = cells[p];
    let f = false, e = false;
    for (let s = 0; s < states; s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      if (cell !== EMPTY) { const t = fNext[s]; if (t >= 0 && bwd[nb + t]) f = true; }
      if (cell !== FILLED) { const t = eNext[s]; if (t >= 0 && bwd[nb + t]) e = true; }
      if (f && e) break;
    }
    if (!f && !e) return false;
    canF[p] = f; canE[p] = e;
  }
  return true;
}

// Count completions of a line, capped (used to rank lines for branching).
function lineCount(line, cells, n, cap, scratchCounts) {
  const { states, fNext, eNext, accept } = line;
  let cur = scratchCounts.a, nxt = scratchCounts.b;
  cur.fill(0); nxt.fill(0);
  cur[0] = 1;
  for (let p = 0; p < n; p++) {
    nxt.fill(0);
    const cell = cells[p];
    let any = false;
    for (let s = 0; s < states; s++) {
      const ways = cur[s];
      if (!ways) continue;
      if (cell !== FILLED) { const t = eNext[s]; if (t >= 0) { nxt[t] = Math.min(cap, nxt[t] + ways); any = true; } }
      if (cell !== EMPTY) { const t = fNext[s]; if (t >= 0) { nxt[t] = Math.min(cap, nxt[t] + ways); any = true; } }
    }
    if (!any) return 0;
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  let total = 0;
  for (let s = 0; s < states; s++) if (accept[s]) total = Math.min(cap, total + cur[s]);
  return total;
}

// ---------------------------------------------------------------------------
// Puzzle context: prebuilt line automata + reusable scratch buffers.
// ---------------------------------------------------------------------------
function makeCtx(W, H, rowClues, colClues) {
  const rowLines = rowClues.map(makeLine);
  const colLines = colClues.map(makeLine);
  let maxStates = 0, maxN = Math.max(W, H);
  for (const l of [...rowLines, ...colLines]) if (l.states > maxStates) maxStates = l.states;
  const scratch = {
    fwd: new Uint8Array((maxN + 1) * maxStates),
    bwd: new Uint8Array((maxN + 1) * maxStates),
    canF: new Array(maxN).fill(false),
    canE: new Array(maxN).fill(false),
  };
  const counts = { a: new Float64Array(maxStates), b: new Float64Array(maxStates) };
  return { W, H, rowLines, colLines, rowCluesRaw: rowClues, colCluesRaw: colClues, scratch, counts, rowBuf: new Int8Array(maxN), colBuf: new Int8Array(maxN) };
}

// Worklist propagation. Mutates grid. Returns 'solved'|'stuck'|'contradiction'.
function propagate(ctx, grid, seedRows, seedCols) {
  const { W, H, rowLines, colLines, scratch } = ctx;
  const rowQ = new Int32Array(H), colQ = new Int32Array(W);
  const inRow = new Uint8Array(H), inCol = new Uint8Array(W);
  let rn = 0, cn = 0;
  if (seedRows) { for (const y of seedRows) if (!inRow[y]) { inRow[y] = 1; rowQ[rn++] = y; } }
  else { for (let y = 0; y < H; y++) { inRow[y] = 1; rowQ[rn++] = y; } }
  if (seedCols) { for (const x of seedCols) if (!inCol[x]) { inCol[x] = 1; colQ[cn++] = x; } }
  else { for (let x = 0; x < W; x++) { inCol[x] = 1; colQ[cn++] = x; } }
  const buf = ctx.rowBuf;
  while (rn > 0 || cn > 0) {
    while (rn > 0) {
      const y = rowQ[--rn]; inRow[y] = 0;
      for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
      if (!linePossibilities(rowLines[y], buf, W, scratch)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (buf[x] === UNKNOWN) {
          const v = scratch.canF[x] && !scratch.canE[x] ? FILLED : scratch.canE[x] && !scratch.canF[x] ? EMPTY : 0;
          if (v) { grid[y * W + x] = v; if (!inCol[x]) { inCol[x] = 1; colQ[cn++] = x; } }
        }
      }
    }
    while (cn > 0) {
      const x = colQ[--cn]; inCol[x] = 0;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
      if (!linePossibilities(colLines[x], buf, H, scratch)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (buf[y] === UNKNOWN) {
          const v = scratch.canF[y] && !scratch.canE[y] ? FILLED : scratch.canE[y] && !scratch.canF[y] ? EMPTY : 0;
          if (v) { grid[y * W + x] = v; if (!inRow[y]) { inRow[y] = 1; rowQ[rn++] = y; } }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function mostConstrainedLine(ctx, grid) {
  const { W, H, rowLines, colLines, counts } = ctx;
  const CAP = 100000;
  const buf = ctx.rowBuf;
  let best = null;
  for (let y = 0; y < H; y++) {
    let has = false;
    for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]; if (buf[x] === UNKNOWN) has = true; }
    if (!has) continue;
    const c = lineCount(rowLines[y], buf, W, CAP, counts);
    if (c === 0) return { contradiction: true };
    if (!best || c < best.count) best = { isRow: true, index: y, count: c };
    if (c === 2) return best;
  }
  for (let x = 0; x < W; x++) {
    let has = false;
    for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]; if (buf[y] === UNKNOWN) has = true; }
    if (!has) continue;
    const c = lineCount(colLines[x], buf, H, CAP, counts);
    if (c === 0) return { contradiction: true };
    if (!best || c < best.count) best = { isRow: false, index: x, count: c };
    if (c === 2) return best;
  }
  return best;
}

// Full probing: for every unknown cell, tentatively set each value and run
// (incremental, seeded) propagation; if one value contradicts, the other
// is forced. Repeats until a whole round forces nothing. This is the
// pbnsolve-style step that cracks random instances whose line deduction
// alone is weak. budget.trials caps the number of trial propagations.
function probeAll(ctx, grid, budget) {
  const { W, H } = ctx;
  for (;;) {
    let progressed = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      if (budget.trials-- <= 0) return 'stuck';
      let forced = 0;
      for (const val of [FILLED, EMPTY]) {
        const trial = Int8Array.from(grid);
        trial[idx] = val;
        const y = Math.floor(idx / W), x = idx % W;
        if (propagate(ctx, trial, [y], [x]) === 'contradiction') { forced = val === FILLED ? EMPTY : FILLED; break; }
      }
      if (forced) {
        grid[idx] = forced;
        const st = propagate(ctx, grid);
        if (st !== 'stuck') return st;
        progressed = true;
        break; // restart the round on the new grid
      }
    }
    if (!progressed) return 'stuck';
  }
}

function search(ctx, grid, budget) {
  let st = propagate(ctx, grid);
  if (st !== 'stuck') return st;
  st = probeAll(ctx, grid, budget);
  if (st !== 'stuck') return st;
  if (budget.nodes <= 0) return 'stuck';
  budget.nodes--;
  const line = mostConstrainedLine(ctx, grid);
  if (!line) return 'solved';
  if (line.contradiction) return 'contradiction';
  const { W, H } = ctx;
  let idx = -1;
  if (line.isRow) { for (let x = 0; x < W; x++) if (grid[line.index * W + x] === UNKNOWN) { idx = line.index * W + x; break; } }
  else { for (let y = 0; y < H; y++) if (grid[y * W + line.index] === UNKNOWN) { idx = y * W + line.index; break; } }
  for (const val of [FILLED, EMPTY]) {
    const trial = Int8Array.from(grid);
    trial[idx] = val;
    const r = search(ctx, trial, budget);
    if (r === 'solved') { grid.set(trial); return 'solved'; }
    if (budget.nodes <= 0 || budget.trials <= 0) return 'stuck';
  }
  return 'contradiction';
}



function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashClues(rowClues, colClues) {
  let h = 2166136261 >>> 0;
  const mix = (v) => { h ^= v + 1; h = Math.imul(h, 16777619); };
  for (const c of rowClues) { mix(c.length); for (const v of c) mix(v); }
  for (const c of colClues) { mix(c.length); for (const v of c) mix(v); }
  return h >>> 0;
}

// DP table of completion counts for a line: cnt[p][s] (Float64, capped).
function countTable(line, cells, n) {
  const { states, fNext, eNext, accept } = line;
  const cnt = new Array(n + 1);
  cnt[n] = new Float64Array(states);
  for (let s = 0; s < states; s++) if (accept[s]) cnt[n][s] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const row = new Float64Array(states);
    const cell = cells[p];
    for (let s = 0; s < states; s++) {
      let total = 0;
      if (cell !== FILLED) { const t = eNext[s]; if (t >= 0) total += cnt[p + 1][t]; }
      if (cell !== EMPTY) { const t = fNext[s]; if (t >= 0) total += cnt[p + 1][t]; }
      row[s] = Math.min(1e15, total);
    }
    cnt[p] = row;
  }
  return cnt;
}

// ---------------------------------------------------------------------------
// Sequential importance sampling: build a full grid cell by cell in
// row-major order. Both the row and the column automaton state are
// deterministic given the prefix, and precomputed DP count tables give the
// number of completions of each line from each state; choosing each cell
// with probability proportional to (row completions x column completions)
// approximates sampling a uniformly random solution, which suits these
// loose random instances with very many solutions. A dead end restarts
// with the next draws of the deterministic PRNG stream.
// ---------------------------------------------------------------------------
function sampleSolve(ctx, grid, maxAttempts) {
  const { W, H, rowLines, colLines } = ctx;
  const fixed = Int8Array.from(grid);
  const rng = mulberry32(hashClues(ctx.rowCluesRaw, ctx.colCluesRaw) ^ 0x9e3779b9);
  const rowCnt = [], colCnt = [];
  const buf = ctx.rowBuf;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = fixed[y * W + x];
    const cnt = countTable(rowLines[y], buf, W);
    if (cnt[0][0] === 0) return 'contradiction';
    rowCnt.push(cnt);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = fixed[y * W + x];
    const cnt = countTable(colLines[x], buf, H);
    if (cnt[0][0] === 0) return 'contradiction';
    colCnt.push(cnt);
  }
  const colStates = new Int32Array(W);
  const newColStates = new Int32Array(W);
  const work = Int8Array.from(fixed);
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    colStates.fill(0);
    work.set(fixed);
    let ok = true;
    for (let y = 0; y < H && ok; y++) {
      const rl = rowLines[y];
      let rs = 0;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const known = fixed[idx];
        const cl = colLines[x];
        const cs = colStates[x];
        let wF = 0, wE = 0, nsF = -1, nsE = -1, ncF = -1, ncE = -1;
        if (known !== EMPTY) {
          nsF = rl.fNext[rs]; ncF = cl.fNext[cs];
          if (nsF >= 0 && ncF >= 0 && rowCnt[y][x + 1][nsF] > 0) wF = colCnt[x][y + 1][ncF];
        }
        if (known !== FILLED) {
          nsE = rl.eNext[rs]; ncE = cl.eNext[cs];
          if (nsE >= 0 && ncE >= 0 && rowCnt[y][x + 1][nsE] > 0) wE = colCnt[x][y + 1][ncE];
        }
        if (wF === 0 && wE === 0) { ok = false; break; }
        let val;
        if (wF === 0) val = EMPTY;
        else if (wE === 0) val = FILLED;
        else val = rng() * (wF + wE) < wF ? FILLED : EMPTY;
        if (val === FILLED) { work[idx] = FILLED; rs = nsF; newColStates[x] = ncF; }
        else { work[idx] = EMPTY; rs = nsE; newColStates[x] = ncE; }
      }
      if (ok) colStates.set(newColStates);
    }
    if (ok) { grid.set(work); return 'solved'; }
  }
  return 'stuck';
}


// ---------------------------------------------------------------------------
// Hybrid: randomized row-pattern DFS. Rows are assigned top to bottom;
// each row's pattern is sampled cell by cell with weights from the column
// completion-count tables (hard-filtered by both automata and by the
// cells currently known), then worklist propagation runs; failure restores
// the grid and the next sampled pattern is tried (a bounded number per
// row), then the search backtracks. Deterministic: one PRNG stream seeded
// from the clues drives every choice.
// ---------------------------------------------------------------------------

function buildFeas(line, cells, n) {
  const { states, fNext, eNext, accept } = line;
  const fwd = new Array(n + 1), bwd = new Array(n + 1);
  fwd[0] = new Set([0]);
  for (let p = 0; p < n; p++) {
    const s = new Set();
    for (const st of fwd[p]) {
      if (cells[p] !== FILLED && eNext[st] >= 0) s.add(eNext[st]);
      if (cells[p] !== EMPTY && fNext[st] >= 0) s.add(fNext[st]);
    }
    fwd[p + 1] = s;
  }
  bwd[n] = new Set();
  for (let s = 0; s < states; s++) if (accept[s]) bwd[n].add(s);
  for (let p = n - 1; p >= 0; p--) {
    const s = new Set();
    for (let st = 0; st < states; st++) {
      if (cells[p] !== FILLED && eNext[st] >= 0 && bwd[p + 1].has(eNext[st])) s.add(st);
      if (cells[p] !== EMPTY && fNext[st] >= 0 && bwd[p + 1].has(fNext[st])) s.add(st);
    }
    bwd[p] = s;
  }
  const feas = new Array(n + 1);
  for (let p = 0; p <= n; p++) {
    feas[p] = new Set();
    for (const s of fwd[p]) if (bwd[p].has(s)) feas[p].add(s);
  }
  return feas;
}

function hybridSolve(ctx, grid, budget) {
  const { W, H, rowLines, colLines } = ctx;
  const fixed0 = Int8Array.from(grid);
  const rowCnt = [], colCnt = [], colFeas = [];
  const buf = ctx.rowBuf;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = fixed0[y * W + x];
    const cnt = countTable(rowLines[y], buf, W);
    if (cnt[0][0] === 0) return 'contradiction';
    rowCnt.push(cnt);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = fixed0[y * W + x];
    const cnt = countTable(colLines[x], buf, H);
    if (cnt[0][0] === 0) return 'contradiction';
    colCnt.push(cnt);
    colFeas.push(buildFeas(colLines[x], buf, H));
  }
  const allCols = Array.from({ length: W }, (_, x) => x);

  // Enumerate patterns for row y consistent with `base` known cells and
  // the column states; values are tried in descending column-completion
  // weight. cb(patternStates) returns true to stop (solved).
  function genRow(y, base, colStates, cb) {
    const rl = rowLines[y];
    const outStates = new Int32Array(W);
    let patterns = 0;
    function rec(x, rs) {
      if (budget.patterns-- <= 0) return true;
      if (x === W) {
        if (!rl.accept[rs]) return false;
        patterns++;
        return cb(outStates);
      }
      const idx = y * W + x;
      const known = base[idx];
      const cl = colLines[x];
      const cs = colStates[x];
      const feas = colFeas[x][x === 0 ? 0 : 0]; // placeholder (unused)
      // candidate values with weights
      let first = 0, second = 0, ns1 = -1, ns2 = -1, nc1 = -1, nc2 = -1;
      const tryF = known !== EMPTY;
      const tryE = known !== FILLED;
      let wF = -1, wE = -1, nsF = -1, nsE = -1, ncF = -1, ncE = -1;
      if (tryF) {
        nsF = rl.fNext[rs]; ncF = cl.fNext[cs];
        if (nsF >= 0 && ncF >= 0 && rowCnt[y][x + 1][nsF] > 0 && colFeas[x][y + 1].has(ncF)) wF = colCnt[x][y + 1][ncF];
      }
      if (tryE) {
        nsE = rl.eNext[rs]; ncE = cl.eNext[cs];
        if (nsE >= 0 && ncE >= 0 && rowCnt[y][x + 1][nsE] > 0 && colFeas[x][y + 1].has(ncE)) wE = colCnt[x][y + 1][ncE];
      }
      const order = [];
      if (wF >= 0 && wE >= 0) { if (wF >= wE) order.push([FILLED, nsF, ncF], [EMPTY, nsE, ncE]); else order.push([EMPTY, nsE, ncE], [FILLED, nsF, ncF]); }
      else if (wF >= 0) order.push([FILLED, nsF, ncF]);
      else if (wE >= 0) order.push([EMPTY, nsE, ncE]);
      for (const [val, ns, ncs] of order) {
        grid[idx] = val;
        outStates[x] = ncs;
        if (rec(x + 1, ns)) return true;
        if (patterns >= 400) return false;
      }
      return false;
    }
    return rec(0, 0);
  }

  function dfs(y, colStates) {
    while (y < H) {
      let has = false;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { has = true; break; }
      if (has) break;
      for (let x = 0; x < W; x++) {
        const cl = colLines[x];
        colStates[x] = grid[y * W + x] === FILLED ? cl.fNext[colStates[x]] : cl.eNext[colStates[x]];
        if (colStates[x] < 0) return false;
      }
      y++;
    }
    if (y === H) {
      for (let x = 0; x < W; x++) if (!colLines[x].accept[colStates[x]]) return false;
      return true;
    }
    if (budget.patterns <= 0) return false;
    const base = Int8Array.from(grid);
    const baseStates = Int32Array.from(colStates);
    let solved = false;
    genRow(y, base, baseStates, (outStates) => {
      const snap = Int8Array.from(grid);
      const st = propagate(ctx, grid, [y], allCols);
      if (st === 'solved') { solved = true; return true; }
      if (st === 'stuck' && dfs(y + 1, Int32Array.from(outStates))) { solved = true; return true; }
      grid.set(snap);
      return budget.patterns <= 0;
    });
    if (!solved) grid.set(base);
    return solved;
  }

  const states0 = new Int32Array(W);
  // Column states must reflect any rows already fully assigned in grid.
  return dfs(0, states0) ? 'solved' : (budget.patterns <= 0 ? 'stuck' : 'contradiction');
}

// CDCL SAT solver + nonogram block-start encoding. Standalone test module.
// Literal: lit = 2*v + sign (sign 0 = positive x_v, 1 = negative ¬x_v), v >= 1.

class SatSolver {
  constructor() {
    this.nVars = 0;
    this.clauses = [];        // array of Int32Array
    this.wHead = [-1, -1];    // per lit: first watcher entry index or -1 (lits start at 2)
    this.wClause = [];        // watcher entry -> clause id
    this.wBlock = [];         // watcher entry -> blocker lit
    this.wNext = [];          // watcher entry -> next entry index
    this.assign = [0];        // 1-based: 0 unassigned, 1 true, -1 false
    this.phase = [0];
    this.level = [0];
    this.reason = [-1];
    this.activity = [0];
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    this.varInc = 1;
    this.conflicts = 0;
    this.conflictBudget = Infinity;
    this.heap = [];           // var ids
    this.heapPos = [0];       // var -> position in heap or -1
    this.seen = [0];
    this.ok = true;
  }
  newVar() {
    const v = ++this.nVars;
    this.assign.push(0); this.phase.push(-1); this.level.push(0);
    this.reason.push(-1); this.activity.push(0); this.seen.push(0);
    this.wHead.push(-1, -1);
    this.heapPos.push(-1);
    this.heapPush(v);
    return v;
  }
  litVal(l) {
    const a = this.assign[l >> 1];
    if (a === 0) return 0;
    const want = (l & 1) === 0 ? 1 : -1;
    return a === want ? 1 : -1;
  }
  enqueue(l, reason) {
    const v = l >> 1;
    const val = (l & 1) === 0 ? 1 : -1;
    if (this.assign[v] !== 0) return this.assign[v] === val;
    this.assign[v] = val;
    this.phase[v] = val;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail.push(l);
    return true;
  }
  addClauseArr(lits) {
    if (!this.ok) return -1;
    // dedupe/simplify assumed done by caller for encoding clauses (no tautologies by construction)
    const id = this.clauses.length;
    const c = Int32Array.from(lits);
    this.clauses.push(c);
    if (c.length === 1) {
      if (!this.enqueue(c[0], id)) this.ok = false;
    } else {
      this.attach(id, c[0], c[1]);
      this.attach(id, c[1], c[0]);
    }
    return id;
  }
  attach(cid, lit, blocker) {
    const e = this.wClause.length;
    this.wClause.push(cid);
    this.wBlock.push(blocker);
    this.wNext.push(this.wHead[lit]);
    this.wHead[lit] = e;
  }
  // --- VSIDS heap (max-heap by activity, tie: smaller var first) ---
  heapLess(a, b) { // true if a should be below b
    const d = this.activity[a] - this.activity[b];
    if (d !== 0) return d < 0;
    return a > b;
  }
  heapPush(v) {
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  heapUp(i) {
    const v = this.heap[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.heapLess(this.heap[p], v)) break;
      this.heap[i] = this.heap[p]; this.heapPos[this.heap[i]] = i;
      i = p;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapDown(i) {
    const v = this.heap[i];
    const n = this.heap.length;
    for (;;) {
      let child = 2 * i + 1;
      if (child >= n) break;
      if (child + 1 < n && this.heapLess(this.heap[child], this.heap[child + 1])) child++;
      if (!this.heapLess(v, this.heap[child])) break;
      this.heap[i] = this.heap[child]; this.heapPos[this.heap[i]] = i;
      i = child;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapRemoveAt(i) {
    const v = this.heap[i];
    const last = this.heap.pop();
    this.heapPos[v] = -1;
    if (i < this.heap.length) {
      this.heap[i] = last; this.heapPos[last] = i;
      this.heapUp(i); this.heapDown(i);
    }
    return v;
  }
  pickVar() {
    while (this.heap.length > 0) {
      const v = this.heap[0];
      this.heapRemoveAt(0);
      if (this.assign[v] === 0) return v;
    }
    return -1;
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 1; i <= this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    const p = this.heapPos[v];
    if (p >= 0) this.heapUp(p);
  }
  cancelUntil(lvl) {
    while (this.trailLim.length > lvl) {
      const lim = this.trailLim.pop();
      while (this.trail.length > lim) {
        const l = this.trail.pop();
        const v = l >> 1;
        this.assign[v] = 0;
        this.reason[v] = -1;
        if (this.heapPos[v] < 0) this.heapPush(v);
      }
    }
    this.qhead = this.trail.length;
  }
  propagate() {
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++]; // p is the literal that became true
      const falseLit = p ^ 1;             // the literal that became false
      let e = this.wHead[falseLit];
      this.wHead[falseLit] = -1;
      let newHead = -1, newTail = -1;
      const keep = (en) => {
        this.wNext[en] = -1;
        if (newTail === -1) newHead = en; else this.wNext[newTail] = en;
        newTail = en;
      };
      let confl = -1;
      while (e !== -1) {
        const en = e; e = this.wNext[e];
        const cid = this.wClause[en];
        const c = this.clauses[cid];
        if (confl >= 0) { keep(en); continue; }
        if (c.length === 1) { keep(en); continue; }
        if (c[0] === falseLit) { const t = c[0]; c[0] = c[1]; c[1] = t; }
        if (this.litVal(this.wBlock[en]) === 1) { keep(en); continue; }
        let found = -1;
        for (let i = 2; i < c.length; i++) {
          if (this.litVal(c[i]) !== -1) { found = i; break; }
        }
        if (found >= 0) {
          const t = c[1]; c[1] = c[found]; c[found] = t;
          this.wNext[en] = this.wHead[c[1]];
          this.wHead[c[1]] = en;
          continue;
        }
        keep(en);
        this.wBlock[en] = c[0];
        const v0 = this.litVal(c[0]);
        if (v0 === 0) {
          if (!this.enqueue(c[0], cid)) confl = cid;
        } else if (v0 === -1) {
          confl = cid;
        }
      }
      this.wHead[falseLit] = newHead;
      if (confl >= 0) { this.qhead = this.trail.length; return confl; }
    }
    return -1;
  }
  analyze(conflId) {
    const learnt = [0]; // placeholder for asserting lit
    let idx = this.trail.length - 1;
    let pathC = 0;
    let p = -1;
    let btlevel = 0;
    const curLevel = this.trailLim.length;
    do {
      const c = this.clauses[conflId];
      for (let j = p === -1 ? 0 : 1; j < c.length; j++) {
        const q = c[j];
        const v = q >> 1;
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v] >= curLevel) pathC++;
          else {
            learnt.push(q);
            if (this.level[v] > btlevel) btlevel = this.level[v];
          }
        }
      }
      while (!this.seen[this.trail[idx] >> 1]) idx--;
      p = this.trail[idx--];
      conflId = this.reason[p >> 1];
      this.seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    // clear seen for learnt lits (they were marked)
    for (let i = 1; i < learnt.length; i++) this.seen[learnt[i] >> 1] = 0;
    return { learnt, btlevel };
  }
  solve() {
    if (!this.ok) return 'unsat';
    let restartBase = 100;
    let conflictsAtRestart = 0;
    let lubyIdx = 1;
    const luby = (x) => {
      // MiniSat's Luby sequence: 1,1,2,1,1,2,4,1,...
      let size = 1, seq = 0;
      while (size < x + 1) { seq++; size = 2 * size + 1; }
      while (size - 1 !== x) { size = (size - 1) >> 1; seq--; x = x % size; }
      return 1 << seq;
    };
    for (;;) {
      const confl = this.propagate();
      if (confl >= 0) {
        this.conflicts++;
        if (this.trailLim.length === 0) return 'unsat';
        if (this.conflicts >= this.conflictBudget) return 'timeout';
        const { learnt, btlevel } = this.analyze(confl);
        this.cancelUntil(btlevel);
        const cid = this.addClauseArr(learnt);
        this.enqueue(learnt[0], cid);
        this.varInc *= 1 / 0.95;
      } else {
        // restart?
        if (this.conflicts - conflictsAtRestart >= restartBase * luby(lubyIdx)) {
          conflictsAtRestart = this.conflicts;
          lubyIdx++;
          this.cancelUntil(0);
          continue;
        }
        const v = this.pickVar();
        if (v === -1) return 'sat';
        this.trailLim.push(this.trail.length);
        const lit = this.phase[v] === 1 ? 2 * v : 2 * v + 1;
        this.enqueue(lit, -1);
      }
    }
  }
}

// ---------------- Nonogram encoding (block-start variables) ----------------
const pos = (v) => 2 * v;
const neg = (v) => 2 * v + 1;

function encodeLine(S, cells, clue, add) {
  const n = cells.length, b = clue.length;
  if (b === 0) { for (const c of cells) add([neg(c)]); return; }
  const sum = clue.reduce((a, x) => a + x, 0);
  const slack = n - (sum + b - 1);
  // feasible start ranges
  const lo = [], hi = [];
  { let acc = 0; for (let k = 0; k < b; k++) { lo.push(acc); acc += clue[k] + 1; } }
  { let acc = n; for (let k = b - 1; k >= 0; k--) { hi.push(0); acc -= clue[k]; hi[k] = acc; acc -= 1; } }
  // B[k]: Map start -> var
  const B = [];
  for (let k = 0; k < b; k++) {
    const m = new Map();
    for (let s = lo[k]; s <= hi[k]; s++) m.set(s, S.newVar());
    B.push(m);
  }
  // exactly one start per block (Sinz AMO + ALO)
  for (let k = 0; k < b; k++) {
    const vars = [...B[k].values()];
    if (vars.length === 1) { add([pos(vars[0])]); continue; }
    add(vars.map(pos));
    const aux = [];
    for (let i = 0; i < vars.length - 1; i++) aux.push(S.newVar());
    add([neg(vars[0]), pos(aux[0])]);
    add([neg(vars[vars.length - 1]), neg(aux[aux.length - 1])]);
    for (let i = 1; i < vars.length - 1; i++) {
      add([neg(vars[i]), pos(aux[i])]);
      add([neg(aux[i - 1]), pos(aux[i])]);
      add([neg(vars[i]), neg(aux[i - 1])]);
    }
  }
  // S[k][i] = block k starts at or before i, for i in [lo_k, hi_k]
  const Svar = [];
  for (let k = 0; k < b; k++) {
    const m = new Map();
    let prev = -1; // -1 encodes constant false
    for (let i = lo[k]; i <= hi[k]; i++) {
      const sv = S.newVar();
      const bv = B[k].get(i);
      if (prev === -1) {
        add([neg(sv), pos(bv)]);
        add([neg(bv), pos(sv)]);
      } else {
        add([neg(sv), pos(prev), pos(bv)]);
        add([neg(prev), pos(sv)]);
        add([neg(bv), pos(sv)]);
      }
      m.set(i, sv);
      prev = sv;
    }
    add([pos(m.get(hi[k]))]); // block must start within range
    Svar.push(m);
  }
  // ordering: block k+1 start s requires block k started by s - L[k] - 1
  for (let k = 0; k + 1 < b; k++) {
    for (const [s, bv] of B[k + 1]) {
      const t = s - clue[k] - 1;
      if (t >= hi[k]) continue; // always true
      const sv = Svar[k].get(t);
      if (sv === undefined) { add([neg(bv)]); } // impossible start
      else add([neg(bv), pos(sv)]);
    }
  }
  // coverage: cell j filled iff some block covers it
  for (let j = 0; j < n; j++) {
    const covering = [];
    for (let k = 0; k < b; k++) {
      for (const [s, bv] of B[k]) {
        if (s <= j && j < s + clue[k]) covering.push(bv);
      }
    }
    add([neg(cells[j]), ...covering.map(pos)]);
  }
  for (let k = 0; k < b; k++) {
    for (const [s, bv] of B[k]) {
      for (let j = s; j < s + clue[k]; j++) add([neg(bv), pos(cells[j])]);
    }
  }
}

function encodePuzzle(S, W, H, rowClues, colClues) {
  const cellVar = new Int32Array(W * H);
  for (let i = 0; i < W * H; i++) { cellVar[i] = S.newVar(); S.phase[cellVar[i]] = 1; }
  // Add clauses to the solver as they are generated instead of staging all
  // of them in one big array first: for a 60x60 puzzle that staging array
  // alone holds ~370k clause arrays (~70 MB transient) on top of the
  // solver's own copies.
  const add = (c) => S.addClauseArr(c);
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) cells.push(cellVar[y * W + x]);
    encodeLine(S, cells, rowClues[y], add);
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) cells.push(cellVar[y * W + x]);
    encodeLine(S, cells, colClues[x], add);
  }
  return cellVar;
}

// Deterministic conflict budget for the SAT fallback, by puzzle area.
// Conflict counts are deterministic (no wall clock, no randomness), so two
// runs on the same input write identical bytes. Budgets measured on the
// practice set: 40x40 needs ~1.8k conflicts, 50x50 ~20k, 60x60 ~110k;
// 65x65 needs >200k and is out of reach inside the 60 s set limit, so the
// largest puzzles get no SAT attempt (their best-effort grid is written).
function satConflictBudget(area) {
  if (area <= 1600) return 20000;
  if (area <= 2500) return 40000;
  if (area <= 3600) return 140000;
  return 0;
}

// CDCL SAT fallback. Encodes the puzzle (block-start variables) and solves
// within a fixed deterministic conflict budget. Returns 'solved' or 'stuck'.
// NOTE: propagation-fixed cells are deliberately NOT seeded as unit
// clauses: measured on the practice set, seeding them hurts the search
// badly (50x50: 20k -> 39k conflicts, 3.9s -> 13.7s; 60x60 similar
// slowdown), while fixing only 0.2-1.8% of cells.
function satSolve(ctx, grid) {
  const { W, H, rowCluesRaw, colCluesRaw } = ctx;
  const budget = satConflictBudget(W * H);
  if (budget <= 0) return 'stuck'; // checked before encoding: no point
  // building 500k+ clauses for a puzzle we will not attempt.
  const S = new SatSolver();
  const cellVar = encodePuzzle(S, W, H, rowCluesRaw, colCluesRaw);
  S.conflictBudget = budget;
  if (S.solve() !== 'sat') return 'stuck';
  for (let i = 0; i < grid.length; i++) grid[i] = S.assign[cellVar[i]] === 1 ? FILLED : EMPTY;
  return 'solved';
}

function solvePuzzle(W, H, rowClues, colClues) {
  const ctx = makeCtx(W, H, rowClues, colClues);
  const grid = new Int8Array(W * H);
  let status = propagate(ctx, grid);
  if (status === 'stuck') status = satSolve(ctx, grid);
  // Cheap classical fallback only for small puzzles: on the practice set the
  // hybrid/DFS stages never solve a large puzzle and cost up to ~11 s each.
  if (status === 'stuck' && W * H <= 1600) {
    status = hybridSolve(ctx, grid, { patterns: 120000 });
    if (status === 'stuck') {
      const budget = { nodes: 20, trials: 8000 };
      status = search(ctx, grid, budget);
    }
  }
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return { text: lines.join('\n') + '\n', solved: status === 'solved' };
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((v) => v > 0);
  };
  const rowClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  const colClues = [];
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  // Solve smallest first and write each solution immediately: if the 60 s
  // set limit kills the process, the most solvable instances are already
  // on disk (scoring is per instance).
  const jobs = ids.map((id) => {
    const raw = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const { W, H } = parsePuzzle(raw);
    return { id, raw, area: W * H };
  }).sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  for (const { id, raw } of jobs) {
    const { W, H, rowClues, colClues } = parsePuzzle(raw);
    const { text } = solvePuzzle(W, H, rowClues, colClues);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), text);
  }
}

main();
