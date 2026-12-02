// Nonogram solver for make.fun's nonogram-solver-01.
//
// Strategy, by instance shape:
//  - exact line solving to a fixed point, then depth-first search over the
//    remaining unknowns when few are left (small dense puzzles);
//  - loopy belief propagation with decimation for large loose puzzles: every
//    cell sits in one row factor and one column factor, line messages come
//    from a weighted counting DP over block placements, and the most
//    confident cells are fixed in batches until an exact search can finish;
//  - a min-conflicts style local search as a last resort.
// All budgets count work (DP cells, search nodes, steps), never the clock,
// and every random choice comes from a PRNG seeded by the puzzle text, so
// two runs on one set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- small utilities ----------

function hashText(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function makeRng(seed) {
  let a = seed >>> 0, b = (seed * 2654435761) >>> 0, c = (seed ^ 0x9e3779b9) >>> 0, d = (seed * 40503 + 12345) >>> 0;
  if ((a | b | c | d) === 0) a = 1;
  const rotl = (x, k) => (x << k) | (x >>> (32 - k));
  return () => {
    const r = Math.imul(rotl(Math.imul(b, 5), 7), 9) >>> 0;
    const t = b << 9; c ^= a; d ^= b; const nb = b ^ c, na = a ^ d; c ^= t; d = rotl(d, 11); a = na; b = nb;
    return r / 4294967296;
  };
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------- exact line solver ----------
// solveLineExact(line, clue, out): writes into out the value every valid
// placement agrees on (UNKNOWN where placements disagree). Returns false
// when no placement fits the fixed cells.
// Method: forward feasibility f[i][j] (blocks 0..j-1 fit in [0,i), cell i-1
// empty or i=0) and backward feasibility b[i][j] (blocks j..k-1 fit in
// [i,L), cell i-1 empty or i=0), then per-cell can-fill / can-empty tests.

function solveLineExact(line, clue, out, f, b) {
  const L = line.length, k = clue.length, Wd = k + 1;
  f.fill(0, 0, (L + 1) * Wd);
  b.fill(0, 0, (L + 1) * Wd);
  f[0] = 1;
  for (let i = 0; i <= L; i++) {
    for (let j = 0; j <= k; j++) {
      if (!f[i * Wd + j]) continue;
      if (i < L && line[i] !== FILLED) f[(i + 1) * Wd + j] = 1;
      if (j < k) {
        const e = i + clue[j];
        if (e <= L) {
          let ok = true;
          for (let t = i; t < e; t++) if (line[t] === EMPTY) { ok = false; break; }
          if (ok) {
            if (e < L) { if (line[e] !== FILLED) f[(e + 1) * Wd + j + 1] = 1; }
            else f[L * Wd + j + 1] = 1;
          }
        }
      }
    }
  }
  if (!f[L * Wd + k]) return false;
  b[L * Wd + k] = 1;
  for (let i = L; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === L && j === k) continue;
      let ok = false;
      if (i < L && line[i] !== FILLED && b[(i + 1) * Wd + j]) ok = true;
      if (!ok && j < k) {
        const e = i + clue[j];
        if (e <= L) {
          let fits = true;
          for (let t = i; t < e; t++) if (line[t] === EMPTY) { fits = false; break; }
          if (fits) {
            if (e < L) { if (line[e] !== FILLED && b[(e + 1) * Wd + j + 1]) ok = true; }
            else if (b[L * Wd + j + 1]) ok = true;
          }
        }
      }
      b[i * Wd + j] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) { out[c] = line[c]; continue; }
    let canEmpty = false, canFill = false;
    for (let j = 0; j <= k; j++) {
      if (f[c * Wd + j] && b[(c + 1) * Wd + j]) { canEmpty = true; break; }
    }
    if (!canEmpty) {
      // cell c as the separator right after block j-1 (which ends at c)
      for (let j = 1; j <= k && !canEmpty; j++) {
        const len = clue[j - 1], s = c - len;
        if (s < 0 || !f[s * Wd + (j - 1)]) continue;
        let fits = true;
        for (let t = s; t < c; t++) if (line[t] === EMPTY) { fits = false; break; }
        if (fits && b[(c + 1) * Wd + j]) canEmpty = true;
      }
    }
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        if (!f[s * Wd + j]) continue;
        let fits = true;
        for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { fits = false; break; }
        if (!fits) continue;
        const e = s + len;
        if (e < L) { if (line[e] !== FILLED && b[(e + 1) * Wd + j + 1]) { canFill = true; break; } }
        else if (b[L * Wd + j + 1]) { canFill = true; break; }
      }
    }
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'.
// work counts line solves; stops with 'stuck' once work exceeds budget.
function lineSolve(p, grid, budget, scratch) {
  const { width: W, height: H, rows, cols } = p;
  const { rowDirty, colDirty, lineBuf, lineOut, f, b } = scratch;
  rowDirty.fill(1); colDirty.fill(1);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; if (lineBuf[x] === UNKNOWN) unknown++; }
      if (!unknown) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLineExact(lineBuf.subarray(0, W), rows[y], lineOut, f, b)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) { grid[y * W + x] = lineOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) unknown++; }
      if (!unknown) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLineExact(lineBuf.subarray(0, H), cols[x], lineOut, f, b)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) { grid[y * W + x] = lineOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verifyGrid(p, grid) ? 'solved' : 'contradiction', work };
}

function makeScratch(p) {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) maxK = Math.max(maxK, c.length);
  return {
    rowDirty: new Uint8Array(p.height),
    colDirty: new Uint8Array(p.width),
    lineBuf: new Int8Array(maxL),
    lineOut: new Int8Array(maxL),
    f: new Uint8Array((maxL + 1) * (maxK + 1)),
    b: new Uint8Array((maxL + 1) * (maxK + 1)),
  };
}

// Depth-first search over line solving. valuePref[i] (0..1) orders the two
// values at a branch cell when given. Budget counts line solves.
// Returns {grid, work} (grid null on exhaustion/budget).
function exactSearch(p, startGrid, budget, valuePref, scratch) {
  let work = 0;
  let out = false;
  const { width: W, height: H } = p;
  function branchCell(grid) {
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  function visit(grid) {
    if (out) return null;
    const r = lineSolve(p, grid, budget - work, scratch);
    work += r.work;
    if (work > budget) { out = true; return null; }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    const cell = branchCell(grid);
    if (cell < 0) return null;
    const prefFilled = valuePref ? valuePref[cell] >= 0.5 : true;
    const order = prefFilled ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const s = visit(g);
      if (s) return s;
      if (out) return null;
    }
    return null;
  }
  return { grid: visit(startGrid.slice()), work };
}

// ---------- belief propagation with decimation ----------
// Weighted line DP: F[i][j] = total weight of prefixes [0,i) placing blocks
// 0..j-1 (cell i-1 empty or i=0); B[i][j] = same for suffixes [i,L) placing
// blocks j..k-1. Block weights use prefix products with zero counts so each
// placement costs O(1). Marginals: sum over placements covering the cell.

function lineMarginals(w1, w0, clue, out, F, B, prefP, prefZ) {
  const L = w1.length, k = clue.length, Wd = k + 1;
  prefP[0] = 1; prefZ[0] = 0;
  for (let i = 0; i < L; i++) {
    prefZ[i + 1] = prefZ[i] + (w1[i] === 0 ? 1 : 0);
    prefP[i + 1] = prefP[i] * (w1[i] === 0 ? 1 : w1[i]);
  }
  const blockW = (s, e) => (prefZ[e] - prefZ[s] > 0 ? 0 : prefP[e] / prefP[s]);
  F.fill(0, 0, (L + 1) * Wd);
  B.fill(0, 0, (L + 1) * Wd);
  F[0] = 1;
  for (let i = 0; i <= L; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = F[i * Wd + j];
      if (cur === 0) continue;
      if (i < L && w0[i] !== 0) F[(i + 1) * Wd + j] += cur * w0[i];
      if (j < k) {
        const e = i + clue[j];
        if (e <= L) {
          const bw = blockW(i, e);
          if (bw !== 0) {
            if (e < L) { if (w0[e] !== 0) F[(e + 1) * Wd + j + 1] += cur * bw * w0[e]; }
            else F[L * Wd + j + 1] += cur * bw;
          }
        }
      }
    }
  }
  const Z = F[L * Wd + k];
  if (Z === 0) return 0;
  B[L * Wd + k] = 1;
  for (let i = L; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === L && j === k) continue;
      let v = 0;
      if (i < L && w0[i] !== 0) v += w0[i] * B[(i + 1) * Wd + j];
      if (j < k) {
        const e = i + clue[j];
        if (e <= L) {
          const bw = blockW(i, e);
          if (bw !== 0) {
            if (e < L) { if (w0[e] !== 0) v += bw * w0[e] * B[(e + 1) * Wd + j + 1]; }
            else v += bw * B[L * Wd + j + 1];
          }
        }
      }
      B[i * Wd + j] = v;
    }
  }
  out.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const f = F[s * Wd + j];
      if (f === 0) continue;
      const e = s + len;
      const bw = blockW(s, e);
      if (bw === 0) continue;
      const b = e < L ? (w0[e] !== 0 ? w0[e] * B[(e + 1) * Wd + j + 1] : 0) : B[L * Wd + j + 1];
      const contrib = (f * bw * b) / Z;
      if (contrib === 0) continue;
      for (let t = s; t < e; t++) out[t] += contrib;
    }
  }
  return Z;
}

// BP + decimation with an exact finish. Work is counted in DP cells
// ((L+1)*(k+1) per line call) against `workBudget`.
// Returns {grid, belief} (grid null when not solved; belief always set).
function solveBP(p, seed, workBudget, scratch) {
  const { width: W, height: H, rows, cols } = p;
  const N = W * H;
  const rnd = makeRng(seed);
  const totalFilled = rows.reduce((a, c) => a + c.reduce((x, y) => x + y, 0), 0);
  const dens = totalFilled / N;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...rows, ...cols]) maxK = Math.max(maxK, c.length);
  const F = new Float64Array((maxL + 1) * (maxK + 1));
  const B = new Float64Array((maxL + 1) * (maxK + 1));
  const w1 = new Float64Array(maxL), w0 = new Float64Array(maxL), marg = new Float64Array(maxL);
  const prefP = new Float64Array(maxL + 1), prefZ = new Int32Array(maxL + 1);
  const EPS = 1e-10;
  const rowCells = [], colCells = [];
  for (let y = 0; y < H; y++) { const a = new Int32Array(W); for (let x = 0; x < W; x++) a[x] = y * W + x; rowCells.push(a); }
  for (let x = 0; x < W; x++) { const a = new Int32Array(H); for (let y = 0; y < H; y++) a[y] = y * W + x; colCells.push(a); }
  const rowWork = rows.map((c) => (W + 1) * (c.length + 1));
  const colWork = cols.map((c) => (H + 1) * (c.length + 1));
  let work = 0;
  let lastBelief = new Float64Array(N).fill(dens);

  const CONFIGS = [
    { batch: 0.06, damp: 0.5, jitter: 0 },
    { batch: 0.03, damp: 0.35, jitter: 0.01 },
    { batch: 0.1, damp: 0.65, jitter: 0.005 },
    { batch: 0.02, damp: 0.5, jitter: 0.02 },
    { batch: 0.045, damp: 0.25, jitter: 0.03 },
    { batch: 0.08, damp: 0.45, jitter: 0.04 },
  ];
  for (let attempt = 0; attempt < CONFIGS.length && work < workBudget; attempt++) {
    const cfg = CONFIGS[attempt];
    const msgR = new Float64Array(N).fill(dens);
    const msgC = new Float64Array(N).fill(dens);
    const fixed = new Int8Array(N).fill(-1);
    const fixConf = new Float64Array(N).fill(0);
    const rowFree = new Int32Array(H).fill(W);
    const colFree = new Int32Array(W).fill(H);
    let fixedCount = 0, ok = true;
    const deduced = []; // cells fixed by exact propagation, cleared whenever a decimated cell is unfixed
    const exactGrid = new Int8Array(N);
    const damp = cfg.damp;
    const batch = cfg.batch;
    const jitter = cfg.jitter;
    let unfixRounds = 0;
    let contraLine = -1; // row y, or W + col x, that last contradicted

    function sweep() {
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        if (rowFree[y] === 0) continue;
        const cells = rowCells[y];
        for (let i = 0; i < W; i++) {
          const c = cells[i];
          if (fixed[c] === 1) { w1[i] = 1; w0[i] = 0; }
          else if (fixed[c] === 0) { w1[i] = 0; w0[i] = 1; }
          else { const pr = Math.min(1 - EPS, Math.max(EPS, msgC[c])); w1[i] = pr; w0[i] = 1 - pr; }
        }
        work += rowWork[y];
        const Z = lineMarginals(w1.subarray(0, W), w0.subarray(0, W), rows[y], marg, F, B, prefP, prefZ);
        if (Z === 0) { contraLine = y; return -1; }
        for (let i = 0; i < W; i++) {
          const c = cells[i];
          if (fixed[c] >= 0) continue;
          const m1 = Math.min(1 - EPS, Math.max(EPS, marg[i]));
          const a1 = m1 / w1[i], a0 = (1 - m1) / w0[i];
          const np = a1 / (a1 + a0);
          const nv = (1 - damp) * msgR[c] + damp * np;
          const d = Math.abs(nv - msgR[c]);
          if (d > maxDelta) maxDelta = d;
          msgR[c] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        if (colFree[x] === 0) continue;
        const cells = colCells[x];
        for (let i = 0; i < H; i++) {
          const c = cells[i];
          if (fixed[c] === 1) { w1[i] = 1; w0[i] = 0; }
          else if (fixed[c] === 0) { w1[i] = 0; w0[i] = 1; }
          else { const pr = Math.min(1 - EPS, Math.max(EPS, msgR[c])); w1[i] = pr; w0[i] = 1 - pr; }
        }
        work += colWork[x];
        const Z = lineMarginals(w1.subarray(0, H), w0.subarray(0, H), cols[x], marg, F, B, prefP, prefZ);
        if (Z === 0) { contraLine = W + x; return -1; }
        for (let i = 0; i < H; i++) {
          const c = cells[i];
          if (fixed[c] >= 0) continue;
          const m1 = Math.min(1 - EPS, Math.max(EPS, marg[i]));
          const a1 = m1 / w1[i], a0 = (1 - m1) / w0[i];
          const np = a1 / (a1 + a0);
          const nv = (1 - damp) * msgC[c] + damp * np;
          const d = Math.abs(nv - msgC[c]);
          if (d > maxDelta) maxDelta = d;
          msgC[c] = nv;
        }
      }
      return maxDelta;
    }

    function beliefs() {
      const bel = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        if (fixed[i] >= 0) { bel[i] = fixed[i]; continue; }
        const o = (msgR[i] / (1 - msgR[i])) * (msgC[i] / (1 - msgC[i]));
        bel[i] = o / (1 + o);
      }
      return bel;
    }

    function unfixCells(cells) {
      for (const i of cells) {
        if (fixed[i] < 0) continue;
        fixed[i] = -1; fixConf[i] = 0; fixedCount--;
        rowFree[(i / W) | 0]++; colFree[i % W]++;
      }
      // deductions were consequences of the fixed set: clear them all
      for (const i of deduced) {
        if (fixed[i] < 0) continue;
        fixed[i] = -1; fixConf[i] = 0; fixedCount--;
        rowFree[(i / W) | 0]++; colFree[i % W]++;
      }
      deduced.length = 0;
    }

    // Exact propagation from the current fixed set: line-solve to a fixed
    // point; merge deductions into `fixed`. Returns 'ok' | 'contradiction' | 'solved'.
    function propagate() {
      for (let i = 0; i < N; i++) exactGrid[i] = fixed[i] === 1 ? FILLED : fixed[i] === 0 ? EMPTY : UNKNOWN;
      const r = lineSolve(p, exactGrid, 4000, scratch);
      work += r.work * 1500;
      if (r.status === 'contradiction') return 'contradiction';
      for (let i = 0; i < N; i++) {
        if (fixed[i] < 0 && exactGrid[i] !== UNKNOWN) {
          fixed[i] = exactGrid[i] === FILLED ? 1 : 0;
          fixConf[i] = 0.5;
          fixedCount++;
          rowFree[(i / W) | 0]--; colFree[i % W]--;
          deduced.push(i);
        }
      }
      return r.status === 'solved' ? 'solved' : 'ok';
    }

    function unfixLeastConfident(count) {
      const fixedCells = [];
      for (let i = 0; i < N; i++) if (fixed[i] >= 0) fixedCells.push(i);
      fixedCells.sort((a, b) => fixConf[a] - fixConf[b]);
      unfixCells(fixedCells.slice(0, Math.min(count, fixedCells.length)));
    }

    // Unfix the least confident fixed cells of one line (row y, or W + col x),
    // plus a few least confident cells overall.
    function unfixInLine(lineId) {
      const cells = lineId < W ? rowCells[lineId] : colCells[lineId - W];
      const inLine = [];
      for (const i of cells) if (fixed[i] >= 0) inLine.push(i);
      inLine.sort((a, b) => fixConf[a] - fixConf[b]);
      unfixCells(inLine.slice(0, Math.max(3, Math.ceil(inLine.length * 0.35))));
      unfixLeastConfident(6);
    }

    const FINISH_FREE = 650;
    while (ok && work < workBudget) {
      // BP sweeps until messages settle (bounded)
      let contra = false;
      for (let r = 0; r < 14; r++) {
        const d = sweep();
        if (d < 0) { contra = true; break; }
        if (d < 1e-5) break;
        if (work >= workBudget) break;
      }
      if (contra) {
        if (++unfixRounds > 40) { ok = false; break; }
        if (contraLine >= 0) unfixInLine(contraLine);
        else unfixLeastConfident(Math.max(8, (fixedCount * 0.06) | 0));
        contraLine = -1;
        continue;
      }
      const bel = beliefs();
      lastBelief = bel;
      const free = N - fixedCount;
      if (free === 0) {
        const grid = new Int8Array(N);
        for (let i = 0; i < N; i++) grid[i] = fixed[i] === 1 ? FILLED : EMPTY;
        if (verifyGrid(p, grid)) return { grid, belief: bel };
        ok = false; break;
      }
      if (free <= FINISH_FREE) {
        // exact finish from the fixed cells, beliefs ordering branch values
        const start = new Int8Array(N);
        for (let i = 0; i < N; i++) start[i] = fixed[i] === 1 ? FILLED : fixed[i] === 0 ? EMPTY : UNKNOWN;
        const lsBudget = 25000;
        const res = exactSearch(p, start, lsBudget, bel, scratch);
        work += res.work * 1500; // charge the search against the same budget scale
        if (res.grid && verifyGrid(p, res.grid)) return { grid: res.grid, belief: bel };
        if (++unfixRounds > 40) { ok = false; break; }
        unfixLeastConfident(Math.max(16, (fixedCount * 0.1) | 0));
        continue;
      }
      // decimate: every very confident cell, plus at least `batch` of the free ones
      const order = [];
      for (let i = 0; i < N; i++) if (fixed[i] < 0) order.push(i);
      order.sort((a, b) => (Math.abs(bel[b] - 0.5) + jitter * rnd()) - (Math.abs(bel[a] - 0.5) + jitter * rnd()));
      let take = Math.max(1, Math.floor(order.length * batch));
      while (take < order.length && Math.abs(bel[order[take]] - 0.5) >= 0.495) take++;
      take = Math.min(take, Math.max(1, Math.floor(order.length * 0.3)));
      for (let t = 0; t < take; t++) {
        const i = order[t];
        fixed[i] = bel[i] >= 0.5 ? 1 : 0;
        fixConf[i] = Math.abs(bel[i] - 0.5);
        fixedCount++;
        rowFree[(i / W) | 0]--; colFree[i % W]--;
      }
      const pr = propagate();
      if (pr === 'solved') {
        const grid = new Int8Array(N);
        for (let i = 0; i < N; i++) grid[i] = fixed[i] === 1 ? FILLED : EMPTY;
        if (verifyGrid(p, grid)) return { grid, belief: bel };
        ok = false; break;
      }
      if (pr === 'contradiction') {
        if (++unfixRounds > 40) { ok = false; break; }
        unfixLeastConfident(Math.max(10, (fixedCount * 0.07) | 0));
      }
    }
    // attempt failed: loop retries with smaller batches while budget remains
  }
  return { grid: null, belief: lastBelief };
}

// ---------- local-search fallback (cell flips, min-flips cost) ----------

function lineFlipCost(line, clue, dp, pref) {
  const L = line.length, k = clue.length, Wd = k + 1, INF = 1e9;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + line[i];
  dp.fill(INF, 0, (L + 1) * Wd);
  dp[0] = 0;
  for (let i = 0; i <= L; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = dp[i * Wd + j];
      if (cur >= INF) continue;
      if (i < L) {
        const idx = (i + 1) * Wd + j, v = cur + (line[i] ? 1 : 0);
        if (v < dp[idx]) dp[idx] = v;
      }
      if (j < k) {
        const e = i + clue[j];
        if (e <= L) {
          const fillFlips = (e - i) - (pref[e] - pref[i]);
          if (e < L) {
            const idx = (e + 1) * Wd + j + 1, v = cur + fillFlips + (line[e] ? 1 : 0);
            if (v < dp[idx]) dp[idx] = v;
          } else {
            const idx = L * Wd + j + 1, v = cur + fillFlips;
            if (v < dp[idx]) dp[idx] = v;
          }
        }
      }
    }
  }
  return dp[L * Wd + k];
}

function solveSA(p, seed, initGrid, maxSteps) {
  const { width: W, height: H, rows, cols } = p;
  const N = W * H;
  const rnd = makeRng(seed);
  const ri = (n) => (rnd() * n) | 0;
  const grid = new Uint8Array(N);
  for (let i = 0; i < N; i++) grid[i] = initGrid[i] === FILLED ? 1 : 0;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...rows, ...cols]) maxK = Math.max(maxK, c.length);
  const dp = new Int32Array((maxL + 1) * (maxK + 1));
  const pref = new Int32Array(maxL + 1);
  const line = new Uint8Array(maxL);
  const rowCost = new Int32Array(H), colCost = new Int32Array(W);
  function computeRow(y) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    return lineFlipCost(line.subarray(0, W), rows[y], dp, pref);
  }
  function computeCol(x) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    return lineFlipCost(line.subarray(0, H), cols[x], dp, pref);
  }
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = computeRow(y); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = computeCol(x); total += colCost[x]; }
  let best = total, bestGrid = grid.slice(), sinceBest = 0;
  for (let step = 0; step < maxSteps && total > 0; step++) {
    const T = 1.4 * Math.pow(0.03 / 1.4, step / maxSteps);
    // pick a cell in a violated line
    let cell = -1;
    for (let t = 0; t < 12; t++) {
      if (rnd() < 0.5) { const y = ri(H); if (rowCost[y] > 0) { cell = y * W + ri(W); break; } }
      else { const x = ri(W); if (colCost[x] > 0) { cell = ri(H) * W + x; break; } }
    }
    if (cell < 0) cell = ri(N);
    const y = (cell / W) | 0, x = cell % W;
    grid[cell] ^= 1;
    const nr = computeRow(y), nc = computeCol(x);
    const delta = nr - rowCost[y] + nc - colCost[x];
    if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
      rowCost[y] = nr; colCost[x] = nc; total += delta;
      if (total < best) { best = total; bestGrid = grid.slice(); sinceBest = 0; }
      else sinceBest++;
    } else { grid[cell] ^= 1; sinceBest++; }
    if (sinceBest > 40000) {
      grid.set(bestGrid);
      for (let n = 0; n < N * 0.02; n++) grid[ri(N)] ^= 1;
      total = 0;
      for (let yy = 0; yy < H; yy++) { rowCost[yy] = computeRow(yy); total += rowCost[yy]; }
      for (let xx = 0; xx < W; xx++) { colCost[xx] = computeCol(xx); total += colCost[xx]; }
      sinceBest = 0;
    }
  }
  const out = new Int8Array(N);
  for (let i = 0; i < N; i++) out[i] = bestGrid[i] ? FILLED : EMPTY;
  return { grid: out, cost: best };
}

// ---------- per-instance driver ----------

function solveInstance(p, text) {
  const scratch = makeScratch(p);
  const N = p.width * p.height;
  const seed = hashText(text);
  const grid0 = new Int8Array(N);
  const r0 = lineSolve(p, grid0, 20000, scratch);
  if (r0.status === 'solved') return grid0;
  let unknowns = 0;
  for (let i = 0; i < N; i++) if (grid0[i] === UNKNOWN) unknowns++;
  if (r0.status === 'stuck' && unknowns <= 90) {
    const sol = exactSearch(p, grid0, 60000, null, scratch).grid;
    if (sol && verifyGrid(p, sol)) return sol;
  }
  // One unified work budget per instance (DP-cell equivalents), split across
  // stages so the whole set stays well inside the wall even when every
  // instance burns its full budget: BP 45%, local search 30% + 10%, repair 15%.
  const U = Math.min(280000000, Math.max(40000000, N * 60000));
  const bp = solveBP(p, seed, Math.floor(U * 0.45), scratch);
  if (bp.grid) return bp.grid;
  // local search from the BP beliefs (or the line-solved partial grid)
  const init = new Int8Array(N);
  for (let i = 0; i < N; i++) {
    if (grid0[i] !== UNKNOWN) init[i] = grid0[i];
    else init[i] = bp.belief[i] >= 0.5 ? FILLED : EMPTY;
  }
  const saSteps = Math.floor((U * 0.3) / 1700);
  let sa = solveSA(p, seed ^ 0x51ab, init, saSteps);
  if (sa.cost === 0 && verifyGrid(p, sa.grid)) return sa.grid;
  // close instances get more local search with fresh seeds
  for (let round = 0; round < 2 && sa.cost <= 25; round++) {
    const again = solveSA(p, (seed ^ 0x77cd) + round * 131, sa.grid, Math.floor((U * 0.05) / 1700));
    if (again.cost < sa.cost) sa = again;
    if (sa.cost === 0 && verifyGrid(p, sa.grid)) return sa.grid;
  }
  // residual exact repair: free the cells of every broken line (plus a
  // growing neighbourhood) and search exactly, SA values ordering branches
  if (sa.cost <= 80) {
    const { width: W, height: H, rows, cols } = p;
    const badRow = new Uint8Array(H), badCol = new Uint8Array(W);
    for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(sa.grid.subarray(y * W, (y + 1) * W)), rows[y])) badRow[y] = 1;
    const colBuf = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = sa.grid[y * W + x];
      if (!sameClue(lineClueOf(colBuf), cols[x])) badCol[x] = 1;
    }
    const pref = new Float64Array(N);
    for (let i = 0; i < N; i++) pref[i] = sa.grid[i] === FILLED ? 0.9 : 0.1;
    const repairBudget = Math.floor((U * 0.15) / 1500 / 3);
    for (const radius of [0, 1, 2]) {
      const start = new Int8Array(N);
      for (let i = 0; i < N; i++) {
        const y = (i / W) | 0, x = i % W;
        let free = badRow[y] || badCol[x];
        for (let d = 1; d <= radius && !free; d++) {
          free = (y - d >= 0 && badRow[y - d]) || (y + d < H && badRow[y + d]) || (x - d >= 0 && badCol[x - d]) || (x + d < W && badCol[x + d]);
        }
        start[i] = free ? UNKNOWN : sa.grid[i];
      }
      const sol = exactSearch(p, start, repairBudget, pref, scratch).grid;
      if (sol && verifyGrid(p, sol)) return sol;
    }
  }
  // answer with the best grid we have (valid format even when unsolved)
  const fallback = new Int8Array(N);
  for (let i = 0; i < N; i++) fallback[i] = grid0[i] === FILLED ? FILLED : EMPTY;
  return sa.cost > 0 ? sa.grid : fallback;
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(IN).sort()) {
  let text = '';
  let p = null;
  try {
    text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
    p = parsePuzzle(text);
    const grid = solveInstance(p, text);
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, grid));
  } catch (err) {
    // still answer in the stated format when the size is known
    try {
      if (!p) p = parsePuzzle(text);
      const empty = new Int8Array(p.width * p.height).fill(EMPTY);
      mkdirSync(join(OUT, id), { recursive: true });
      writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, empty));
    } catch { /* nothing more can be done for this instance */ }
  }
}
