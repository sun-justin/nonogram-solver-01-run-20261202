// Nonogram solver: exact line solving by DP, propagation to a fixed point,
// single-cell probing at every search node, and depth-first backtracking
// over single cells. All search budgets are counted in units of work (line
// solves), never in wall-clock time, so two runs on the same input write
// the same bytes. Written from scratch for nonogram-solver-01-run-20261202.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- puzzle IO

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puz, grid) {
  const out = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------------ exact line DP
//
// solveLine(line, clue, out, scratch): every placement of the clue's blocks
// consistent with the known cells is weighed; a cell filled in every
// placement becomes FILLED, empty in every placement becomes EMPTY, anything
// else stays UNKNOWN. Returns false when no placement fits at all.

function makeScratch(maxLen, maxBlocks) {
  return {
    pe: new Int32Array(maxLen + 1),
    pf: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    canE: new Uint8Array(maxLen),
    mark: new Int32Array(maxLen + 1),
    buf: new Int8Array(maxLen),
    out: new Int8Array(maxLen),
  };
}

function solveLine(line, n, clue, out, s) {
  const k = clue.length;
  const { pe, pf, fwd, bwd, canE, mark } = s;
  pe[0] = 0;
  pf[0] = 0;
  for (let i = 0; i < n; i++) {
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const S = n + 1;
  const T = n + 2;
  for (let i = 0; i <= n; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  // Boundary cells the DP loops never write but do read: no blocks fit in
  // an empty prefix, and remaining blocks do not fit in an empty suffix.
  // The scratch is reused across calls, so stale values here would corrupt
  // the DP; set them explicitly every call.
  for (let j = 1; j <= k; j++) fwd[j * S] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= n; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED ? 1 : 0;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && pe[i] - pe[st] === 0) {
          if (j === 1) ok = fwd[st] === 1 ? 1 : 0;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1 ? 1 : 0;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * S + n] !== 1) return false;
  for (let i = 0; i <= n; i++) bwd[k * T + i] = pf[n] - pf[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * T + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * T;
    const next = (j + 1) * T;
    for (let i = n - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1 ? 1 : 0;
      if (!ok) {
        const e = i + len;
        if (e <= n && pe[e] - pe[i] === 0) {
          if (j === k - 1) ok = bwd[k * T + e] === 1 ? 1 : 0;
          else ok = e < n && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
        }
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < n; c++) canE[c] = 0;
  for (let c = 0; c < n; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * T + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= n; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= n; st++) {
      if (!noE(st, st + len)) continue;
      const left =
        j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * S + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? bwd[k * T + e] === 1
          : e < n && line[e] !== FILLED && bwd[(j + 1) * T + e + 1] === 1;
      if (!right) continue;
      mark[st]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ------------------------------------------------------- propagation + probe
//
// ctx: { limit, used, out } — work counted in line solves; when the limit is
// spent the search stops deterministically and the caller keeps the partial
// grid. status: 'solved' | 'stuck' | 'contradiction'.

function propagate(puz, grid, ctx, s, rowDirty, colDirty) {
  const W = puz.width;
  const H = puz.height;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        s.buf[x] = grid[y * W + x];
        if (s.buf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++ctx.used > ctx.limit) {
        ctx.out = true;
        return 'stuck';
      }
      if (!solveLine(s.buf, W, puz.rows[y], s.out, s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (s.out[x] !== s.buf[x]) {
          grid[y * W + x] = s.out[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        s.buf[y] = grid[y * W + x];
        if (s.buf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++ctx.used > ctx.limit) {
        ctx.out = true;
        return 'stuck';
      }
      if (!solveLine(s.buf, H, puz.cols[x], s.out, s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (s.out[y] !== s.buf[y]) {
          grid[y * W + x] = s.out[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allDirty(puz) {
  return {
    r: new Uint8Array(puz.height).fill(1),
    c: new Uint8Array(puz.width).fill(1),
  };
}

function singleDirty(puz, cell) {
  const d = { r: new Uint8Array(puz.height), c: new Uint8Array(puz.width) };
  d.r[(cell / puz.width) | 0] = 1;
  d.c[cell % puz.width] = 1;
  return d;
}

function unknownCount(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// One probing pass: try every unknown cell both ways on a copy; a value
// that contradicts is ruled out (the other value, with everything that
// trial deduced, is kept); cells both trials agree on are kept too.
function probePass(puz, grid, ctx, s) {
  let changed = false;
  for (let cell = 0; cell < grid.length; cell++) {
    if (ctx.out) return 'stuck';
    if (grid[cell] !== UNKNOWN) continue;
    const results = [];
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const d = singleDirty(puz, cell);
      const st = propagate(puz, g, ctx, s, d.r, d.c);
      results.push({ g, st });
      if (ctx.out) return 'stuck';
    }
    const a = results[0];
    const b = results[1];
    if (a.st === 'solved') {
      grid.set(a.g);
      return 'solved';
    }
    if (b.st === 'solved') {
      grid.set(b.g);
      return 'solved';
    }
    if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
    if (a.st === 'contradiction') {
      grid.set(b.g);
      changed = true;
    } else if (b.st === 'contradiction') {
      grid.set(a.g);
      changed = true;
    } else {
      let local = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
          grid[i] = a.g[i];
          local = true;
        }
      }
      if (local) {
        changed = true;
        const d = allDirty(puz);
        const st = propagate(puz, grid, ctx, s, d.r, d.c);
        if (st !== 'stuck') return st;
      }
    }
  }
  return changed ? 'moved' : 'stuck';
}

// Settle a grid: propagate, then probing passes while they move anything.
function settle(puz, grid, ctx, s) {
  const d = allDirty(puz);
  let st = propagate(puz, grid, ctx, s, d.r, d.c);
  if (st !== 'stuck' || ctx.out) return st;
  for (;;) {
    const p = probePass(puz, grid, ctx, s);
    if (p === 'solved' || p === 'contradiction' || p === 'stuck') return p;
    if (p === 'moved') {
      const d2 = allDirty(puz);
      st = propagate(puz, grid, ctx, s, d2.r, d2.c);
      if (st !== 'stuck') return st;
    }
  }
}

// ------------------------------------------------------------- backtracking

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells.
function branchCell(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

function dfs(puz, grid, ctx, s) {
  const st = settle(puz, grid, ctx, s);
  if (st !== 'stuck' || ctx.out) return st === 'solved' ? grid : null;
  const cell = branchCell(puz, grid);
  if (cell < 0) return null;
  // Planted density is about one half or higher, so try filled first.
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const found = dfs(puz, g, ctx, s);
    if (found) return found;
    if (ctx.out) return null;
  }
  return null;
}

// ------------------------------------------------------------------- driver

function solveOne(puz) {
  const maxLen = Math.max(puz.width, puz.height);
  let maxBlocks = 1;
  for (const c of [...puz.rows, ...puz.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
  const s = makeScratch(maxLen, maxBlocks);
  const cells = puz.width * puz.height;
  // Work budget in line solves, scaled by puzzle size. The practice set's
  // medium puzzles need at most ~77k work, so 400k is generous headroom;
  // the 60-70 puzzles do not solve even at 5,000k work, so they get a
  // small fail-fast budget instead of eating the 60-second wall for the
  // whole set (a run past the wall earns nothing on any instance).
  const limit = cells <= 900 ? 300000 : cells <= 2600 ? 400000 : 100000;
  const ctx = { limit, used: 0, out: false };
  const grid = new Int8Array(cells);
  const solved = dfs(puz, grid, ctx, s);
  return { grid: solved ?? grid, solved: solved !== null, used: ctx.used, exhausted: ctx.out };
}

for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solveOne(puz);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
