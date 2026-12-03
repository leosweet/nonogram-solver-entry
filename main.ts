// Nonogram solver, written from scratch for this competition.
// One run solves a whole set of 10 puzzles: reads /input/<id>/puzzle.txt,
// writes /output/<id>/solution.txt ('#' filled, '.' empty).
// Method: exact line solving by forward/backward DP over block placements,
// iterated to a fixed point, then deterministic branching with backtracking.
// Branching tries a whole line's placements first (the most constrained
// line with few placements); a single cell is the fallback.
// Deterministic by construction: no clock, no randomness, no environment
// reads except the input/output directory paths and an optional debug flag,
// and all search budgets are counted in work units (line solves +
// placements + search nodes), never in wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';

// ---- deterministic work budget ----
let work = 0;
let workLimit = 2000000;
let aborted = false;
const stats = { lineBranch: 0, cellBranch: 0, probeRound: 0, probeForced: 0 };
function tick(n) {
  work += n;
  if (work > workLimit) aborted = true;
  return !aborted;
}

// ---- scratch space for line solving (reused, no per-call allocation) ----
const MAXN = 80;
const MAXM = 40;
const STRIDE = 128;
const MAXST = (MAXM + 1) * STRIDE;
const fwdList = [];
const bwdList = [];
for (let i = 0; i <= MAXN; i++) {
  fwdList.push(new Int32Array(MAXST));
  bwdList.push(new Int32Array(MAXST));
}
const fwdLen = new Int32Array(MAXN + 1);
const bwdLen = new Int32Array(MAXN + 1);
const mark = new Int32Array(MAXST);
let stamp = 0;
function nextStamp() {
  stamp++;
  if (stamp > 1000000000) {
    mark.fill(0);
    stamp = 1;
  }
  return stamp;
}

// Solve one line in place. line holds -1 unknown, 0 empty, 1 filled.
// Returns 1 if cells were forced, 0 if nothing changed, -1 on contradiction.
// States are (block index, current run length), coded bi*128 + run.
function lineSolve(clue, line) {
  const n = line.length;
  const m = clue.length;
  const code = (bi, run) => bi * 128 + run;
  fwdLen[0] = 1;
  fwdList[0][0] = 0;
  for (let pos = 0; pos < n; pos++) {
    const cur = fwdList[pos];
    const curLen = fwdLen[pos];
    const nxt = fwdList[pos + 1];
    let nxtLen = 0;
    const st = nextStamp();
    const known = line[pos];
    for (let i = 0; i < curLen; i++) {
      const s = cur[i];
      const bi = (s / 128) | 0;
      const run = s % 128;
      if (known !== 1) {
        // Place an empty cell.
        let ns = -1;
        if (run === 0) ns = code(bi, 0);
        else if (bi < m && run === clue[bi]) ns = code(bi + 1, 0);
        if (ns >= 0 && mark[ns] !== st) {
          mark[ns] = st;
          nxt[nxtLen++] = ns;
        }
      }
      if (known !== 0) {
        // Place a filled cell.
        if (bi < m && run < clue[bi]) {
          const ns = code(bi, run + 1);
          if (mark[ns] !== st) {
            mark[ns] = st;
            nxt[nxtLen++] = ns;
          }
        }
      }
    }
    if (nxtLen === 0) return -1;
    fwdLen[pos + 1] = nxtLen;
  }
  // Terminal states: all blocks placed, or the last block ends at the edge.
  const term0 = code(m, 0);
  const term1 = m > 0 ? code(m - 1, clue[m - 1]) : -1;
  let lastLen = 0;
  const last = bwdList[n];
  for (let i = 0; i < fwdLen[n]; i++) {
    const s = fwdList[n][i];
    if (s === term0 || s === term1) last[lastLen++] = s;
  }
  if (lastLen === 0) return -1;
  bwdLen[n] = lastLen;
  let changed = 0;
  for (let pos = n - 1; pos >= 0; pos--) {
    // Membership of bwd[pos+1].
    const st = nextStamp();
    const nxtSet = bwdList[pos + 1];
    for (let i = 0; i < bwdLen[pos + 1]; i++) mark[nxtSet[i]] = st;
    const cur = fwdList[pos];
    const curLen = fwdLen[pos];
    const out = bwdList[pos];
    let outLen = 0;
    const known = line[pos];
    let canEmpty = false;
    let canFill = false;
    for (let i = 0; i < curLen; i++) {
      const s = cur[i];
      const bi = (s / 128) | 0;
      const run = s % 128;
      let survives = false;
      if (known !== 1) {
        let ns = -1;
        if (run === 0) ns = code(bi, 0);
        else if (bi < m && run === clue[bi]) ns = code(bi + 1, 0);
        if (ns >= 0 && mark[ns] === st) {
          canEmpty = true;
          survives = true;
        }
      }
      if (known !== 0) {
        if (bi < m && run < clue[bi] && mark[code(bi, run + 1)] === st) {
          canFill = true;
          survives = true;
        }
      }
      if (survives) out[outLen++] = s;
    }
    if (outLen === 0) return -1;
    bwdLen[pos] = outLen;
    if (line[pos] === -1) {
      if (!canEmpty && !canFill) return -1;
      if (canFill && !canEmpty) {
        line[pos] = 1;
        changed = 1;
      } else if (canEmpty && !canFill) {
        line[pos] = 0;
        changed = 1;
      }
    }
  }
  return changed;
}

// ---- counting DP for per-cell fill marginals (branch heuristic) ----
const fcArr = [];
const bcArr = [];
for (let i = 0; i <= MAXN; i++) {
  fcArr.push(new Float64Array(MAXST));
  bcArr.push(new Float64Array(MAXST));
}
const cmark = new Int32Array(MAXST);
let cstamp = 0;

// Fill `out` with P(cell is filled) over all placements of the line that
// agree with its known cells (known cells get 0/1). Returns the number of
// such placements (0 when infeasible). Counts are capped so they stay
// exact in a double.
function lineMarginals(clue, line, out) {
  const n = line.length;
  const m = clue.length;
  const code = (bi, run) => bi * 128 + run;
  const CAP = 1e15;
  fwdLen[0] = 1;
  fwdList[0][0] = 0;
  fcArr[0][0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const cur = fwdList[pos];
    const curLen = fwdLen[pos];
    const nxt = fwdList[pos + 1];
    let nxtLen = 0;
    const st = nextStamp();
    const known = line[pos];
    cstamp++;
    if (cstamp > 1000000000) {
      cmark.fill(0);
      cstamp = 1;
    }
    const cst = cstamp;
    for (let i = 0; i < curLen; i++) {
      const s = cur[i];
      const cnt = fcArr[pos][s];
      if (cnt === 0) continue;
      const bi = (s / 128) | 0;
      const run = s % 128;
      if (known !== 1) {
        let ns = -1;
        if (run === 0) ns = code(bi, 0);
        else if (bi < m && run === clue[bi]) ns = code(bi + 1, 0);
        if (ns >= 0) {
          if (mark[ns] !== st) {
            mark[ns] = st;
            nxt[nxtLen++] = ns;
          }
          if (cmark[ns] !== cst) {
            cmark[ns] = cst;
            fcArr[pos + 1][ns] = 0;
          }
          const v = fcArr[pos + 1][ns] + cnt;
          fcArr[pos + 1][ns] = v > CAP ? CAP : v;
        }
      }
      if (known !== 0) {
        if (bi < m && run < clue[bi]) {
          const ns = code(bi, run + 1);
          if (mark[ns] !== st) {
            mark[ns] = st;
            nxt[nxtLen++] = ns;
          }
          if (cmark[ns] !== cst) {
            cmark[ns] = cst;
            fcArr[pos + 1][ns] = 0;
          }
          const v = fcArr[pos + 1][ns] + cnt;
          fcArr[pos + 1][ns] = v > CAP ? CAP : v;
        }
      }
    }
    if (nxtLen === 0) return 0;
    fwdLen[pos + 1] = nxtLen;
  }
  const term0 = code(m, 0);
  const term1 = m > 0 ? code(m - 1, clue[m - 1]) : -1;
  let total = 0;
  for (let i = 0; i < fwdLen[n]; i++) {
    const s = fwdList[n][i];
    if (s === term0 || s === term1) total += fcArr[n][s];
  }
  if (total === 0) return 0;
  for (let i = 0; i < fwdLen[n]; i++) {
    const s = fwdList[n][i];
    bcArr[n][s] = s === term0 || s === term1 ? 1 : 0;
  }
  for (let pos = n - 1; pos >= 0; pos--) {
    const cur = fwdList[pos];
    const curLen = fwdLen[pos];
    const known = line[pos];
    for (let i = 0; i < curLen; i++) {
      const s = cur[i];
      const bi = (s / 128) | 0;
      const run = s % 128;
      let b = 0;
      if (known !== 1) {
        let ns = -1;
        if (run === 0) ns = code(bi, 0);
        else if (bi < m && run === clue[bi]) ns = code(bi + 1, 0);
        if (ns >= 0) b += bcArr[pos + 1][ns];
      }
      if (known !== 0) {
        if (bi < m && run < clue[bi]) b += bcArr[pos + 1][code(bi, run + 1)];
      }
      bcArr[pos][s] = b > CAP ? CAP : b;
    }
  }
  for (let pos = 0; pos < n; pos++) {
    if (line[pos] !== -1) {
      out[pos] = line[pos];
      continue;
    }
    let fill = 0;
    const cur = fwdList[pos];
    const curLen = fwdLen[pos];
    for (let i = 0; i < curLen; i++) {
      const s = cur[i];
      const bi = (s / 128) | 0;
      const run = s % 128;
      if (bi < m && run < clue[bi]) {
        fill += fcArr[pos][s] * bcArr[pos + 1][code(bi, run + 1)];
      }
    }
    out[pos] = fill / total;
  }
  return total;
}

// Propagate a grid to a fixed point with a worklist. seedRows/seedCols are
// the lines to start from (null = all lines). Returns false on
// contradiction or when the work budget runs out (see `aborted`).
function propagate(grid, W, H, rowClues, colClues, seedRows, seedCols) {
  const rowQ = [];
  const colQ = [];
  const rowIn = new Uint8Array(H);
  const colIn = new Uint8Array(W);
  const pushRow = (r) => {
    if (!rowIn[r]) {
      rowQ.push(r);
      rowIn[r] = 1;
    }
  };
  const pushCol = (c) => {
    if (!colIn[c]) {
      colQ.push(c);
      colIn[c] = 1;
    }
  };
  if (seedRows === null) for (let r = 0; r < H; r++) pushRow(r);
  else for (const r of seedRows) pushRow(r);
  if (seedCols === null) for (let c = 0; c < W; c++) pushCol(c);
  else for (const c of seedCols) pushCol(c);
  const tmp = new Int8Array(Math.max(W, H));
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      rowIn[r] = 0;
      for (let c = 0; c < W; c++) tmp[c] = grid[r * W + c];
      if (!tick(1)) return false;
      const res = lineSolve(rowClues[r], tmp.subarray(0, W));
      if (res === -1) return false;
      if (res === 1) {
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] === -1 && tmp[c] !== -1) {
            grid[r * W + c] = tmp[c];
            pushCol(c);
          }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      colIn[c] = 0;
      for (let r = 0; r < H; r++) tmp[r] = grid[r * W + c];
      if (!tick(1)) return false;
      const res = lineSolve(colClues[c], tmp.subarray(0, H));
      if (res === -1) return false;
      if (res === 1) {
        for (let r = 0; r < H; r++) {
          if (grid[r * W + c] === -1 && tmp[r] !== -1) {
            grid[r * W + c] = tmp[r];
            pushRow(r);
          }
        }
      }
    }
  }
  return true;
}

function isComplete(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// Enumerate all placements of one line consistent with its known cells,
// up to `cap` placements (returns more than cap as cap+1 entries is avoided:
// it stops as soon as cap placements are found). Each placement is a full
// Int8Array line of 0/1.
function enumPlacements(clue, line, cap) {
  const n = line.length;
  const m = clue.length;
  const out = [];
  const cur = new Int8Array(n);
  const minLen = new Int32Array(m + 1);
  for (let bi = m - 1; bi >= 0; bi--) {
    minLen[bi] = clue[bi] + (bi < m - 1 ? 1 + minLen[bi + 1] : 0);
  }
  const rec = (bi, pos) => {
    if (aborted) return;
    if (!tick(1)) return;
    if (out.length >= cap) return;
    if (bi === m) {
      for (let p = pos; p < n; p++) if (line[p] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[bi];
    for (let s = pos; s + minLen[bi] <= n; s++) {
      let ok = true;
      for (let p = pos; p < s; p++) {
        if (line[p] === 1) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a known filled cell blocks every later start too
      for (let p = s; p < s + len; p++) {
        if (line[p] === 0) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (bi < m - 1 && s + len < n && line[s + len] === 1) continue; // separator must stay empty
      for (let p = s; p < s + len; p++) cur[p] = 1;
      rec(bi + 1, s + len + 1);
      for (let p = s; p < s + len; p++) cur[p] = 0;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Pick the most constrained unknown cell (highest row-known + col-known,
// first in row-major order on ties). Deterministic.
function pickCell(grid, W, H) {
  const rowKnown = new Int32Array(H);
  const colKnown = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] !== -1) {
        rowKnown[r]++;
        colKnown[c]++;
      }
    }
  }
  let best = -1;
  let bestScore = -1;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === -1) {
        const s = rowKnown[r] + colKnown[c];
        if (s > bestScore) {
          bestScore = s;
          best = r * W + c;
        }
      }
    }
  }
  return best;
}

const tmpLine = new Int8Array(Math.max(70, 80));
const margA = new Float64Array(80);
const margB = new Float64Array(80);

// Choose how to branch: the most constrained line (fewest unknowns) whose
// placements number 2..64; otherwise the unknown cell whose fill
// probability (row and column marginals combined) is most decided, trying
// the likelier value first. Returns { kind: 'line', ... } or
// { kind: 'cell', cell, values } or null when the budget ran out.
function chooseBranch(grid, W, H, rowClues, colClues, useMarginals) {
  const cands = [];
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) unk++;
    if (unk > 0) cands.push({ isRow: true, index: r, unk });
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) unk++;
    if (unk > 0) cands.push({ isRow: false, index: c, unk });
  }
  cands.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  const tried = Math.min(cands.length, 6);
  for (let i = 0; i < tried; i++) {
    const cand = cands[i];
    if (cand.unk > 20) continue; // wide-open lines almost never branch small
    const n = cand.isRow ? W : H;
    for (let k = 0; k < n; k++) {
      tmpLine[k] = cand.isRow ? grid[cand.index * W + k] : grid[k * W + cand.index];
    }
    if (!tick(1)) return null;
    const placements = enumPlacements(
      cand.isRow ? rowClues[cand.index] : colClues[cand.index],
      tmpLine.subarray(0, n),
      65,
    );
    tick(placements.length);
    if (aborted) return null;
    if (placements.length >= 2 && placements.length <= 64) {
      return { kind: 'line', isRow: cand.isRow, index: cand.index, placements };
    }
  }
  if (!useMarginals) return { kind: 'cell', cell: pickCell(grid, W, H), values: [1, 0] };
  // Marginal branching on the most constrained line.
  const best = cands[0];
  const n = best.isRow ? W : H;
  for (let k = 0; k < n; k++) {
    tmpLine[k] = best.isRow ? grid[best.index * W + k] : grid[k * W + best.index];
  }
  if (!tick(5)) return null;
  const total = lineMarginals(best.isRow ? rowClues[best.index] : colClues[best.index], tmpLine.subarray(0, n), margA);
  if (total === 0 || aborted) return null;
  const cells = [];
  for (let k = 0; k < n; k++) {
    if (tmpLine[k] === -1) cells.push(k);
  }
  cells.sort((a, b) => Math.abs(margA[b] - 0.5) - Math.abs(margA[a] - 0.5));
  let pick = -1;
  let pickP = 0.5;
  let pickScore = -1;
  const top = Math.min(cells.length, 3);
  for (let t = 0; t < top; t++) {
    const k = cells[t];
    const r = best.isRow ? best.index : k;
    const c = best.isRow ? k : best.index;
    const cn = best.isRow ? H : W;
    for (let j = 0; j < cn; j++) {
      tmpLine[j] = best.isRow ? grid[j * W + c] : grid[r * W + j];
    }
    if (!tick(5)) return null;
    const tot2 = lineMarginals(best.isRow ? colClues[c] : rowClues[r], tmpLine.subarray(0, cn), margB);
    if (tot2 === 0 || aborted) return null;
    const pr = Math.min(0.999, Math.max(0.001, margA[k]));
    const pc = Math.min(0.999, Math.max(0.001, margB[best.isRow ? r : c]));
    const odds = (pr / (1 - pr)) * (pc / (1 - pc));
    const p = odds / (1 + odds);
    const score = Math.abs(p - 0.5);
    if (score > pickScore) {
      pickScore = score;
      pick = r * W + c;
      pickP = p;
    }
  }
  if (pick < 0) return { kind: 'cell', cell: pickCell(grid, W, H), values: [1, 0] };
  const likely = pickP >= 0.5 ? 1 : 0;
  return { kind: 'cell', cell: pick, values: [likely, 1 - likely] };
}

// Probing with consensus: on the most constrained line with unknown
// cells, try each unknown cell both ways. If one value contradicts under
// propagation, the other value is forced. If both survive, any cell that
// both trials force to the same value is forced too (the probed cell must
// take one of the two values). All forced cells of one pass are collected
// first, then applied together. Updates `grid` in place.
// Returns 'progress' (cells were forced), 'stuck' (nothing forced),
// 'solved' (the grid was completed), 'dead' (the grid is unsatisfiable),
// or null when the work budget ran out.
function probeRound(grid, W, H, rowClues, colClues) {
  let bestIsRow = true;
  let bestIdx = -1;
  let bestUnk = Infinity;
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestIdx < 0) return 'solved';
  const n = bestIsRow ? W : H;
  const forced = new Map();
  const force = (idx, v) => {
    const prev = forced.get(idx);
    if (prev === undefined) forced.set(idx, v);
    else if (prev !== v) return false; // conflicting deductions: unsat
    return true;
  };
  // Probe only a few cells per round: a full-line pass costs more than it
  // returns once the grid grows. The outer loop re-probes after progress.
  let probed = 0;
  for (let k = 0; k < n && probed < 10; k++) {
    const r = bestIsRow ? bestIdx : k;
    const c = bestIsRow ? k : bestIdx;
    const idx = r * W + c;
    if (grid[idx] !== -1) continue;
    probed++;
    let trial1 = null;
    let trial0 = null;
    for (let v = 1; v >= 0; v--) {
      const trial = grid.slice();
      trial[idx] = v;
      if (!tick(1)) return null;
      if (!propagate(trial, W, H, rowClues, colClues, [r], [c])) {
        if (aborted) return null;
        // v contradicts: force the opposite value.
        if (!force(idx, 1 - v)) return 'dead';
        trial1 = null;
        trial0 = null;
        break;
      }
      if (aborted) return null;
      if (isComplete(trial)) {
        grid.set(trial);
        return 'solved';
      }
      if (v === 1) trial1 = trial;
      else trial0 = trial;
    }
    if (trial1 !== null && trial0 !== null) {
      // Consensus: cells forced the same way by both trials.
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === -1 && trial1[i] !== -1 && trial1[i] === trial0[i]) {
          if (!force(i, trial1[i])) return 'dead';
        }
      }
    }
    if (aborted) return null;
  }
  if (forced.size === 0) return 'stuck';
  const seedRows = [];
  const seedCols = [];
  const rowSeen = new Uint8Array(H);
  const colSeen = new Uint8Array(W);
  for (const [idx, v] of forced) {
    grid[idx] = v;
    const r = (idx / W) | 0;
    const c = idx % W;
    if (!rowSeen[r]) {
      rowSeen[r] = 1;
      seedRows.push(r);
    }
    if (!colSeen[c]) {
      colSeen[c] = 1;
      seedCols.push(c);
    }
  }
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) {
    return aborted ? null : 'dead';
  }
  return 'progress';
}

// Depth-first search. Probing runs only near the root (depth <= 1): a
// probe round at every node costs more work than it returns. Returns a
// solved grid, or null.
function dfs(grid, W, H, rowClues, colClues, seedRows, seedCols, depth) {
  if (aborted) return null;
  if (!tick(1)) return null;
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) return null;
  if (aborted) return null;
  if (isComplete(grid)) return grid;
  // Probe until no more cells can be forced without branching.
  if (depth <= 1) {
    for (;;) {
      if (aborted) return null;
      const res = probeRound(grid, W, H, rowClues, colClues);
      stats.probeRound++;
      if (res === null || res === 'dead') return null;
      if (res === 'solved') return grid;
      if (res === 'stuck') break;
      stats.probeForced++;
      if (isComplete(grid)) return grid;
    }
  }
  const branch = chooseBranch(grid, W, H, rowClues, colClues, depth <= 2);
  if (branch === null || aborted) return null;
  if (branch.kind === 'line') {
    stats.lineBranch++;
    for (const placement of branch.placements) {
      const next = grid.slice();
      if (branch.isRow) {
        for (let c = 0; c < W; c++) next[branch.index * W + c] = placement[c];
        const solved = dfs(next, W, H, rowClues, colClues, [branch.index], null, depth + 1);
        if (solved !== null) return solved;
      } else {
        for (let r = 0; r < H; r++) next[r * W + branch.index] = placement[r];
        const solved = dfs(next, W, H, rowClues, colClues, null, [branch.index], depth + 1);
        if (solved !== null) return solved;
      }
      if (aborted) return null;
    }
    return null;
  }
  const cell = branch.cell;
  if (cell < 0) return grid;
  stats.cellBranch++;
  const r = (cell / W) | 0;
  const c = cell % W;
  const values = branch.values ?? [1, 0];
  for (const v of values) {
    const next = grid.slice();
    next[cell] = v;
    const solved = dfs(next, W, H, rowClues, colClues, [r], [c], depth + 1);
    if (solved !== null) return solved;
    if (aborted) return null;
  }
  return null;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const parseClue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function cluesMatch(cells, clue) {
  const got = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) {
      got.push(run);
      run = 0;
    }
  }
  if (run > 0) got.push(run);
  if (got.length !== clue.length) return false;
  for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
  return true;
}

function verify(grid, W, H, rowClues, colClues) {
  const line = new Int8Array(Math.max(W, H));
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
    if (!cluesMatch(line.subarray(0, W), rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
    if (!cluesMatch(line.subarray(0, H), colClues[c])) return false;
  }
  return true;
}

function solveOne(text) {
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  // Flat work budget per puzzle. The easy puzzles need only a few thousand
  // units (the 49x40 practice puzzle: ~16k); the hard ones do not finish
  // even at 1M+ units, so a larger budget would only burn wall time. The
  // cap keeps the whole set far inside the 60 s wall budget without ever
  // reading a clock.
  work = 0;
  aborted = false;
  workLimit = 120000;
  if (DEBUG && process.env.NONO_WORKLIMIT) workLimit = Number(process.env.NONO_WORKLIMIT);
  stats.lineBranch = 0;
  stats.cellBranch = 0;
  stats.probeRound = 0;
  stats.probeForced = 0;
  if (DEBUG) {
    // Pure-propagation reach, for diagnosis only (work counters reset after).
    const g2 = new Int8Array(W * H).fill(-1);
    propagate(g2, W, H, rowClues, colClues, null, null);
    let known = 0;
    for (let i = 0; i < g2.length; i++) if (g2[i] !== -1) known++;
    process.stderr.write(`prop-only known=${known}/${W * H} work=${work}\n`);
    work = 0;
    aborted = false;
  }
  const grid = new Int8Array(W * H).fill(-1);
  const solved = dfs(grid, W, H, rowClues, colClues, null, null, 0);
  const good = solved !== null && isComplete(solved) && verify(solved, W, H, rowClues, colClues);
  const out = good ? solved : grid;
  if (DEBUG) {
    process.stderr.write(
      `puzzle ${W}x${H} work=${work} aborted=${aborted} solved=${good} ` +
        `lineBranch=${stats.lineBranch} cellBranch=${stats.cellBranch} ` +
        `probeRound=${stats.probeRound} probeForced=${stats.probeForced}\n`,
    );
  }
  const rows = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) line += out[r * W + c] === 1 ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const solution = solveOne(text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solution);
}
