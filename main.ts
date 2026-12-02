// Nonogram solver: exact per-line DP, cross-line propagation, placement
// probing, and depth-first search branching on whole line placements.
// Deterministic by construction: fixed enumeration order, work-count
// budgets only, no clock, no randomness, no I/O outside /input and /output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets (counted, never clocked). Work is counted in
// DP passes (one exact line solve, placement count, or fraction pass),
// the atomic cost unit; it tracks wall time far more stably than nodes.
const WORK_BUDGET = 300000;
const PLACE_CAP = 32;
const SELECT_CAP = 4096;

type Clue = number[];

interface Puzzle {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const first = lines[0].trim().split(/\s+/).map(Number);
  const w = first[0];
  const h = first[1];
  const clue = (l: string): Clue => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

function clueOfLine(cells: ArrayLike<number>): Clue {
  const out: Clue = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FIL) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: Clue, b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

class Solver {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
  maxL: number;
  maxK: number;
  // Reusable scratch, sized for the longest line in this puzzle.
  fwd: Uint8Array;
  bwd: Uint8Array;
  prefF: Int32Array;
  prefE: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  diff: Int32Array;
  canEmpty: Uint8Array;
  cnt: Int32Array;
  fcntF: Float64Array;
  fcntB: Float64Array;
  frac: Float64Array;
  nodes: number;
  work: number;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxL = Math.max(p.w, p.h);
    let mk = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > mk) mk = c.length;
    this.maxK = mk;
    const L = this.maxL;
    const K = this.maxK;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.prefF = new Int32Array(L + 1);
    this.prefE = new Int32Array(L + 1);
    this.lineBuf = new Int8Array(L);
    this.outBuf = new Int8Array(L);
    this.diff = new Int32Array(L + 1);
    this.canEmpty = new Uint8Array(L);
    this.cnt = new Int32Array((K + 1) * (L + 1));
    this.fcntF = new Float64Array((K + 1) * (L + 1));
    this.fcntB = new Float64Array((K + 1) * (L + 2));
    this.frac = new Float64Array(L);
    this.nodes = 0;
    this.work = 0;
  }

  // Prefix sums of FILLED / EMPTY over lineBuf[0..L).
  prefix(L: number): void {
    this.prefF[0] = 0;
    this.prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      this.prefF[i + 1] = this.prefF[i] + (this.lineBuf[i] === FIL ? 1 : 0);
      this.prefE[i + 1] = this.prefE[i] + (this.lineBuf[i] === EMP ? 1 : 0);
    }
  }

  filledIn(a: number, b: number): number {
    return this.prefF[b] - this.prefF[a];
  }

  emptyIn(a: number, b: number): number {
    return this.prefE[b] - this.prefE[a];
  }

  // Exact line solve: lineBuf holds known cells, clue the blocks.
  // Writes forced cells into outBuf (UNK where undecided). Returns false
  // when no placement of the blocks fits the known cells.
  solveLine(L: number, clue: Clue): boolean {
    this.work++;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefix(L);
    const fwd = this.fwd;
    const bwd = this.bwd;
    // fwd[j][i]: first j blocks fit inside [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = this.filledIn(0, i) === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (this.lineBuf[i - 1] !== FIL && fwd[base + i - 1] === 1) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && this.emptyIn(s, i) === 0) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && this.lineBuf[s - 1] !== FIL && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = this.filledIn(i, L) === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (this.lineBuf[i] !== FIL && bwd[base + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && this.emptyIn(i, e) === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
            else if (e < L && this.lineBuf[e] !== FIL && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // Cells that may stay empty: some split point works around them.
    for (let c = 0; c < L; c++) this.canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (this.lineBuf[c] === FIL) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    // Cells some block placement covers: difference array over placements.
    for (let i = 0; i <= L; i++) this.diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (this.emptyIn(s, s + len) !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && this.lineBuf[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && this.lineBuf[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.diff[s]++;
        this.diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.diff[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (this.lineBuf[c] !== UNK) {
        this.outBuf[c] = this.lineBuf[c];
        continue;
      }
      if (!f && !e) return false;
      this.outBuf[c] = f && e ? UNK : f ? FIL : EMP;
    }
    return true;
  }

  // Number of placements of clue consistent with lineBuf, capped at cap.
  countPlacements(L: number, clue: Clue, cap: number): number {
    this.work++;
    const k = clue.length;
    const W1 = L + 1;
    this.prefix(L);
    const cnt = this.cnt;
    for (let i = 0; i <= L; i++) cnt[i] = this.filledIn(0, i) === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (this.lineBuf[i - 1] !== FIL) n += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && this.emptyIn(s, i) === 0) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && this.lineBuf[s - 1] !== FIL) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n > cap ? cap : n;
      }
    }
    return cnt[k * W1 + L];
  }

  // Fill fraction of each cell of the line in lineBuf: over all placements
  // of clue consistent with the known cells, how many fill that cell.
  // Written into this.frac (meaningful for unknown cells). Float64
  // counting DP, forward and backward, mirroring the exact line solve.
  lineFractions(L: number, clue: Clue): void {
    this.work++;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefix(L);
    const fcF = this.fcntF;
    const fcB = this.fcntB;
    for (let i = 0; i <= L; i++) fcF[i] = this.filledIn(0, i) === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fcF[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (this.lineBuf[i - 1] !== FIL) n += fcF[base + i - 1];
        const s = i - len;
        if (s >= 0 && this.emptyIn(s, i) === 0) {
          if (j === 1) n += fcF[s];
          else if (s >= 1 && this.lineBuf[s - 1] !== FIL) n += fcF[prev + s - 1];
        }
        fcF[base + i] = n;
      }
    }
    const total = fcF[k * W1 + L];
    for (let i = 0; i <= L; i++) fcB[k * W2 + i] = this.filledIn(i, L) === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) fcB[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let n = 0;
        if (this.lineBuf[i] !== FIL) n += fcB[base + i + 1];
        const e = i + len;
        if (e <= L && this.emptyIn(i, e) === 0) {
          if (j === k - 1) n += fcB[k * W2 + e];
          else if (e < L && this.lineBuf[e] !== FIL) n += fcB[next + e + 1];
        }
        fcB[base + i] = n;
      }
    }
    for (let c = 0; c < L; c++) this.frac[c] = 0;
    if (total === 0) return;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (this.emptyIn(s, s + len) !== 0) continue;
        let left: number;
        if (j === 0) left = fcF[s];
        else left = s >= 1 && this.lineBuf[s - 1] !== FIL ? fcF[j * W1 + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = fcB[k * W2 + e];
        else right = e < L && this.lineBuf[e] !== FIL ? fcB[(j + 1) * W2 + e + 1] : 0;
        if (right === 0) continue;
        const wgt = left * right;
        for (let c = s; c < e; c++) this.frac[c] += wgt;
      }
    }
    for (let c = 0; c < L; c++) this.frac[c] /= total;
  }

  // Enumerate placements of clue consistent with lineBuf, in fixed order.
  // Each yielded placement is a full line (FIL/EMP) written into `into`.
  // Stops after `limit` placements; returns how many were yielded.
  enumeratePlacements(L: number, clue: Clue, into: Int8Array, limit: number, emit: (line: Int8Array) => void): number {
    // Rebuild the prefix sums for the line currently in lineBuf: the
    // caller loads lineBuf, and earlier calls may have left stale sums.
    this.prefix(L);
    const k = clue.length;
    let yielded = 0;
    const place = (j: number, start: number): boolean => {
      if (yielded >= limit) return false;
      // The cell just before this block's window is the separator left by
      // the previous block: it is empty in every placement using this path.
      if (j > 0) into[start - 1] = EMP;
      if (j === k) {
        // Fill the tail with EMP, check known FILLED cells are covered.
        for (let i = start; i < L; i++) into[i] = EMP;
        for (let i = 0; i < L; i++) {
          if (this.lineBuf[i] === FIL && into[i] !== FIL) return true;
          if (this.lineBuf[i] === EMP && into[i] !== EMP) return true;
        }
        yielded++;
        emit(into);
        return yielded < limit;
      }
      const len = clue[j];
      // Earliest start: after previous block + separator; latest: room for rest.
      let rest = 0;
      for (let t = j; t < k; t++) rest += clue[t] + 1;
      rest -= 1;
      const last = L - rest;
      for (let s = start; s <= last; s++) {
        if (this.emptyIn(s, s + len) !== 0) continue;
        if (s > start && this.lineBuf[s - 1] === FIL) continue;
        if (s > 0 && j > 0 && this.lineBuf[s - 1] === FIL) continue;
        // Separator before this block must not be FILLED (checked above for
        // s>start); cells before s stay EMP.
        for (let i = start; i < s; i++) into[i] = EMP;
        for (let i = s; i < s + len; i++) into[i] = FIL;
        if (!place(j + 1, s + len + 1)) return false;
        if (yielded >= limit) return false;
      }
      return true;
    };
    // Leading cells before the first block are EMP; place() handles them.
    place(0, 0);
    return yielded;
  }

  // Propagate exact line solving to a fixed point. Returns 1 solved,
  // 0 stuck, -1 contradiction. Mutates grid in place.
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): number {
    const W = this.w;
    const H = this.h;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.lineBuf[x] = v;
          if (v === UNK) unk++;
        }
        if (unk === 0) {
          if (!sameClue(clueOfLine(this.lineBuf.subarray(0, W)), this.rows[y])) return -1;
          continue;
        }
        if (!this.solveLine(W, this.rows[y])) return -1;
        for (let x = 0; x < W; x++) {
          if (this.outBuf[x] !== this.lineBuf[x]) {
            grid[y * W + x] = this.outBuf[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.lineBuf[y] = v;
          if (v === UNK) unk++;
        }
        if (unk === 0) {
          if (!sameClue(clueOfLine(this.lineBuf.subarray(0, H)), this.cols[x])) return -1;
          continue;
        }
        if (!this.solveLine(H, this.cols[x])) return -1;
        for (let y = 0; y < H; y++) {
          if (this.outBuf[y] !== this.lineBuf[y]) {
            grid[y * W + x] = this.outBuf[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return 0;
    return this.verifyGrid(grid) ? 1 : -1;
  }

  verifyGrid(grid: Int8Array): boolean {
    const W = this.w;
    const H = this.h;
    for (let y = 0; y < H; y++) {
      if (!sameClue(clueOfLine(grid.subarray(y * W, (y + 1) * W)), this.rows[y])) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!sameClue(clueOfLine(col), this.cols[x])) return false;
    }
    return true;
  }

  allDirty(): { r: Uint8Array; c: Uint8Array } {
    return { r: new Uint8Array(this.h).fill(1), c: new Uint8Array(this.w).fill(1) };
  }

  // Dirty sets seeded from one changed cell, one changed line, or a list
  // of changed cells. A grid already at a fixed point only needs the
  // lines touching a change re-solved; the cascade marks the rest.
  dirtyForCell(y: number, x: number): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.h);
    const c = new Uint8Array(this.w);
    r[y] = 1;
    c[x] = 1;
    return { r, c };
  }

  dirtyForLine(isRow: boolean, index: number): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.h);
    const c = new Uint8Array(this.w);
    if (isRow) {
      r[index] = 1;
      c.fill(1);
    } else {
      c[index] = 1;
      r.fill(1);
    }
    return { r, c };
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
    return n;
  }

  // Pick the row/col to branch on: among the lines with the fewest
  // unknown cells (a cheap proxy for few placements), count placements
  // and take the smallest count. Returns null when a counted line has
  // zero placements.
  pickBranchLine(grid: Int8Array): { isRow: boolean; index: number; count: number } | null {
    const W = this.w;
    const H = this.h;
    const cand: { isRow: boolean; index: number; unk: number }[] = [];
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) unk++;
      if (unk > 0) cand.push({ isRow: true, index: y, unk });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNK) unk++;
      if (unk > 0) cand.push({ isRow: false, index: x, unk });
    }
    if (cand.length === 0) return null;
    cand.sort((a, b) => a.unk - b.unk);
    const top = cand.slice(0, 6);
    let best: { isRow: boolean; index: number; count: number } | null = null;
    for (const c of top) {
      const L = c.isRow ? W : H;
      const clue = c.isRow ? this.rows[c.index] : this.cols[c.index];
      for (let i = 0; i < L; i++) {
        this.lineBuf[i] = c.isRow ? grid[c.index * W + i] : grid[i * W + c.index];
      }
      const n = this.countPlacements(L, clue, SELECT_CAP);
      if (n === 0) return null;
      if (best === null || n < best.count) {
        best = { isRow: c.isRow, index: c.index, count: n };
        if (n <= 1) return best;
      }
    }
    return best;
  }

  dirtyFromCells(cells: number[]): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.h);
    const c = new Uint8Array(this.w);
    for (const i of cells) {
      r[(i / this.w) | 0] = 1;
      c[i % this.w] = 1;
    }
    return { r, c };
  }

  // Single-cell probing on a grid at a fixed point: try every unknown
  // cell both ways (seeded propagation), keep what both trials agree on
  // and what a contradiction forces. Deterministic order: rows with the
  // fewest unknowns first. Tries at most maxCells cells. Returns 1
  // solved, -1 contradiction, 0 no progress, 2 progress made. The grid
  // stays at a fixed point throughout: agreed cells are propagated
  // before the next trial.
  cellProbe(grid: Int8Array, maxCells: number): number {
    const W = this.w;
    const H = this.h;
    const order: number[] = [];
    for (let y = 0; y < H; y++) order.push(y);
    const unkOf = (y: number): number => {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) n++;
      return n;
    };
    order.sort((a, b) => unkOf(a) - unkOf(b) || a - b);
    let tried = 0;
    let moved = false;
    for (const y of order) {
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        if (grid[cell] !== UNK) continue;
        if (tried >= maxCells) return moved ? 2 : 0;
        tried++;
        const d1 = this.dirtyForCell(y, x);
        const g1 = grid.slice();
        g1[cell] = FIL;
        const s1 = this.propagate(g1, d1.r, d1.c);
        if (s1 === 1) {
          grid.set(g1);
          return 1;
        }
        const d2 = this.dirtyForCell(y, x);
        const g2 = grid.slice();
        g2[cell] = EMP;
        const s2 = this.propagate(g2, d2.r, d2.c);
        if (s2 === 1) {
          grid.set(g2);
          return 1;
        }
        if (s1 === -1 && s2 === -1) return -1;
        if (s1 === -1) {
          grid.set(g2);
          moved = true;
          continue;
        }
        if (s2 === -1) {
          grid.set(g1);
          moved = true;
          continue;
        }
        const changed: number[] = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNK && g1[i] !== UNK && g1[i] === g2[i]) {
            grid[i] = g1[i];
            changed.push(i);
          }
        }
        if (changed.length > 0) {
          moved = true;
          const d = this.dirtyFromCells(changed);
          const st = this.propagate(grid, d.r, d.c);
          if (st === 1) return 1;
          if (st === -1) return -1;
        }
      }
    }
    return moved ? 2 : 0;
  }

  dfs(grid: Int8Array, depth: number, dr?: Uint8Array, dc?: Uint8Array): Int8Array | null {
    this.nodes++;
    if (this.work > WORK_BUDGET) return null;
    const d0 = dr !== undefined && dc !== undefined ? { r: dr, c: dc } : this.allDirty();
    const st = this.propagate(grid, d0.r, d0.c);
    if (st === 1) return grid;
    if (st === -1) return null;
    // Branch on the line with the fewest placements. Few placements are
    // tried one by one, each propagated, and the search continues only on
    // the survivors, so probing and branching are a single step. Many
    // placements fall back to one cell of that line, chosen by placement
    // fractions: the unknown cell furthest from even, likelier value first.
    const pick = this.pickBranchLine(grid);
    if (pick === null) return null;
    const W = this.w;
    const H = this.h;
    const L = pick.isRow ? W : H;
    const clue = pick.isRow ? this.rows[pick.index] : this.cols[pick.index];
    for (let i = 0; i < L; i++) {
      this.lineBuf[i] = pick.isRow ? grid[pick.index * W + i] : grid[i * W + pick.index];
    }
    if (pick.count <= PLACE_CAP) {
      const placement = new Int8Array(L);
      const placements: Int8Array[] = [];
      this.enumeratePlacements(L, clue, placement, PLACE_CAP + 1, (line) => {
        placements.push(line.slice());
      });
      const emptyR = new Uint8Array(this.h);
      const emptyC = new Uint8Array(this.w);
      for (const pl of placements) {
        const g = grid.slice();
        if (pick.isRow) {
          for (let x = 0; x < W; x++) g[pick.index * W + x] = pl[x];
        } else {
          for (let y = 0; y < H; y++) g[y * W + pick.index] = pl[y];
        }
        const d = this.dirtyForLine(pick.isRow, pick.index);
        const pst = this.propagate(g, d.r, d.c);
        if (pst === 1) return g;
        if (pst === -1) continue;
        if (this.work > WORK_BUDGET) return null;
        const r = this.dfs(g, depth + 1, emptyR, emptyC);
        if (r !== null) return r;
        if (this.work > WORK_BUDGET) return null;
      }
      return null;
    }
    // Many placements: branch on the most skewed unknown cell of the line.
    this.lineFractions(L, clue);
    let cell = -1;
    let cellFrac = 0.5;
    let bestSkew = -1;
    for (let i = 0; i < L; i++) {
      if (this.lineBuf[i] !== UNK) continue;
      const skew = Math.abs(this.frac[i] - 0.5);
      if (skew > bestSkew) {
        bestSkew = skew;
        cell = pick.isRow ? pick.index * W + i : i * W + pick.index;
        cellFrac = this.frac[i];
      }
    }
    if (cell < 0) return null;
    const cy = (cell / W) | 0;
    const cx = cell % W;
    const first = cellFrac >= 0.5 ? FIL : EMP;
    for (const v of [first, first === FIL ? EMP : FIL]) {
      const g = grid.slice();
      g[cell] = v;
      const d = this.dirtyForCell(cy, cx);
      const r = this.dfs(g, depth + 1, d.r, d.c);
      if (r !== null) return r;
      if (this.work > WORK_BUDGET) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.w * this.h);
    const d = this.allDirty();
    const st = this.propagate(grid, d.r, d.c);
    if (st === 1) return { grid, solved: true };
    if (st === -1) return { grid, solved: false };
    // Root cell probing, a few passes until it stops moving.
    for (let pass = 0; pass < 4; pass++) {
      const pr = this.cellProbe(grid, 3000);
      if (pr === 1) return { grid, solved: true };
      if (pr === -1 || pr === 0) break;
    }
    const r = this.dfs(grid, 0);
    if (r !== null) return { grid: r, solved: true };
    // Fallback: best-effort partial grid, unknowns written empty. Valid
    // format, zero points, keeps the entry passing the format gate.
    const d2 = this.allDirty();
    this.propagate(grid, d2.r, d2.c);
    return { grid, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FIL ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const { grid } = solver.solve();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
