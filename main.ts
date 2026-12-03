// Nonogram solver: exact per-line DP (forward/backward counts) + propagation to a
// fixed point + root cell probing + work-budgeted DFS branching.
// Node builtins only. Fully deterministic: no clock, no randomness; every budget is
// counted in DP calls, never in wall time, so two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const WORK_PER_PUZZLE = 120000;
const COUNT_CAP = 1e15;
const PROBE_ROUNDS = 4;
const PROBE_CELLS_PER_ROUND = 3000;
const BRANCH_ENUM_LIMIT = 32;
const BRANCH_CANDIDATES = 6;

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

function parsePuzzle(text: string): { w: number; h: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const parts = lines[0]!.split(/\s+/).map(Number);
  const w = parts[0]!;
  const h = parts[1]!;
  const clue = (l: string): number[] => (l === '0' ? [] : l.split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  work = 0;
  nodes = 0;
  maxK: number;
  stride: number;
  fwd: Float64Array;
  fa: Float64Array;
  bwd: Float64Array;
  lineCells: Int8Array;
  lineForced: Int8Array;
  lineProb: Float64Array;
  preEmpty: Int32Array;
  colBuf: Int8Array;
  fillAdd: Int32Array;
  probAdd: Float64Array;
  dirtyRow: Uint8Array;
  dirtyCol: Uint8Array;
  changedIdx: Int32Array;

  constructor(w: number, h: number, rows: number[][], cols: number[][]) {
    this.w = w;
    this.h = h;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(w * h);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    const maxL = Math.max(w, h);
    this.stride = maxK + 1;
    const cells = (maxL + 1) * (maxK + 1);
    this.fwd = new Float64Array(cells);
    this.fa = new Float64Array(cells);
    this.bwd = new Float64Array(cells);
    this.lineCells = new Int8Array(maxL);
    this.lineForced = new Int8Array(maxL);
    this.lineProb = new Float64Array(maxL);
    this.preEmpty = new Int32Array(maxL + 1);
    this.colBuf = new Int8Array(Math.max(w, h));
    this.fillAdd = new Int32Array(maxL + 1);
    this.probAdd = new Float64Array(maxL + 1);
    this.dirtyRow = new Uint8Array(h);
    this.dirtyCol = new Uint8Array(w);
    this.changedIdx = new Int32Array(maxL);
  }

  get(x: number, y: number): number {
    return this.grid[y * this.w + x]!;
  }

  set(x: number, y: number, v: number): void {
    this.grid[y * this.w + x] = v;
  }

  // Analyse one line: cells[0..n) hold UNKNOWN/FILLED/EMPTY.
  // Returns the number of placements consistent with the known cells (0 = contradiction).
  // Fills lineForced with per-cell forced values and, when wantProb, lineProb with
  // the fraction of placements that fill each cell.
  // Tables (all freshly zeroed each call, never reused across calls):
  //   fwd[i][j]: ways to place the first j blocks inside the first i cells.
  //   fa[i][j]:  ways to place the first j blocks inside the first i cells with
  //              cell i-1 empty (a clean boundary, i.e. a separator before block j).
  //   bwd[i][j]: ways to place blocks j.. inside cells i.. with cell i empty.
  analyze(clue: number[], cells: Int8Array, n: number, wantProb: boolean): number {
    this.work++;
    const k = clue.length;
    const S = this.stride;
    const fwd = this.fwd;
    const fa = this.fa;
    const bwd = this.bwd;
    // Zero only the (n+1) x (k+1) region this call actually uses.
    fwd.fill(0, 0, (n + 1) * S);
    fa.fill(0, 0, (n + 1) * S);
    bwd.fill(0, 0, (n + 1) * S);
    const cap = COUNT_CAP;
    // Prefix sums of known-empty cells, so "block fits" is an O(1) test.
    const pre = this.preEmpty;
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (cells[i] === EMPTY ? 1 : 0);

    fwd[0] = 1;
    fa[0] = 1;
    bwd[n * S + k] = 1;
    for (let i = 1; i <= n; i++) {
      const e = cells[i - 1] !== FILLED ? 1 : 0;
      fwd[i * S] = e ? fwd[(i - 1) * S]! : 0;
      fa[i * S] = fwd[i * S]!;
    }
    for (let i = n - 1; i >= 0; i--) {
      bwd[i * S + k] = cells[i] !== FILLED ? bwd[(i + 1) * S + k]! : 0;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= n; i++) {
        let f = 0;
        let a = 0;
        if (cells[i - 1] !== FILLED) {
          f += fwd[(i - 1) * S + j]!;
          a += fa[(i - 1) * S + j]!;
        }
        if (i >= len) {
          const s = i - len;
          if (pre[i]! - pre[s]! === 0) {
            if (s === 0) {
              if (j - 1 === 0) f += 1;
            } else if (cells[s - 1] !== FILLED) {
              f += fwd[(s - 1) * S + (j - 1)]!;
            }
          }
          // Block j-1 ends at i-2, cell i-1 stays empty (the fa boundary):
          // the boundary cell itself must be emptyable, not just the block.
          if (i - 1 >= len && cells[i - 1] !== FILLED) {
            const s2 = i - 1 - len;
            if (pre[i - 1]! - pre[s2]! === 0) a += fa[s2 * S + (j - 1)]!;
          }
        }
        fwd[i * S + j] = f > cap ? cap : f;
        fa[i * S + j] = a > cap ? cap : a;
      }
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let j = k - 1; j >= 0; j--) {
        let t = 0;
        if (cells[i] !== FILLED) t += bwd[(i + 1) * S + j]!;
        const len = clue[j]!;
        const e = i + 1 + len;
        // Block j starts at i+1; cell i is its separator and must be emptyable.
        if (cells[i] !== FILLED && e <= n && pre[e]! - pre[i + 1]! === 0) t += bwd[e * S + (j + 1)]!;
        bwd[i * S + j] = t > cap ? cap : t;
      }
    }
    const total = fwd[n * S + k]!;
    if (total === 0) return 0;
    const forced = this.lineForced;
    const prob = this.lineProb;
    // Range-add every block placement once: a placement of block j at
    // [s, s+len) adds its ways to every cell it covers, instead of
    // re-scanning all starts for every cell.
    const fillAdd = this.fillAdd;
    const probAdd = this.probAdd;
    fillAdd.fill(0, 0, n + 1);
    probAdd.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= n; s++) {
        if (pre[s + len]! - pre[s]! !== 0) continue;
        const ways = fa[s * S + j]! * bwd[(s + len) * S + (j + 1)]!;
        if (ways > 0) {
          fillAdd[s] = fillAdd[s]! + 1;
          fillAdd[s + len] = fillAdd[s + len]! - 1;
          if (wantProb) {
            probAdd[s] = probAdd[s]! + ways;
            probAdd[s + len] = probAdd[s + len]! - ways;
          }
        }
      }
    }
    let fillRun = 0;
    let probRun = 0;
    for (let i = 0; i < n; i++) {
      fillRun += fillAdd[i]!;
      probRun += probAdd[i]!;
      let emptyOk = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[i * S + j]! > 0 && bwd[i * S + j]! > 0) {
          emptyOk = true;
          break;
        }
      }
      const fillOk = fillRun > 0;
      if (!emptyOk && !fillOk) return 0;
      forced[i] = fillOk && !emptyOk ? FILLED : !fillOk && emptyOk ? EMPTY : UNKNOWN;
      prob[i] = wantProb ? probRun / total : 0;
    }
    return total;
  }

  // Gather a row (isRow) or column into lineCells, analyse it, and, when apply,
  // write any forced values back into the grid. Returns false on contradiction.
  // Changed line positions land in changedIdx[0..changedCount).
  solveLineIntoGrid(isRow: boolean, idx: number, wantProb: boolean, apply: boolean): { ok: boolean; changedCount: number; total: number } {
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    const n = isRow ? this.w : this.h;
    const cells = this.lineCells;
    if (isRow) {
      for (let x = 0; x < n; x++) cells[x] = this.get(x, idx);
    } else {
      for (let y = 0; y < n; y++) cells[y] = this.get(idx, y);
    }
    const total = this.analyze(clue, cells, n, wantProb);
    if (total === 0) return { ok: false, changedCount: 0, total: 0 };
    let changedCount = 0;
    if (apply) {
      for (let i = 0; i < n; i++) {
        const v = this.lineForced[i]!;
        if (v !== UNKNOWN && cells[i] === UNKNOWN) {
          if (isRow) this.set(i, idx, v);
          else this.set(idx, i, v);
          this.changedIdx[changedCount++] = i;
        }
      }
    }
    return { ok: true, changedCount, total };
  }

  unknowns(): number {
    let u = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) u++;
    return u;
  }

  // Propagate dirty lines to a fixed point. seedRows/seedCols name the lines that
  // changed since the last fixed point (null = every line, only for the first
  // call on a fresh grid). A line that changes cells dirties only the
  // perpendicular lines through those cells, so a one-cell trial re-solves a
  // handful of lines instead of the whole grid.
  propagate(seedRows: number[] | null, seedCols: number[] | null): Status {
    const dirtyRow = this.dirtyRow;
    const dirtyCol = this.dirtyCol;
    dirtyRow.fill(0);
    dirtyCol.fill(0);
    if (seedRows === null) dirtyRow.fill(1);
    else for (const y of seedRows) dirtyRow[y] = 1;
    if (seedCols === null) dirtyCol.fill(1);
    else for (const x of seedCols) dirtyCol[x] = 1;
    for (;;) {
      let changedAny = false;
      for (let y = 0; y < this.h; y++) {
        if (!dirtyRow[y]) continue;
        dirtyRow[y] = 0;
        if (this.work >= WORK_PER_PUZZLE) return 'budget';
        const r = this.solveLineIntoGrid(true, y, false, true);
        if (!r.ok) return 'contradiction';
        if (r.changedCount > 0) {
          changedAny = true;
          for (let c = 0; c < r.changedCount; c++) dirtyCol[this.changedIdx[c]!] = 1;
        }
      }
      for (let x = 0; x < this.w; x++) {
        if (!dirtyCol[x]) continue;
        dirtyCol[x] = 0;
        if (this.work >= WORK_PER_PUZZLE) return 'budget';
        const r = this.solveLineIntoGrid(false, x, false, true);
        if (!r.ok) return 'contradiction';
        if (r.changedCount > 0) {
          changedAny = true;
          for (let c = 0; c < r.changedCount; c++) dirtyRow[this.changedIdx[c]!] = 1;
        }
      }
      if (!changedAny) break;
    }
    return this.unknowns() === 0 ? 'solved' : 'stuck';
  }

  // Propagate a detached grid copy; returns its status. this.grid is untouched.
  propagateCopy(g: Int8Array, seedRows: number[], seedCols: number[]): Status {
    const saved = this.grid;
    this.grid = g;
    const st = this.propagate(seedRows, seedCols);
    this.grid = saved;
    return st;
  }

  // Root cell probing: try each unknown cell both ways with seed propagation.
  // A contradiction fixes the other value; agreement between both trials fixes
  // every cell the two trials share.
  probe(): Status {
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      if (this.work >= WORK_PER_PUZZLE) return 'budget';
      const rowUnknown = new Int32Array(this.h);
      for (let y = 0; y < this.h; y++) {
        let u = 0;
        for (let x = 0; x < this.w; x++) if (this.get(x, y) === UNKNOWN) u++;
        rowUnknown[y] = u;
      }
      const order: number[] = [];
      for (let y = 0; y < this.h; y++) if (rowUnknown[y]! > 0) order.push(y);
      order.sort((a, b) => rowUnknown[a]! - rowUnknown[b]!);
      let fixed = 0;
      let tried = 0;
      outer: for (const y of order) {
        for (let x = 0; x < this.w; x++) {
          if (this.get(x, y) !== UNKNOWN) continue;
          if (tried >= PROBE_CELLS_PER_ROUND) break outer;
          if (this.work >= WORK_PER_PUZZLE) return 'budget';
          tried++;
          const idx = y * this.w + x;
          const trialA = this.grid.slice();
          trialA[idx] = FILLED;
          const stA = this.propagateCopy(trialA, [y], [x]);
          if (stA === 'solved') {
            this.grid = trialA;
            return 'solved';
          }
          if (stA === 'contradiction') {
            this.set(x, y, EMPTY);
            const st = this.propagate([y], [x]);
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
            if (st === 'budget') return 'budget';
            fixed++;
            continue;
          }
          if (stA === 'budget') return 'budget';
          const trialB = this.grid.slice();
          trialB[idx] = EMPTY;
          const stB = this.propagateCopy(trialB, [y], [x]);
          if (stB === 'solved') {
            this.grid = trialB;
            return 'solved';
          }
          if (stB === 'contradiction') {
            this.set(x, y, FILLED);
            const st = this.propagate([y], [x]);
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
            if (st === 'budget') return 'budget';
            fixed++;
            continue;
          }
          if (stB === 'budget') return 'budget';
          // Both survive: fix every cell the two trials agree on.
          const touchedRows: number[] = [];
          const touchedCols: number[] = [];
          const seenRow = new Uint8Array(this.h);
          const seenCol = new Uint8Array(this.w);
          for (let i = 0; i < this.grid.length; i++) {
            if (this.grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
              this.grid[i] = trialA[i]!;
              fixed++;
              const cy = Math.floor(i / this.w);
              const cx = i % this.w;
              if (!seenRow[cy]) { seenRow[cy] = 1; touchedRows.push(cy); }
              if (!seenCol[cx]) { seenCol[cx] = 1; touchedCols.push(cx); }
            }
          }
          if (touchedRows.length > 0 || touchedCols.length > 0) {
            const st = this.propagate(touchedRows, touchedCols);
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
            if (st === 'budget') return 'budget';
          }
        }
      }
      if (fixed === 0) break;
    }
    return this.unknowns() === 0 ? 'solved' : 'stuck';
  }

  // Enumerate every placement of one line consistent with its known cells.
  // Each placement is an Int8Array of FILLED/EMPTY over the line.
  enumeratePlacements(clue: number[], cells: Int8Array, n: number, out: Int8Array[]): void {
    const k = clue.length;
    const cur = new Int8Array(n).fill(EMPTY);
    const rec = (bi: number, pos: number): void => {
      if (out.length > BRANCH_ENUM_LIMIT) return;
      if (bi === k) {
        // pos is the separator cell after the last block: it must be emptyable too.
        for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
        out.push(cur.slice());
        return;
      }
      const len = clue[bi]!;
      let rest = 0;
      for (let j = bi + 1; j < k; j++) rest += clue[j]! + 1;
      const lastStart = n - len - rest;
      // pos is the first cell after the previous block, i.e. the mandatory
      // separator cell: the next block starts at pos+1 or later, and the gap
      // check below covers the separator itself.
      for (let s = bi > 0 ? pos + 1 : pos; s <= lastStart; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (cells[i] === FILLED) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + len; i++) if (cells[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(bi + 1, s + len);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (cells[s] === FILLED) break;
      }
    };
    rec(0, 0);
  }

  // Pick the branching line: among the BRANCH_CANDIDATES lines with the fewest
  // unknowns, the one with the fewest placements.
  pickBranchLine(): { isRow: boolean; idx: number; total: number } | null {
    const cands: { isRow: boolean; idx: number; u: number }[] = [];
    for (let y = 0; y < this.h; y++) {
      let u = 0;
      for (let x = 0; x < this.w; x++) if (this.get(x, y) === UNKNOWN) u++;
      if (u > 0) cands.push({ isRow: true, idx: y, u });
    }
    for (let x = 0; x < this.w; x++) {
      let u = 0;
      for (let y = 0; y < this.h; y++) if (this.get(x, y) === UNKNOWN) u++;
      if (u > 0) cands.push({ isRow: false, idx: x, u });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.u - b.u);
    const short = cands.slice(0, BRANCH_CANDIDATES);
    let best: { isRow: boolean; idx: number; total: number } | null = null;
    for (const c of short) {
      if (this.work >= WORK_PER_PUZZLE) return null;
      const r = this.solveLineIntoGrid(c.isRow, c.idx, false, false);
      if (!r.ok) return null;
      if (best === null || r.total < best.total) best = { isRow: c.isRow, idx: c.idx, total: r.total };
    }
    return best;
  }

  dfs(seedRows: number[], seedCols: number[]): boolean {
    this.nodes++;
    if (this.work >= WORK_PER_PUZZLE) return false;
    const st = this.propagate(seedRows, seedCols);
    if (st === 'solved') return true;
    if (st !== 'stuck') return false;
    const pick = this.pickBranchLine();
    if (pick === null) return false;
    const clue = pick.isRow ? this.rows[pick.idx]! : this.cols[pick.idx]!;
    const n = pick.isRow ? this.w : this.h;
    const cells = this.colBuf;
    if (pick.isRow) {
      for (let x = 0; x < n; x++) cells[x] = this.get(x, pick.idx);
    } else {
      for (let y = 0; y < n; y++) cells[y] = this.get(pick.idx, y);
    }
    if (pick.total <= BRANCH_ENUM_LIMIT) {
      const placements: Int8Array[] = [];
      this.enumeratePlacements(clue, cells, n, placements);
      // Copy the line's cells: the recursive dfs below reuses colBuf.
      const before = cells.slice(0, n);
      for (const p of placements) {
        if (this.work >= WORK_PER_PUZZLE) return false;
        const g = this.grid.slice();
        const changedCols: number[] = [];
        const changedRows: number[] = [];
        for (let i = 0; i < n; i++) {
          const old = before[i]!;
          if (p[i] === old) continue;
          if (pick.isRow) {
            g[pick.idx * this.w + i] = p[i]!;
            changedCols.push(i);
          } else {
            g[i * this.w + pick.idx] = p[i]!;
            changedRows.push(i);
          }
        }
        const saved = this.grid;
        this.grid = g;
        const won = this.dfs(changedRows, changedCols);
        if (won) return true;
        this.grid = saved;
      }
      return false;
    }
    // Too many placements: branch on the single most decided unknown cell.
    const r = this.solveLineIntoGrid(pick.isRow, pick.idx, true, false);
    if (!r.ok) return false;
    let bx = -1;
    let by = -1;
    let bestScore = -1;
    let bestProb = 0.5;
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const p = this.lineProb[i]!;
      const score = Math.abs(p - 0.5);
      if (score > bestScore) {
        bestScore = score;
        bestProb = p;
        if (pick.isRow) { bx = i; by = pick.idx; } else { bx = pick.idx; by = i; }
      }
    }
    if (bx < 0) return false;
    const first = bestProb >= 0.5 ? FILLED : EMPTY;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      if (this.work >= WORK_PER_PUZZLE) return false;
      const g = this.grid.slice();
      g[by * this.w + bx] = v;
      const saved = this.grid;
      this.grid = g;
      const won = this.dfs([by], [bx]);
      if (won) return true;
      this.grid = saved;
    }
    return false;
  }

  solve(): { solved: boolean; nodes: number; work: number } {
    let st = this.propagate(null, null);
    if (st === 'solved') return { solved: true, nodes: this.nodes, work: this.work };
    if (st === 'stuck') st = this.probe();
    if (st === 'solved') return { solved: true, nodes: this.nodes, work: this.work };
    if (st === 'stuck') {
      const won = this.dfs([], []);
      return { solved: won, nodes: this.nodes, work: this.work };
    }
    return { solved: false, nodes: this.nodes, work: this.work };
  }

  render(): string {
    const out: string[] = [];
    for (let y = 0; y < this.h; y++) {
      let row = '';
      for (let x = 0; x < this.w; x++) row += this.get(x, y) === FILLED ? '#' : '.';
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const solver = new Solver(p.w, p.h, p.rows, p.cols);
  solver.solve();
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), solver.render());
}
