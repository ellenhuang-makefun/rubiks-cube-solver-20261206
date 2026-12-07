// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver, 6 December 2026" bounty.
// A from-scratch two-phase solver (Kociemba's algorithm, implemented here from the published
// description of the method): phase 1 drives the cube into the subgroup <U, D, R2, L2, F2, B2>
// using combined orientation/slice pruning tables plus a twist/flip table, phase 2 finishes
// inside that subgroup with combined permutation pruning tables. The search is
// iterative-deepening over the phase-1 depth and is budgeted purely by node count, so two runs
// write identical bytes. No wall clock is read. Cubes the first axis leaves long are retried
// on the other two axes (with a cap of one less than the best length so far) and on the
// inverse cube, and the shortest solution found is kept. The inverse attempt is earned
// by the main axis's length alone: even when an extra axis has already improved the
// cube below the retry length, the inverse search still runs, since its tree differs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ budgets
// Node budget per cube for the main axis, and for each extra axis tried after it.
// The search is budgeted purely by node count, so two runs write identical bytes.
const AXIS0_NODES = 20_000_000;
const EXTRA_AXIS_NODES = 10_000_000;
// A cube whose main-axis solution is this long or longer (or missing) is worth retrying
// on the other two axes: the best two-phase length varies by axis, sometimes by 2-3 moves.
const RETRY_AT_LEN = 19;
// Budget for one inverse attempt (below), and the shortest main-axis length that earns one.
const INV_AXIS_NODES = 10_000_000;
const INV_MIN_LEN = 19;
// Longest solution the main search accepts. A cube it cannot solve in this length falls back
// to a first-solution search with a longer cap.
const MAX_LEN = 22;
const FALLBACK_LEN = 24;
const FALLBACK_NODES = 5_000_000;

// ------------------------------------------------------------------ the cube
// Corner positions URF UFL ULB UBR DFR DLF DBL DRB; edge positions UR UF UL UB DR DF DL DB
// FR FL BL BR. A cube is {cp, co, ep, eo}; multiplication A*B applies B first, then A.
const FACES = 'URFDLB';
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];
const ID_CP = [0, 1, 2, 3, 4, 5, 6, 7];
const ID_EP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const Z8 = [0, 0, 0, 0, 0, 0, 0, 0];
const Z12 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

function identity() { return { cp: ID_CP.slice(), co: Z8.slice(), ep: ID_EP.slice(), eo: Z12.slice() }; }
function mul(A, B) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const f = B.cp[i]; cp[i] = A.cp[f]; co[i] = (A.co[f] + B.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const f = B.ep[i]; ep[i] = A.ep[f]; eo[i] = (A.eo[f] + B.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
function invert(C) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[C.cp[i]] = i; co[C.cp[i]] = (3 - C.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[C.ep[i]] = i; eo[C.ep[i]] = C.eo[i]; }
  return { cp, co, ep, eo };
}
// A move number is face*3 + power (0 quarter, 1 half, 2 counter-quarter). Applies it in place.
const _tcp = new Array(8), _tco = new Array(8), _tep = new Array(12), _teo = new Array(12);
function applyMove(C, m) {
  const face = BASIC[(m / 3) | 0];
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let i = 0; i < 8; i++) { _tcp[i] = C.cp[i]; _tco[i] = C.co[i]; }
    for (let i = 0; i < 12; i++) { _tep[i] = C.ep[i]; _teo[i] = C.eo[i]; }
    for (let i = 0; i < 8; i++) { const f = face.cp[i]; C.cp[i] = _tcp[f]; const v = _tco[f] + face.co[i]; C.co[i] = v >= 3 ? v - 3 : v; }
    for (let i = 0; i < 12; i++) { const f = face.ep[i]; C.ep[i] = _tep[f]; C.eo[i] = _teo[f] ^ face.eo[i]; }
  }
  return C;
}
function isSolved(C) {
  for (let i = 0; i < 8; i++) if (C.cp[i] !== i || C.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (C.ep[i] !== i || C.eo[i] !== 0) return false;
  return true;
}

// ------------------------------------------------------------------ facelets
// The facelet string is Kociemba's: 54 letters, faces U, R, F, D, L, B, nine facelets each,
// read row by row as the face is seen from outside with U up for R, F, L and B, F at the
// bottom of U's picture and F at the top of D's. Each letter names the face whose centre
// colour the facelet has.
const fidx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)], [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)], [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)], [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)], [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET = [
  [fidx('U', 6), fidx('R', 2)], [fidx('U', 8), fidx('F', 2)], [fidx('U', 4), fidx('L', 2)], [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)], [fidx('D', 2), fidx('F', 8)], [fidx('D', 4), fidx('L', 8)], [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)], [fidx('F', 4), fidx('L', 6)], [fidx('B', 6), fidx('L', 4)], [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const C = identity();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); C.cp[i] = j; C.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); C.ep[i] = j; C.eo[i] = o;
  }
  if (toFacelets(C) !== s) return null;
  return C;
}
function toFacelets(C) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + C.co[i]) % 3]] = CORNER_COLOR[C.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + C.eo[i]) % 2]] = EDGE_COLOR[C.ep[i]][n];
  return out.join('');
}
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ------------------------------------------------------------------ coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function Cnk(n, k) {
  if (n < k || k < 0) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) s = (s * (n - i)) / (i + 1);
  return s;
}
// Corner orientation as a base-3 number over the first seven corners (2187 states).
function getTwist(C) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + C.co[i]; return t; }
function setTwist(C, t) {
  let s = 0;
  for (let i = 6; i >= 0; i--) { C.co[i] = t % 3; s += C.co[i]; t = (t / 3) | 0; }
  C.co[7] = (3 - (s % 3)) % 3;
}
// Edge orientation as a binary number over the first eleven edges (2048 states).
function getFlip(C) { let t = 0; for (let i = 0; i < 11; i++) t = t * 2 + C.eo[i]; return t; }
function setFlip(C, t) {
  let s = 0;
  for (let i = 10; i >= 0; i--) { C.eo[i] = t % 2; s += C.eo[i]; t = (t / 2) | 0; }
  C.eo[11] = s % 2;
}
// Slice: colex rank of the positions holding the eight non-slice edges (495 states).
// The solved cube has them at positions 0..7, so its rank is 0.
function getSlice(C) {
  const q = [];
  for (let i = 0; i < 12; i++) if (C.ep[i] < 8) q.push(i);
  let r = 0;
  for (let j = 0; j < 8; j++) r += Cnk(q[j], j + 1);
  return r;
}
function setSlice(C, rank) {
  const q = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 8; k >= 1; k--) {
    let n = 11;
    while (Cnk(n, k) > rank) n--;
    q[k - 1] = n; rank -= Cnk(n, k);
  }
  let j = 0, s = 0;
  for (let i = 0; i < 12; i++) {
    if (j < 8 && q[j] === i) { C.ep[i] = j; j++; }
    else { C.ep[i] = 8 + s; s++; }
  }
}
// Corner permutation as a Lehmer code (40320 states).
function getCPerm(C) {
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (C.cp[j] < C.cp[i]) c++;
    idx += c * FACT[7 - i];
  }
  return idx;
}
function setCPerm(C, idx) {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const q = (idx / f) | 0;
    C.cp[i] = avail.splice(q, 1)[0];
    idx -= q * f;
  }
}
// Edge permutation of the eight non-slice edges, in position order (40320 states).
function getEPerm(C) {
  const vals = [];
  for (let i = 0; i < 12; i++) if (C.ep[i] < 8) vals.push(C.ep[i]);
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (vals[j] < vals[i]) c++;
    idx += c * FACT[7 - i];
  }
  return idx;
}
function setEPerm(C, idx) {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  const perm = [];
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const q = (idx / f) | 0;
    perm.push(avail.splice(q, 1)[0]);
    idx -= q * f;
  }
  let j = 0;
  for (let i = 0; i < 12; i++) {
    if (C.ep[i] >= 8) continue;
    C.ep[i] = perm[j++];
  }
}
// Permutation of the four slice edges among the slice positions, as a Lehmer code (24 states).
function getSlicePerm(C) {
  const vals = [];
  for (let i = 0; i < 12; i++) if (C.ep[i] >= 8) vals.push(C.ep[i] - 8);
  let idx = 0;
  for (let i = 0; i < 4; i++) {
    let c = 0;
    for (let j = i + 1; j < 4; j++) if (vals[j] < vals[i]) c++;
    idx += c * FACT[3 - i];
  }
  return idx;
}
function setSlicePerm(C, idx) {
  const avail = [0, 1, 2, 3];
  const perm = [];
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    const q = (idx / f) | 0;
    perm.push(avail.splice(q, 1)[0]);
    idx -= q * f;
  }
  let j = 0;
  for (let i = 0; i < 12; i++) if (C.ep[i] >= 8) C.ep[i] = 8 + perm[j++];
}

// ------------------------------------------------------------------ tables
// Phase 2's moves: U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2IDX = new Int8Array(18).fill(-1);
for (let k = 0; k < 10; k++) P2IDX[P2MOVES[k]] = k;

function buildMoveTables() {
  const twistMove = new Uint16Array(2187 * 18);
  const flipMove = new Uint16Array(2048 * 18);
  const sliceMove = new Uint16Array(495 * 18);
  let C = identity();
  for (let t = 0; t < 2187; t++) {
    setTwist(C, t);
    for (let m = 0; m < 18; m++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, m);
      twistMove[t * 18 + m] = getTwist(D);
    }
  }
  C = identity();
  for (let t = 0; t < 2048; t++) {
    setFlip(C, t);
    for (let m = 0; m < 18; m++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, m);
      flipMove[t * 18 + m] = getFlip(D);
    }
  }
  C = identity();
  for (let t = 0; t < 495; t++) {
    setSlice(C, t);
    for (let m = 0; m < 18; m++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, m);
      sliceMove[t * 18 + m] = getSlice(D);
    }
  }
  const cPermMove = new Uint16Array(40320 * 10);
  const ePermMove = new Uint16Array(40320 * 10);
  const slicePermMove = new Uint8Array(24 * 10);
  C = identity();
  for (let t = 0; t < 40320; t++) {
    setCPerm(C, t);
    for (let k = 0; k < 10; k++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, P2MOVES[k]);
      cPermMove[t * 10 + k] = getCPerm(D);
    }
  }
  C = identity();
  for (let t = 0; t < 40320; t++) {
    setEPerm(C, t);
    for (let k = 0; k < 10; k++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, P2MOVES[k]);
      ePermMove[t * 10 + k] = getEPerm(D);
    }
  }
  C = identity();
  for (let t = 0; t < 24; t++) {
    setSlicePerm(C, t);
    for (let k = 0; k < 10; k++) {
      const D = { cp: C.cp.slice(), co: C.co.slice(), ep: C.ep.slice(), eo: C.eo.slice() };
      applyMove(D, P2MOVES[k]);
      slicePermMove[t * 10 + k] = getSlicePerm(D);
    }
  }
  return { twistMove, flipMove, sliceMove, cPermMove, ePermMove, slicePermMove };
}

// Breadth-first distances over a pair of coordinates: state = a * Nb + b.
function bfsPair(Na, Nb, nMoves, moveA, moveB) {
  const N = Na * Nb;
  const prun = new Int8Array(N).fill(-1);
  prun[0] = 0;
  const q = new Int32Array(N);
  let head = 0, tail = 0;
  q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = prun[s] + 1;
    const a = (s / Nb) | 0, b = s % Nb;
    const ba = a * nMoves, bb = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[ba + m] * Nb + moveB[bb + m];
      if (prun[ns] < 0) { prun[ns] = d; q[tail++] = ns; }
    }
  }
  return prun;
}

function buildPruning(T) {
  // Phase 1: state = coordinate * 495 + slice. The third table pairs the two
  // orientations against each other (min2phase's TwistFlip idea): its average
  // distance is higher than either pair above, so the max of the three prunes
  // the phase-1 tree harder. It costs one more BFS at startup (~1s).
  const sliceTwist = bfsPair(2187, 495, 18, T.twistMove, T.sliceMove);
  const sliceFlip = bfsPair(2048, 495, 18, T.flipMove, T.sliceMove);
  const twistFlip = bfsPair(2187, 2048, 18, T.twistMove, T.flipMove);
  // Phase 2: state = permutation * 24 + slice permutation.
  const cPermSlice = bfsPair(40320, 24, 10, T.cPermMove, T.slicePermMove);
  const ePermSlice = bfsPair(40320, 24, 10, T.ePermMove, T.slicePermMove);
  return { sliceTwist, sliceFlip, twistFlip, cPermSlice, ePermSlice };
}

// ------------------------------------------------------------------ the search
// Moves allowed after a move of face `last` (0..5, 6 = none): no face twice running,
// opposite faces only in the order U D, R L, F B.
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last < 7; last++) {
  const a = [], b = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) a.push(face * 3 + p);
    }
  }
  for (const m of P2MOVES) {
    const f = (m / 3) | 0;
    if (last === 6 || (f !== last && f !== last - 3)) b.push(m);
  }
  NEXT1.push(Int8Array.from(a));
  NEXT2.push(Int8Array.from(b));
}
const FACE_OF = Int8Array.from({ length: 18 }, (_, m) => (m / 3) | 0);
const IN_P2 = new Uint8Array(18);
for (const m of P2MOVES) IN_P2[m] = 1;

// Two-phase search for the shortest solution of C0 it can find within nodeBudget.
// Iterates the phase-1 depth d1 from 0 upward; at each subgroup state reached it runs an
// iterative-deepening phase-2 search for the shortest completion. Returns the best solution
// found (or null) and the nodes spent. Deterministic: the budget is a node count, never time.
function solveCube(C0, T, P, maxLen, nodeBudget, first) {
  const flip0 = getFlip(C0);
  const twist0 = getTwist(C0);
  const slice0 = getSlice(C0);
  const path = new Int8Array(64);
  let best = null;
  let bestLen = maxLen + 1;
  let spent = 0;
  let stop = false;

  const SF = P.sliceFlip, ST = P.sliceTwist, TF = P.twistFlip;
  const CPS = P.cPermSlice, EPS = P.ePermSlice;
  const FM = T.flipMove, TM = T.twistMove, SM = T.sliceMove;
  const CPM = T.cPermMove, EPM = T.ePermMove, SPM = T.slicePermMove;

  function phase2(depth, togo, cPerm, ePerm, slicePerm, last) {
    if (++spent > nodeBudget) { stop = true; return false; }
    const _a = CPS[cPerm * 24 + slicePerm], _b = EPS[ePerm * 24 + slicePerm];
    const _d = _a > _b ? _a : _b;
    if (togo === 0) return _d === 0;
    if (_d > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      const ki = P2IDX[m];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, CPM[cPerm * 10 + ki], EPM[ePerm * 10 + ki], SPM[slicePerm * 10 + ki], FACE_OF[m])) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1) {
    // Replay the phase-1 path on a copy to read the phase-2 coordinates at the subgroup state.
    const C = { cp: C0.cp.slice(), co: C0.co.slice(), ep: C0.ep.slice(), eo: C0.eo.slice() };
    for (let i = 0; i < d1; i++) applyMove(C, path[i]);
    const cPerm = getCPerm(C);
    const ePerm = getEPerm(C);
    const slicePerm = getSlicePerm(C);
    const last = d1 === 0 ? 6 : FACE_OF[path[d1 - 1]];
    const _da = CPS[cPerm * 24 + slicePerm], _db = EPS[ePerm * 24 + slicePerm];
    const d2min = _da > _db ? _da : _db;
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, cPerm, ePerm, slicePerm, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (first) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, slice, last) {
    if (++spent > nodeBudget) { stop = true; return; }
    const _a = SF[flip * 495 + slice], _b = ST[twist * 495 + slice], _c = TF[twist * 2048 + flip];
    let _d = _a > _b ? _a : _b; if (_c > _d) _d = _c;
    if (togo === 0) {
      if (_d === 0 && (depth === 0 || !IN_P2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (_d > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, FM[flip * 18 + m], TM[twist * 18 + m], SM[slice * 18 + m], FACE_OF[m]);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return { moves: best, nodes: spent };
}

// ------------------------------------------------------------------ other axes
// A two-phase solution's length depends on which pair of opposite faces plays the U/D
// role. These two whole-cube rotations (derived from the cube's 3D geometry and verified:
// each to the fourth power is the identity, and each conjugates face turns to face turns)
// re-aim the solver at the F/B axis and the R/L axis. Conjugating the cube by R and the
// solution's moves back by R's face map gives a solution of the original cube.
const ROTX = { cp: [4, 5, 1, 0, 7, 6, 2, 3], co: [2, 1, 2, 1, 1, 2, 1, 2], ep: [8, 5, 9, 1, 11, 7, 10, 3, 4, 6, 2, 0], eo: [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0] };
const ROTZ = { cp: [1, 5, 6, 2, 0, 4, 7, 3], co: [1, 2, 1, 2, 2, 1, 2, 1], ep: [2, 9, 6, 10, 0, 8, 4, 11, 1, 5, 7, 3], eo: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] };
const PHIX = [2, 1, 3, 5, 4, 0]; // rotX move map: U->F R->R F->D D->B L->L B->U
const PHIZ = [4, 0, 2, 1, 3, 5]; // rotZ move map: U->L R->U F->F D->R L->D B->B
function conjugate(C, R) {
  const Ri = invert(R);
  return mul(mul(Ri, C), R);
}
function invertMoves(moves) {
  // Invert a move sequence: reverse the order, each move replaced by its inverse
  // (quarter <-> counter-quarter, half stays half).
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1);
  }
  return out;
}
function mapMoves(moves, phi) {
  return moves.map((m) => phi[(m / 3) | 0] * 3 + (m % 3));
}

// ------------------------------------------------------------------ driver
const T = buildMoveTables();
const P = buildPruning(T);
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (const id of ids) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  let moves = null;
  if (cube !== null) {
    const r0 = solveCube(cube, T, P, MAX_LEN, AXIS0_NODES, false);
    moves = r0.moves;
    const axis0Len = moves ? moves.length : MAX_LEN + 1;
    if (!moves || moves.length >= RETRY_AT_LEN) {
      for (const [R, phi] of [[ROTX, PHIX], [ROTZ, PHIZ]]) {
        // Only a strictly shorter solution can help, so cap the search there:
        // the extra axis then spends its budget on the depths that matter.
        const ml = moves ? moves.length - 1 : MAX_LEN;
        const r = solveCube(conjugate(cube, R), T, P, ml, EXTRA_AXIS_NODES, false);
        if (r.moves) {
          const mapped = mapMoves(r.moves, phi);
          if (!moves || mapped.length < moves.length) moves = mapped;
        }
      }
    }
    if (moves && axis0Len >= INV_MIN_LEN) {
      // Inverse attempt (min2phase's idea): the inverse cube's two-phase search
      // explores a different tree, and its solutions invert to solutions of this
      // cube of the same length. Only a strictly shorter one can help.
      const r3 = solveCube(invert(cube), T, P, moves.length - 1, INV_AXIS_NODES, false);
      if (r3.moves) {
        const back = invertMoves(r3.moves);
        if (back.length < moves.length) moves = back;
      }
    }
    if (!moves) {
      const r2 = solveCube(cube, T, P, FALLBACK_LEN, FALLBACK_NODES, true);
      moves = r2.moves;
    }
    if (moves) {
      // Safety net: only write a solution that really solves the cube.
      const check = { cp: cube.cp.slice(), co: cube.co.slice(), ep: cube.ep.slice(), eo: cube.eo.slice() };
      for (const m of moves) applyMove(check, m);
      if (!isSolved(check)) moves = null;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
