import { Dictionary, LIKELY } from './dictionary';
import { ALL_GREEN, colorsToPattern, patternAt, patternToColors } from './pattern';

export interface Row { word: string; colors: number[] }
export interface Scored { word: string; H: number; V: number; pwin: number; tier: number }
export interface Candidate { word: string; q: number; tier: number }
export interface Turn {
  word: string; colors: number[]; tier: number; error?: string;
  skill: number; luck: number; H: number; V: number; Vmax: number; bits: number;
  beforeCount: number; afterCount: number; afterLikely: number; massPct: number; winProb: number;
  top: Scored[]; remaining: Candidate[]; violations: string[]; lostBits: number;
}
export interface Analysis { turns: Turn[]; bot: string[] | null; answer: string | null; startCount: number; ms: number }

const mass = new Float64Array(243);
const xlog = (p: number) => (p > 0 ? -p * Math.log2(p) : 0);

/** Fills `mass` with q-mass per pattern for guess g over the candidate set. */
function partition(d: Dictionary, g: number, S: Int32Array, q: Float64Array) {
  mass.fill(0);
  const go = g * 5;
  for (let i = 0; i < S.length; i++) mass[patternAt(d.codes, go, S[i] * 5)] += q[i];
}
function entropy(): number {
  let h = 0;
  for (let p = 0; p < 243; p++) if (mass[p] > 0) h -= mass[p] * Math.log2(mass[p]);
  return h > 0 ? h : 0;
}
function posterior(d: Dictionary, S: Int32Array): Float64Array {
  let total = 0;
  for (let i = 0; i < S.length; i++) total += d.weights[S[i]];
  const q = new Float64Array(S.length);
  for (let i = 0; i < S.length; i++) q[i] = d.weights[S[i]] / total;
  return q;
}

/**
 * Exact top-k of V(g) = H(g) + P(win|g) over the dictionary. Guesses are visited in order of a rigorous
 * upper bound (entropy subadditivity over per-letter outcomes), so the loop can stop without losing any optimum.
 */
export function searchTop(d: Dictionary, S: Int32Array, k = 3, allow?: (g: number) => boolean): Scored[] {
  const q = posterior(d, S);
  const n = d.words.length, c = d.codes;
  const qOf = new Float64Array(n);
  const at = new Float64Array(5 * 26), atLeast = new Float64Array(26 * 6);
  const cnt = new Uint8Array(26);
  for (let i = 0; i < S.length; i++) {
    const o = S[i] * 5;
    qOf[S[i]] = q[i];
    cnt.fill(0);
    for (let j = 0; j < 5; j++) {
      const ch = c[o + j];
      at[j * 26 + ch] += q[i];
      atLeast[ch * 6 + ++cnt[ch]] += q[i];
    }
  }
  const bound = new Float64Array(n);
  const order: number[] = [];
  for (let g = 0; g < n; g++) {
    if (allow && !allow(g)) continue;
    const o = g * 5;
    let b = 0;
    for (let j = 0; j < 5; j++) {
      const ch = c[o + j];
      let first = true, times = 1;
      for (let m = 0; m < j; m++) if (c[o + m] === ch) first = false;
      if (!first) continue;
      for (let m = j + 1; m < 5; m++) if (c[o + m] === ch) times++;
      const has = atLeast[ch * 6 + 1];
      if (times === 1) {
        const green = at[j * 26 + ch];
        b += xlog(green) + xlog(has - green) + xlog(1 - has);
      } else {
        for (let m = j; m < 5; m++) if (c[o + m] === ch) b += xlog(at[m * 26 + ch]) + xlog(1 - at[m * 26 + ch]);
        let prev = 1;
        for (let t = 1; t <= times; t++) { b += xlog(prev - atLeast[ch * 6 + t]); prev = atLeast[ch * 6 + t]; }
        b += xlog(prev);
      }
    }
    bound[g] = Math.min(b, Math.log2(Math.min(243, S.length))) + qOf[g];
    order.push(g);
  }
  order.sort((a, b) => bound[b] - bound[a]);
  const best: (Scored & { i: number })[] = [];
  for (const g of order) {
    if (best.length === k && bound[g] + 1e-9 < best[k - 1].V) break;
    partition(d, g, S, q);
    const H = entropy(), V = H + qOf[g];
    if (best.length < k || V > best[k - 1].V) {
      best.push({ i: g, word: d.words[g], H, V, pwin: qOf[g], tier: d.tiers[g] });
      best.sort((a, b) => b.V - a.V || b.pwin - a.pwin || a.i - b.i);
      if (best.length > k) best.pop();
    }
  }
  return best.map(({ i: _i, ...s }) => s);
}

/**
 * Words the bot may suggest: Likely words only. Once no Likely word is still possible (a rare answer),
 * the remaining candidates are allowed too, so the bot can finish the game.
 */
function botPool(d: Dictionary, S: Int32Array): (g: number) => boolean {
  const rest = S.some(i => d.tiers[i] === LIKELY) ? null : new Set(S);
  return g => d.tiers[g] === LIKELY || (rest !== null && rest.has(g));
}
export function searchBot(d: Dictionary, S: Int32Array, k = 3, also: (g: number) => boolean = () => true): Scored[] {
  const pool = botPool(d, S);
  const found = searchTop(d, S, k, g => pool(g) && also(g));
  return found.length ? found : searchTop(d, S, k, also);
}

const cache = new Map<string, Scored[]>();
function cachedTop(d: Dictionary, key: string, S: Int32Array): Scored[] {
  const k = `${d.hash}|${key}`;
  let v = cache.get(k);
  if (!v) {
    if (cache.size > 500) cache.clear();
    cache.set(k, (v = searchBot(d, S)));
  }
  return v;
}

function filter(d: Dictionary, S: Int32Array, g: string, p: number): Int32Array {
  const code = Uint8Array.from(g + '.....', ch => ch.charCodeAt(0) - 65);
  const buf = new Uint8Array(10);
  buf.set(code.subarray(0, 5));
  return S.filter(w => { buf.set(d.codes.subarray(w * 5, w * 5 + 5), 5); return patternAt(buf, 0, 5) === p; });
}

/** Hard-mode rules: confirmed greens stay put; letters proven absent are not reused. */
function constraints(prev: Row[]) {
  const green: (string | null)[] = [null, null, null, null, null];
  const present = new Set<string>(), gray = new Set<string>();
  for (const r of prev) r.colors.forEach((col, i) => {
    if (col === 2) green[i] = r.word[i];
    if (col > 0) present.add(r.word[i]); else gray.add(r.word[i]);
  });
  const absent = new Set([...gray].filter(ch => !present.has(ch)));
  return (word: string) => {
    const out: string[] = [];
    green.forEach((ch, i) => { if (ch && word[i] !== ch) out.push(`Moved green ${ch} from position ${i + 1}`); });
    for (const ch of new Set(word)) if (absent.has(ch)) out.push(`Reused gray ${ch}`);
    return out;
  };
}

const clamp = (x: number) => Math.max(0, Math.min(99, x));

export function scoreTurn(d: Dictionary, S: Int32Array, key: string, row: Row, prev: Row[]): { turn: Turn; next: Int32Array } {
  const word = row.word, g = d.index.get(word)!;
  const pat = colorsToPattern(row.colors);
  const turn: Turn = {
    word, colors: row.colors, tier: d.tiers[g], skill: 0, luck: 0, H: 0, V: 0, Vmax: 0, bits: 0,
    beforeCount: S.length, afterCount: 0, afterLikely: 0, massPct: 0, winProb: 0,
    top: [], remaining: [], violations: constraints(prev)(word), lostBits: 0,
  };
  const next = filter(d, S, word, pat);
  const q = posterior(d, S);
  let M = 0;
  const buf = new Set(next);
  for (let i = 0; i < S.length; i++) if (buf.has(S[i])) M += q[i];
  if (next.length === 0 || !(M > 0)) {
    turn.error = `No word in the active dictionary is consistent with ${word} colored this way, given the earlier rows. Check the tile colors, or add the answer to your word list.`;
    return { turn, next };
  }
  const qg = S.indexOf(g) >= 0 ? q[S.indexOf(g)] : 0;
  partition(d, g, S, q);
  turn.H = entropy();
  turn.winProb = qg;
  turn.V = turn.H + qg;

  // Luck: mid-rank percentile of I = -log2(M). Smaller pattern mass means more information.
  let below = 0, equal = 0;
  for (let p = 0; p < 243; p++) {
    const m = mass[p];
    if (m <= 0) continue;
    if (Math.abs(m - M) <= 1e-9 * M) equal += m;
    else if (m > M) below += m;
  }
  turn.bits = Math.max(0, -Math.log2(M));
  turn.luck = S.length === 1 ? 50 : clamp(Math.round((below + 0.5 * equal) * 99));

  turn.top = cachedTop(d, key, S);
  turn.Vmax = Math.max(turn.top[0].V, turn.V);
  turn.skill = S.length === 1 && S[0] === g ? 99 : clamp(Math.round((99 * turn.V) / turn.Vmax));

  if (turn.violations.length) {
    const check = constraints(prev);
    const legal = searchBot(d, S, 1, i => check(d.words[i]).length === 0)[0];
    if (legal) turn.lostBits = Math.max(0, legal.H - turn.H);
  }

  const qn = posterior(d, next);
  turn.afterCount = next.length;
  turn.massPct = M * 100;
  next.forEach(w => { if (d.tiers[w] === LIKELY) turn.afterLikely++; });
  turn.remaining = Array.from(next, (w, i) => ({ word: d.words[w], q: qn[i], tier: d.tiers[w] }))
    .sort((a, b) => b.q - a.q || a.word.localeCompare(b.word)).slice(0, 300);
  return { turn, next };
}

export function analyzeGame(d: Dictionary, rows: Row[], known?: string): Analysis {
  const t0 = performance.now();
  const all = Int32Array.from(d.words.keys()).filter(i => d.weights[i] > 0);
  const turns: Turn[] = [];
  let S: Int32Array = all, key = '';
  for (let r = 0; r < rows.length; r++) {
    const { turn, next } = scoreTurn(d, S, key, rows[r], rows.slice(0, r));
    turns.push(turn);
    if (turn.error) break;
    S = next;
    key += `${rows[r].word}:${colorsToPattern(rows[r].colors)};`;
    if (colorsToPattern(rows[r].colors) === ALL_GREEN) break;
  }
  const last = turns[turns.length - 1];
  const answer = known && d.index.has(known) ? known
    : last && !last.error && last.afterCount === 1 ? last.remaining[0].word : null;
  let bot: string[] | null = null;
  if (answer) {
    bot = [];
    let B: Int32Array = all, bkey = '';
    while (bot.length < 12) {
      const g = cachedTop(d, bkey, B)[0].word;
      bot.push(g);
      if (g === answer) break;
      const buf = Uint8Array.from(g + answer, ch => ch.charCodeAt(0) - 65);
      const p = patternAt(buf, 0, 5);
      B = filter(d, B, g, p);
      bkey += `${g}:${p};`;
    }
  }
  return { turns, bot, answer, startCount: all.length, ms: performance.now() - t0 };
}
export { patternToColors };
