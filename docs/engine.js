// Runs the exported transformer one token at a time, using a small WebAssembly kernel for the math.
// The architecture mirrors chipclimber/model.py and the file format mirrors chipclimber/export.py.

export const VOICES = ["p1", "p2", "tr", "no"];
export const UNITS_PER_BAR = 32;

// Compiled from kernel.wat.
const KERNEL =
  "AGFzbQEAAAABCQFgBX9/f39/AAMDAgAABQMBAAEHHQMGbWVtb3J5AgAIbXVsdGlwbHkAAAVibGVuZAABCv0CApgCAgJ/BHsgAiAEQQJ0aiEGA0AgAiEF/QwAAAAAAAAAAAAAAAAAAAAAIQf9DAAAAAAAAAAAAAAAAAAAAAAhCP0MAAAAAAAAAAAAAAAAAAAAACEJ/QwAAAAAAAAAAAAAAAAAAAAAIQoDQCAHIAH9AAQAIAX9AAQA/eYB/eQBIQcgCCAB/QAEECAF/QAEEP3mAf3kASEIIAkgAf0ABCAgBf0ABCD95gH95AEhCSAKIAH9AAQwIAX9AAQw/eYB/eQBIQogAUHAAGohASAFQcAAaiEFIAUgBkkNAAsgByAI/eQBIAkgCv3kAf3kASEHIAAgB/0fACAH/R8BkiAH/R8CIAf9HwOSkjgCACAAQQRqIQAgA0EBayIDDQALC2ECAn8BeyAAIARBAnRqIQYDQCAAIQUgAv0JAgAhBwNAIAUgBf0ABAAgByAB/QAEAP3mAf3kAf0LBAAgAUEQaiEBIAVBEGohBSAFIAZJDQALIAJBBGohAiADQQFrIgMNAAsL";

export function parseModel(buffer) {
  const headerSize = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerSize)));
  let offset = 4 + headerSize;
  const code = Uint8Array.from(atob(KERNEL), (c) => c.charCodeAt(0));
  const kernel = new WebAssembly.Instance(new WebAssembly.Module(code)).exports;
  const { dim, hidden, layers, context, vocab } = header.config;
  const count = header.tensors.reduce((sum, { shape }) => sum + shape.reduce((a, b) => a * b), 0);
  const scratch = 8 * dim + 3 * hidden + context + vocab + 256;
  const needed = 4 * (count + 2 * layers * context * dim + scratch + 16 * header.tensors.length);
  kernel.memory.grow(Math.ceil(needed / 65536));
  let free = 0;
  const allocate = (size) => {
    const array = new Float32Array(kernel.memory.buffer, free, size);
    free += Math.ceil(size / 4) * 16;
    return array;
  };

  const weights = {};
  for (const { name, shape } of header.tensors) {
    const [rows, columns] = shape;
    if (shape.length === 1) {
      weights[name] = allocate(rows);
      weights[name].set(new Float32Array(buffer, offset, rows));
      offset += rows * 4;
      continue;
    }
    const scales = new Float32Array(buffer, offset, rows);
    const bytes = new Int8Array(buffer, offset + rows * 4, rows * columns);
    const matrix = allocate(rows * columns);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++) matrix[r * columns + c] = bytes[r * columns + c] * scales[r];
    }
    weights[name] = matrix;
    offset += rows * 4 + Math.ceil((rows * columns) / 4) * 4;
  }
  return { ...header, weights, kernel, allocate };
}

function normalize(out, x, gain) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const scale = 1 / Math.sqrt(sum / x.length + 1e-6);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * gain[i];
}

export class Transformer {
  constructor(model) {
    const { dim, heads, hidden, layers, context, vocab } = model.config;
    this.config = model.config;
    this.weights = model.weights;
    this.headDim = dim / heads;
    const { allocate } = model;
    this.kernel = model.kernel;
    this.keys = Array.from({ length: layers }, () => allocate(context * dim));
    this.values = Array.from({ length: layers }, () => allocate(context * dim));
    this.x = allocate(dim);
    this.normed = allocate(dim);
    this.qkv = allocate(3 * dim);
    this.mixed = allocate(dim);
    this.projected = allocate(dim);
    this.gates = allocate(2 * hidden);
    this.active = allocate(hidden);
    this.scores = allocate(context);
    this.logits = allocate(vocab);
    this.length = 0;
  }

  reset() {
    this.length = 0;
  }

  multiply(out, matrix, vector, rows, columns) {
    this.kernel.multiply(out.byteOffset, matrix.byteOffset, vector.byteOffset, rows, columns);
  }

  rotate(vector, start, position) {
    const half = this.headDim / 2;
    for (let i = 0; i < half; i++) {
      const angle = position * Math.pow(10000, (-2 * i) / this.headDim);
      const cos = Math.cos(angle), sin = Math.sin(angle);
      const a = vector[start + i], b = vector[start + half + i];
      vector[start + i] = a * cos - b * sin;
      vector[start + half + i] = a * sin + b * cos;
    }
  }

  // Feed one token and get the logits for the next one.
  step(token) {
    const { dim, heads, hidden, layers, vocab } = this.config;
    const { x, normed, qkv, mixed, projected, gates, active, scores, headDim, weights } = this;
    const position = this.length++;
    x.set(weights["embed.weight"].subarray(token * dim, (token + 1) * dim));
    for (let layer = 0; layer < layers; layer++) {
      const name = `blocks.${layer}.`;
      const keys = this.keys[layer], values = this.values[layer];
      normalize(normed, x, weights[name + "norm1.weight"]);
      this.multiply(qkv, weights[name + "qkv.weight"], normed, 3 * dim, dim);
      mixed.fill(0);
      for (let h = 0; h < heads; h++) {
        const at = h * headDim;
        this.rotate(qkv, at, position);
        this.rotate(qkv, dim + at, position);
        // Keys and values are stored per head so each attention pass reads memory in order.
        const base = h * this.config.context * headDim;
        const row = base + position * headDim;
        keys.set(qkv.subarray(dim + at, dim + at + headDim), row);
        values.set(qkv.subarray(2 * dim + at, 2 * dim + at + headDim), row);
        const count = position + 1;
        this.kernel.multiply(scores.byteOffset, keys.byteOffset + base * 4, qkv.byteOffset + at * 4, count, headDim);
        let highest = -Infinity;
        for (let t = 0; t < count; t++) if (scores[t] > highest) highest = scores[t];
        const scale = 1 / Math.sqrt(headDim);
        let total = 0;
        for (let t = 0; t < count; t++) total += scores[t] = Math.exp((scores[t] - highest) * scale);
        for (let t = 0; t < count; t++) scores[t] /= total;
        this.kernel.blend(mixed.byteOffset + at * 4, values.byteOffset + base * 4, scores.byteOffset, count, headDim);
      }
      this.multiply(projected, weights[name + "out.weight"], mixed, dim, dim);
      for (let i = 0; i < dim; i++) x[i] += projected[i];

      normalize(normed, x, weights[name + "norm2.weight"]);
      this.multiply(gates, weights[name + "up.weight"], normed, 2 * hidden, dim);
      for (let i = 0; i < hidden; i++) {
        active[i] = (gates[i] / (1 + Math.exp(-gates[i]))) * gates[hidden + i];
      }
      this.multiply(projected, weights[name + "down.weight"], active, dim, hidden);
      for (let i = 0; i < dim; i++) x[i] += projected[i];
    }
    normalize(normed, x, weights["norm.weight"]);
    this.multiply(this.logits, weights["embed.weight"], normed, vocab, dim);
    return this.logits;
  }
}

// Same rules as Grammar in chipclimber/generate.py: the output is always playable.
export class Grammar {
  constructor(vocab, bars) {
    this.tokens = vocab.map((text) => {
      const [kind, ...rest] = text.split("_");
      return { kind, value: rest.join("_"), voice: VOICES.indexOf(kind) };
    });
    this.bars = bars;
    this.bar = 0;
    this.position = -1;
    this.voice = -1;
    this.kind = "start";
  }

  push(id) {
    const token = this.tokens[id];
    this.kind = token.kind;
    if (token.kind === "BAR") {
      this.bar++;
      this.position = this.voice = -1;
    } else if (token.kind === "pos") {
      this.position = Number(token.value);
      this.voice = -1;
    } else if (token.voice >= 0) {
      this.voice = token.voice;
    }
  }

  allows(id) {
    const { kind, value, voice } = this.tokens[id];
    if (this.kind === "start") return kind === "BAR";
    if (VOICES.includes(this.kind)) return kind === "dur";
    const laterVoice = voice > this.voice;
    if (this.kind === "timbre") return laterVoice && kind !== "tr";
    const note = laterVoice || (kind === "timbre" && this.voice < 3);
    if (this.kind === "pos") return note;
    const move = kind === "pos" && Number(value) > this.position;
    const end = kind === (this.bar >= this.bars ? "EOS" : "BAR");
    return move || end || (this.kind === "dur" && note);
  }
}

export function randomFrom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sample(logits, grammar, temperature, topP, random) {
  const options = [];
  let highest = -Infinity;
  for (let id = 0; id < logits.length; id++) {
    if (!grammar.allows(id)) continue;
    const score = logits[id] / temperature;
    options.push([id, score]);
    if (score > highest) highest = score;
  }
  let total = 0;
  for (const option of options) total += option[1] = Math.exp(option[1] - highest);
  options.sort((a, b) => b[1] - a[1]);
  let kept = 0, count = 0;
  while (count < options.length && kept < topP * total) kept += options[count++][1];
  let target = random() * kept;
  for (let i = 0; i < count; i++) {
    target -= options[i][1];
    if (target <= 0) return options[i][0];
  }
  return options[0][0];
}

// Yields one bar at a time as a list of notes, so playback can start before the song is finished.
export function* compose(model, transformer, { controls, bars, seed, temperature = 0.95, topP = 0.95 }) {
  const id = (text) => model.vocab.indexOf(text);
  const prefix = [id("BOS")];
  for (const key of ["scene", "mode", "tempo", "energy", "length"]) prefix.push(id(`${key}_${controls[key]}`));
  const grammar = new Grammar(model.vocab, bars);
  const random = randomFrom(seed);
  const sounds = {};
  let notes = [], sound = null, pending = null;

  transformer.reset();
  let logits;
  for (const token of prefix) logits = transformer.step(token);
  while (transformer.length < model.config.context) {
    const next = sample(logits, grammar, temperature, topP, random);
    grammar.push(next);
    const { kind, value, voice } = grammar.tokens[next];
    if (kind === "BAR" || kind === "EOS") {
      if (grammar.bar > (kind === "BAR" ? 1 : 0)) yield notes;
      if (kind === "EOS") return;
      notes = [];
    } else if (kind === "timbre") {
      sound = value.split("_").map(Number);
    } else if (voice >= 0) {
      if (sound) sounds[kind] = sound;
      sound = null;
      pending = { voice, pitch: Number(value) };
    } else if (kind === "dur") {
      const fallback = voice === 3 ? [2, 0, 0] : [2, 2, 0];
      const [volume, duty, envelope] = sounds[VOICES[pending.voice]] ?? fallback;
      notes.push({ ...pending, start: grammar.position, length: Number(value), volume, duty, envelope });
    }
    logits = transformer.step(next);
  }
  // Out of context: the unfinished bar is dropped so the song still loops on a bar line.
}
