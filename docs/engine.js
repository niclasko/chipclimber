// Runs the exported transformer one token at a time, using a small WebAssembly kernel for the math.
// The architecture mirrors chipclimber/model.py and the file format mirrors chipclimber/export.py.

export const VOICES = ["p1", "p2", "tr", "no"];
export const UNITS_PER_BAR = 32;

// Compiled from kernel.wat.
const KERNEL =
  "AGFzbQEAAAABEwJgBX9/f39/AGAHf39/f39/fwADBAMAAQAFAwEAAQcpBAZtZW1vcnkCAAhtdWx0aXBseQAACW11bHRpcGx5MgABBWJsZW5kAAIKgQcDmAICAn8EeyACIARBAnRqIQYDQCACIQX9DAAAAAAAAAAAAAAAAAAAAAAhB/0MAAAAAAAAAAAAAAAAAAAAACEI/QwAAAAAAAAAAAAAAAAAAAAAIQn9DAAAAAAAAAAAAAAAAAAAAAAhCgNAIAcgAf0ABAAgBf0ABAD95gH95AEhByAIIAH9AAQQIAX9AAQQ/eYB/eQBIQggCSAB/QAEICAF/QAEIP3mAf3kASEJIAogAf0ABDAgBf0ABDD95gH95AEhCiABQcAAaiEBIAVBwABqIQUgBSAGSQ0ACyAHIAj95AEgCSAK/eQB/eQBIQcgACAH/R8AIAf9HwGSIAf9HwIgB/0fA5KSOAIAIABBBGohACADQQFrIgMNAAsLggQCA38MeyADIAZBAnRqIQkDQCADIQcgBCEI/QwAAAAAAAAAAAAAAAAAAAAAIQ79DAAAAAAAAAAAAAAAAAAAAAAhD/0MAAAAAAAAAAAAAAAAAAAAACEQ/QwAAAAAAAAAAAAAAAAAAAAAIRH9DAAAAAAAAAAAAAAAAAAAAAAhEv0MAAAAAAAAAAAAAAAAAAAAACET/QwAAAAAAAAAAAAAAAAAAAAAIRT9DAAAAAAAAAAAAAAAAAAAAAAhFQNAIAL9AAQAIQogAv0ABBAhCyAC/QAEICEMIAL9AAQwIQ0gDiAKIAf9AAQA/eYB/eQBIQ4gDyALIAf9AAQQ/eYB/eQBIQ8gECAMIAf9AAQg/eYB/eQBIRAgESANIAf9AAQw/eYB/eQBIREgEiAKIAj9AAQA/eYB/eQBIRIgEyALIAj9AAQQ/eYB/eQBIRMgFCAMIAj9AAQg/eYB/eQBIRQgFSANIAj9AAQw/eYB/eQBIRUgAkHAAGohAiAHQcAAaiEHIAhBwABqIQggByAJSQ0ACyAOIA/95AEgECAR/eQB/eQBIQ4gACAO/R8AIA79HwGSIA79HwIgDv0fA5KSOAIAIABBBGohACASIBP95AEgFCAV/eQB/eQBIRIgASAS/R8AIBL9HwGSIBL9HwIgEv0fA5KSOAIAIAFBBGohASAFQQFrIgUNAAsLYQICfwF7IAAgBEECdGohBgNAIAAhBSAC/QkCACEHA0AgBSAF/QAEACAHIAH9AAQA/eYB/eQB/QsEACABQRBqIQEgBUEQaiEFIAUgBkkNAAsgAkEEaiECIANBAWsiAw0ACws=";

// The cartridge model only has the weights -1, 0 and +1, packed five to a byte.
function unpack(packed) {
  const signs = new Int8Array(packed.length * 5);
  for (let i = 0; i < packed.length; i++) {
    for (let digit = 0, rest = packed[i]; digit < 5; digit++, rest = Math.floor(rest / 3)) signs[i * 5 + digit] = (rest % 3) - 1;
  }
  return signs;
}

export function parseModel(buffer) {
  const headerSize = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerSize)));
  let offset = 4 + headerSize;
  const code = Uint8Array.from(atob(KERNEL), (c) => c.charCodeAt(0));
  const kernel = new WebAssembly.Instance(new WebAssembly.Module(code)).exports;
  const { dim, hidden, layers, context, vocab } = header.config;
  const count = header.tensors.reduce((sum, { shape }) => sum + shape.reduce((a, b) => a * b), 0);
  const scratch = 8 * dim + 3 * hidden + context + vocab + 256;
  // Room for two sequences, which guided composing needs.
  const needed = 4 * (count + 2 * (2 * layers * context * dim + scratch) + 16 * header.tensors.length);
  kernel.memory.grow(Math.ceil(needed / 65536));
  let free = 0;
  const allocate = (size) => {
    const array = new Float32Array(kernel.memory.buffer, free, size);
    free += Math.ceil(size / 4) * 16;
    return array;
  };

  const weights = {};
  for (const { name, shape, ternary } of header.tensors) {
    const [rows, columns] = shape;
    if (shape.length === 1) {
      weights[name] = allocate(rows);
      weights[name].set(new Float32Array(buffer, offset, rows));
      offset += rows * 4;
      continue;
    }
    const scales = new Float32Array(buffer, offset, rows);
    const size = ternary ? Math.ceil((rows * columns) / 5) : rows * columns;
    const bytes = ternary ? unpack(new Uint8Array(buffer, offset + rows * 4, size)) : new Int8Array(buffer, offset + rows * 4, size);
    const matrix = allocate(rows * columns);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++) matrix[r * columns + c] = bytes[r * columns + c] * scales[r];
    }
    weights[name] = matrix;
    offset += rows * 4 + Math.ceil(size / 4) * 4;
  }
  return { ...header, weights, kernel, allocate };
}

const STORY = ["theme", "bass", "rhythm", "build"];

function normalize(out, x, gain) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const scale = 1 / Math.sqrt(sum / x.length + 1e-6);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * gain[i];
}

export class Transformer {
  // Runs one or two sequences side by side. They share the weights but nothing else.
  constructor(model, sequences = 1) {
    const { dim, heads, hidden, layers, context, vocab } = model.config;
    const { allocate } = model;
    this.config = model.config;
    this.controls = model.controls;
    this.weights = model.weights;
    this.kernel = model.kernel;
    this.headDim = dim / heads;
    this.cos = new Float32Array(this.headDim / 2);
    this.sin = new Float32Array(this.headDim / 2);
    this.lanes = Array.from({ length: sequences }, () => ({
      keys: Array.from({ length: layers }, () => allocate(context * dim)),
      values: Array.from({ length: layers }, () => allocate(context * dim)),
      x: allocate(dim),
      normed: allocate(dim),
      qkv: allocate(3 * dim),
      mixed: allocate(dim),
      projected: allocate(dim),
      gates: allocate(2 * hidden),
      active: allocate(hidden),
      scores: allocate(context),
      logits: allocate(vocab),
    }));
    this.length = 0;
    this.cue = null; // what Recall says comes next, for models that listen to it
  }

  reset() {
    this.length = 0;
    this.cue = null;
  }

  // lane[out] = weights[name] x lane[input], for every lane
  multiply(out, name, input, rows, columns) {
    const [one, two] = this.lanes;
    const matrix = this.weights[name].byteOffset;
    if (two) {
      this.kernel.multiply2(
        one[out].byteOffset, two[out].byteOffset, matrix, one[input].byteOffset, two[input].byteOffset, rows, columns,
      );
    } else {
      this.kernel.multiply(one[out].byteOffset, matrix, one[input].byteOffset, rows, columns);
    }
  }

  rotate(vector, start) {
    const half = this.headDim / 2;
    for (let i = 0; i < half; i++) {
      const a = vector[start + i], b = vector[start + half + i];
      vector[start + i] = a * this.cos[i] - b * this.sin[i];
      vector[start + half + i] = a * this.sin[i] + b * this.cos[i];
    }
  }

  attend({ keys, values, qkv, mixed, scores }, layer, position) {
    const { dim, heads, context } = this.config;
    const { headDim, kernel } = this;
    mixed.fill(0);
    for (let h = 0; h < heads; h++) {
      const at = h * headDim;
      this.rotate(qkv, at);
      this.rotate(qkv, dim + at);
      // Keys and values are stored per head so each attention pass reads memory in order.
      const base = h * context * headDim;
      const row = base + position * headDim;
      keys[layer].set(qkv.subarray(dim + at, dim + at + headDim), row);
      values[layer].set(qkv.subarray(2 * dim + at, 2 * dim + at + headDim), row);
      const count = position + 1;
      kernel.multiply(scores.byteOffset, keys[layer].byteOffset + base * 4, qkv.byteOffset + at * 4, count, headDim);
      let highest = -Infinity;
      for (let t = 0; t < count; t++) if (scores[t] > highest) highest = scores[t];
      const scale = 1 / Math.sqrt(headDim);
      let total = 0;
      for (let t = 0; t < count; t++) total += scores[t] = Math.exp((scores[t] - highest) * scale);
      for (let t = 0; t < count; t++) scores[t] /= total;
      kernel.blend(mixed.byteOffset + at * 4, values[layer].byteOffset + base * 4, scores.byteOffset, count, headDim);
    }
  }

  // Keeps the story labels from the start of the song in view all along. Mirrors remind() in chipclimber/model.py.
  remind(tokens, position, add) {
    const { dim } = this.config;
    const last = this.controls.length;
    if (position <= last) {
      this.lanes.forEach((lane, i) => {
        if (position === 0) lane.wishes = new Float32Array(dim);
        else if (STORY.includes(this.controls[position - 1])) {
          for (let k = 0; k < dim; k++) lane.wishes[k] += this.weights["embed.weight"][tokens[i] * dim + k];
        }
      });
    }
    if (position < last) return;
    if (position === last) {
      for (const lane of this.lanes) lane.normed.set(lane.wishes);
      this.multiply("projected", "reminder.weight", "normed", dim, dim);
      for (const lane of this.lanes) lane.wishes = lane.projected.slice();
    }
    for (const lane of this.lanes) lane.projected.set(lane.wishes);
    this.lanes.forEach(add);
  }

  // Feed one token per sequence and get the logits for the next one, also per sequence.
  step(...tokens) {
    const { dim, hidden, layers, vocab } = this.config;
    const { weights, lanes, headDim } = this;
    const position = this.length++;
    for (let i = 0; i < headDim / 2; i++) {
      const angle = position * Math.pow(10000, (-2 * i) / headDim);
      this.cos[i] = Math.cos(angle);
      this.sin[i] = Math.sin(angle);
    }
    lanes.forEach((lane, i) => lane.x.set(weights["embed.weight"].subarray(tokens[i] * dim, (tokens[i] + 1) * dim)));
    const add = ({ x, projected }) => {
      for (let i = 0; i < dim; i++) x[i] += projected[i];
    };
    if (this.cue !== null && weights["cue.weight"]) {
      for (const lane of lanes) lane.normed.set(weights["embed.weight"].subarray(this.cue * dim, (this.cue + 1) * dim));
      this.multiply("projected", "cue.weight", "normed", dim, dim);
      lanes.forEach(add);
    }
    if (weights["reminder.weight"]) this.remind(tokens, position, add);
    for (let layer = 0; layer < layers; layer++) {
      const name = `blocks.${layer}.`;
      for (const lane of lanes) normalize(lane.normed, lane.x, weights[name + "norm1.weight"]);
      this.multiply("qkv", name + "qkv.weight", "normed", 3 * dim, dim);
      for (const lane of lanes) this.attend(lane, layer, position);
      this.multiply("projected", name + "out.weight", "mixed", dim, dim);
      lanes.forEach(add);

      for (const lane of lanes) normalize(lane.normed, lane.x, weights[name + "norm2.weight"]);
      this.multiply("gates", name + "up.weight", "normed", 2 * hidden, dim);
      for (const { gates, active } of lanes) {
        for (let i = 0; i < hidden; i++) active[i] = (gates[i] / (1 + Math.exp(-gates[i]))) * gates[hidden + i];
      }
      this.multiply("projected", name + "down.weight", "active", dim, hidden);
      lanes.forEach(add);
    }
    for (const lane of lanes) normalize(lane.normed, lane.x, weights["norm.weight"]);
    this.multiply("logits", "embed.weight", "normed", vocab, dim);
    return lanes.map((lane) => lane.logits);
  }
}

const PLAN_BARS = 32;
const readTokens = (vocab) =>
  vocab.map((text) => {
    const [kind, ...rest] = text.split("_");
    return { kind, value: rest.join("_"), voice: VOICES.indexOf(kind) };
  });
const wrap = (bar) => ((bar % PLAN_BARS) + PLAN_BARS) % PLAN_BARS;

// While a bar is meant to return, points at what came next in the bar it returns to.
// Same as Recall in chipclimber/plan.py.
export class Recall {
  constructor(vocab) {
    this.tokens = readTokens(vocab);
    this.nextBar = vocab.indexOf("BAR");
    this.bars = [];
    this.source = null;
    this.next = this.position = 0;
    this.voice = -1;
  }

  // Takes the token just written and returns the cue for the one after it, or null.
  push(id) {
    const { kind, value, voice } = this.tokens[id];
    if (kind === "BAR") {
      this.bars.push([]);
      this.source = null;
      this.next = 0;
      this.voice = -1;
    }
    if (!this.bars.length || kind === "EOS") return null;
    let place = { BAR: -4, at: -3, like: -2, chord: -1 }[kind] ?? 0;
    if (kind === "pos") {
      place = this.position = 32 * Number(value);
      this.voice = -1;
    } else if (kind === "timbre") {
      place = this.position + 4 * this.voice + 5;
    } else if (voice >= 0) {
      this.voice = voice;
      place = this.position + 4 * voice + 3;
    } else if (kind === "dur") {
      place = this.position + 4 * this.voice + 4;
    }
    this.bars.at(-1).push([place, id]);
    if (kind === "like" && value !== "new") {
      const now = this.bars.length - 1;
      const source = now - wrap(now - Number(value));
      this.source = source >= 0 && source < now ? this.bars[source] : null;
    }
    if (!this.source) return null;
    while (this.next < this.source.length && this.source[this.next][0] <= place) this.next++;
    return this.source[this.next]?.[1] ?? this.nextBar;
  }
}

// Same rules as Grammar in chipclimber/generate.py: the output is always playable.
export class Grammar {
  constructor(vocab, bars, extras = []) {
    this.tokens = readTokens(vocab);
    this.planned = extras.includes("plan");
    this.chords = extras.includes("chords");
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
    if (this.kind === "BAR" && this.planned) return kind === "at" && Number(value) === wrap(this.bar - 1);
    if (this.kind === "at") {
      const back = wrap(this.bar - 1 - Number(value));
      return kind === "like" && (value === "new" || (back > 0 && back < this.bar));
    }
    if (this.kind === "like" && this.chords) return kind === "chord";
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
// With guidance above 1, a second sequence predicts without these labels, and the difference
// they make is exaggerated by that factor. Mirrors generate() in chipclimber/generate.py.
const GUIDED = ["key", "energy", "register", "drums", "touch", "color", "motion", "theme", "bass", "rhythm", "build"];

export function* compose(model, transformer, { controls, bars, seed, temperature = 1.1, topP = 0.98, guidance = 2.5, onToken }) {
  const id = (text) => model.vocab.indexOf(text);
  const prefix = [id("BOS")], plainPrefix = [id("BOS")];
  for (const name of model.controls) {
    prefix.push(id(`${name}_${controls[name] ?? "any"}`));
    plainPrefix.push(id(`${name}_${GUIDED.includes(name) ? "any" : controls[name] ?? "any"}`));
  }
  const guided = new Float32Array(model.config.vocab);
  const calm = new Float32Array(model.config.vocab);
  const predict = (token, plainToken = token) => {
    const [asked, base] = transformer.step(token, plainToken);
    calm.set(asked);
    if (!base) return asked;
    for (let i = 0; i < guided.length; i++) guided[i] = base[i] + guidance * (asked[i] - base[i]);
    return guided;
  };
  const grammar = new Grammar(model.vocab, bars, model.config.extras);
  const recall = model.recall && new Recall(model.vocab);
  // The plan is drawn as the model sees it, a little in favour of returning, and returning bars are written calmly.
  const choose = () => {
    if (recall && grammar.kind === "at") {
      const favour = Math.log(model.recall.returns);
      grammar.tokens.forEach(({ kind, value }, i) => (calm[i] += kind === "like" && value !== "new" ? favour : 0));
      return sample(calm, grammar, 1, topP, random);
    }
    if (recall?.source) return sample(calm, grammar, model.recall.steady, topP, random);
    return sample(logits, grammar, temperature, topP, random);
  };
  const random = randomFrom(seed);
  const sounds = {};
  let notes = [], sound = null, pending = null;

  transformer.reset();
  let logits;
  prefix.forEach((token, i) => (logits = predict(token, plainPrefix[i])));
  while (transformer.length < model.config.context) {
    const next = choose();
    if (recall) transformer.cue = recall.push(next);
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
    onToken?.(model.vocab[next], grammar, kind === "dur" ? notes.at(-1) : null);
    logits = predict(next);
  }
  // Out of context: the unfinished bar is dropped so the song still loops on a bar line.
}
