// Loads each model once, when it is first asked for, then composes and renders songs bar by bar off the main thread.
import { parseModel, Transformer, compose } from "./engine.js?v=15";
import { byId } from "./cartridges.js?v=15";
import { Synth } from "./synth.js?v=15";

const carts = {};
let current = 0;

async function load(cart) {
  const { file } = byId(cart);
  const response = await fetch(file);
  if (!response.ok) throw new Error(`${file} returned HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    postMessage({ type: "loading", cart, share: total ? Math.min(1, loaded / total) : 0 });
  }
  const bytes = new Uint8Array(loaded);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.length;
  }
  const model = parseModel(bytes.buffer);
  const transformer = new Transformer(model, 2);
  postMessage({ type: "ready", cart, games: model.games });
  return { model, transformer };
}

// Only the latest cartridge is kept: each takes about 80 MB of memory, which is a lot for a phone.
// The browser still has the file of an earlier one. A failed download is forgotten, so it can be retried.
function insert(cart) {
  if (carts[cart]) return carts[cart];
  for (const other in carts) delete carts[other];
  const loading = load(cart).catch((error) => {
    if (carts[cart] === loading) delete carts[cart];
    postMessage({ type: "error", cart, message: error.message });
  });
  return (carts[cart] = loading);
}

onmessage = async ({ data }) => {
  if (data.type === "load") return insert(data.cart);
  const id = (current = data.id);
  if (data.type !== "compose") return;
  const loaded = await insert(data.cart);
  if (!loaded || id !== current) return;
  const { model, transformer } = loaded;
  const synth = new Synth(data.sampleRate, model.steps[data.controls.tempo]);
  let index = 0;
  // Reports what the model writes as it goes, a few tokens at a time.
  let tokens = [], written = [], count = 0;
  const report = () => {
    postMessage({ type: "tokens", id, tokens, notes: written, count });
    tokens = [];
    written = [];
  };
  const onToken = (text, grammar, note) => {
    const bar = grammar.bar - 1;
    count++;
    tokens.push({ text, voice: grammar.voice, at: bar + Math.max(0, grammar.position) / 32 });
    if (note) written.push({ ...note, bar });
    if (tokens.length >= 5) report();
  };
  for (const notes of compose(model, transformer, { ...data, onToken })) {
    const audio = synth.renderBar(notes);
    postMessage({ type: "bar", id, index: index++, notes, audio }, [audio.buffer]);
    await new Promise((resolve) => setTimeout(resolve)); // lets a newer request interrupt this one
    if (id !== current) return;
  }
  report();
  postMessage({ type: "done", id, bars: index });
};
