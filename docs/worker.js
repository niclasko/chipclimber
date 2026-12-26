// Loads the model once, then composes and renders songs bar by bar off the main thread.
import { parseModel, Transformer, compose } from "./engine.js?v=8";
import { Synth } from "./synth.js?v=8";

let model, transformer;
let current = 0;

async function load() {
  const response = await fetch("model.bin?v=8");
  if (!response.ok) throw new Error(`model.bin returned HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    postMessage({ type: "loading", share: total ? Math.min(1, loaded / total) : 0 });
  }
  const bytes = new Uint8Array(loaded);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.length;
  }
  model = parseModel(bytes.buffer);
  transformer = new Transformer(model, 2);
  postMessage({ type: "ready", games: model.games, steps: model.steps });
}

const ready = load().catch((error) => postMessage({ type: "error", message: error.message }));

onmessage = async ({ data }) => {
  const id = (current = data.id);
  await ready;
  if (!model || data.type !== "compose") return;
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
