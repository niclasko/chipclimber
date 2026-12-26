import { ENERGIES, SCENES, bpmToTempo, interpret, tempoToBpm } from "./prompt.js";
import { randomFrom } from "./engine.js";
import { Scene } from "./scene.js";
import { toWav } from "./synth.js";

const $ = (id) => document.getElementById(id);
const BARS = 16;
const CHRISTMAS = "Christmas 1986";
const IDEAS = [
  CHRISTMAS,
  "icy mountain climb", "final boss, fast and angry", "spooky castle", "happy village shop",
  "lonely space station", "underwater, calm", "ninja chase at night",
];

const scene = new Scene($("scene"));
const worker = new Worker("worker.js", { type: "module" });

let games = {}, learned = {}, isReady = false;
fetch("words.json").then((r) => (r.ok ? r.json() : {})).then((table) => (learned = table), () => {}); // optional
let audio = null, output = null;
let song = null; // the song being composed or played
let requests = 0;

const status = (text) => ($("status").textContent = text);

function options(select, values, label = (v) => v) {
  select.replaceChildren(...values.map((value) => new Option(label(value), value)));
}
options($("scene-select"), SCENES, (s) => (s === "gameover" ? "game over" : s));
options($("energy-select"), ENERGIES);
options($("tempo-select"), [...Array(16).keys()].reverse(), (i) => `${Math.round(tempoToBpm(i))} bpm`);

for (const idea of IDEAS) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = idea;
  button.disabled = true;
  button.onclick = () => {
    $("prompt").value = idea;
    start();
  };
  $("ideas").append(button);
}

function newSeed() {
  return crypto.getRandomValues(new Uint32Array(1))[0];
}

function stop() {
  requests++;
  worker.postMessage({ type: "stop", id: requests });
  if (output) {
    output.gain.setTargetAtTime(0, audio.currentTime, 0.02);
    const old = output;
    setTimeout(() => old.disconnect(), 200);
    output = null;
  }
  if (song) song.stopped = true;
  $("banner").hidden = true;
}

// Reads the text, then plays. `overrides` come from the dropdowns or a shared link.
function start({ seed = newSeed(), overrides = {} } = {}) {
  if (!isReady) return;
  const text = $("prompt").value.trim() || $("prompt").placeholder;
  const guess = interpret(text, { games, learned, random: randomFrom(seed) });
  const controls = {
    scene: guess.scene,
    mode: guess.mode,
    energy: guess.energy,
    tempo: String(bpmToTempo(guess.bpm)),
    length: "long",
    ...guess.traits,
    ...overrides,
  };
  controls.key = `${guess.tonic}_${controls.mode}`;
  play(text, controls, seed, guess.understood, guess.traits);
}

const DESCRIBE = {
  register: (v) => `${v} notes`, drums: (v) => (v === "none" ? "no drums" : "heavy drums"),
  touch: (v) => (v === "short" ? "crisp rhythm" : "long tones"), color: (v) => `${v} harmony`, motion: (v) => `${v} melody`,
};

function play(text, controls, seed, understood, traits) {
  stop();
  // Browsers only allow sound after a click or key press, which is what brought us here.
  audio ??= new AudioContext();
  audio.resume();
  output = audio.createGain();
  output.gain.value = 0.9;
  output.connect(audio.destination);

  song = {
    id: ++requests, text, controls, seed,
    bars: [], notes: [], times: [], next: 0, loops: 0, finished: false, began: performance.now(),
  };
  $("scene-select").value = controls.scene;
  $("mode-select").value = controls.mode;
  $("energy-select").value = controls.energy;
  $("tempo-select").value = controls.tempo;
  $("player").hidden = false;
  $("ideas").hidden = true;
  $("save").disabled = true;
  scene.setMood(/christmas|xmas|1986/i.test(text) ? "christmas" : controls.scene);
  measure();

  song.summary = understood.length
    ? `Heard: ${understood.slice(0, 6).join(", ")}`
    : "No mood words found, so this one is a surprise";
  const plan = Object.entries(traits).map(([name, value]) => DESCRIBE[name](value));
  song.summary += `. Aiming for ${[controls.mode, ...plan].join(", ")}`;
  status(`${song.summary}. Composing...`);
  worker.postMessage({ type: "compose", id: song.id, controls, seed, bars: BARS, sampleRate: audio.sampleRate });
}

worker.onmessage = ({ data }) => {
  if (data.type === "loading") {
    status(`Loading the composer... ${Math.round(data.share * 100)}%`);
  } else if (data.type === "ready") {
    ({ games } = data);
    isReady = true;
    $("play").disabled = false;
    $("play").textContent = "Play";
    for (const button of $("ideas").children) button.disabled = false;
    status("Type a place, a mood or a speed. The song is composed on your device.");
    openSharedLink();
  } else if (data.type === "error") {
    $("play").textContent = "Offline";
    status(`The composer could not load (${data.message}). Reload the page to try again.`);
  } else if (song && data.id === song.id) {
    if (data.type === "bar") {
      song.bars.push(data.audio);
      song.notes.push(data.notes);
    } else if (data.type === "done") {
      song.finished = true;
      $("save").disabled = false;
      status(`${song.summary}. ${data.bars} bars, looping.`);
    }
    schedule();
  }
};
worker.onerror = (event) => status(`The composer stopped working (${event.message || "worker failed"}). Reload the page.`);

// Starts once enough is ready that composing stays ahead of playback.
function canBegin() {
  if (song.finished) return song.bars.length > 0;
  if (song.bars.length < 2) return false;
  const perBar = (performance.now() - song.began) / 1000 / song.bars.length;
  const barLength = song.bars[0].length / audio.sampleRate;
  return song.bars.length * barLength > (BARS - song.bars.length) * (perBar - barLength) + 0.5;
}

// Queues bars a few seconds ahead, wrapping around once the song is finished.
function schedule() {
  if (!song || song.stopped || (!song.times.length && !canBegin())) return;
  while (true) {
    let index = song.next;
    if (index >= song.bars.length) {
      if (!song.finished || !song.bars.length) return;
      index = song.next = 0;
      song.loops++;
    }
    const last = song.times.at(-1);
    const at = Math.max(last?.end ?? 0, audio.currentTime + (last ? 0.01 : 0.08));
    if (last && at > audio.currentTime + 3) return;
    const samples = song.bars[index];
    const buffer = audio.createBuffer(1, samples.length, audio.sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(output);
    source.start(at);
    song.times.push({ index, floor: song.floor = (song.floor ?? -1) + 1, start: at, end: at + buffer.duration, hits: 0, loop: song.loops });
    if (song.times.length > 12) song.times.shift();
    song.next++;
  }
}
setInterval(schedule, 250); // keeps playing when the tab is in the background

let previous = performance.now(), shownLoop = 0;
function frame(now) {
  const delta = Math.min(0.1, (now - previous) / 1000);
  previous = now;
  let climb = null;
  if (song && !song.stopped && song.times.length) {
    const time = audio.currentTime - (audio.outputLatency || 0);
    const bar = song.times.find((b) => time < b.end) ?? song.times.at(-1);
    const within = Math.min(0.999, Math.max(0, (time - bar.start) / (bar.end - bar.start)));
    climb = bar.floor + within;
    const notes = song.notes[bar.index];
    while (bar.hits < notes.length && notes[bar.hits].start / 32 <= within) {
      const note = notes[bar.hits++];
      scene.hit(note.voice, note.voice === 2 ? 0.8 : 0.45 + note.volume * 0.18);
    }
    if (bar.loop !== shownLoop) {
      shownLoop = bar.loop;
      if (bar.loop > 0) {
        scene.celebrate();
        $("banner").textContent = `Summit! Loop ${bar.loop + 1}`;
        $("banner").hidden = false;
        setTimeout(() => ($("banner").hidden = true), 2600);
      }
    }
  }
  scene.draw(now / 1000, delta, climb);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

function measure() {
  const top = $("panel").getBoundingClientRect().top;
  scene.setPanel(Math.max(0, innerHeight - top));
}
new ResizeObserver(measure).observe($("panel"));
addEventListener("resize", measure);

const chosen = () => ({
  scene: $("scene-select").value,
  mode: $("mode-select").value,
  energy: $("energy-select").value,
  tempo: $("tempo-select").value,
});

$("form").onsubmit = (event) => {
  event.preventDefault();
  $("prompt").blur();
  if (/^\s*rambo\s*$/i.test($("prompt").value)) return location.assign("rambo.html"); // a true story
  start();
};
$("again").onclick = () => start({ overrides: chosen() });
$("stop").onclick = () => {
  stop();
  $("player").hidden = true;
  $("ideas").hidden = false;
  scene.setMood();
  status("Stopped. What should we play next?");
};
for (const id of ["scene-select", "mode-select", "energy-select", "tempo-select"]) {
  $(id).onchange = () => start({ seed: song.seed, overrides: chosen() });
}

$("share").onclick = async () => {
  const { text, seed, controls } = song;
  const hash = new URLSearchParams({ q: text, seed, scene: controls.scene, mode: controls.mode, energy: controls.energy, tempo: controls.tempo });
  const link = `${location.origin}${location.pathname}#${hash}`;
  try {
    await navigator.clipboard.writeText(link);
    status("Link copied. It replays exactly this song.");
  } catch {
    location.hash = hash;
    status("Copy the link from the address bar. It replays exactly this song.");
  }
};

$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(toWav(song.bars, audio.sampleRate));
  link.download = `chipclimber-${song.text.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40)}.wav`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};

let shared = null;
function openSharedLink() {
  const query = new URLSearchParams(location.hash.slice(1));
  if (location.hash === "#christmas") {
    $("prompt").value = CHRISTMAS;
    scene.setMood("christmas");
    status("Press Play. Player 2 is ready.");
  }
  if (!query.has("seed")) return;
  const valid = {
    scene: SCENES, mode: ["major", "minor"], energy: ENERGIES, tempo: [...Array(16).keys()].map(String),
  };
  const overrides = {};
  for (const [key, allowed] of Object.entries(valid)) {
    if (allowed.includes(query.get(key))) overrides[key] = query.get(key);
  }
  shared = { seed: Number(query.get("seed")) >>> 0, overrides };
  $("prompt").value = (query.get("q") ?? "").slice(0, 160);
  status("Someone sent you a song. Press Play to hear it.");
  $("form").onsubmit = (event) => {
    event.preventDefault();
    const same = $("prompt").value === (query.get("q") ?? "").slice(0, 160);
    start(shared && same ? shared : {});
    shared = null;
  };
}
