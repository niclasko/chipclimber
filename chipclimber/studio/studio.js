// The studio page: shows the saved progress of each step and starts, pauses or continues it.
import "/fluent.min.js";
import { CLIMBERS, SHARED, STAND } from "/scene.js";
import { Synth } from "/synth.js";

const $ = (id) => document.getElementById(id);
const VOICE_COLORS = ["#f8b800", "#58d854", "#3cbcfc", "#f85898"];
const REPORT = {
  "score": "Overall score", "  theme": "Bars that bring back a melody", "  motif": "Short figures that return", "score, weakest 10%": "Score of the weakest songs", "variety": "Variety between songs",
  "copied phrases": "Copied melody", "copied from the hits": "Copied from the hits", "key as asked": "Right key", "  stuck": "Stuck on a few notes", "  static": "Longest stretch without change",
};
const percent = (x) => `${Math.round(x * 100)}%`;

let state = null, shown = null, connected = true;

const tunes = () => state.hit_list.reduce((sum, [, names]) => sum + names.length, 0);
const steps = () => state.hits?.log.at(-1)?.step ?? 0;

function timeLeft() {
  if (state.seconds_left == null) return "Working out how long this takes...";
  const minutes = Math.max(1, Math.round(state.seconds_left / 60));
  return `About ${minutes} minute${minutes > 1 ? "s" : ""} left`;
}

// Every step says whether it can be opened, whether it is finished, and what to show.
const STEPS = [
  {
    name: "Greatest hits", job: "hits",
    open: () => true,
    done: () => Boolean(state.hits?.finished),
    note: () => (state.hits?.finished ? "finished" : state.running === "hits" ? `${steps()} of ${state.hits?.steps ?? 300} rounds` : "not started"),
    share: () => (state.running === "hits" && state.hits ? steps() / state.hits.steps : 0),
    text: () => (state.hits?.finished ? "Finished. The new model is saved next to the current one."
      : `The model practises some more. Half of what it hears is now ${tunes()} of the best-loved tunes, and the rest comes from all its training songs. The current model is kept.`),
  },
  {
    name: "Compare", job: "compare",
    open: () => Boolean(state.hits?.finished),
    done: () => Boolean(state.report),
    note: () => (state.report ? "finished" : state.running === "compare" ? "a few minutes" : "not started"),
    text: () => (state.report ? "Averages over 120 new songs from each model, for the same requests." : "The old and the new model write songs for the same new requests, and both are measured."),
  },
  {
    name: "Blind final", listen: true,
    open: () => Boolean(state.report),
    done: () => Boolean(state.final?.tally),
    note: () => (state.final ? `${state.final.done} of ${state.final.total} pairs` : "not started"),
    text: () => "One song is from the old model and one from the new. Choose the one you would rather hear again. You will see which model won when you have judged them all.",
    finished: () => {
      const { old, new: fresh, same } = state.final.tally;
      return `You chose the new model ${fresh} times, the old one ${old} times, and heard no difference ${same} times. ${fresh - old >= 5 ? "The new model wins!" : old - fresh >= 5 ? "The old model wins, so it stays." : "That is too close to call, so the old model stays for now."}`;
    },
  },
];

function current() {
  const busy = STEPS.findIndex((s) => s.job && s.job === state.running);
  if (busy >= 0) return busy;
  const next = STEPS.findIndex((s) => s.open() && !s.done());
  return next >= 0 ? next : STEPS.findLastIndex((s) => s.open());
}

const WIDE = 60; // pixels per ledge

function drawMountain() {
  const share = STEPS.map((s) => (s.done() ? 1 : s.share && s.open() ? s.share() : 0));
  const step = share.findIndex((x) => x < 1);
  const climbed = step < 0 ? STEPS.length : step + Math.min(0.75, share[step]);
  let svg = "";
  for (let i = 0; i <= STEPS.length; i++) {
    const x = i * WIDE, y = 52 - i * 11;
    svg += `<rect x="${x}" y="${y}" width="${WIDE}" height="${62 - y}" fill="#132056"/>`;
    for (let b = 0; b < 7; b++) svg += `<rect x="${x + b * 8}" y="${y}" width="7" height="4" fill="${i <= climbed ? "#7fd4ff" : "#24357f"}"/>`;
  }
  svg += `<rect x="230" y="1" width="1" height="16" fill="#fcfcfc"/><rect x="231" y="1" width="8" height="6" fill="${climbed >= STEPS.length ? "#58d854" : "#e45c10"}"/>`;
  const x = Math.round(climbed * WIDE + 1), y = 52 - Math.floor(climbed) * 11 - 13;
  const colors = { ...SHARED, ...CLIMBERS[0] };
  STAND.forEach((row, r) => [...row].forEach((key, c) => {
    if (key !== ".") svg += `<rect x="${x + c}" y="${y + r}" width="1" height="1" fill="${colors[key]}"/>`;
  }));
  $("mountain").innerHTML = svg;
}

const buttons = STEPS.map((step, i) => {
  const item = document.createElement("li"), button = document.createElement("button");
  const mark = document.createElement("i"), label = document.createElement("span"), note = document.createElement("small");
  button.type = "button";
  label.append(step.name, note);
  button.append(mark, label);
  button.onclick = () => go(i);
  item.append(button);
  $("steps").append(item);
  return { button, note };
});

function go(i) {
  shown = i;
  render();
}

function setButton(id, text, action, disabled = false) {
  const button = $(id);
  button.hidden = false;
  button.textContent = text;
  button.onclick = action;
  button.disabled = disabled;
}

function render() {
  const at = shown ?? current(), step = STEPS[at], next = STEPS[at + 1];
  const busy = Boolean(step.job && state.running === step.job);
  drawMountain();
  STEPS.forEach((s, i) => {
    const { button, note } = buttons[i];
    const working = s.job && s.job === state.running;
    button.className = working ? "busy" : s.done() ? "done" : "";
    button.disabled = !s.open();
    note.textContent = working ? `${s.note()}, running` : s.note();
    if (i === at) button.setAttribute("aria-current", "step"); else button.removeAttribute("aria-current");
  });

  const problem = !connected ? "The studio has stopped. Start it again and this page continues by itself."
    : state.failed ? `This step stopped unexpectedly (${state.failed.message}). You can start it again.` : "";
  $("problem").hidden = !problem;
  $("problem-text").textContent = problem;
  $("title").textContent = step.name;
  const waiting = step.job && !busy && !step.done() && state.running;
  $("text").textContent = (step.listen && step.done() ? step.finished() : step.text())
    + (waiting ? " Another step is running, so wait for it or stop it first." : "");

  $("work").hidden = !busy;
  if (busy && !step.share) $("bar").removeAttribute("value");
  else $("bar").setAttribute("value", Math.round((step.share?.() ?? 0) * 100));
  $("progress").textContent = step.share ? `${step.note()}. ${timeLeft()}` : "Writing and measuring songs...";

  $("listen").hidden = !step.listen || step.done();
  if (step.listen && !step.done()) openPairs(); else closePairs();

  $("hits").hidden = step.job !== "hits";
  if ($("hits").hidden && hit !== null) silence();
  if (!$("hits").hidden && !$("hits").dataset.filled) {
    $("hits").dataset.filled = "yes";
    $("hits").firstElementChild.textContent = `See and hear the ${tunes()} tunes`;
    $("hits").querySelector("dl").append(...state.hit_list.flatMap(([game, names]) => {
      const title = document.createElement("dt"), list = document.createElement("dd");
      title.textContent = game;
      list.append(...names.map((name) => {
        const button = document.createElement("button"), at = jukebox.length;
        button.type = "button";
        button.textContent = name;
        button.setAttribute("aria-pressed", "false");
        button.onclick = () => (hit === at ? silence() : playHit(at));
        jukebox.push({ game, name, button });
        return button;
      }));
      return [title, list];
    }));
  }

  $("report").hidden = !(step.job === "compare" && state.report);
  if (!$("report").hidden) {
    const rows = Object.entries(REPORT).map(([key, name]) => `<tr><th scope="row">${name}</th><td>${percent(state.report.old[key])}</td><td>${percent(state.report.new[key])}</td></tr>`);
    $("report").innerHTML = `<thead><tr><th scope="col">Measure</th><th scope="col">Old</th><th scope="col">New</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  $("go").hidden = $("again").hidden = true;
  if (busy) setButton("go", "Stop", () => post("stop"));
  else if (step.job && !step.done()) setButton("go", "Start", () => post("start", { job: step.job }), Boolean(state.running));
  else if (step.done() && next?.open()) setButton("go", `Next: ${next.name}`, () => go(at + 1));
  if (step.job === "hits" && step.done() && !state.running) {
    setButton("again", "Start over", () => confirm("Start over? This replaces the new model and everything after it.") && post("start", { job: "hits" }));
  }
}

async function post(action, body = {}) {
  try {
    const response = await fetch(`/local/${action}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!response.ok) return false;
    state = await response.json();
    render();
    return true;
  } catch {
    connected = false;
    render();
    return false;
  }
}

// Listening
const jukebox = [];
let hit = null;
let listening = false, pairs = [], pair = 0, heard = new Set(), audio = null, source = null, playing = null, frame = 0;

function silence() {
  cancelAnimationFrame(frame);
  if (source) { source.onended = null; source.stop(); }
  source = playing = hit = null;
  for (const i of [0, 1]) $(`play${i}`).textContent = `Play ${"AB"[i]}`;
  for (const { button } of jukebox) button.setAttribute("aria-pressed", "false");
  $("jukebox").textContent = "Play all";
  $("skip").hidden = true;
  $("now").textContent = "Choose a tune to hear the original.";
}

function draw(index, share = 0) {
  const canvas = $(`view${index}`), context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  const { notes } = pairs[pair].songs[index];
  const end = Math.max(...notes.map((n) => n[1] + n[2]));
  for (const [voice, start, length, pitch] of notes) {
    const x = Math.floor((start / end) * canvas.width), y = voice === 3 ? 69 : Math.round(64 - ((pitch - 21) / 75) * 62);
    context.fillStyle = start / end < share ? "#fcfcfc" : VOICE_COLORS[voice];
    context.fillRect(x, y, voice === 3 ? 1 : Math.max(1, Math.floor((length / end) * canvas.width)), 2);
  }
}

function play(index) {
  const again = playing === index;
  silence();
  draw(0);
  draw(1);
  if (again) return;
  const { step, notes } = pairs[pair].songs[index];
  playing = index;
  const length = sound(step, notes, () => { silence(); draw(index); });
  const began = audio.currentTime;
  const follow = () => {
    draw(index, (audio.currentTime - began) / length);
    frame = requestAnimationFrame(follow);
  };
  follow();
  $(`play${index}`).textContent = `Stop ${"AB"[index]}`;
  heard.add(index);
  allow();
}

async function playHit(at) {
  audio ??= new AudioContext();
  audio.resume();
  silence();
  hit = at;
  shown = 0; // stay here when the tuning finishes in the meantime
  const { game, name, button } = jukebox[at];
  button.setAttribute("aria-pressed", "true");
  $("jukebox").textContent = "Stop";
  $("skip").hidden = false;
  $("now").textContent = `Playing: ${name}, from ${game}`;
  const query = new URLSearchParams({ game, tune: name });
  const notes = await fetch(`/local/hit?${query}`).then((r) => (r.ok ? r.json() : null), () => null);
  if (hit !== at) return;
  if (!notes) {
    silence();
    $("now").textContent = `${name} could not be played.`;
    return;
  }
  const most = 3 * 60 * 60; // three minutes of frames
  // With a step of 2 the synth counts in frames, so the original timing is kept exactly.
  sound(2, notes.filter((n) => n[1] < most), () => playHit((at + 1) % jukebox.length));
}

$("jukebox").onclick = () => (hit === null ? playHit(0) : silence());
$("skip").onclick = () => playHit((hit + 1) % jukebox.length);

function sound(step, notes, ended) {
  audio ??= new AudioContext();
  audio.resume();
  const synth = new Synth(audio.sampleRate, step);
  const bars = Array.from({ length: 1 + Math.max(...notes.map((n) => Math.floor(n[1] / 32))) }, () => []);
  for (const [voice, start, length, pitch, volume, duty, envelope] of notes) {
    bars[Math.floor(start / 32)].push({ voice, start: start % 32, length, pitch, volume, duty, envelope });
  }
  const parts = bars.map((bar) => synth.renderBar(bar));
  const buffer = audio.createBuffer(1, parts.reduce((sum, p) => sum + p.length, 0), audio.sampleRate);
  let offset = 0;
  for (const part of parts) {
    buffer.copyToChannel(part, 0, offset);
    offset += part.length;
  }
  source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  source.onended = ended;
  source.start();
  return buffer.duration;
}

function allow() {
  const ready = heard.size === 2;
  for (const id of ["pick0", "pick1", "same"]) $(id).disabled = !ready;
  $("back").disabled = pair === 0;
  $("pair").textContent = `Pair ${pair + 1} of ${pairs.length}.${ready ? "" : " Play both songs before choosing."}`;
}

function showPair() {
  silence();
  heard = new Set();
  draw(0);
  draw(1);
  allow();
}

async function openPairs() {
  if (listening) return;
  listening = true;
  for (const id of ["play0", "play1", "pick0", "pick1", "same", "back"]) $(id).disabled = true;
  $("pair").textContent = "Loading the songs...";
  const data = await fetch("/local/pairs").then((r) => r.json()).catch(() => null);
  if (!listening) return;
  if (!data?.pairs.length) {
    listening = false;
    $("pair").textContent = "The songs could not be loaded. Trying again...";
    setTimeout(render, 3000);
    return;
  }
  pairs = data.pairs;
  pair = Math.max(0, pairs.findIndex((p) => !data.done.includes(p.id)));
  $("play0").disabled = $("play1").disabled = false;
  showPair();
}

function closePairs() {
  if (listening) silence();
  listening = false;
}

async function choose(choice) {
  silence();
  const saved = await post("choice", { id: pairs[pair].id, choice });
  if (!saved) {
    $("pair").textContent = "That choice was not saved. Please try again.";
    return;
  }
  if (pair < pairs.length - 1) pair++;
  if (listening) showPair();
}

for (const i of [0, 1]) {
  $(`play${i}`).onclick = () => play(i);
  $(`pick${i}`).onclick = () => choose(i);
}
$("same").onclick = () => choose(null);
$("back").onclick = () => {
  pair--;
  showPair();
};

async function refresh() {
  const next = await fetch("/local/state").then((r) => (r.ok ? r.json() : null), () => null);
  const changed = connected !== Boolean(next) || JSON.stringify(next) !== JSON.stringify(state);
  connected = Boolean(next);
  if (next) state = next;
  if (!state) $("title").textContent = "The studio is not answering";
  else if (changed) render();
}
await refresh();
setInterval(refresh, 2000);
