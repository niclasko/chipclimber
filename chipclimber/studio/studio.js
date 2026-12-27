// The studio page: shows the saved progress of each step and starts, pauses or continues it.
import "/fluent.min.js";
import { CLIMBERS, SHARED, STAND } from "/scene.js";
import { Synth } from "/synth.js";

const $ = (id) => document.getElementById(id);
const VOICE_COLORS = ["#f8b800", "#58d854", "#3cbcfc", "#f85898"];
const REPORT = {
  "score": "Overall score", "  theme": "Bars that bring back a melody", "  motif": "Short figures that return", "score, weakest 10%": "Score of the weakest songs", "variety": "Variety between songs",
  "copied phrases": "Copied melody", "key as asked": "Right key", "  stuck": "Stuck on a few notes", "  static": "Longest stretch without change",
};
const percent = (x) => `${Math.round(x * 100)}%`;

let state = null, shown = null, connected = true;

const learned = () => state.tune?.log.at(-1)?.step ?? 0;

function timeLeft() {
  if (state.seconds_left == null) return "Working out how long this takes...";
  const minutes = Math.max(1, Math.round(state.seconds_left / 60));
  return `About ${minutes} minute${minutes > 1 ? "s" : ""} left`;
}

// Every step says whether it can be opened, whether it is finished, and what to show.
const STEPS = [
  {
    name: "Write songs", job: "pool",
    open: () => true,
    done: () => state.pool.done >= state.pool.total,
    note: () => `${state.pool.done * state.pool.each} of ${state.pool.total * state.pool.each} songs`,
    share: () => state.pool.done / state.pool.total,
    text: () => (state.pool.done >= state.pool.total ? "All songs are written."
      : `The model writes ${state.pool.each} songs for each of ${state.pool.total} requests, so the good ones can be told from the bad. You can start listening once ${state.pool.enough * state.pool.each} are ready.`),
  },
  {
    name: "Listen and choose", set: "taste",
    open: () => state.pool.done >= state.pool.enough,
    done: () => state.taste.done >= state.taste.total,
    note: () => `${state.taste.done} of ${state.taste.total} pairs`,
    text: () => "Both songs were written for the same request. Choose the one you would rather hear again, and trust your first feeling.",
    finished: () => "Thank you! Your choices now help decide what counts as a good song.",
  },
  {
    name: "Learn", job: "tune",
    open: () => state.pool.done >= state.pool.enough && state.taste.done > 0,
    done: () => Boolean(state.tune?.finished),
    note: () => (!state.tune ? "not started" : state.tune.finished ? "finished" : `${learned()} of ${state.tune.steps} steps`),
    share: () => (state.tune ? learned() / state.tune.steps : 0),
    text: () => {
      if (!state.tune?.finished) return "The model learns to prefer the better songs, while practising on real ones so that it stays musical. The current model is kept.";
      return state.tune.saved ? "Finished. The new model is saved next to the current one."
        : "The model drifted too far from real music, so nothing was kept. More choices in step 2 may help.";
    },
  },
  {
    name: "Compare", job: "compare",
    open: () => Boolean(state.tune?.finished && state.tune.saved),
    done: () => Boolean(state.report),
    note: () => (state.report ? "finished" : state.running === "compare" ? "a few minutes" : "not started"),
    text: () => (state.report ? "Averages over 120 new songs from each model, for the same requests." : "The old and the new model write songs for the same new requests, and both are measured."),
  },
  {
    name: "Blind final", set: "final",
    open: () => Boolean(state.report),
    done: () => Boolean(state.final?.tally),
    note: () => (state.final ? `${state.final.done} of ${state.final.total} pairs` : "not started"),
    text: () => "One song is from the old model and one from the new. You will see which won when you have judged them all.",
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

function drawMountain() {
  const share = STEPS.map((s) => (s.done() ? 1 : s.share && s.open() ? s.share() : 0));
  const step = share.findIndex((x) => x < 1);
  const climbed = step < 0 ? 5 : step + Math.min(0.75, share[step]);
  let svg = "";
  for (let i = 0; i <= 5; i++) {
    const x = i * 40, y = 52 - i * 7;
    svg += `<rect x="${x}" y="${y}" width="40" height="${62 - y}" fill="#132056"/>`;
    for (let b = 0; b < 5; b++) svg += `<rect x="${x + b * 8}" y="${y}" width="7" height="4" fill="${i <= climbed ? "#7fd4ff" : "#24357f"}"/>`;
  }
  svg += `<rect x="230" y="1" width="1" height="16" fill="#fcfcfc"/><rect x="231" y="1" width="8" height="6" fill="${climbed >= 5 ? "#58d854" : "#e45c10"}"/>`;
  const x = Math.round(climbed * 40 + 1), y = 52 - Math.floor(climbed) * 7 - 13;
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
    : state.failed ? `This step stopped unexpectedly (${state.failed.message}). Your progress is saved, so you can continue.` : "";
  $("problem").hidden = !problem;
  $("problem-text").textContent = problem;
  $("title").textContent = step.name;
  const waiting = step.job && !busy && !step.done() && state.running;
  $("text").textContent = (step.set && step.done() ? step.finished() : step.text())
    + (waiting ? " Another step is running, so wait for it or pause it first." : "");

  $("work").hidden = !step.job || (!busy && (step.done() || !step.share?.()));
  if (busy && !step.share) $("bar").removeAttribute("value");
  else $("bar").setAttribute("value", Math.round((step.share?.() ?? 0) * 100));
  $("progress").textContent = !busy ? `Paused at ${step.note()}` : step.share ? `${step.note()}. ${timeLeft()}` : "Writing and measuring songs...";

  $("listen").hidden = !step.set || step.done();
  if (step.set && !step.done()) openSet(step.set); else closeSet();

  $("report").hidden = !(step.job === "compare" && state.report);
  if (!$("report").hidden) {
    const rows = Object.entries(REPORT).map(([key, name]) => `<tr><th scope="row">${name}</th><td>${percent(state.report.old[key])}</td><td>${percent(state.report.new[key])}</td></tr>`);
    $("report").innerHTML = `<thead><tr><th scope="col">Measure</th><th scope="col">Old</th><th scope="col">New</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  $("go").hidden = $("again").hidden = true;
  if (busy) setButton("go", "Pause", () => post("stop"));
  else if (step.job && !step.done()) setButton("go", step.share?.() ? "Continue" : "Start", () => post("start", { job: step.job }), Boolean(state.running));
  else if (step.done() && next?.open()) setButton("go", `Next: ${next.name}`, () => go(at + 1));
  if (step.job === "pool" && !step.done() && next.open()) setButton("again", `Go to: ${next.name}`, () => go(at + 1));
  if (step.job === "tune" && step.done() && !state.running) {
    setButton("again", "Learn again", () => confirm("Learn again from the start? This replaces the current result.") && post("start", { job: "tune", fresh: true }));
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
let openName = null, pairs = [], pair = 0, heard = new Set(), audio = null, source = null, playing = null, frame = 0;

function silence() {
  cancelAnimationFrame(frame);
  if (source) { source.onended = null; source.stop(); }
  source = playing = null;
  for (const i of [0, 1]) $(`play${i}`).textContent = `Play ${"AB"[i]}`;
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
  audio ??= new AudioContext();
  audio.resume();
  const { step, notes } = pairs[pair].songs[index];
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
  playing = index;
  source.buffer = buffer;
  source.connect(audio.destination);
  source.onended = () => { silence(); draw(index); };
  source.start();
  const began = audio.currentTime;
  const follow = () => {
    draw(index, (audio.currentTime - began) / buffer.duration);
    frame = requestAnimationFrame(follow);
  };
  follow();
  $(`play${index}`).textContent = `Stop ${"AB"[index]}`;
  heard.add(index);
  allow();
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

async function openSet(name) {
  if (openName === name) return;
  openName = name;
  for (const id of ["play0", "play1", "pick0", "pick1", "same", "back"]) $(id).disabled = true;
  $("pair").textContent = "Picking songs for you. The first time, this can take a minute.";
  const data = await fetch(`/local/pairs/${name}`).then((r) => r.json()).catch(() => null);
  if (openName !== name) return;
  if (!data?.pairs.length) {
    openName = null;
    $("pair").textContent = "The songs could not be loaded. Trying again...";
    setTimeout(render, 3000);
    return;
  }
  pairs = data.pairs;
  pair = Math.max(0, pairs.findIndex((p) => !data.done.includes(p.id)));
  $("play0").disabled = $("play1").disabled = false;
  showPair();
}

function closeSet() {
  if (openName) silence();
  openName = null;
}

async function choose(choice) {
  silence();
  const saved = await post("choice", { set: openName, id: pairs[pair].id, choice });
  if (!saved) {
    $("pair").textContent = "That choice was not saved. Please try again.";
    return;
  }
  if (pair < pairs.length - 1) pair++;
  if (openName) showPair();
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
