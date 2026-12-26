import { Controls, VALID } from "./controls.js?v=3";
import { bpmToTempo, interpret } from "./prompt.js?v=3";
import { FAVOURITES, inventSeveral } from "./ideas.js?v=3";
import { randomFrom } from "./engine.js?v=3";
import { Scene } from "./scene.js?v=3";
import { Sheet } from "./sheet.js?v=3";
import { toWav } from "./synth.js?v=3";

const $ = (id) => document.getElementById(id);
const BARS = 16;
const CHRISTMAS = "Christmas 1986";

const scene = new Scene($("scene"));
const worker = new Worker("worker.js?v=3", { type: "module" });

let games = {}, learned = {}, isReady = false;
const wordsLoaded = fetch("words.json?v=3").then((r) => (r.ok ? r.json() : {})).then((table) => (learned = table), () => {}); // optional
let audio = null, output = null;
let song = null; // the song being composed or played
let requests = 0;

const status = (text) => ($("status").textContent = text);
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0];
const words = () => $("prompt").value.trim() || $("prompt").placeholder;

// What the next press of Play will use. The seed is drawn in advance, so the settings on screen are
// exactly the ones the song gets, including those left to chance.
const next = { seed: newSeed(), byHand: {}, guess: null, controls: null, played: false, sampling: {} };

// Links made before version 2 were sampled more cautiously. They keep that, so they keep their song.
const VERSION = "2";
const FIRST_SAMPLING = { temperature: 0.95, topP: 0.95 };

const sheet = new Sheet($("sheet"), $("ticker"), BARS);
const settings = new Controls($("settings"), (name, value) => {
  next.byHand[name] = value;
  refresh();
  if (song && !song.stopped) play();
});

function refresh() {
  const before = next.guess;
  const guess = (next.guess = interpret(words(), { games, learned, random: randomFrom(next.seed) }));
  const fromText = { scene: guess.scene, mode: guess.mode, energy: guess.energy, tempo: String(bpmToTempo(guess.bpm)), ...guess.traits };
  // The latest wish wins: new words take back a setting that was changed by hand.
  for (const name of guess.decided) {
    if (before && next.text !== words() && before.values[name] !== fromText[name]) delete next.byHand[name];
    if (next.byHand[name] === fromText[name]) delete next.byHand[name]; // the words already say so
  }
  guess.values = fromText;
  next.text = words();
  next.controls = { length: "long", ...fromText, ...next.byHand };
  next.controls.key = `${guess.tonic}_${next.controls.mode}`;
  settings.show(next.controls, guess.decided, next.byHand);
  if (!song || song.stopped) scene.setMood(place());
}

const place = () => (/christmas|xmas|1986/i.test(words()) ? "christmas" : next.controls.scene);

function heard() {
  const { understood } = next.guess;
  return understood.length ? `Your words: ${understood.slice(0, 6).join(", ")}` : "No known words yet, so this one is a surprise";
}

function redraw() {
  next.seed = newSeed();
  next.sampling = {};
  next.played = false;
}

function chip(text, onclick) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.disabled = !isReady;
  button.onclick = onclick;
  return button;
}

function offer(ideas) {
  const fresh = chip("New ideas", () => {
    offer(inventSeveral(3));
    $("ideas").firstChild.focus();
  });
  fresh.id = "fresh";
  $("ideas").replaceChildren(fresh, ...ideas.map((idea) => chip(idea, () => {
    $("prompt").value = idea;
    next.byHand = {};
    if (next.played) redraw();
    refresh();
    play();
  })));
}
offer(FAVOURITES.slice(0, 3));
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

function play() {
  if (!isReady) return;
  stop();
  // Browsers only allow sound after a click or key press, which is what brought us here.
  audio ??= new AudioContext();
  audio.resume();
  output = audio.createGain();
  output.gain.value = 0.9;
  output.connect(audio.destination);

  const { seed, controls, sampling } = next;
  next.played = true;
  song = {
    id: ++requests, text: words(), controls, seed, sampling, count: 0,
    bars: [], notes: [], times: [], next: 0, loops: 0, finished: false, began: performance.now(),
  };
  sheet.clear(BARS);
  $("player").hidden = false;
  $("save").disabled = true;
  $("link").value = linkTo(song);
  scene.setMood(place());
  measure();
  $("status").setAttribute("aria-busy", "true"); // spares screen readers the running count
  status("Writing...");
  worker.postMessage({ type: "compose", id: song.id, controls, seed, bars: BARS, sampleRate: audio.sampleRate, ...sampling });
}
worker.onmessage = async ({ data }) => {
  if (data.type === "loading") {
    status(`Loading the composer... ${Math.round(data.share * 100)}%`);
  } else if (data.type === "ready") {
    ({ games } = data);
    await wordsLoaded;
    isReady = true;
    $("play").disabled = false;
    $("play").textContent = "Play";
    for (const button of $("ideas").children) button.disabled = false;
    status("Type, and watch the settings follow your words.");
    openSharedLink();
  } else if (data.type === "error") {
    $("play").textContent = "Offline";
    status(`The composer could not load (${data.message}). Reload the page to try again.`);
  } else if (song && data.id === song.id) {
    if (data.type === "tokens") {
      song.count = data.count;
      sheet.add(data.tokens, data.notes);
      status(`Writing token ${data.count}...`);
    } else if (data.type === "bar") {
      song.bars.push(data.audio);
      song.notes.push(data.notes);
    } else if (data.type === "done") {
      song.finished = true;
      $("save").disabled = false;
      const seconds = ((performance.now() - song.began) / 1000).toFixed(1);
      sheet.finish(data.bars);
      $("status").removeAttribute("aria-busy");
      status(`Written just now: ${song.count.toLocaleString("en")} tokens in ${seconds} seconds.`);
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
  let climb = null, spot = null;
  if (song && !song.stopped && song.times.length) {
    const time = audio.currentTime - (audio.outputLatency || 0);
    const bar = song.times.find((b) => time < b.end) ?? song.times.at(-1);
    const within = Math.min(0.999, Math.max(0, (time - bar.start) / (bar.end - bar.start)));
    climb = bar.floor + within;
    spot = bar.index + within;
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
  if (song && !song.stopped) sheet.draw(spot, !song.finished, now / 1000);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

function measure() {
  const top = $("panel").getBoundingClientRect().top;
  scene.setPanel(Math.max(0, innerHeight - top));
}
new ResizeObserver(measure).observe($("panel"));
addEventListener("resize", measure);

$("prompt").oninput = () => {
  if (next.played) redraw();
  refresh();
  if (isReady) status(heard());
};
$("form").onsubmit = (event) => {
  event.preventDefault();
  $("prompt").blur();
  if (/\brambo\b/i.test($("prompt").value)) return location.assign("rambo.html"); // a true story
  if (next.played) redraw();
  refresh();
  play();
};
$("again").onclick = () => {
  const { length, key, ...same } = song.controls;
  next.byHand = { ...same };
  redraw();
  refresh();
  play();
};
$("stop").onclick = () => {
  stop();
  $("player").hidden = true;
  showLink(false);
  refresh();
  status("Stopped. What should we play next?");
};

function linkTo({ text, seed, controls, sampling }) {
  const { length, key, ...shown } = controls;
  if (sampling !== FIRST_SAMPLING) shown.v = VERSION;
  return `${location.origin}${location.pathname}#${new URLSearchParams({ q: text, seed, ...shown })}`;
}

function showLink(open) {
  $("share-box").hidden = !open;
  $("share").setAttribute("aria-expanded", open);
  $("copy").textContent = "Copy";
}
$("share").onclick = () => {
  const open = $("share-box").hidden;
  showLink(open);
  if (open) $("link").select();
};
$("link").onfocus = () => $("link").select();
$("copy").onclick = async () => {
  $("link").select();
  try {
    await navigator.clipboard.writeText($("link").value);
    $("copy").textContent = "Copied!";
    setTimeout(() => ($("copy").textContent = "Copy"), 2000);
  } catch {
    status("Your browser blocked copying. The link is selected, so copy it from the box.");
  }
};

$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(toWav(song.bars, audio.sampleRate));
  link.download = `chipclimber-${song.text.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40)}.wav`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};

function openSharedLink() {
  const query = new URLSearchParams(location.hash.slice(1));
  if (location.hash === "#christmas") $("prompt").value = CHRISTMAS;
  if (query.has("seed")) {
    $("prompt").value = (query.get("q") ?? "").slice(0, 160);
    next.seed = Number(query.get("seed")) >>> 0;
    if (query.get("v") !== VERSION) next.sampling = FIRST_SAMPLING;
    for (const [name, allowed] of Object.entries(VALID)) {
      if (allowed.includes(query.get(name))) next.byHand[name] = query.get(name);
    }
  }
  refresh();
  if (query.has("seed")) status("Someone sent you a song. Press Play to hear it.");
  else if (location.hash === "#christmas") status("Press Play. Player 2 is ready.");
}
refresh();
