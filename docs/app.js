import { Controls, STORY, VALID } from "./controls.js?v=15";
import { bpmToTempo, interpret } from "./prompt.js?v=15";
import { FAVOURITES, inventSeveral } from "./ideas.js?v=15";
import { Game } from "./game.js?v=15";
import { randomFrom } from "./engine.js?v=15";
import { CLIMBERS, SHARED, STAND, Scene } from "./scene.js?v=15";
import { Sheet } from "./sheet.js?v=15";
import { byId, CARTRIDGES } from "./cartridges.js?v=15";
import { Console } from "./console.js?v=15";
import { anyPlayer, call, myPlayer, playerOf, remember, titleFor, titleOf } from "./social.js?v=15";
import { toWav } from "./synth.js?v=15";

const $ = (id) => document.getElementById(id);
const BARS = 16;
const CHRISTMAS = "Christmas 1986";

const scene = new Scene($("scene"));
const worker = new Worker("worker.js?v=15", { type: "module" });

let games = {}, learned = {}, isReady = false;
const wordsLoaded = fetch("words.json?v=15").then((r) => (r.ok ? r.json() : {})).then((table) => (learned = table), () => {}); // optional
let audio = null, output = null;
let song = null; // the song being composed or played
let requests = 0;

const status = (text) => ($("status").textContent = text);
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0];
const words = () => $("prompt").value.trim() || $("prompt").placeholder;

// What the next press of Play will use. The seed is drawn in advance, so the settings on screen are
// exactly the ones the song gets, including those left to chance.
const next = { seed: newSeed(), byHand: {}, guess: null, controls: null, played: false, sampling: {}, cart: null, tonic: null };
const loaded = new Set();

let inserted = null; // the last cartridge that loaded
const machine = new Console(
  { button: $("console"), screen: $("console-screen"), name: $("cart-name"), shelf: $("shelf"), list: $("carts") },
  (id) => {
    choose(byId(id));
    if (song && !song.stopped) play(); // the same request, so the two can be compared
  },
);
function choose(cart) {
  next.cart = cart;
  machine.insert(cart);
  machine.busy = !loaded.has(cart.id);
  worker.postMessage({ type: "load", cart: cart.id });
  if (isReady && !machine.busy) status(cart.line);
  refresh();
}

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
  const guess = (next.guess = interpret(words(), { games, learned, random: randomFrom(next.seed), story: next.cart?.story }));
  const fromText = { scene: guess.scene, mode: guess.mode, energy: guess.energy, tempo: String(bpmToTempo(guess.bpm)), ...guess.traits };
  // The latest wish wins: new words take back a setting that was changed by hand.
  for (const name of guess.decided) {
    if (before && next.text !== words() && before.values[name] !== fromText[name]) delete next.byHand[name];
    if (next.byHand[name] === fromText[name]) delete next.byHand[name]; // the words already say so
  }
  guess.values = fromText;
  next.text = words();
  next.controls = { length: "long", ...fromText, ...next.byHand };
  if (!next.cart?.story) for (const name of STORY) delete next.controls[name];
  next.controls.key = `${next.tonic ?? guess.tonic}_${next.controls.mode}`;
  settings.show(next.controls, guess.decided, next.byHand, next.cart?.story);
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
  next.tonic = null;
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

  const { seed, controls, sampling, cart, tonic } = next;
  next.played = true;
  song = {
    id: ++requests, text: words(), controls, seed, sampling, cart, tonic, count: 0,
    bars: [], notes: [], times: [], next: 0, loops: 0, finished: false, began: performance.now(),
  };
  sheet.clear(BARS);
  scene.game = null;
  if (players) {
    setPlayers(players);
    document.activeElement?.blur(); // Space should jump, not press Play again
  }
  $("player").hidden = false;
  $("save").disabled = $("add").disabled = true;
  $("link").value = `♪ ${song.text}: ${linkTo(song)}`; // apps that shorten links hide the words in them
  scene.setMood(place());
  measure();
  $("status").setAttribute("aria-busy", "true"); // spares screen readers the running count
  status("Writing...");
  worker.postMessage({ type: "compose", id: song.id, cart: cart.id, controls, seed, bars: BARS, sampleRate: audio.sampleRate, ...sampling });
}
worker.onmessage = async ({ data }) => {
  if (data.type === "loading") {
    if (data.cart === next.cart.id) status(`Loading the composer... ${Math.round(data.share * 100)}%`);
  } else if (data.type === "ready") {
    inserted = byId(data.cart);
    loaded.add(data.cart);
    if (data.cart === next.cart.id) machine.busy = false;
    if (song && !song.bars.length) song.began = performance.now(); // the download is not writing time
    if (isReady) {
      if (data.cart === next.cart.id && (!song || song.stopped)) status(next.cart.line);
      return;
    }
    ({ games } = data);
    await wordsLoaded;
    isReady = true;
    $("play").disabled = false;
    $("play").textContent = "Play";
    for (const button of $("ideas").children) button.disabled = false;
    status("Type, and watch the settings follow your words.");
    openSharedLink();
  } else if (data.type === "error" && inserted) {
    if (data.cart !== next.cart.id) return;
    if (song && !song.stopped) stop();
    choose(inserted);
    status(`That cartridge could not load (${data.message}). Back to ${inserted.name}.`);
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
      $("add").disabled = song.sampling === FIRST_SAMPLING; // the jukebox only knows the current way of drawing notes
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

// The bar being heard right now, and how far into it we are.
function heardNow() {
  if (!song || song.stopped || !song.times.length) return null;
  const now = audio.currentTime - (audio.outputLatency || 0);
  const bar = song.times.find((b) => now < b.end) ?? song.times.at(-1);
  const within = Math.min(0.999, Math.max(0, (now - bar.start) / (bar.end - bar.start)));
  return { now, bar, within, position: bar.floor + within };
}

let players = 0; // 0 means just listening
function setUpGame() {
  const { notes, controls } = song;
  const barSeconds = song.bars[0].length / audio.sampleRate;
  scene.game = song.game = new Game({
    players, energy: controls.energy, barSeconds,
    notesAt: (floor) => notes[song.finished ? floor % song.bars.length : floor],
  });
}

function setPlayers(count) {
  players = count;
  scene.game = null;
  if (song) song.game = null;
  $("climb").setAttribute("aria-expanded", count > 0);
  $("climb").textContent = count ? "Back to the music" : "Climb along";
  $("players").hidden = $("score").hidden = !count;
  $("score").textContent = "Get ready";
  document.body.classList.toggle("climbing", count > 0);
  measure();
  $("hint").textContent = !count ? "" : count === 1
    ? "Jump for the crystals: Space, or tap the mountain."
    : "Player 1: A, or tap left. Player 2: L, or tap right.";
}

function jump(player) {
  const heard = heardNow();
  if (!song?.game || !heard || player >= players) return;
  if (song.game.jump(player, heard.position, heard.now)) caught(player, null, heard.position);
}

function caught(player, crystal, position) {
  scene.sparkle(player, position);
  if (crystal) ping(crystal.pitch + 12);
}

// A quiet echo of the caught note, so it always fits the song.
function ping(pitch) {
  const source = audio.createOscillator(), gain = audio.createGain();
  source.type = "square";
  source.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
  gain.gain.setValueAtTime(0.05, audio.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + 0.12);
  source.connect(gain).connect(output);
  source.start();
  source.stop(audio.currentTime + 0.12);
}

$("climb").onclick = () => {
  setPlayers(players ? 0 : Number(document.querySelector("[name=players]:checked").value));
  $("climb").blur(); // otherwise Space would press the button instead of jumping
};
for (const radio of document.querySelectorAll("[name=players]")) {
  radio.onchange = () => {
    setPlayers(Number(radio.value));
    radio.blur();
  };
}
addEventListener("keydown", (event) => {
  if (!players || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  if (document.activeElement !== document.body) return; // typing or using a control
  const player = { Space: 0, KeyA: 0, KeyL: 1 }[event.code];
  if (player === undefined) return;
  event.preventDefault();
  jump(player);
});
addEventListener("pointerdown", (event) => {
  if (!players || event.target.closest("#panel, footer")) return;
  jump(players === 2 && event.clientX > innerWidth / 2 ? 1 : 0);
});

let previous = performance.now(), shownLoop = 0;
function frame(now) {
  const delta = Math.min(0.1, (now - previous) / 1000);
  previous = now;
  let climb = null, spot = null;
  const heard = heardNow();
  if (heard) {
    const { bar, within } = heard;
    climb = heard.position;
    if (players && !song.game) setUpGame();
    const game = song.game;
    if (game) {
      scene.now = heard.now;
      for (const [crystal, player] of game.update(climb, heard.now)) caught(player, crystal, climb);
      if (game.total && $("score").textContent !== game.score()) $("score").textContent = game.score();
    }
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
        $("banner").textContent = song.game?.total ? `Summit! ${song.game.score()}` : `Summit! Loop ${bar.loop + 1}`;
        song.game?.reset();
        $("banner").hidden = false;
        setTimeout(() => ($("banner").hidden = true), 2600);
      }
    }
  }
  scene.draw(now / 1000, delta, climb);
  machine.draw(now);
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
  setPlayers(0);
  $("player").hidden = true;
  showLink(false);
  refresh();
  status("Stopped. What should we play next?");
};

function linkTo({ text, seed, controls, sampling, cart, tonic }) {
  const { length, key, ...shown } = controls;
  if (sampling !== FIRST_SAMPLING) shown.v = VERSION;
  if (cart !== CARTRIDGES[0]) shown.cart = cart.id;
  if (tonic !== null) shown.tonic = tonic; // jukebox titles do not say the key, so the link does
  return `${location.origin}${location.pathname}#${new URLSearchParams({ q: text, seed, ...shown })}`;
}

function showLink(open) {
  $("share-box").hidden = !open;
  $("share").setAttribute("aria-expanded", open);
  $("copy").textContent = "Copy";
}
function selectLink() {
  $("link").focus({ preventScroll: true });
  $("link").setSelectionRange(0, $("link").value.length); // select() alone is not enough on iOS
}
$("share").onclick = () => {
  const open = $("share-box").hidden;
  showLink(open);
  if (!open) return;
  selectLink();
  $("share-box").scrollIntoView({ block: "nearest" }); // on a phone it opens below the screen
};
$("link").onclick = selectLink;
$("copy").onclick = async () => {
  selectLink();
  // Browsers inside other apps often block the modern way, so the old one goes first, while the tap still counts.
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {}
  try {
    await navigator.clipboard.writeText($("link").value);
    copied = true;
  } catch {}
  $("copy").textContent = copied ? "Copied!" : "Copy";
  if (copied) setTimeout(() => ($("copy").textContent = "Copy"), 2000);
  else status("Copying is blocked here. Hold a finger on the link and choose Copy.");
};
// Phones have a share menu of their own, with messages, mail and copy in it.
$("send").hidden = !navigator.share || !matchMedia("(pointer: coarse)").matches;
$("send").onclick = () => navigator.share({ text: $("link").value }).catch((error) => {
  if (error.name !== "AbortError") status("The share menu did not open. Use Copy instead.");
});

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
  if (query.has("seed") || query.has("like")) {
    $("prompt").value = (query.get("q") ?? query.get("like") ?? "").slice(0, 160);
    if (query.has("seed")) {
      next.seed = Number(query.get("seed")) >>> 0;
      if (query.get("v") !== VERSION) next.sampling = FIRST_SAMPLING;
      if (/^([0-9]|1[01])$/.test(query.get("tonic"))) next.tonic = Number(query.get("tonic"));
    }
    for (const [name, allowed] of Object.entries(VALID)) {
      if (allowed.includes(query.get(name))) next.byHand[name] = query.get(name);
    }
  }
  next.text = words(); // the link's settings stand, even where its words suggest otherwise
  refresh();
  if (query.has("seed")) status("Someone sent you a song. Press Play to hear it.");
  else if (query.has("like")) status("Settings borrowed from that song. Press Play for a new one.");
  else if (location.hash === "#christmas") status("Press Play. Player 2 is ready.");
}
refresh();
choose(byId(new URLSearchParams(location.hash.slice(1)).get("cart")));

// The About box: Player 2 on a character card.
const portrait = $("portrait").getContext("2d");
STAND.forEach((row, y) => [...row].forEach((key, x) => {
  if (key === ".") return;
  portrait.fillStyle = { ...SHARED, ...CLIMBERS[1] }[key];
  portrait.fillRect(x + 2, y + 2, 1, 1);
}));
$("about-open").onclick = () => $("about").showModal();

// The jukebox gets the song's settings, and a title and name from fixed lists. Never the typed words.
const adding = { song: null, title: 0, player: 0 };
function showNames() {
  $("song-title").textContent = titleOf(adding.title);
  $("player-name").textContent = playerOf(adding.player);
}
$("add").onclick = () => {
  Object.assign(adding, { song, title: titleFor(song.controls), player: myPlayer() });
  showNames();
  $("adding-note").textContent = "Everyone will be able to play it and give it a star. Only the settings and these names are shared, never what you typed.";
  $("put-in").hidden = $("retitle").hidden = $("rename").hidden = false;
  $("put-in").disabled = false;
  $("to-jukebox").hidden = true;
  $("adding").showModal();
};
$("retitle").onclick = () => {
  adding.title = titleFor(adding.song.controls);
  showNames();
};
$("rename").onclick = () => {
  adding.player = remember("player", anyPlayer());
  showNames();
};
$("put-in").onclick = async () => {
  const { seed, cart, controls: { length, key, ...settings } } = adding.song;
  $("put-in").disabled = true;
  $("adding-note").textContent = "Putting it in...";
  try {
    const { already } = await call("/songs", {
      seed, cart: cart.id, title: adding.title, player: adding.player, settings: { ...settings, tonic: key.split("_")[0] },
    });
    $("adding-note").textContent = already ? "This song is already in the jukebox." : "It is in! Now others can hear it.";
    $("put-in").hidden = $("retitle").hidden = $("rename").hidden = true;
    $("to-jukebox").hidden = false;
  } catch (error) {
    $("put-in").disabled = false;
    $("adding-note").textContent = `That did not work. ${error.name === "Error" ? error.message : "The jukebox is not answering. Try again later."}`;
  }
};
for (const name of ["about", "shelf", "adding"]) {
  const box = $(name);
  $(`${name}-close`).onclick = () => box.close();
  // These must not return false, which would switch off links and keys inside the box.
  box.onkeydown = (event) => {
    if (event.key === "Escape") box.close();
  };
  box.onclick = (event) => {
    if (event.target === box) box.close(); // a click outside the box
  };
}
