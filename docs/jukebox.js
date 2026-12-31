// Plays the songs visitors put in the jukebox. Only settings are stored, so every song is composed again here.
import { byId, CARTRIDGES } from "./cartridges.js?v=16";
import { drawCartridge } from "./console.js?v=16";
import { tempoToBpm } from "./prompt.js?v=16";
import { call, playerOf, remember, titleOf } from "./social.js?v=16";

const $ = (id) => document.getElementById(id);
const BARS = 16, ROUNDS = 2; // each song plays twice, then the next one starts
const STAR = '<svg viewBox="0 0 9 9" width="18" height="18" aria-hidden="true" shape-rendering="crispEdges"><path fill="currentColor" d="M4 0h1v2h1v1h3v1H8v1H7v2h1v2H6V8H5V7H4v1H3v1H1V7h1V5H1V4H0V3h3V2h1z"/></svg>';

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}
function art(cartridge) {
  const canvas = element("canvas", { width: 20, height: 24 });
  canvas.setAttribute("aria-hidden", "true");
  drawCartridge(canvas.getContext("2d"), cartridge, 0, 0);
  return canvas;
}

let songs = [], audio = null, output = null, current = null, requests = 0;
const worker = new Worker("worker.js?v=16", { type: "module" });

function silence() {
  worker.postMessage({ type: "stop", id: ++requests });
  output?.disconnect();
  output = current = null;
  $("now").hidden = true;
  mark();
}
function mark() {
  for (const row of $("songs").children) {
    const on = current?.song.id === Number(row.dataset.id);
    row.classList.toggle("on", on);
    row.querySelector(".play").textContent = on ? "Stop" : "Play";
  }
}

function play(song) {
  silence();
  audio ??= new AudioContext();
  audio.resume();
  output = audio.createGain();
  output.gain.value = 0.9;
  output.connect(audio.destination);
  const { tonic, ...settings } = song.settings;
  const controls = { length: "long", ...settings, key: `${tonic}_${settings.mode}` };
  current = { id: ++requests, song, bars: [], next: 0, end: 0, round: 0, finished: false, began: performance.now() };
  worker.postMessage({ type: "compose", id: current.id, cart: song.cart, controls, seed: song.seed, bars: BARS, sampleRate: audio.sampleRate });
  $("playing").textContent = `Composing ${titleOf(song.title)}...`;
  $("now").hidden = false;
  mark();
}

worker.onmessage = ({ data }) => {
  if (!current) return;
  if (data.type === "loading" && data.cart === current.song.cart) {
    $("playing").textContent = `Loading ${byId(data.cart).name}... ${Math.round(data.share * 100)}%`;
  } else if (data.type === "ready") {
    current.began = performance.now();
    $("playing").textContent = `Composing ${titleOf(current.song.title)}...`;
  } else if (data.type === "error" && data.cart === current.song.cart) {
    silence();
    $("found").textContent = "The cartridge could not load. Check your connection and try again.";
  } else if (data.id === current.id) {
    if (data.type === "bar") current.bars.push(data.audio);
    if (data.type === "done") current.finished = true;
    schedule();
  }
};

// Starts once enough is ready that composing stays ahead of playback.
function canBegin({ bars, finished, began }) {
  if (finished) return bars.length > 0;
  if (bars.length < 2) return false;
  const perBar = (performance.now() - began) / 1000 / bars.length;
  const barLength = bars[0].length / audio.sampleRate;
  return bars.length * barLength > (BARS - bars.length) * (perBar - barLength) + 0.5;
}
function schedule() {
  const c = current;
  if (!c || (!c.end && !canBegin(c))) return;
  if (!c.end) $("playing").textContent = `Now playing: ${titleOf(c.song.title)}, by ${playerOf(c.song.player)}`;
  while (c.end < audio.currentTime + 3) {
    if (c.next >= c.bars.length) {
      if (!c.finished) return;
      if (c.round + 1 >= ROUNDS) {
        if (audio.currentTime > c.end) {
          const at = songs.findIndex(({ id }) => id === c.song.id);
          if (songs.length > 1) play(songs[(at + 1) % songs.length]);
          else silence();
        }
        return;
      }
      c.round++;
      c.next = 0;
    }
    const samples = c.bars[c.next++];
    const buffer = audio.createBuffer(1, samples.length, audio.sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(output);
    const at = Math.max(c.end, audio.currentTime + 0.05);
    source.start(at);
    c.end = at + buffer.duration;
  }
}
setInterval(schedule, 250);

const starred = new Set(remember("stars") ?? []);
function starButton(song) {
  const button = element("button", { type: "button", className: "star" });
  const show = () => {
    const mine = starred.has(song.id);
    button.innerHTML = STAR;
    button.append(` ${song.stars}`);
    button.setAttribute("aria-pressed", mine);
    button.setAttribute("aria-label", `${titleOf(song.title)}: ${song.stars} stars. ${mine ? "You gave one" : "Give a star"}`);
  };
  button.onclick = async () => {
    if (starred.has(song.id)) return;
    starred.add(song.id);
    song.stars++;
    show();
    try {
      ({ stars: song.stars } = await call(`/songs/${song.id}/star`, {}));
      remember("stars", [...starred].slice(-2000));
    } catch (error) {
      starred.delete(song.id);
      song.stars--;
      $("found").textContent = `The star did not get through. ${error.message}`;
    }
    show();
  };
  show();
  return button;
}

function songRow(song) {
  const { settings, seed, cart } = song;
  const name = titleOf(song.title), cartridge = byId(cart);
  const facts = [settings.mode === "major" ? "happy" : "sad", `${Math.round(tempoToBpm(Number(settings.tempo)))} bpm`, settings.energy, cartridge.name];
  const chosen = Object.fromEntries(Object.entries(settings).filter(([, value]) => value !== "any"));
  const query = new URLSearchParams({ q: name, seed, ...chosen, v: 2, ...(cartridge === CARTRIDGES[0] ? {} : { cart }) });
  const row = element("li", {}, art(cartridge),
    element("div", { className: "what" },
      element("span", { className: "title", textContent: name }),
      element("span", { className: "facts", textContent: `by ${playerOf(song.player)}` }),
      element("span", { className: "facts", textContent: facts.join(", ") }),
      element("a", { href: `./#${query}`, textContent: "Open" })),
    element("button", { type: "button", className: "play", onclick: () => (current?.song.id === song.id ? silence() : play(song)) }),
    starButton(song));
  row.dataset.id = song.id;
  return row;
}

function showChart(carts) {
  const rows = CARTRIDGES.map((cartridge) => ({ cartridge, songs: 0, stars: 0, ...carts.find(({ cart }) => cart === cartridge.id) }));
  rows.sort((a, b) => b.stars - a.stars || b.songs - a.songs);
  const most = Math.max(1, ...rows.map(({ stars }) => stars));
  const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
  $("carts").replaceChildren(...rows.map(({ cartridge, songs: count, stars }) => {
    const bar = element("span", { className: "bar" });
    bar.style.width = `${(stars / most) * 100}%`;
    return element("li", {}, art(cartridge), element("div", { className: "what" },
      element("span", { className: "title", textContent: cartridge.name }), bar,
      element("span", { className: "facts", textContent: `${plural(stars, "star")}, ${plural(count, "song")}` })));
  }));
  $("chart").hidden = !carts.length;
}

let opened = 0;
async function open(sort) {
  const request = ++opened;
  for (const tab of document.querySelectorAll("[data-sort]")) tab.setAttribute("aria-pressed", tab.dataset.sort === sort);
  $("found").textContent = "Loading...";
  try {
    const answer = await call(`/songs?sort=${sort}`);
    if (request !== opened) return;
    songs = answer.songs.filter(({ cart }) => CARTRIDGES.some(({ id }) => id === cart));
    $("found").textContent = songs.length ? "" : "No songs yet. Yours could be the first!";
    $("songs").replaceChildren(...songs.map(songRow));
    showChart(answer.carts);
    mark();
  } catch {
    if (request === opened) $("found").textContent = "The jukebox is out of order. Please try again later. Making songs still works.";
  }
}
for (const tab of document.querySelectorAll("[data-sort]")) tab.onclick = () => open(tab.dataset.sort);
$("stop").onclick = silence;
open(location.hash === "#new" ? "new" : "top");
