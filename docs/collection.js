// Browse the training songs. The originals can only be heard when the page runs on your own computer,
// where `chipclimber serve` reads them from the downloaded dataset.
import { tempoToBpm } from "./prompt.js?v=11";
import { Synth } from "./synth.js?v=11";

const $ = (id) => document.getElementById(id);
// Each shelf is the music one cartridge learned from first.
const SHELVES = {
  nes: {
    file: "collection.json?v=11", local: "song", first: "Ice Climber", all: true,
    groups: "games", songs: "songs", listen: "Original", find: "Find a game or a song", example: "ice climber", tip: "Try part of a name, like \"zelda\" or \"boss\".",
    intro: (count) => `The model learned to write music from ${count} of these songs. Songs marked "never seen" were kept aside to test it, and those marked "left out" had no steady beat or were duplicates. Pick one, and the model writes a new song with the same mood, speed and feel. `
      + (canListen ? "This page runs on your own computer, so you can also play the originals." : "The originals belong to their owners, so you can browse them here but not hear them."),
  },
  world: {
    file: "scores.json?v=11", local: "score", cart: "world",
    groups: "composers", songs: "pieces", listen: "Listen", find: "Find a composer or a piece", example: "bach", tip: "Try part of a name, like \"bach\" or \"waltz\".",
    intro: () => `Before the NES songs, the World Tour cartridge studied 10,110 public domain scores, rearranged for four voices. Many are hymns, choir pieces and old dance tunes. Pick one, and World Tour writes a new NES song with the same mood, speed and feel. `
      + (canListen ? "This page runs on your own computer, so you can also hear them as the model did." : "Titles are as the people who shared them wrote them."),
  },
};
let shelf = SHELVES.nes;
const STATUS = ["left out", "never seen", ""];
const MOST_SHOWN = 60;
const isLocal = ["localhost", "127.0.0.1"].includes(location.hostname);

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

let audio = null, source = null, canListen = false;

async function listen(name, title) {
  audio ??= new AudioContext();
  audio.resume();
  silence();
  const wanted = (source = audio.createBufferSource());
  const response = await fetch(`local/${shelf.local}?name=${encodeURIComponent(name)}`);
  if (!response.ok || wanted !== source) return;
  const notes = (await response.json()).map(([voice, start, length, pitch, volume, duty, envelope]) => (
    { voice, start, length, pitch, volume, duty, envelope }));
  // With a step of 2 the synth counts in frames, so the original timing is kept exactly.
  const synth = new Synth(audio.sampleRate, 2);
  const chunks = Math.min(340, Math.ceil(Math.max(...notes.map((n) => n.start + n.length)) / 32)); // 3 minutes
  const byChunk = Array.from({ length: chunks }, () => []);
  for (const note of notes) byChunk[Math.floor(note.start / 32)]?.push({ ...note, start: note.start % 32 });
  const parts = byChunk.map((chunk) => synth.renderBar(chunk));
  const buffer = audio.createBuffer(1, parts.reduce((sum, p) => sum + p.length, 0), audio.sampleRate);
  let at = 0;
  for (const part of parts) {
    buffer.copyToChannel(part, 0, at);
    at += part.length;
  }
  source.buffer = buffer;
  source.connect(audio.destination);
  source.onended = () => wanted === source && silence();
  source.start();
  $("playing").textContent = `${shelf.cart ? "Rearranged" : "Original"}: ${title}`;
  $("now").hidden = false;
}

function silence() {
  if (source?.buffer) source.stop();
  source = null;
  $("now").hidden = true;
}
$("stop").onclick = silence;

function trackRow(game, fields, [name, title, status, ...values]) {
  const traits = Object.fromEntries(fields.map((field, i) => [field, values[i]]));
  const facts = [traits.mode === "major" ? "happy" : "sad", `${Math.round(tempoToBpm(Number(traits.tempo)))} bpm`, traits.energy];
  if (STATUS[status]) facts.push(STATUS[status]);
  if (traits.scene === "any") delete traits.scene;
  const query = new URLSearchParams({ like: `${game}: ${title}`, ...traits });
  if (shelf.cart) query.set("cart", shelf.cart);
  const row = element("li", {},
    element("span", { className: "title", textContent: title }),
    element("span", { className: "facts", textContent: facts.join(", ") }),
    element("a", { href: `./#${query}`, textContent: "Make one like it" }));
  if (canListen) row.append(element("button", { type: "button", textContent: shelf.listen, onclick: () => listen(name, `${game}, ${title}`) }));
  return row;
}

function gameBox(game, tracks, fields, open) {
  const box = element("details", { className: "album", open }, element("summary", {}, game, element("span", { textContent: ` ${tracks.length}` })));
  const fill = () => {
    if (box.open && box.children.length === 1) box.append(element("ul", {}, ...tracks.map((track) => trackRow(game, fields, track))));
  };
  box.ontoggle = fill; // rows are only built when a game is opened
  fill();
  return box;
}

function show({ games, fields }) {
  const wanted = $("search").value.toLowerCase().trim();
  const matches = [];
  for (const [game, tracks] of Object.entries(games)) {
    if (!wanted || game.toLowerCase().includes(wanted)) matches.push([game, tracks]);
    else {
      const some = tracks.filter(([, title]) => title.toLowerCase().includes(wanted));
      if (some.length) matches.push([game, some]);
    }
  }
  if (!wanted) matches.sort(([a], [b]) => (b === shelf.first) - (a === shelf.first)); // where it all started
  const songs = matches.reduce((sum, [, tracks]) => sum + tracks.length, 0);
  const cut = matches.length > MOST_SHOWN && (wanted || !shelf.all);
  $("found").textContent = !matches.length ? `Nothing found. ${shelf.tip}`
    : `${songs.toLocaleString("en")} ${shelf.songs}, ${matches.length.toLocaleString("en")} ${shelf.groups}${cut ? `, showing ${MOST_SHOWN}. Search to find the rest.` : ""}`;
  $("games").replaceChildren(...(cut ? matches.slice(0, MOST_SHOWN) : matches).map(([game, tracks]) => (
    gameBox(game, tracks, fields, wanted ? matches.length <= 5 : game === shelf.first))));
}

async function open(name) {
  const chosen = (shelf = SHELVES[name]);
  silence();
  for (const tab of document.querySelectorAll("[data-shelf]")) tab.setAttribute("aria-pressed", tab.dataset.shelf === name);
  $("find").textContent = chosen.find;
  $("search").placeholder = chosen.example;
  $("search").value = "";
  try {
    if (!chosen.data) {
      $("intro").textContent = "Loading...";
      $("found").textContent = "";
      $("games").replaceChildren();
      const response = await fetch(chosen.file);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      chosen.data = await response.json();
    }
    if (chosen !== shelf) return; // another tab was opened meanwhile
    const trained = Object.values(chosen.data.games).flat().filter(([, , status]) => status === 2).length;
    $("intro").textContent = chosen.intro(trained.toLocaleString("en"));
    show(chosen.data);
  } catch (error) {
    if (chosen === shelf) $("intro").textContent = `The collection could not load (${error.message}). Reload the page to try again.`;
  }
}

$("search").oninput = () => shelf.data && show(shelf.data);
for (const tab of document.querySelectorAll("[data-shelf]")) {
  tab.onclick = () => {
    history.replaceState(null, "", tab.dataset.shelf === "nes" ? "collection.html" : `#${tab.dataset.shelf}`);
    open(tab.dataset.shelf);
  };
}
if (isLocal) canListen = await fetch("local/ping").then((r) => r.ok, () => false);
open(location.hash === "#world" ? "world" : "nes");
