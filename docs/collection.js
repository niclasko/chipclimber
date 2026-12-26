// Browse the training songs. The originals can only be heard when the page runs on your own computer,
// where `chipclimber serve` reads them from the downloaded dataset.
import { tempoToBpm } from "./prompt.js?v=8";
import { Synth } from "./synth.js?v=8";

const $ = (id) => document.getElementById(id);
const FAVOURITE = "Ice Climber";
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
  const response = await fetch(`local/song?name=${encodeURIComponent(name)}`);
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
  $("playing").textContent = `Original: ${title}`;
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
  const row = element("li", {},
    element("span", { className: "title", textContent: title }),
    element("span", { className: "facts", textContent: facts.join(", ") }),
    element("a", { href: `./#${query}`, textContent: "Make one like it" }));
  if (canListen) row.append(element("button", { type: "button", textContent: "Original", onclick: () => listen(name, `${game}, ${title}`) }));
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
  if (!wanted) matches.sort(([a], [b]) => (b === FAVOURITE) - (a === FAVOURITE)); // where it all started
  const songs = matches.reduce((sum, [, tracks]) => sum + tracks.length, 0);
  $("found").textContent = !matches.length ? "Nothing found. Try part of a name, like \"zelda\" or \"boss\"."
    : `${songs.toLocaleString("en")} songs in ${matches.length} games${matches.length > MOST_SHOWN && wanted ? `, showing ${MOST_SHOWN}` : ""}`;
  $("games").replaceChildren(...(wanted ? matches.slice(0, MOST_SHOWN) : matches).map(([game, tracks]) => (
    gameBox(game, tracks, fields, wanted ? matches.length <= 5 : game === FAVOURITE))));
}

async function start() {
  const response = await fetch("collection.json?v=8");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  if (isLocal) canListen = await fetch("local/ping").then((r) => r.ok, () => false);
  const all = Object.values(data.games).flat();
  const trained = all.filter(([, , status]) => status === 2).length;
  $("intro").textContent = `The model learned to write music from ${trained.toLocaleString("en")} of these songs. Songs marked "never seen" were kept aside to test it, and those marked "left out" had no steady beat or were duplicates. Pick one, and the model writes a new song with the same mood, speed and feel. `
    + (canListen ? "This page runs on your own computer, so you can also play the originals." : "The originals belong to their owners, so you can browse them here but not hear them.");
  $("search").oninput = () => show(data);
  show(data);
}
start().catch((error) => ($("intro").textContent = `The collection could not load (${error.message}). Reload the page to try again.`));
