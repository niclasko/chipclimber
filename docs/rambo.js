// A true story from Malmö, 1987 or thereabouts. One button, about one minute.
import { anyPlayer, call, myPlayer, playerOf, remember } from "./social.js?v=16";

const canvas = document.getElementById("stage");
const g = canvas.getContext("2d");
const caption = document.getElementById("caption");
const button = document.getElementById("go");
const again = document.getElementById("again");
const entry = document.getElementById("entry");
const scores = document.getElementById("scores");
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

const MARTIN = { hair: "#7a4a20", shirt: "#e45c10" };
const NICLAS = { hair: "#d8a850", shirt: "#00a844" };
const SKIN = "#fcd8a8";

const box = (color, x, y, w, h) => {
  g.fillStyle = color;
  g.fillRect(Math.round(x), Math.round(y), w, h);
};

// A wall seen at an angle: top and bottom edges run from the left values to the right ones.
function slope(color, left, right, topLeft, topRight, bottomLeft, bottomRight) {
  for (let x = left; x < right; x++) {
    const share = (x - left) / (right - left);
    const top = Math.round(topLeft + (topRight - topLeft) * share);
    box(color, x, top, 1, Math.round(bottomLeft + (bottomRight - bottomLeft) * share) - top);
  }
}

let audio;
function tone(from, to, seconds, type = "square", volume = 0.06, delay = 0) {
  if (!audio) return;
  const at = audio.currentTime + delay;
  const source = audio.createOscillator(), gain = audio.createGain();
  source.type = type;
  source.frequency.setValueAtTime(from, at);
  source.frequency.exponentialRampToValueAtTime(to, at + seconds);
  gain.gain.setValueAtTime(volume, at);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
  source.connect(gain).connect(audio.destination);
  source.start(at);
  source.stop(at + seconds);
}
function crash() {
  if (!audio) return;
  const buffer = audio.createBuffer(1, audio.sampleRate * 0.7, audio.sampleRate);
  const samples = buffer.getChannelData(0);
  let held = 0;
  for (let i = 0; i < samples.length; i++) {
    if (i % 5 === 0) held = Math.random() * 2 - 1;
    samples[i] = held * 0.22 * Math.exp((-5 * i) / samples.length);
  }
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  source.start();
  for (let i = 0; i < 7; i++) tone(1800 + 350 * ((i * 3) % 5), 900, 0.12, "square", 0.025, 0.12 + i * 0.07);
}
const jingle = (notes) => notes.forEach((n, i) => tone(n, n * 0.99, 0.16, "square", 0.06, i * 0.13));

// Seen from behind. `x` is the middle and `y` the feet.
function kid(x, y, who, { step = 0, arm = 0, band = false, tall = 0, bandage = false } = {}) {
  x = Math.round(x);
  y = Math.round(y) - tall;
  const swing = step % 2 ? 2 : 0;
  box("#24357f", x - 4, y - 7, 3, 7 + tall - swing);
  box("#24357f", x + 1, y - 7, 3, 5 + tall + swing);
  box(who.shirt, x - 5, y - 16, 10, 10);
  box(who.shirt, x - 7, y - 15 + swing, 2, 6);
  if (arm) {
    box(who.shirt, x + 5, y - 15 - arm, 2, 4 + arm);
    box(bandage ? "#fcfcfc" : SKIN, x + 4, y - 19 - arm, 4, 4);
    box(bandage ? "#fcfcfc" : SKIN, x + 6, y - 23 - arm, 2, 4);
  } else {
    box(who.shirt, x + 5, y - 13 - swing, 2, 6);
  }
  box(SKIN, x - 2, y - 18, 4, 2);
  box(who.hair, x - 5, y - 26, 10, 8);
  box(who.hair, x - 4, y - 27, 8, 1);
  box(SKIN, x - 6, y - 23, 1, 3);
  box(SKIN, x + 5, y - 23, 1, 3);
  if (band) {
    box("#e02020", x - 5, y - 24, 10, 2);
    box("#e02020", x - 1, y - 23, 2, 6);
    box("#e02020", x + 2, y - 23, 1, 5);
  }
}

const LETTERS = { V: "101101101101010", I: "111010010010111", D: "110101101101110", E: "111100110100111", O: "111101101101111", M: "101111111101101", X: "101101010101101",
  0: "111101101101111", 1: "010110010010111", 2: "111001111100111", 3: "111001111001111", 4: "101101111001001",
  5: "111100111001111", 6: "111100111101111", 7: "111001001001001", 8: "111101111101111", 9: "111101111001111", ".": "000000000000010" };
function sign(text, x, y, color, size = 2) {
  [...text].forEach((letter, i) => [...LETTERS[letter]].forEach((bit, b) => {
    if (bit === "1") box(color, x + (i * 4 + (b % 3)) * size, y + Math.floor(b / 3) * size, size, size);
  }));
}

// The world's best times, with those of two brothers to beat. Without a connection they stand alone.
const PLACES = 10;
const FIRST_TIMES = [{ player: -1, time: 1050 }, { player: -2, time: 1250 }];
let world = null, player = 0;
const fetchBoard = () => call("/times").then(({ times }) => (world = times), () => (world = null));

function showBoard(latest) {
  document.getElementById("board-title").textContent = world ? "Best times in the world" : "Best times";
  document.getElementById("board").replaceChildren(...(world ?? FIRST_TIMES).map((score) => {
    const row = document.createElement("li");
    row.className = score.player === latest ? "new" : "";
    for (const text of [playerOf(score.player), `${(score.time / 100).toFixed(2)} s`]) row.append(Object.assign(document.createElement("span"), { textContent: text }));
    return row;
  }));
  scores.hidden = false;
}
const note = document.getElementById("entry-note"), save = document.getElementById("save");
const showName = () => (document.getElementById("player-name").textContent = playerOf(player));
function leaveEntry() {
  entry.hidden = true;
  button.hidden = again.hidden = false;
  button.focus();
}
document.getElementById("rename").onclick = () => {
  player = remember("player", anyPlayer());
  showName();
};
document.getElementById("skip").onclick = leaveEntry;
entry.onsubmit = async (event) => {
  event.preventDefault();
  save.disabled = true;
  try {
    ({ times: world } = await call("/times", { player, time: Math.round(state.time * 100) }));
    showBoard(player);
    leaveEntry();
  } catch (error) {
    note.textContent = `Not saved. ${error.name === "Error" ? error.message : "The board is not answering. Try again."}`;
  }
  save.disabled = false;
};

function street(time, broken) {
  box("#e8b060", 0, 0, 240, 30);
  for (let x = 8; x < 240; x += 24) {
    box("#fcf0d0", x, 6, 12, 14);
    box("#5a7fb8", x + 1, 7, 10, 12);
    box("#fcf0d0", x + 5, 7, 2, 12);
  }
  box("#c08840", 0, 28, 240, 2);
  box("#1a1020", 0, 30, 240, 14);
  sign("VIDEOMIX", 89, 32, Math.sin(time * 4) > -0.8 ? "#f85898" : "#7a2c50");
  // The shop: display windows, then a square nook to the right with the entrance.
  box("#d8c8b0", 0, 44, 240, 38);
  for (const x of [38, 80]) {
    box("#4a2c1a", x, 51, 38, 26);
    box("#3a2a4a", x + 2, 53, 34, 22);
    box("#e45c10", x + 5, 56, 9, 14);
    box("#fcf0a0", x + 7, 59, 5, 4);
    box("#3cbcfc", x + 21, 56, 9, 14);
    box("#fcfcfc", x + 23, 63, 5, 4);
  }
  // Inside the nook: door in the left wall, glass straight ahead.
  slope("#b8a488", 124, 144, 48, 52, 84, 78);
  slope("#4a2c1a", 127, 141, 51, 54, 83, 79);
  slope("#7fb0d8", 129, 139, 54, 56, 74, 72);
  box("#f8b800", 138, 67, 2, 3);
  slope("#a8947a", 188, 208, 52, 48, 78, 84);
  box("#8a7a68", 144, 78, 44, 2);
  for (let y = 78; y < 84; y++) box(y % 3 ? "#9a8c7a" : "#867868", 144 - (y - 77) * 3, y, 44 + (y - 77) * 6, 1);
  box("#3a2a4a", 144, 50, 44, 28);
  const tapes = ["#f8b800", "#58d854", "#3cbcfc", "#f85898", "#fcfcfc", "#e45c10"];
  for (let row = 0; row < 2; row++) {
    box("#6b4226", 146, 61 + row * 10, 40, 1);
    for (let i = 0; i < 10; i++) box(tapes[(i * 7 + row * 3) % 6], 147 + i * 4, 54 + row * 10 + (i % 3 ? 0 : 1), 3, 7 - (i % 3 ? 0 : 1));
  }
  if (broken) {
    g.fillStyle = "#dff4ff";
    for (const [x, y, w, h] of [[144, 50, 4, 9], [148, 50, 4, 4], [183, 50, 5, 11], [179, 50, 4, 4], [144, 72, 5, 6], [182, 71, 6, 7], [162, 50, 5, 3]]) g.fillRect(x, y, w, h);
  } else if (Math.sin(time * 1.7) > 0.93) {
    // The only hint that there is glass at all.
    box("#fcfcfc", 180, 54, 1, 5);
    box("#fcfcfc", 178, 56, 5, 1);
  }
  box("#0f7a45", 34, 44, 178, 5);
  for (let x = 34; x < 212; x += 8) box("#0b5a34", x, 48, 4, 3);
  box("#a89880", 0, 80, 124, 4);
  box("#a89880", 208, 80, 32, 4);
  box("#a89880", 124, 84, 84, 2);
  box("#b8b0a8", 0, 84, 240, 16);
  for (let x = 0; x < 240; x += 16) box("#a09890", x, 84, 1, 16);
  box("#e0dcd0", 0, 100, 240, 2);
  box("#3a3a48", 0, 102, 240, 48);
  for (let x = 6; x < 240; x += 40) box("#e0dcd0", x, 122, 20, 2);
  for (const x of [18, 226]) {
    box("#5a3418", x - 2, 62, 5, 36);
    box("#3f8a3a", x - 14, 42, 29, 22);
    box("#57a84a", x - 10, 38, 21, 20);
    box("#7cc460", x - 5, 42, 6, 4);
  }
  // Dad's car, parked across the street.
  box("#8a2030", 8, 128, 54, 12);
  box("#8a2030", 18, 119, 32, 10);
  box("#9fd0f0", 21, 121, 12, 7);
  box("#9fd0f0", 35, 121, 12, 7);
  box("#1a1020", 14, 137, 9, 7);
  box("#1a1020", 46, 137, 9, 7);
  box("#fcf0a0", 60, 131, 2, 3);
}

function hospital(time) {
  box("#cfe8e4", 0, 0, 240, 150);
  box("#a8d0ca", 0, 112, 240, 38);
  box("#0f8a55", 24, 18, 34, 34);
  box("#fcfcfc", 37, 23, 8, 24);
  box("#fcfcfc", 29, 31, 24, 8);
  const bob = calm ? 0 : Math.round(Math.sin(time * 3) * 2);
  box(MARTIN.shirt, 100, 118 + bob, 44, 40);
  box(SKIN, 104, 74 + bob, 36, 46);
  for (const x of [109, 119]) box("#e0b888", x + 8, 74 + bob, 1, 22);
  box(SKIN, 92, 90 + bob, 14, 10);
  box("#fcfcfc", 102, 24 + bob, 16, 60);
  for (let y = 30; y < 82; y += 8) box("#c8d4d8", 102, y + bob, 16, 1);
  box("#fcfcfc", 104, 92 + bob, 36, 10);
  const shine = calm || Math.floor(time * 3) % 2;
  if (shine) for (const [x, y] of [[92, 18], [122, 12], [126, 36]]) box("#f8b800", x, y, 4, 4);
}

function evening(time) {
  box("#1a1838", 0, 0, 240, 110);
  box("#3a2418", 0, 110, 240, 40);
  box("#6b4226", 66, 12, 108, 78);
  box("#1a1020", 72, 18, 84, 64);
  box("#0c1445", 75, 21, 78, 58);
  box("#c0a080", 161, 26, 6, 6);
  box("#c0a080", 161, 38, 6, 6);
  box("#4a2c1a", 58, 90, 124, 16);
  g.save();
  g.beginPath();
  g.rect(75, 21, 78, 58);
  g.clip();
  // An athletics game: crowd, running track, hurdles and a finish line.
  const run = state.race * 620;
  const moving = state.hand > 0.35 && state.race < 1;
  box("#3cbcfc", 75, 21, 78, 14);
  box("#24357f", 75, 33, 78, 12);
  for (let i = 0; i < 60; i++) {
    const x = 75 + ((((i * 23 - run * 0.5) % 80) + 80) % 80);
    const cheer = moving && !calm && Math.floor(time * 6 + i) % 3 === 0 ? 1 : 0;
    box(["#f8b800", "#f85898", "#fcfcfc", "#58d854"][i % 4], x, 35 + (i % 4) * 2 - cheer, 1, 2);
  }
  box("#0f7a45", 75, 45, 78, 6);
  box("#c8502c", 75, 51, 78, 28);
  for (const y of [51, 60, 69, 78]) box("#fcfcfc", 75, y, 78, 1);
  let lift = 0;
  for (let i = 1; i < 6; i++) {
    const x = 98 + i * 105 - run;
    box("#fcfcfc", x, 59, 1, 10);
    box("#fcfcfc", x + 5, 59, 1, 10);
    box("#f8b800", x, 58, 6, 2);
    if (Math.abs(x - 98) < 16) lift = Math.round(12 * Math.cos(((x - 98) / 16) * (Math.PI / 2)));
  }
  for (let y = 51; y < 79; y += 4) for (let i = 0; i < 2; i++) box((y / 4 + i) % 2 < 1 ? "#fcfcfc" : "#1a1020", 104 + 620 - run + i * 3, y, 3, 4);
  const stride = moving && !lift ? Math.floor(state.race * 90) % 2 : 0;
  sign(state.time.toFixed(2).padStart(5, "0"), 78, 23, "#fcfcfc");
  const y = 66 - lift;
  box("#7a4a20", 98, y - 15, 5, 3);
  box(SKIN, 98, y - 12, 5, 3);
  box(MARTIN.shirt, 97, y - 9, 6, 5);
  box(SKIN, stride ? 103 : 94, y - 8, 3, 2);
  box("#fcfcfc", 97, y - 4, 6, 2);
  box(SKIN, 96 - (lift || stride ? 2 : 0), y - 2, 2, 3);
  box(SKIN, 101 + (lift || stride ? 2 : 0), y - 2, 2, 3);
  g.restore();
  kid(142, 140, NICLAS);
  kid(98, 140, MARTIN, { arm: 2 + Math.round(state.hand * 20), bandage: true, tall: 3, band: state.name === "end" });
  // How high is the hand?
  box("#fcfcfc", 12, 30, 12, 82);
  box("#1a1020", 14, 32, 8, 78);
  const level = Math.round(state.hand * 76);
  box(moving ? "#58d854" : "#e02020", 15, 109 - level, 6, level);
  box("#fcfcfc", 9, 109 - Math.round(0.35 * 76), 18, 1);
}

const state = { name: "intro", since: 0, run: 0, speed: 0, hand: 1, race: 0, steps: 0, pace: 0, time: 0 };
let shards = [];
let clock = 0;
let refocus = false;

function go(name, text, label) {
  state.name = name;
  state.since = clock;
  caption.textContent = text;
  // Hiding a focused button drops keyboard focus, so hand it back afterwards.
  if (!label && !button.hidden) refocus = document.activeElement === button;
  button.hidden = !label;
  if (label) button.textContent = label;
  if (label && refocus) button.focus({ preventScroll: true });
  if (label) refocus = false;
}

const press = {
  intro() {
    go("run", "Run for it! Keep tapping. Niclas is right behind.", "Run!");
  },
  run() {
    state.speed = Math.min(0.5, state.speed + 0.13);
    state.steps++;
    tone(180 + (state.steps % 2) * 60, 120, 0.05);
  },
  crashed() {
    go("hospital", "Stitches, one very large bandage, and doctor's orders: keep that hand up in the air.", "But can we still rent the game?");
    jingle([392, 330, 262]);
  },
  hospital() {
    startRace("Of course they could. It was probably Track & Field, a game about hitting buttons as fast as you can. Tap to run, but keep that finger up! Below the line, he stops.");
  },
  evening() {
    state.pace = Math.min(0.14, state.pace + 0.022);
    state.hand = Math.min(1, state.hand + 0.2);
    tone(500 + state.hand * 400, 700 + state.hand * 400, 0.06);
  },
  end() {
    startRace("Tap as fast as you can, and keep that finger up!");
  },
};

function startRace(text) {
  Object.assign(state, { hand: 1, race: 0, pace: 0, time: 0 });
  fetchBoard();
  scores.hidden = again.hidden = entry.hidden = true;
  go("evening", text, "Run!");
  jingle([523, 659, 784]);
}

function finishRace() {
  Object.assign(state, { hand: 1, race: 1, time: Math.round(state.time * 100) / 100 });
  const time = Math.round(state.time * 100);
  player = myPlayer();
  const best = world && (world.length < PLACES || time < world.at(-1).time);
  go("end", `${state.time.toFixed(2)} seconds! That is dedication. From then on, they had a name for him at Videomix: Rambo.`, "Run again");
  showBoard();
  // While someone saves a time, the other buttons wait. Fast tappers would press them by mistake.
  button.hidden = again.hidden = Boolean(best);
  entry.hidden = !best;
  note.textContent = "High score! Your name on the board:";
  showName();
  save.disabled = true;
  setTimeout(() => {
    save.disabled = false;
    if (!entry.hidden) save.focus();
  }, 900);
  jingle([523, 523, 659, 784, 659, 784, 1047]);
}

again.onclick = () => {
  Object.assign(state, { run: 0, speed: 0, hand: 1, race: 0 });
  shards = [];
  scores.hidden = again.hidden = true;
  intro();
};
// Holding Enter would otherwise repeat the press by itself.
button.onkeydown = (event) => {
  if (event.repeat) event.preventDefault();
};

button.onclick = () => {
  audio ??= new AudioContext();
  audio.resume();
  press[state.name]?.();
};

function intro() {
  go("intro", "Malmö, 1987 or thereabouts. A new game is out, and Videomix, across the street, has it for rent. Dad has parked the car. Martin cannot wait.", "Start");
}

function update(delta) {
  const age = clock - state.since;
  if (state.name === "run") {
    state.speed *= Math.exp(-delta * 1.6);
    state.run += state.speed * delta;
    if (state.run > 0.55 && !state.hinted) {
      state.hinted = true;
      caption.textContent = "The door is inside the entrance, on the left. But why turn, when it is wide open straight ahead?";
    }
    if (state.run >= 1) {
      state.hinted = false;
      go("leap", "Straight ahead!", null);
      tone(300, 1200, 0.5);
    }
  } else if (state.name === "leap" && age > 0.55) {
    crash();
    shards = Array.from({ length: 70 }, (_, i) => ({
      x: 166 + (Math.random() - 0.5) * 38, y: 66 + (Math.random() - 0.5) * 24,
      vx: (Math.random() - 0.5) * 150, vy: -Math.random() * 90, size: 1 + (i % 3), life: 1.6,
    }));
    go("smash", "It was not open.", null);
  } else if (state.name === "smash" && age > 2.4) {
    go("crashed", "It was a very clean window. Martin landed on the shop floor and, by some miracle, hurt only one finger. Niclas had been about to do exactly the same.", "To the hospital");
  } else if (state.name === "evening") {
    state.hand = Math.max(0, state.hand - delta * 0.34);
    state.pace *= Math.exp(-delta * 1.6);
    if (state.pace > 0.001 || state.time) state.time = Math.min(99.99, state.time + delta);
    if (state.hand > 0.35) state.race += state.pace * delta;
    if (state.race >= 1) finishRace();
  }
  for (const s of shards) {
    s.life -= delta;
    s.x += s.vx * delta;
    s.y += s.vy * delta;
    s.vy += 210 * delta;
  }
  shards = shards.filter((s) => s.life > 0);
}

function draw() {
  const age = clock - state.since;
  g.setTransform(1, 0, 0, 1, 0, 0);
  if (state.name === "hospital") return hospital(clock);
  if (state.name === "evening" || state.name === "end") return evening(clock);
  if (state.name === "smash" && age < 0.4 && !calm) g.translate(Math.round(Math.sin(age * 90) * 3), 0);
  const broken = state.name === "smash" || state.name === "crashed";
  street(clock, broken);
  const step = Math.floor(state.run * 40);
  const wait = state.name === "intro" && !calm ? Math.abs(Math.sin(clock * 6)) * 3 : 0;
  let x = 74 + state.run * 91, y = 144 - state.run * 46;
  if (state.name === "leap") y -= Math.sin((Math.min(age, 0.55) / 0.55) * 1.7) * 18;
  // Niclas follows two steps behind, and stops just in time.
  const behind = Math.max(0, state.run - 0.16);
  if (!broken) {
    kid(66 + behind * 84, 146 - behind * 40, NICLAS, { step });
    kid(x, y - wait, MARTIN, { step, tall: 3 });
  } else {
    // Sitting on the shop floor among the tapes, one finger in the air.
    if (age > 0.5 || state.name === "crashed") {
      g.save();
      g.beginPath();
      g.rect(144, 40, 44, 38);
      g.clip();
      kid(166, 84, MARTIN, { arm: state.name === "crashed" ? 4 : 0, tall: 3 });
      g.restore();
    }
    kid(140, 112, NICLAS);
    if (state.name === "crashed") {
      box("#fcfcfc", 150, 80, 5, 1);
      box("#dff4ff", 158, 87, 3, 2);
      box("#dff4ff", 172, 82, 4, 2);
      box("#dff4ff", 184, 86, 2, 2);
      box("#dff4ff", 176, 91, 3, 1);
    }
  }
  for (const s of shards) box(s.size > 2 ? "#fcfcfc" : "#bfe8ff", s.x, s.y, s.size, s.size);
}

let previous = performance.now();
function frame(now) {
  const delta = Math.min(0.05, (now - previous) / 1000);
  previous = now;
  clock += delta;
  update(delta);
  draw();
  requestAnimationFrame(frame);
}
intro();
requestAnimationFrame(frame);
