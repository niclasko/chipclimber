// The ice mountain. Everything is drawn from code on a low-resolution canvas and scaled up.

const FLOOR = 48; // pixels between floors
const BRICK = 8;

const THEMES = {
  default: { sky: ["#05051c", "#0c1445", "#1b2f7d"], aurora: "#2fbf9f", wall: "#132056", ice: "#7fd4ff" },
  boss: { sky: ["#12020f", "#3a0a26", "#7a1730"], aurora: "#ff5a4f", wall: "#2c0d2b", ice: "#ff9d8a" },
  dungeon: { sky: ["#07030f", "#180f33", "#33225c"], aurora: "#7e5bd6", wall: "#1a1238", ice: "#b7a1f2" },
  space: { sky: ["#000006", "#05051f", "#150c40"], aurora: "#b04fd8", wall: "#0f0e38", ice: "#8ea6ff" },
  water: { sky: ["#021526", "#043a55", "#0a6c80"], aurora: "#6ff0d0", wall: "#07344c", ice: "#8ff5ea" },
  day: { sky: ["#1b57c4", "#4d97ec", "#a8dcff"], aurora: null, wall: "#2a5fae", ice: "#e2f6ff" },
  christmas: { sky: ["#04081c", "#0b1f3f", "#1c4468"], aurora: "#58d854", wall: "#16294f", ice: "#dff4ff" },
  dusk: { sky: ["#27103f", "#8a2f62", "#f08a5b"], aurora: null, wall: "#4a1f58", ice: "#ffd0a8" },
};
const SCENE_THEME = {
  christmas: "christmas", boss: "boss", gameover: "boss", dungeon: "dungeon", space: "space", water: "water",
  town: "day", overworld: "day", victory: "day", ending: "dusk", story: "dusk",
};

// Original sprites: two bundled-up climbers with bobble hats, scarves and backpacks.
export const STAND = [
  "....ww......",
  "...hhhh.....",
  "..hhhhhh....",
  "..wwwwww....",
  "..fkffkf....",
  "..ffffff....",
  "..sssssss...",
  "bbcccccc.s..",
  "bbcccccccf..",
  "bbcccccc....",
  "..cccccc....",
  "..dd..dd....",
  "..kk..kk....",
];
const STEP = [...STAND.slice(0, 11), "...dddd.....", "...kkkk....."];
const JUMP = [
  "....ww......",
  "...hhhh..f..",
  "..hhhhhh.c..",
  "..wwwwww.c..",
  "..fkffkfcc..",
  "..ffffffc...",
  "ssssssscc...",
  "bbcccccc....",
  "bbcccccc....",
  "bbcccccc....",
  ".dccccccd...",
  ".kk....dk...",
  "............",
];
export const CLIMBERS = [
  { h: "#f8b800", c: "#e45c10", s: "#fcfcfc", d: "#503000", b: "#7c5cfc" },
  { h: "#58d854", c: "#00a844", s: "#f85898", d: "#004058", b: "#fca044" },
];
export const SHARED = { w: "#fcfcfc", f: "#fcd8a8", k: "#1a1020" };

function hash(n) {
  let t = Math.imul((n | 0) ^ 0x9e3779b9, 0x85ebca6b);
  t = Math.imul(t ^ (t >>> 13), 0xc2b2ae35);
  return ((t ^ (t >>> 16)) >>> 0) / 4294967296;
}

export class Scene {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d", { alpha: false });
    this.calm = matchMedia("(prefers-reduced-motion: reduce)");
    this.theme = THEMES.default;
    this.camera = 0;
    this.game = null;
    this.now = 0; // the clock the game runs on
    this.bump = [0, 0, 0, 0];
    this.flash = 0;
    this.sparks = [];
    this.snow = Array.from({ length: 90 }, (_, i) => ({ x: hash(i), y: hash(i + 500), z: 0.4 + hash(i + 900) }));
    this.resize();
    addEventListener("resize", () => this.resize());
  }

  resize() {
    this.scale = Math.max(2, Math.round(Math.min(innerWidth / 300, innerHeight / 230)));
    this.width = this.canvas.width = Math.ceil(innerWidth / this.scale);
    this.height = this.canvas.height = Math.ceil(innerHeight / this.scale);
    this.half = Math.min(150, Math.floor(this.width / 2) - 6);
  }

  // Pixels at the bottom hidden by the control panel, so the climbers stay in view above it.
  setPanel(height) {
    this.panel = height / this.scale;
  }

  setMood(scene) {
    this.theme = THEMES[SCENE_THEME[scene]] ?? THEMES.default;
  }

  hit(voice, strength) {
    this.bump[voice] = Math.max(this.bump[voice], strength);
  }

  celebrate() {
    if (this.calm.matches) return;
    this.flash = 1;
    for (let i = 0; i < 70; i++) {
      const angle = hash(i + this.sparks.length) * Math.PI * 2;
      const speed = 25 + 70 * hash(i + 77);
      this.sparks.push({ x: this.width / 2, y: this.height * 0.35, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed - 30, life: 1.6, color: ["#f8b800", "#f85898", "#58d854", "#3cbcfc", "#fcfcfc"][i % 5] });
    }
  }

  holeAt(floor) {
    return Math.round((hash(floor + 31) - 0.5) * (this.half * 2 - 90));
  }

  // `climb` is the musical position in bars, or null when nothing is playing.
  draw(time, delta, climb) {
    const { context: g, width: w, height: h, theme } = this;
    const position = climb ?? 0;
    const floor = Math.floor(position);
    const jump = Math.max(0, (position - floor - 0.8) / 0.2); // the camera only moves with the jump
    const target = (floor + jump * jump * (3 - 2 * jump)) * FLOOR;
    this.camera += (target - this.camera) * Math.min(1, delta * 12);
    if (Math.abs(target - this.camera) > FLOOR * 6) this.camera = target;
    const base = Math.round((h - (this.panel ?? 70)) * 0.8);
    const screenY = (y) => Math.round(base - y + this.camera);
    const middle = Math.floor(w / 2);

    this.drawSky(g, w, h, time, theme);
    this.drawPeaks(g, w, h, theme);
    this.drawMountain(g, middle, h, screenY, theme, position);

    for (let i = 0; i < 4; i++) this.bump[i] *= Math.exp(-delta * 9);
    this.floorY = screenY(floor * FLOOR);
    if (this.game && climb !== null) this.drawCrystals(g, middle, screenY, floor, time);
    for (let i = 1; i >= 0; i--) this.drawClimber(g, i, middle, screenY, floor, position - floor, climb !== null, time);
    this.drawSnow(g, w, h, time, delta);
    this.drawSparks(g, delta);
    if (this.flash > 0.02) {
      g.fillStyle = `rgba(255,255,255,${this.flash * 0.35})`;
      g.fillRect(0, 0, w, h);
      this.flash *= Math.exp(-delta * 5);
    }
  }

  drawSky(g, w, h, time, theme) {
    const bands = 9;
    for (let i = 0; i < bands; i++) {
      const at = (i / (bands - 1)) * (theme.sky.length - 1);
      const index = Math.min(theme.sky.length - 2, Math.floor(at));
      const top = Math.floor((i * h) / bands);
      g.fillStyle = theme.sky[index];
      g.fillRect(0, top, w, Math.ceil(h / bands) + 1);
      // Checkerboard dithering blends neighbouring colours, as the old hardware had to.
      const share = at - index;
      if (share < 0.2) continue;
      g.fillStyle = theme.sky[index + 1];
      if (share > 0.8) {
        g.fillRect(0, top, w, Math.ceil(h / bands) + 1);
      } else {
        const gap = share > 0.45 ? 2 : 4;
        for (let y = top; y < top + h / bands; y += gap / 2) {
          for (let x = (y / (gap / 2)) % 2 ? gap / 2 : 0; x < w; x += gap) g.fillRect(x, y, 1, 1);
        }
      }
    }
    if (theme !== THEMES.day) {
      for (let i = 0; i < 80; i++) {
        const twinkle = Math.sin(time * (1 + hash(i)) + i) > 0.6;
        g.fillStyle = twinkle ? "#fcfcfc" : "#8f9fd8";
        g.fillRect(Math.floor(hash(i + 40) * w), Math.floor(hash(i + 140) * h * 0.7), 1, 1);
      }
      const x = Math.floor(w * 0.84), y = Math.floor(h * 0.16);
      g.fillStyle = "#fcf0c0";
      for (let dy = -9; dy <= 9; dy++) {
        const r = Math.floor(Math.sqrt(90 - dy * dy));
        g.fillRect(x - r, y + dy, r * 2, 1);
      }
      g.fillStyle = "#e0c890";
      g.fillRect(x - 4, y - 3, 3, 3);
      g.fillRect(x + 2, y + 2, 4, 2);
      g.fillRect(x - 2, y + 5, 2, 1);
    }
    if (theme.aurora) {
      g.fillStyle = theme.aurora;
      for (let x = 0; x < w; x += 2) {
        const wave = Math.sin(x * 0.025 + time * 0.25) * 9 + Math.sin(x * 0.06 - time * 0.4) * 4;
        const top = Math.floor(h * 0.15 + wave);
        const tall = 12 + Math.floor(8 * Math.sin(x * 0.11 + time * 0.6)) + Math.floor(this.bump[2] * 14);
        for (let y = 0; y < tall; y += 2 + Math.floor(y / 6)) g.fillRect(x, top + y, 1, 1);
      }
    }
  }

  drawPeaks(g, w, h, theme) {
    const layers = [[0.1, 0.52, 34, theme.sky[2]], [0.22, 0.68, 46, theme.wall]];
    layers.forEach(([speed, level, size, color], layer) => {
      const base = h * level + this.camera * speed * 0.15;
      for (let x = 0; x < w; x++) {
        const cell = Math.floor(x / size), inside = (x % size) / size;
        const tall = size * (0.5 + hash(cell + layer * 99) * 0.7);
        const height = tall * (1 - Math.abs(inside - 0.5) * 2);
        const top = Math.floor(base - height);
        g.fillStyle = color;
        g.fillRect(x, top, 1, h - top);
        if (height > tall * 0.62) {
          g.fillStyle = theme.ice;
          g.fillRect(x, top, 1, Math.max(1, Math.floor((height - tall * 0.62) * (0.6 + 0.4 * hash(x)))));
        }
      }
    });
  }

  drawMountain(g, middle, h, screenY, theme, position) {
    const first = Math.floor((this.camera - h) / FLOOR), last = Math.ceil((this.camera + h) / FLOOR);
    for (let floor = Math.max(-3, first); floor <= last; floor++) {
      const y = screenY(floor * FLOOR);
      if (y < -FLOOR || y > h + FLOOR) continue;
      const half = this.half - Math.floor(hash(floor + 7) * 3) * BRICK;
      g.fillStyle = theme.wall;
      g.fillRect(middle - half + 6, y - FLOOR + BRICK, half * 2 - 12, FLOOR - BRICK);
      g.fillStyle = theme.sky[1];
      for (let i = 0; i < 16; i++) {
        const bx = middle - half + 12 + Math.floor(hash(floor * 40 + i) * (half * 2 - 28));
        const by = y - 10 - Math.floor(hash(floor * 40 + i + 20) * (FLOOR - 22));
        g.fillRect(bx, by, 5, 1);
        g.fillRect(bx + 4, by, 1, 3);
      }
      const hole = this.holeAt(floor);
      const passed = floor <= position;
      for (let x = -half; x < half; x += BRICK) {
        if (floor > 0 && Math.abs(x + BRICK / 2 - hole) < 14) continue;
        const px = middle + x;
        g.fillStyle = passed ? theme.ice : "#5a7fb8";
        g.fillRect(px, y, BRICK - 1, BRICK - 1);
        g.fillStyle = "#fcfcfc";
        g.fillRect(px, y, BRICK - 1, passed ? 2 : 1);
        g.fillStyle = theme.sky[1];
        g.fillRect(px + 5, y + 4, 1, 2);
        if (theme === THEMES.christmas) {
          // A string of lights: each bulb flashes with one of the four voices.
          const voice = (((Math.floor(x / BRICK) + floor) % 4) + 4) % 4;
          g.fillStyle = "#0f7a45";
          g.fillRect(px, y + BRICK, BRICK, 1);
          g.fillStyle = this.bump[voice] > 0.25 ? "#fcfcfc" : ["#f8b800", "#58d854", "#3cbcfc", "#f85898"][voice];
          g.fillRect(px + 3, y + BRICK + 1, 3, 3);
          continue;
        }
        const icicle = Math.floor(hash(floor * 91 + x) * 5);
        if (icicle > 1) {
          g.fillStyle = theme.ice;
          g.fillRect(px + 2, y + BRICK - 1, 2, icicle);
          g.fillRect(px + 2, y + BRICK - 1 + icicle, 1, 1);
        }
      }
      if (floor >= 0) this.drawNumber(g, floor + 1, middle - half - 2, y);
    }
    // The equalizer: four crystals that react to the four voices. On narrow screens the console stands
    // on the right, so there they move to the left.
    const left = (this.half - 40) * this.scale < 320 ? 16 - this.half : this.half - 40;
    ["#f8b800", "#58d854", "#3cbcfc", "#f85898"].forEach((color, i) => {
      const x = middle + left + i * 9;
      const y = screenY(Math.floor(position) * FLOOR);
      const tall = 2 + Math.round(this.bump[i] * 20);
      g.fillStyle = color;
      g.fillRect(x, y - tall, 5, tall);
      g.fillStyle = "#fcfcfc";
      g.fillRect(x + 1, y - tall, 1, tall);
    });
  }

  drawNumber(g, value, right, y) {
    const rows = [
      [7, 5, 5, 5, 7], [2, 6, 2, 2, 7], [7, 1, 7, 4, 7], [7, 1, 7, 1, 7], [5, 5, 7, 1, 1],
      [7, 4, 7, 1, 7], [7, 4, 7, 5, 7], [7, 1, 1, 1, 1], [7, 5, 7, 5, 7], [7, 5, 7, 1, 7],
    ];
    const text = String(value);
    const left = right - text.length * 4 - 2;
    if (left < 1) return;
    g.fillStyle = "#fcfcfc";
    [...text].forEach((digit, i) => {
      rows[digit].forEach((bits, row) => {
        for (let b = 0; b < 3; b++) if (bits & (4 >> b)) g.fillRect(left + i * 4 + b, y + 1 + row, 1, 1);
      });
    });
  }

  // Where a climber walks on a floor: from beside the hole below to under the next one.
  path(floor) {
    const from = floor > 0 ? this.holeAt(floor) : -30;
    const to = this.holeAt(floor + 1);
    return { start: from + (floor > 0 ? Math.sign(to - from || 1) * 20 : 0), to };
  }

  drawCrystals(g, middle, screenY, floor, time) {
    for (const level of [floor, floor + 1]) {
      const { start, to } = this.path(level);
      for (const { at, passed } of this.game.crystals(level)) {
        if (passed) continue;
        const x = Math.round(middle + start + (to - start) * (at / 0.8));
        const y = screenY(level * FLOOR) - 27 + Math.round(Math.sin(time * 4 + at * 9));
        g.fillStyle = "#3cbcfc";
        g.fillRect(x - 1, y - 3, 3, 7);
        g.fillRect(x - 2, y - 1, 5, 3);
        g.fillStyle = "#fcfcfc";
        g.fillRect(x - 1, y - 2, 1, 3);
      }
    }
  }

  // A burst in the colour of the climber who caught the crystal.
  sparkle(player, position) {
    const floor = Math.floor(position);
    const { start, to } = this.path(floor);
    const x = this.width / 2 + start + (to - start) * Math.min(1, (position - floor) / 0.8);
    const y = this.floorY - 27;
    for (let i = 0; i < 9; i++) {
      const angle = (i / 9) * Math.PI * 2;
      this.sparks.push({ x, y, vx: Math.cos(angle) * 34, vy: Math.sin(angle) * 34 - 16, life: 0.5, color: i % 3 ? CLIMBERS[player].h : "#fcfcfc" });
    }
  }

  drawClimber(g, index, middle, screenY, floor, within, playing, time) {
    const { start, to } = this.path(floor);
    const player = this.game && index < this.game.players;
    const lag = player ? 0 : index * 0.05; // the second climber follows a moment later
    const at = Math.max(0, within - lag);
    let x, lift = 0, sprite = STAND, facing = to >= start ? 1 : -1;
    if (!playing) {
      x = -16 + index * 30;
      facing = index ? -1 : 1;
      if (Math.sin(time * 2 + index * 2) > 0.93) lift = 2;
    } else if (at < 0.8) {
      const walk = at / 0.8;
      const beside = (index ? -9 : 9) * facing;
      x = start + (to - start) * walk + (player ? (this.game.players > 1 ? beside * 0.6 : 0) : beside * (1 - walk));
      lift = Math.round(player ? this.game.height(index, this.now) * 20 : this.bump[index] * 7);
      sprite = lift > 2 ? JUMP : Math.floor(at * 32) % 2 ? STEP : STAND;
    } else {
      const jump = (at - 0.8) / 0.2;
      const next = Math.sign(this.holeAt(floor + 2) - to || 1) * 20;
      x = to + next * Math.max(0, jump - 0.6) * 2.5;
      lift = Math.round(FLOOR * jump + 16 * Math.sin(Math.PI * jump));
      sprite = JUMP;
    }
    const colors = { ...SHARED, ...CLIMBERS[index] };
    const px = Math.round(middle + x - 6), py = screenY(floor * FLOOR) - 13 - lift;
    sprite.forEach((row, r) => {
      for (let c = 0; c < 12; c++) {
        const key = row[facing > 0 ? c : 11 - c];
        if (key === ".") continue;
        g.fillStyle = colors[key];
        g.fillRect(px + c, py + r, 1, 1);
      }
    });
  }

  drawSnow(g, w, h, time, delta) {
    g.fillStyle = "#fcfcfc";
    const speed = this.calm.matches ? 0.2 : 1;
    for (const flake of this.snow) {
      flake.y += delta * flake.z * 0.11 * speed;
      flake.x += delta * 0.02 * Math.sin(time + flake.z * 9) * speed;
      if (flake.y > 1) flake.y -= 1;
      const y = (((flake.y * h + this.camera * flake.z * 0.6) % h) + h) % h;
      const size = flake.z > 1.15 ? 2 : 1;
      g.fillRect(Math.floor((((flake.x % 1) + 1) % 1) * w), Math.floor(y), size, size);
    }
  }

  drawSparks(g, delta) {
    this.sparks = this.sparks.filter((s) => (s.life -= delta) > 0);
    for (const s of this.sparks) {
      s.x += s.vx * delta;
      s.y += s.vy * delta;
      s.vy += 70 * delta;
      g.fillStyle = s.color;
      g.fillRect(Math.floor(s.x), Math.floor(s.y), 2, 2);
    }
  }
}
