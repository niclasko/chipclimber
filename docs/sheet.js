// The music sheet: every note appears the moment the model writes it, with its tokens ticking past.
const COLORS = ["#f8b800", "#58d854", "#3cbcfc", "#f85898"];
const UNITS = 32;
const HEIGHT = 44;

// Newer models plan each bar before writing it. In words: does an earlier bar return, and on which chord?
const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
function inWords(text) {
  const [kind, value, mode] = text.split("_");
  if (kind === "at") return `bar ${Number(value) + 1}:`;
  if (kind === "like") return value === "new" ? "new idea" : `like bar ${Number(value) + 1}`;
  if (kind === "chord") return value === "none" ? "no chord" : `${NAMES[value]} ${mode}`;
  return text;
}

export class Sheet {
  constructor(canvas, ticker, bars) {
    this.canvas = canvas;
    this.ticker = ticker;
    this.context = canvas.getContext("2d", { alpha: false });
    canvas.height = HEIGHT;
    this.clear(bars);
  }

  clear(bars) {
    this.bars = bars;
    this.notes = [];
    this.tokens = [];
    this.shown = -1;
    this.canvas.width = bars * UNITS;
    this.ticker.replaceChildren();
  }

  add(tokens, notes) {
    this.tokens.push(...tokens);
    this.notes.push(...notes);
  }

  finish(bars) {
    this.bars = bars;
    this.canvas.width = bars * UNITS;
  }

  // `position` is the playhead in bars or null. While writing, the ticker follows the model instead.
  draw(position, writing, time) {
    const { context: g, bars } = this;
    g.fillStyle = "#0a0f38";
    g.fillRect(0, 0, bars * UNITS, HEIGHT);
    g.fillStyle = "#1b2a6b";
    for (let bar = 1; bar < bars; bar++) g.fillRect(bar * UNITS, 0, 1, HEIGHT);
    const now = position === null ? -1 : position * UNITS;
    for (const { bar, start, length, voice, pitch } of this.notes) {
      const x = bar * UNITS + start;
      // Drums sit at the bottom, everything else is placed by pitch.
      const y = voice === 3 ? HEIGHT - 2 - (pitch % 3) * 2 : 35 - Math.round(((pitch - 24) / 72) * 34);
      const playing = now >= x && now < x + length;
      g.fillStyle = playing ? "#fcfcfc" : COLORS[voice];
      g.fillRect(x, y, voice === 3 ? 1 : Math.max(1, length - 1), playing && voice !== 3 ? 2 : 1);
    }
    const last = this.tokens.at(-1);
    if (writing && last && Math.floor(time * 8) % 2 === 0) {
      g.fillStyle = "#fcfcfc";
      g.fillRect(Math.round(last.at * UNITS) + 1, 0, 2, HEIGHT);
    }
    if (now >= 0) {
      g.fillStyle = "#fcfcfc";
      g.fillRect(Math.round(now), 0, 1, HEIGHT);
    }
    this.tick(writing || position === null ? this.tokens.length : this.tokens.findLastIndex((t) => t.at <= position) + 1);
  }

  tick(end) {
    if (end === this.shown) return;
    this.shown = end;
    this.ticker.replaceChildren(...this.tokens.slice(Math.max(0, end - 14), end).map(({ text, voice }) => {
      const chip = document.createElement("span");
      chip.textContent = inWords(text);
      if (voice >= 0) chip.style.color = COLORS[voice];
      return chip;
    }));
  }
}
