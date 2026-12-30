// Draws the token strips, waveforms and loss chart in how.html.
import { CLIMBERS, SHARED, STAND } from "./scene.js?v=11";

const COLORS = ["#f8b800", "#58d854", "#3cbcfc", "#f85898"];

for (const strip of document.querySelectorAll(".tokens")) {
  // A length or timbre token takes the colour of the note it belongs to.
  const tokens = strip.dataset.tokens.split(" ");
  const kinds = tokens.map((token) => token.split("_")[0].toLowerCase());
  tokens.forEach((token, i) => {
    const chip = document.createElement("span");
    chip.textContent = token;
    chip.className = kinds[i] === "dur" ? kinds[i - 1] : kinds[i] === "timbre" ? kinds[i + 1] : kinds[i];
    strip.append(chip);
  });
}

function wave(name, color, level) {
  let path = "";
  for (let x = 0; x < 60; x++) path += `${x ? "L" : "M"}${x * 2} ${Math.round(24 - level(x) * 18)}H${x * 2 + 2}`;
  return `<div><svg viewBox="0 0 120 48"><path d="${path}" fill="none" stroke="${color}" stroke-width="3"/></svg>${name}</div>`;
}
let shift = 1;
document.getElementById("waves").innerHTML = [
  wave("Pulse 1", COLORS[0], (x) => (x % 20 < 5 ? 1 : -1)),
  wave("Pulse 2", COLORS[1], (x) => (x % 20 < 10 ? 1 : -1)),
  wave("Triangle", COLORS[2], (x) => Math.abs(((x + 15) % 30) - 15) / 7.5 - 1),
  wave("Noise", COLORS[3], () => {
    const bit = (shift ^ (shift >> 1)) & 1;
    shift = (shift >> 1) | (bit << 14);
    return ((shift >> 7) ^ shift) & 1 ? 1 : -1;
  }),
].join("");

async function chart() {
  const response = await fetch("training.json?v=11");
  if (!response.ok) return;
  const log = await response.json();
  const width = 720, height = 300, left = 44, bottom = 262, top = 16;
  const minutes = log.at(-1).minutes;
  const values = log.flatMap((row) => [row.train, row.valid]);
  const low = Math.floor(Math.min(...values) * 2) / 2, high = Math.ceil(Math.max(...values) * 2) / 2;
  const x = (m) => left + (m / minutes) * (width - left - 24);
  const y = (loss) => top + ((high - loss) / (high - low)) * (bottom - top);

  let svg = "";
  for (let loss = low; loss <= high; loss += 0.5) {
    svg += `<path d="M${left} ${y(loss)}H${width - 24}" stroke="#24357f" stroke-width="2" stroke-dasharray="2 6"/>`;
    svg += `<text x="0" y="${y(loss) + 5}">${loss.toFixed(1)}</text>`;
  }
  for (let m = 0; m <= minutes; m += 15) svg += `<text x="${x(m)}" y="${height - 14}" text-anchor="middle">${m}m</text>`;
  const line = (key, color) => {
    const points = log.map((row) => `${x(row.minutes).toFixed(1)} ${y(row[key]).toFixed(1)}`);
    return `<path d="M${points.join("L")}" fill="none" stroke="${color}" stroke-width="4"/>`;
  };
  svg += line("train", "#e45c10") + line("valid", "#7fd4ff");
  svg += `<rect x="${width - 250}" y="20" width="12" height="12" fill="#e45c10"/><text x="${width - 230}" y="31">training</text>`;
  svg += `<rect x="${width - 250}" y="42" width="12" height="12" fill="#7fd4ff"/><text x="${width - 230}" y="53">unseen games</text>`;

  const colors = { ...SHARED, ...CLIMBERS[0] };
  let sprite = "";
  STAND.forEach((row, r) => [...row].forEach((key, c) => {
    if (key !== ".") sprite += `<rect x="${c * 2}" y="${r * 2}" width="2" height="2" fill="${colors[key]}"/>`;
  }));
  const label = `Loss on unseen games falls from ${log[0].valid.toFixed(2)} to ${log.at(-1).valid.toFixed(2)} in ${Math.round(minutes)} minutes`;
  const holder = document.getElementById("chart");
  holder.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}">${svg}<g id="hiker">${sprite}</g></svg>`;

  // The climber walks down the curve once, when the chart scrolls into view.
  const hiker = document.getElementById("hiker");
  const place = (m) => {
    const next = Math.max(1, log.findIndex((row) => row.minutes >= m));
    const a = log[next - 1], b = log[next];
    const share = Math.min(1, Math.max(0, (m - a.minutes) / (b.minutes - a.minutes)));
    const loss = a.valid + (b.valid - a.valid) * share;
    hiker.setAttribute("transform", `translate(${Math.round(x(m)) - 12} ${Math.round(y(loss)) - 28})`);
  };
  place(minutes);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  new IntersectionObserver((entries, observer) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    observer.disconnect();
    const began = performance.now(), first = log[0].minutes;
    const walk = (now) => {
      const share = Math.min(1, (now - began) / 5000);
      place(first + (minutes - first) * share);
      if (share < 1) requestAnimationFrame(walk);
    };
    requestAnimationFrame(walk);
  }, { threshold: 0.6 }).observe(holder);
}
chart();
