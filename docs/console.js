// The game console on top of the panel. The cartridge sticking out of it is the model in use, and
// pressing it opens the shelf with the others. An original design, drawn from code.
import { CARTRIDGES } from "./cartridges.js?v=11";

const WIDE = 20, TALL = 24; // the room one cartridge takes
const CONSOLE = { width: 44, height: 31, slot: 19 }; // the slot is where the cartridge disappears
const SWAP = 0.6; // seconds

export function drawCartridge(g, { shell, colors, label }, left, top) {
  const { width, main, light, dark } = shell;
  const x = left + (WIDE - width) / 2;
  const box = (color, dx, dy, w, h) => {
    g.fillStyle = color;
    g.fillRect(x + dx, top + dy, w, h);
  };
  box(dark, 0, 1, width, TALL - 1);
  box(main, 1, 0, width - 2, TALL - 2);
  box(light, 1, 0, width - 2, 1);
  box(light, 1, 0, 1, TALL - 2);
  for (let dx = 4; dx < width - 3; dx += 2) box(dark, dx, 1, 1, 2);
  label.forEach((row, dy) => [...row].forEach((key, dx) => box(colors[key], 3 + dx, 5 + dy, 1, 1)));
  box(dark, 4, TALL - 4, width - 8, 1);
}

function drawConsole(g, light) {
  const { width, height, slot } = CONSOLE;
  const box = (color, x, y, w, h) => {
    g.fillStyle = color;
    g.fillRect(x, y, w, h);
  };
  box("#05051c", 1, slot - 1, width - 2, height - slot + 1);
  box("#05051c", 0, slot, width, height - slot - 1);
  box("#dfe9ff", 2, slot, width - 4, 1);
  box("#a9b7ea", 1, slot + 1, width - 2, 4);
  box("#05051c", 10, slot, 24, 2); // the slot
  box("#4a5a86", 1, slot + 5, width - 2, 5);
  box("#e45c10", 1, slot + 5, width - 2, 1);
  box("#1a1020", 25, slot + 7, 5, 2); // two controller ports
  box("#1a1020", 33, slot + 7, 5, 2);
  box("#1b2f7d", 9, slot + 7, 8, 2); // the power button
  box(light ? "#ff5a4f" : "#4a0f18", 4, slot + 7, 2, 2);
  if (light) box("#ffd0c8", 4, slot + 7, 1, 1);
  box("#2a3560", 4, height - 2, 6, 1);
  box("#2a3560", width - 10, height - 2, 6, 1);
}

export class Console {
  // `onChoose(id)` runs when someone picks a cartridge from the shelf.
  constructor({ button, screen, name, shelf, list }, onChoose) {
    Object.assign(this, { button, name, shelf, onChoose });
    this.calm = matchMedia("(prefers-reduced-motion: reduce)");
    this.context = screen.getContext("2d");
    screen.width = CONSOLE.width;
    screen.height = CONSOLE.height;
    this.inserted = this.leaving = null;
    this.busy = false;
    this.swapped = -Infinity;
    this.cards = CARTRIDGES.map((cartridge) => this.card(cartridge));
    list.replaceChildren(...this.cards);
    button.onclick = () => shelf.showModal();
  }

  card(cartridge) {
    const make = (tag, className, textContent = "") => Object.assign(document.createElement(tag), { className, textContent });
    const card = Object.assign(make("button", "cart"), { type: "button" });
    const art = make("canvas", "pixels");
    art.width = WIDE;
    art.height = TALL;
    art.setAttribute("aria-hidden", "true");
    drawCartridge(art.getContext("2d"), cartridge, 0, 0);
    const text = make("span", "about");
    text.append(make("strong", "", cartridge.name), make("span", "size", cartridge.size), make("span", "line", cartridge.line));
    card.append(art, text);
    card.onclick = () => {
      this.shelf.close();
      if (cartridge !== this.inserted) this.onChoose(cartridge.id);
    };
    return card;
  }

  insert(cartridge) {
    if (cartridge === this.inserted) return;
    this.leaving = this.inserted;
    this.inserted = cartridge;
    this.swapped = this.leaving && !this.calm.matches ? performance.now() : -Infinity;
    this.name.textContent = cartridge.name;
    this.button.setAttribute("aria-label", `Cartridge: ${cartridge.name}. Change cartridge`);
    CARTRIDGES.forEach((c, i) => this.cards[i].setAttribute("aria-pressed", c === cartridge));
  }

  draw(now) {
    const g = this.context;
    const { width, height, slot } = CONSOLE;
    g.clearRect(0, 0, width, height);
    // The old cartridge rises out of view, then the new one drops into the slot.
    const progress = Math.min(1, (now - this.swapped) / 1000 / SWAP);
    const out = progress < 0.5;
    const raised = Math.round(slot * (out ? progress * 2 : (1 - progress) * 2));
    const shown = out ? this.leaving : this.inserted;
    if (shown) drawCartridge(g, shown, (width - WIDE) / 2, slot - 18 - raised);
    const blink = this.calm.matches || Math.floor(now / 250) % 2 === 0;
    drawConsole(g, progress === 1 && (!this.busy || blink));
  }
}
