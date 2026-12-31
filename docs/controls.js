// The options menu. It shows what the words did, and lets you overrule any of it by hand.
import { ENERGIES, SCENES, tempoToBpm } from "./prompt.js?v=16";

const FIELDS = [
  { name: "mode", label: "Mood", options: [["minor", "Sad"], ["major", "Happy"]] },
  { name: "scene", label: "Place", list: SCENES },
  // Tempo tokens run from fast to slow, so the slider is flipped.
  { name: "tempo", label: "Speed", steps: 16, read: (v) => String(15 - v), write: (v) => 15 - v, text: (v) => `${Math.round(tempoToBpm(Number(v)))} bpm` },
  { name: "energy", label: "Energy", steps: 4, read: (v) => ENERGIES[v], write: (v) => ENERGIES.indexOf(v), text: (v) => v },
  { name: "register", more: true, label: "Pitch", options: [["any", "Auto"], ["low", "Low"], ["middle", "Mid"], ["high", "High"]] },
  { name: "drums", more: true, label: "Drums", options: [["any", "Auto"], ["none", "Off"], ["some", "Some"], ["heavy", "Big"]] },
  { name: "touch", more: true, label: "Notes", options: [["any", "Auto"], ["short", "Short"], ["medium", "Mid"], ["long", "Long"]] },
  // For cartridges that know them.
  { name: "theme", more: true, story: true, label: "Themes", options: [["any", "Auto"], ["rare", "Few"], ["some", "Some"], ["often", "Many"]] },
  { name: "bass", more: true, story: true, label: "Bass", options: [["any", "Auto"], ["steady", "Calm"], ["moving", "Mid"], ["restless", "Busy"]] },
  { name: "rhythm", more: true, story: true, label: "Swing", options: [["any", "Auto"], ["straight", "None"], ["mixed", "Some"], ["offbeat", "Lots"]] },
];

export const STORY = FIELDS.filter((f) => f.story).map((f) => f.name);

export const VALID = Object.fromEntries(FIELDS.map((f) => [
  f.name,
  f.list ?? f.options?.map(([value]) => value) ?? [...Array(f.steps).keys()].map(f.read),
]));

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

export class Controls {
  // `onChange(name, value)` runs when someone changes a setting by hand.
  constructor(holder, onChange) {
    this.fields = {};
    this.more = element("div", { id: "more", hidden: true });
    this.toggle = element("button", { type: "button", id: "more-toggle" });
    this.toggle.setAttribute("aria-controls", "more");
    this.toggle.onclick = () => {
      this.more.hidden = !this.more.hidden;
      this.label();
    };
    for (const field of FIELDS) {
      const { box, show } = this.build(field, (value) => onChange(field.name, value));
      this.fields[field.name] = { box, show, value: null, field };
      (field.more ? this.more : holder).append(box);
    }
    holder.append(this.toggle, this.more);
  }

  // When closed, the toggle still tells which of the hidden settings are in use.
  label() {
    const open = !this.more.hidden;
    const used = Object.values(this.fields).filter(({ field, value }) => field.more && value && value !== "any");
    const list = used.map(({ field, value }) => `${field.label} ${field.options.find(([v]) => v === value)[1].toLowerCase()}`);
    this.toggle.textContent = open ? "- Less" : `+ More${list.length ? `: ${list.join(", ")}` : ""}`;
    this.toggle.dataset.from = open || !used.length ? "" : used.some(({ box }) => box.dataset.from === "words") ? "words" : "hand";
    this.toggle.setAttribute("aria-expanded", open);
  }

  build({ name, label, options, list, steps, read, write, text }, changed) {
    const title = element("span", { className: "name", textContent: label });
    if (options) {
      const radios = options.map(([value, caption]) => {
        const radio = element("input", { type: "radio", name, value });
        radio.onchange = () => changed(value);
        return [radio, element("label", {}, radio, element("span", { textContent: caption }))];
      });
      const box = element("div", { className: "field" }, title, element("div", { className: "segments" }, ...radios.map(([, l]) => l)));
      box.setAttribute("role", "radiogroup");
      box.setAttribute("aria-label", label);
      return { box, show: (value) => radios.forEach(([radio]) => (radio.checked = radio.value === value)) };
    }
    if (list) {
      const select = element("select", {}, ...list.map((s) => new Option(s === "gameover" ? "game over" : s, s)));
      select.onchange = () => changed(select.value);
      return { box: element("label", { className: "field" }, title, select), show: (value) => (select.value = value) };
    }
    const slider = element("input", { type: "range", min: 0, max: steps - 1, step: 1 });
    const readout = element("span", { className: "value" });
    const show = (value) => {
      slider.value = write(value);
      slider.style.setProperty("--fill", `${(write(value) / (steps - 1)) * 100}%`);
      readout.textContent = text(value);
      slider.setAttribute("aria-valuetext", text(value));
    };
    slider.oninput = () => show(read(Number(slider.value)));
    slider.onchange = () => changed(read(Number(slider.value)));
    return { box: element("label", { className: "field" }, title, slider, readout), show };
  }

  // Gold marks what came from the words, white what was set by hand.
  show(values, fromWords, byHand, story) {
    for (const [name, field] of Object.entries(this.fields)) {
      field.box.hidden = Boolean(field.field.story && !story);
      const value = values[name] ?? "any";
      const from = name in byHand ? "hand" : fromWords.includes(name) ? "words" : "";
      const changed = field.value !== value || field.box.dataset.from !== from;
      field.show(value);
      field.box.dataset.from = from;
      if (changed && from === "words") {
        field.box.classList.remove("flash");
        void field.box.offsetWidth; // restarts the animation
        field.box.classList.add("flash");
      }
      field.value = value;
    }
    this.label();
  }
}
