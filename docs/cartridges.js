// Every model the site offers. A new one needs an entry here, its file, and nothing else.
// Song links carry the id, so never rename one. The first is the default, and links leave it out.
export const CARTRIDGES = [
  {
    id: "original",
    name: "Chipclimber",
    file: "model.bin?v=9",
    size: "7.7 MB",
    line: "The original. Learned from 3,061 NES songs.",
    shell: { width: 20, main: "#8fa3c8", light: "#dfe9ff", dark: "#4a5a86" },
    colors: { ".": "#132056", n: "#1b2f7d", w: "#fcfcfc", i: "#7fd4ff", b: "#2a5fae", r: "#e45c10", g: "#00a844", y: "#f8b800" },
    label: [
      "..........y...",
      "..w...w.......",
      "......ww......",
      ".....wwww...w.",
      ".....wwiw.....",
      "....wwiiww....",
      "...wiwiiiww...",
      "...iiiibiiw...",
      "..iibiibbiii..",
      ".iibbibbbibii.",
      ".ibbbbrbbgbbi.",
      "nbbbbbrbbgbbbn",
      "wwwwwwwwwwwwww",
    ],
  },
  {
    id: "pocket",
    name: "Pocket Climber",
    file: "pocket.bin?v=9",
    size: "1.8 MB",
    line: "As many weights as the original, but nearly all are just -1, 0 or +1.",
    shell: { width: 16, main: "#f8b800", light: "#ffe08a", dark: "#a86c00" },
    colors: { ".": "#3a1408", w: "#fcfcfc", o: "#e45c10", y: "#f8b800", i: "#7fd4ff" },
    label: [
      "oooooooooo",
      "..........",
      "..........",
      "...yyy....",
      "...y.y..i.",
      "ww.y.y.iii",
      "...y.y..i.",
      "...yyy....",
      "..........",
      "..........",
      "oooooooooo",
      "yyyyyyyyyy",
      "oooooooooo",
    ],
  },
];

export const byId = (id) => CARTRIDGES.find((cartridge) => cartridge.id === id) ?? CARTRIDGES[0];
