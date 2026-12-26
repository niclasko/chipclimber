// Christmas 1986 at the grandparents' country house: Martin and Niclas, one television, one icy mountain.
const canvas = document.getElementById("room");
const g = canvas.getContext("2d");
const LIGHTS = ["#f8b800", "#58d854", "#3cbcfc", "#f85898"];
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

const box = (color, x, y, w, h) => {
  g.fillStyle = color;
  g.fillRect(Math.round(x), Math.round(y), w, h);
};

function tree(time) {
  box("#5a3418", 27, 72, 6, 8);
  for (let row = 0; row < 48; row++) {
    const half = 2 + Math.floor((row % 16) * 0.55 + Math.floor(row / 16) * 4);
    box(row % 16 > 12 ? "#0b5a34" : "#0f7a45", 30 - half, 24 + row, half * 2, 1);
  }
  for (let i = 0; i < 15; i++) {
    const row = 7 + i * 2.8;
    const half = 1 + (row % 16) * 0.5 + Math.floor(row / 16) * 4;
    const lit = (Math.floor(time * 1.5) + i) % 3 > 0;
    box(lit ? LIGHTS[i % 4] : "#3a4a3a", 30 + Math.sin(i * 2.4) * half * 0.8, 24 + row, 2, 2);
  }
  box("#fcf0a0", 28, 20, 4, 4);
  box("#fcf0a0", 26, 21, 8, 2);
}

function gift(x, y, w, h, paper, ribbon) {
  box(paper, x, y, w, h);
  box(ribbon, x + Math.floor(w / 2) - 1, y, 2, h);
  box(ribbon, x + Math.floor(w / 2) - 3, y - 2, 6, 2);
}

function television(time) {
  box("#4a2c1a", 78, 66, 52, 12);
  box("#2e1a10", 82, 70, 20, 6);
  box("#6b4226", 80, 28, 48, 38);
  box("#1a1020", 83, 31, 36, 31);
  box("#c0a080", 122, 34, 3, 3);
  box("#c0a080", 122, 40, 3, 3);
  box("#0c1445", 85, 33, 32, 27);
  // The game on screen: floors scroll down as the two climbers go up.
  const climb = (time * 0.35) % 1;
  for (let floor = -1; floor < 4; floor++) {
    const y = 56 - floor * 9 + climb * 9;
    if (y < 33 || y > 58) continue;
    for (let x = 87; x < 115; x += 4) box("#7fd4ff", x, y, 3, 2);
  }
  const hop = Math.abs(Math.sin(time * 5)) * 2;
  box("#f8b800", 97, 47 - hop, 2, 2);
  box("#e45c10", 97, 49 - hop, 2, 3);
  box("#58d854", 103, 45 + hop, 2, 2);
  box("#00a844", 103, 47 + hop, 2, 3);
}

// Seen from behind, sitting on the floor.
function kid(x, hair, shirt, lean, tall) {
  box("#24357f", x - 1, 88, 16, 5);
  box(shirt, x + 1, 77 - tall, 12, 12 + tall);
  box(shirt, x - 1, 79 - tall, 3, 8 + tall);
  box(shirt, x + 12, 79 - tall, 3, 8 + tall);
  box("#fcd8a8", x + 5 + lean, 75 - tall, 4, 2);
  box(hair, x + 2 + lean, 66 - tall, 10, 9);
  box(hair, x + 3 + lean, 65 - tall, 8, 1);
  box("#fcd8a8", x + 1 + lean, 70 - tall, 1, 3);
  box("#fcd8a8", x + 12 + lean, 70 - tall, 1, 3);
}

function draw(time) {
  // Whitewashed walls between dark beams, in the half-timbered style of southern Sweden.
  box("#cdb995", 0, 0, 160, 80);
  for (let i = 0; i < 90; i++) {
    box(i % 2 ? "#d8c6a4" : "#c0ab86", (i * 67) % 158, (i * 29) % 74, 2 + (i % 3), 1);
  }
  // Lamplight, dithered outwards from the lamp by the clock.
  for (let y = 7; y < 60; y++) {
    for (let x = 58; x < 116; x++) {
      const far = Math.hypot(x - 87, (y - 14) * 1.2);
      if (far < 15 ? (x + y) % 2 === 0 : far < 27 && (x + y * 2) % 4 === 0) box("#f8e4b0", x, y, 1, 1);
    }
  }
  for (const [x, y, w, h] of [[0, 0, 160, 6], [0, 75, 160, 5], [0, 0, 5, 80], [48, 0, 5, 80], [155, 0, 5, 80]]) {
    box("#4a2c1a", x, y, w, h);
    box("#5f3a22", x, y, w > h ? w : 1, w > h ? 1 : h);
  }
  for (let i = 0; i < 43; i++) box("#4a2c1a", 5 + i, 74 - Math.floor(i * 1.55), 1, 5);
  box("#2e1a10", 87, 6, 1, 5);
  box("#b02040", 83, 11, 9, 2);
  box("#b02040", 81, 13, 13, 3);
  box("#fcf0a0", 84, 16, 7, 1);
  // A quarter past eleven, well after bedtime.
  box("#5f3a22", 56, 10, 13, 13);
  box("#fcfcfc", 57, 11, 11, 11);
  box("#1a1020", 62, 13, 1, 4);
  box("#1a1020", 60, 13, 1, 2);
  box("#1a1020", 61, 14, 1, 2);
  box("#1a1020", 62, 16, 5, 1);
  box("#5c3420", 0, 80, 160, 20);
  box("#7a1f2c", 48, 84, 100, 13);
  box("#a83a3a", 50, 85, 96, 1);
  box("#a83a3a", 50, 95, 96, 1);

  box("#6b4226", 134, 16, 22, 28);
  box("#0c1445", 136, 18, 18, 24);
  box("#16294f", 136, 32, 18, 3);
  box("#5a7fb8", 136, 35, 18, 7);
  box("#7fd4ff", 139, 36, 7, 1);
  for (let i = 0; i < 12; i++) {
    const y = (i * 7 + time * (3 + (i % 3))) % 24;
    box("#fcfcfc", 136 + ((i * 11) % 18), 18 + y, 1, 1);
  }
  box("#6b4226", 144, 18, 2, 24);
  box("#6b4226", 136, 29, 18, 2);

  // An electric candle arch, found in Swedish windows every December.
  for (let i = 0; i < 7; i++) {
    const tall = 7 - Math.abs(i - 3) * 2;
    box("#fcfcfc", 138 + i * 2 + (i > 3 ? 1 : 0), 40 - tall, 1, tall);
    box("#fcd040", 138 + i * 2 + (i > 3 ? 1 : 0), 39 - tall, 1, 1);
  }
  box("#b02040", 137, 40, 16, 2);

  tree(time);
  gift(10, 76, 12, 9, "#b02040", "#fcf0a0");
  gift(38, 78, 10, 7, "#2a5fae", "#fcfcfc");
  // A rental tape. Look closely.
  box("#1a1020", 148, 84, 10, 6);
  box("#fcfcfc", 150, 85, 6, 2);
  box("#f85898", 150, 87, 6, 1);
  if (time % 5 < 0.5) {
    box("#fcfcfc", 156, 81, 1, 5);
    box("#fcfcfc", 154, 83, 5, 1);
  }
  television(time);
  // Light from the screen falls on the rug, dithered like the console would do it.
  const reach = 26 + Math.round(Math.sin(time * 9));
  for (let y = 81; y < 97; y++) {
    for (let x = 101 - reach - (y - 81); x < 101 + reach + (y - 81); x++) {
      if ((x + y * 2) % 4 === 0) box("#7f8fc8", x, y, 1, 1);
    }
  }
  box("#1a1020", 91, 78, 1, 9);
  box("#1a1020", 114, 78, 1, 9);
  kid(84, "#7a4a20", "#e45c10", Math.round(Math.sin(time * 1.3)), 3);
  kid(108, "#d8a850", "#00a844", Math.round(Math.sin(time * 1.7 + 2)), 0);
}

if (still) {
  draw(1);
} else {
  let last = -1;
  const loop = (now) => {
    const tick = Math.floor(now / 83); // about 12 frames per second suits the style
    if (tick !== last) draw((last = tick) / 12);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
