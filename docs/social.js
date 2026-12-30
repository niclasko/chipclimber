// The words and the address of the small service behind the jukebox and the Rambo board.
// People never type anything that is stored: titles and names are picked from these lists and saved as
// numbers. Only ever add at the end, because saved songs point at positions. See service/.
export const API = "https://chipclimber.niclasko.workers.dev";

const HAPPY = "Sunny Golden Cheerful Bouncy Sparkling Brave Merry Shining Lucky Breezy Candy Crystal Rainbow Jolly Dancing Glowing Electric Turbo Snowy Royal Minty Cosmic Silver Flying".split(" ");
const SAD = "Frozen Lonely Misty Silent Forgotten Haunted Stormy Hidden Distant Rusty Ancient Whispering Moonlit Icy Gloomy Restless Wandering Broken Velvet Sleepless Winter Foggy Twilight Phantom".split(" ");
const PLACES = {
  title: "Opening Overture Fanfare Curtain", stage: "Climb Run Rooftop Railway", boss: "Duel Dragon Showdown Robot",
  overworld: "Journey Meadow Trail Horizon", dungeon: "Castle Cavern Tower Labyrinth", town: "Village Market Bakery Harbour",
  space: "Planet Comet Moonbase Galaxy", water: "Lagoon Lighthouse Submarine Waterfall", ending: "Sunset Farewell Homecoming Credits",
  victory: "Parade Trophy Summit Fireworks", gameover: "Shadow Echo Ashes Midnight", menu: "Arcade Cartridge Compass Workshop",
  story: "Legend Letter Dream Secret",
};
const FIRST = "Ice Pixel Turbo Neon Retro Snow Cosmic Laser Disco Thunder Arctic Golden Silver Magic Rocket Crystal Bubble Lucky Mighty Speedy Frosty Sunny Electric Mellow Jumpy Waffle Pepper Maple Lemon Mango Velvet Marble".split(" ");
const SECOND = "Fox Owl Otter Penguin Yeti Badger Moose Lynx Walrus Puffin Hedgehog Rabbit Panda Tiger Koala Falcon Turtle Dolphin Bison Wolf Raccoon Llama Gecko Narwhal Squirrel Heron Bear Seal Robin Reindeer Hamster Crab".split(" ");
const BROTHERS = { "-1": "Martin", "-2": "Niclas" }; // only the owner can add these

const MOODS = [...HAPPY, ...SAD];
const NOUNS = Object.values(PLACES).flatMap((words) => words.split(" "));
export const TITLES = MOODS.length * NOUNS.length;
export const PLAYERS = FIRST.length * SECOND.length;

export const titleOf = (n) => `${MOODS[Math.floor(n / NOUNS.length)]} ${NOUNS[n % NOUNS.length]}`;
export const playerOf = (n) => BROTHERS[n] ?? `${FIRST[Math.floor(n / SECOND.length)]} ${SECOND[n % SECOND.length]}`;

const below = (count) => Math.floor(Math.random() * count);
export const anyPlayer = () => below(PLAYERS);
export function titleFor({ scene, mode }) {
  const place = Object.keys(PLACES).indexOf(scene) * 4 + below(4);
  return ((mode === "major" ? 0 : HAPPY.length) + below(HAPPY.length)) * NOUNS.length + place;
}

export async function call(path, body) {
  const response = await fetch(API + path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body && JSON.stringify(body),
    signal: AbortSignal.timeout(8000),
  });
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(answer.error ?? `HTTP ${response.status}`);
  return answer;
}

// Remembered in this browser only.
export function remember(name, value) {
  try {
    if (value !== undefined) localStorage.setItem(name, JSON.stringify(value));
    return value ?? JSON.parse(localStorage.getItem(name));
  } catch {
    return value ?? null; // storage can be blocked or damaged
  }
}
export function myPlayer() {
  const saved = remember("player");
  return Number.isInteger(saved) && saved >= 0 && saved < PLAYERS ? saved : remember("player", anyPlayer());
}
