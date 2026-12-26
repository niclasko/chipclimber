// Invents song ideas. Every mood suits its place, and every word is one that prompt.js understands.

export const FAVOURITES = [
  "Christmas 1986", "icy mountain climb", "final boss, fast and angry", "spooky castle", "happy village shop",
  "lonely space station", "underwater, calm", "ninja chase at night",
];

const GROUPS = [
  {
    moods: ["spooky", "haunted", "gloomy", "mysterious", "eerie"],
    places: ["castle", "ice cave", "dungeon", "tower", "temple", "ghost town", "graveyard", "pirate ship"],
    extras: ["slow", "no drums", "quiet", "very slow", "at night", ""],
  },
  {
    moods: ["happy", "cheerful", "sunny", "silly", "bouncy", "playful"],
    places: ["village", "beach", "island", "birthday party", "snow race", "market", "robot dance", "forest adventure"],
    extras: ["fast", "with my brother", "energetic", "upbeat", ""],
  },
  {
    moods: ["angry", "dark", "evil", "intense", "furious"],
    places: ["dragon battle", "robot boss", "final boss", "demon fight", "space battle", "ninja duel"],
    extras: ["fast", "very fast", "heavy drums", "frantic", ""],
  },
  {
    moods: ["lonely", "sad", "melancholic", "mysterious"],
    places: ["planet", "lighthouse", "moon", "desert journey", "winter forest", "submarine"],
    extras: ["slow", "calm", "no drums", "soft", ""],
  },
  {
    moods: ["heroic", "brave", "epic", "glorious"],
    places: ["mountain climb", "knight quest", "victory", "airship journey", "kingdom adventure", "champion"],
    extras: ["fast", "energetic", "heavy drums", ""],
  },
  {
    moods: ["peaceful", "dreamy", "warm", "sweet"],
    places: ["lake", "sunset", "village", "snow", "clouds", "ocean", "home"],
    extras: ["slow", "no drums", "soft", "very calm", ""],
  },
];

const pick = (list, random) => list[Math.floor(random() * list.length)];

export function invent(random = Math.random) {
  const { moods, places, extras } = pick(GROUPS, random);
  const extra = pick(extras, random);
  return `${pick(moods, random)} ${pick(places, random)}${extra && `, ${extra}`}`;
}

// A few different ideas.
export function inventSeveral(count, random = Math.random) {
  const ideas = new Set();
  while (ideas.size < count) ideas.add(invent(random));
  return [...ideas];
}
