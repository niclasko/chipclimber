// Turns free text such as "spooky castle, slow and sad" into the controls the model was trained on.

export const SCENES = [
  "title", "stage", "boss", "overworld", "dungeon", "town",
  "space", "water", "ending", "victory", "gameover", "menu", "story",
];
export const ENERGIES = ["calm", "medium", "busy", "frantic"];

// [words, effect]. Mood is negative for minor and positive for major. Energy and speed add up.
// A trailing * matches any word ending.
const LEXICON = [
  ["boss battle* fight* war warrior* enemy enemies duel villain* showdown combat monster* dragon* demon* attack*", { scene: "boss", mood: -2, energy: 1.5, speed: 1 }],
  ["castle* dungeon* cave* cavern* tower* temple* tomb* crypt* underground labyrinth maze ruins fortress mine* sewer*", { scene: "dungeon", mood: -1.5 }],
  ["haunted ghost* spooky scary creepy horror vampire* witch* halloween zombie* eerie graveyard skeleton*", { scene: "dungeon", mood: -2.5, speed: -0.5 }],
  ["ice icy snow* frozen frost* winter glacier* mountain* climb* climber* summit peak* avalanche christmas xmas santa", { scene: "stage", mood: 1.5, energy: 0.5 }],
  ["space* star stars galaxy galaxies planet* moon* cosmic cosmos alien* rocket* astronaut* orbit* nebula ufo* sci-fi scifi", { scene: "space", mood: -1 }],
  ["sky clouds cloud flying fly airplane* plane* airship* wings bird*", { scene: "space", mood: 1.5 }],
  ["water* underwater sea ocean* river* lake* fish* swim* beach* island* surf* sail* ship* pirate* boat* submarine* rain* aquatic coral", { scene: "water", mood: 0.5 }],
  ["town* village* shop* market* house* home inn church city cities store cafe bar tavern casino", { scene: "town", mood: 1.5, energy: -0.5 }],
  ["overworld map field* forest* wood* jungle* desert* travel* journey* adventure* explor* quest* world hill* road* valley plains", { scene: "overworld", mood: 0.5 }],
  ["title opening main theme", { scene: "title" }],
  ["ending credits farewell goodbye finale epilogue sunset", { scene: "ending", mood: 1, speed: -0.5 }],
  ["victory win winning winner* triumph* fanfare celebrat* champion* congratulations success party birthday", { scene: "victory", mood: 3, energy: 0.5 }],
  ["death dead dying lose losing lost defeat* funeral failure gameover", { scene: "gameover", mood: -2.5, speed: -1, energy: -1 }],
  ["menu select password options lobby waiting elevator", { scene: "menu", energy: -0.5 }],
  ["story intro prologue cutscene memory memories dialog* legend* tale", { scene: "story", energy: -0.5 }],
  ["stage level action run* jump* race* racing car* chase* ninja* robot* cyber* platformer sport* football hockey skate* street arcade train motorcycle*", { scene: "stage", energy: 1, speed: 0.7 }],

  ["happy cheerful fun joyful joy bright sunny cute silly funny playful bouncy upbeat optimistic nostalgic warm sweet love* summer spring sunshine candy friend* brother* kids", { mood: 3 }],
  ["sad melancholy melancholic gloomy lonely tragic crying tears dark evil sinister mysterious mystery tense tension ominous angry minor night shadow* gothic danger*", { mood: -3 }],
  ["major", { mood: 6 }],
  ["heroic epic brave glorious hero* knight* mighty king* queen* royal majestic", { mood: 0.5, energy: 1, speed: 0.3 }],

  ["fast quick speedy rapid racing turbo hurry rushing speed", { speed: 2.5, energy: 1.5 }],
  ["slow slowly gentle ballad lazy sleepy lullaby", { speed: -2.5, energy: -1.5 }],
  ["calm relax* peaceful quiet soft chill mellow ambient serene dreamy dream* simple minimal soothing tranquil zen", { energy: -2.5, speed: -1 }],
  ["intense crazy frantic chaos chaotic wild insane hectic hard hardcore metal rock punk heavy furious panic explosion* fire lava", { energy: 2.5, speed: 1.5 }],
  ["energetic exciting excited dance dancing disco techno funky funk groovy party driving powerful busy", { energy: 1.5, speed: 0.8 }],
];

// How each trait token is called when a word pushes it down or up.
const TRAITS = {
  register: ["low", "high"],
  drums: ["none", "heavy"],
  touch: ["short", "long"],
};

LEXICON.push(
  ["haunted ghost* spooky scary creepy horror vampire* witch* halloween zombie* eerie graveyard skeleton* evil sinister ominous", { register: -1, touch: 1 }],
  ["castle* dungeon* cave* cavern* tomb* crypt* underground demon* deep low dark", { register: -1 }],
  ["happy cheerful joyful funny playful bouncy silly cute upbeat party birthday", { touch: -1 }],
  ["sad melancholy melancholic lonely gloomy tears crying funeral farewell goodbye", { touch: 1, drums: -1 }],
  ["calm relax* peaceful quiet soft gentle lullaby sleepy serene soothing tranquil ambient zen dreamy", { touch: 1, drums: -1 }],
  ["boss battle* fight* war attack* chase* race* racing action intense frantic hectic metal rock punk", { drums: 1, touch: -1 }],
  ["heroic epic brave glorious triumph* victory fanfare royal majestic", { drums: 1 }],
  ["space* star stars galaxy galaxies planet* cosmic cosmos nebula", { register: 1, touch: 1 }],
  ["water* underwater sea ocean* river* lake* swim* rain* aquatic", { touch: 1 }],
  ["ice icy snow* frozen frost* winter glacier* christmas xmas bell* high tiny", { register: 1, touch: -1 }],
  ["drum* percussion beat* dance dancing disco techno march*", { drums: 1 }],
);

// Only some cartridges know these, so other requests keep meaning exactly what they did.
const STORY = {
  theme: ["rare", "often"],
  bass: ["steady", "restless"],
  rhythm: ["straight", "offbeat"],
};
const STORY_LEXICON = [
  ["catchy hook* chorus* refrain* earworm* memorable repeat* returning recurring anthem* sing-along singalong familiar", { theme: 1 }],
  ["wandering rambling unpredictable improvis* evolving ever-changing restless", { theme: -1 }],
  ["walking groovy groove* funky funk disco boogie* jazz*", { bass: 1 }],
  ["drone* droning hypnotic steady", { bass: -1 }],
  ["offbeat off-beat syncopat* swing* swinging jazz* funky funk groovy groove* latin samba reggae ska ragtime bouncy", { rhythm: 1 }],
  ["straight march* marching military", { rhythm: -1 }],
].map(([words, effect]) => [words, { ...effect, story: true }]);

const RULES = new Map();
const STEMS = [];
for (const [words, effect] of [...LEXICON, ...STORY_LEXICON]) {
  for (const word of words.split(" ")) {
    if (word.endsWith("*")) STEMS.push([word.slice(0, -1), effect]);
    else RULES.set(word, [...(RULES.get(word) ?? []), effect]);
  }
}

function effectsOf(word, story) {
  const effects = [...(RULES.get(word) ?? [])];
  for (const [stem, effect] of STEMS) if (word.startsWith(stem)) effects.push(effect);
  return new Set(effects.filter((effect) => story || !effect.story));
}

const squash = (text) => text.toLowerCase().normalize("NFD").replace(/[^a-z0-9]/g, "");

// The model never sees game names. A name only borrows that soundtrack's typical mood and tempo.
function findGame(text, games) {
  const typed = squash(text);
  let best = null;
  for (const name of Object.keys(games)) {
    const key = squash(name);
    if (key.length >= 5 && typed.includes(key) && key.length > (best?.key.length ?? 0)) best = { name, key };
  }
  return best?.name ?? null;
}

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// Tempos that at least 5% of the training songs use. Others give the model little to go on.
const COMMON_TEMPOS = [1, 2, 5, 8, 11, 13];

// `learned` comes from chipclimber/words.py and covers words that are not in the list above.
export function interpret(text, { games = {}, learned = {}, random = Math.random, story = false } = {}) {
  const lower = text.toLowerCase();
  const words = lower.replace(/['\u2019]s\b/g, "").match(/[a-z][a-z'-]*/g) ?? [];
  const scenes = {};
  const understood = [];
  let mood = 0, energy = 0, speed = 0;
  let hint = 0; // learned mood: a nudge to the odds, never a decision
  const guesses = {};
  const pushes = { register: 0, drums: 0, touch: 0, theme: 0, bass: 0, rhythm: 0 };

  const game = findGame(text, games);
  const profile = game ? games[game] : null;
  if (game) understood.push(game);

  words.forEach((word, i) => {
    const negated = ["not", "no", "without", "less"].includes(words[i - 1]) ||
      (["too", "so", "very"].includes(words[i - 1]) && words[i - 2] === "not");
    const strong = ["very", "really", "super", "extremely", "ultra"].includes(words[i - 1]) && !negated;
    // Words inside a game title describe the game, not the request.
    const inTitle = game && squash(game).includes(squash(word));
    const effects = inTitle ? new Set() : effectsOf(word, story);
    if (!inTitle && !effects.size && !negated && Object.hasOwn(learned, word)) {
      const [scene, major, busy] = learned[word];
      hint += major;
      energy += busy;
      if (scene >= 0) {
        guesses[SCENES[scene]] = (guesses[SCENES[scene]] ?? 0) + 1;
        understood.push(word);
      }
    }
    if (effects.size) understood.push(negated ? `${["no", "without", "less"].includes(words[i - 1]) ? words[i - 1] : "not"} ${word}` : word);
    for (const effect of effects) {
      const weight = negated ? -0.6 : strong ? 1.6 : 1;
      if (effect.scene && !negated) scenes[effect.scene] = (scenes[effect.scene] ?? 0) + 1;
      mood += (effect.mood ?? 0) * weight;
      energy += (effect.energy ?? 0) * weight;
      speed += (effect.speed ?? 0) * weight;
      for (const trait in pushes) pushes[trait] += (effect[trait] ?? 0) * weight;
    }
  });
  if (/game\s+over/.test(lower)) scenes.gameover = 9;

  const ranked = Object.entries(scenes).sort((a, b) => b[1] - a[1]);
  const guessed = Object.entries(guesses).sort((a, b) => b[1] - a[1]);
  const scene = ranked[0]?.[0] ?? guessed[0]?.[0] ?? (profile?.scene !== "any" && profile?.scene) ?? null;
  const baseEnergy = profile ? ENERGIES.indexOf(profile.energy) : 1.6;
  const baseTempo = profile ? Number(profile.tempo) : null;
  const asked = lower.match(/(\d{2,3})\s*bpm/);
  if (asked) understood.push(`${asked[1]} bpm`);
  let bpm = asked ? Number(asked[1]) : (baseTempo === null ? 124 : tempoToBpm(baseTempo)) + speed * 13;
  if (!asked) bpm += (random() - 0.5) * 10;
  while (bpm > 164 && asked) bpm /= 2;
  while (bpm < 82 && asked) bpm *= 2;
  if (!asked) {
    const distance = (index) => Math.abs(tempoToBpm(index) - bpm);
    bpm = tempoToBpm(COMMON_TEMPOS.reduce((a, b) => (distance(b) < distance(a) ? b : a)));
  }

  // Traits nobody asked for are left out, so the model chooses them itself.
  const traits = {};
  for (const [trait, [down, up]] of Object.entries({ ...TRAITS, ...STORY })) {
    if (pushes[trait]) traits[trait] = pushes[trait] < 0 ? down : up;
  }

  // Which settings the text decided, as opposed to the ones left to chance.
  const decided = Object.keys(traits);
  if (scene) decided.push("scene");
  if (mood || hint || profile) decided.push("mode");
  if (energy || profile) decided.push("energy");
  if (asked || speed || profile) decided.push("tempo");

  return {
    decided,
    traits,
    tonic: Math.floor(random() * 12),
    scene: scene || SCENES[Math.floor(random() * 6)],
    mode: mood > 0 ? "major" : mood < 0 ? "minor" : profile?.mode ?? (random() < 1 / (1 + Math.exp(-hint)) ? "major" : "minor"),
    energy: ENERGIES[clamp(Math.round(baseEnergy + energy * 0.6), 0, 3)],
    bpm: Math.round(clamp(bpm, 82, 164)),
    understood: [...new Set(understood)],
  };
}

// Tempo buckets match tempo_index in chipclimber/tokenizer.py.
export function bpmToTempo(bpm) {
  const step = 900 / bpm;
  return clamp(Math.floor(Math.log2(step / 5.5) * 16), 0, 15);
}

export function tempoToBpm(index) {
  return 900 / (5.5 * 2 ** ((index + 0.5) / 16));
}
