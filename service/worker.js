// The service behind the jukebox and the Rambo board. It runs on Cloudflare Workers with a D1 database.
// It stores no text from visitors: every value must be a number in range or a choice from a fixed list.
import { CARTRIDGES } from "../docs/cartridges.js";
import { VALID } from "../docs/controls.js";
import { PLAYERS, TITLES } from "../docs/social.js";

const SITES = /^(https:\/\/niclasko\.github\.io|http:\/\/(localhost|127\.0\.0\.1):\d+)$/;
const SETTINGS = ["scene", "mode", "tonic", "tempo", "energy", "register", "drums", "touch", "theme", "bass", "rhythm"];
const FIRST = 8; // songs from before the others were added are stored without them, so an unused one is left out
const ALLOWED = { ...VALID, tonic: [...Array(12).keys()].map(String) };
const DAILY = { song: 20, star: 200, time: 40 }; // per visitor
const SONGS_A_DAY = 1000; // from everyone together
const FASTEST = 720; // hundredths of a second. The game itself cannot be finished faster.
const SHOWN = 50, BOARD = 10;

class Refusal extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}
const whole = (value, low, high) => {
  if (!Number.isInteger(value) || value < low || value > high) throw new Refusal(400, "That is not on the list.");
  return value;
};

// A visitor is a scrambled address. The key it is scrambled with changes daily, and both are deleted every night.
const today = () => new Date().toISOString().slice(0, 10);
async function visitorOf(request, db) {
  const day = today();
  await db.prepare("INSERT INTO keys (day, secret) VALUES (?, ?) ON CONFLICT DO NOTHING").bind(day, crypto.randomUUID()).run();
  const { secret } = await db.prepare("SELECT secret FROM keys WHERE day = ?").bind(day).first();
  let address = request.headers.get("CF-Connecting-IP") ?? "";
  if (address.includes(":")) address = address.split(":").slice(0, 4).join(":"); // one home, many IPv6 addresses
  const encode = (text) => new TextEncoder().encode(text);
  const key = await crypto.subtle.importKey("raw", encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const bytes = new Uint8Array(await crypto.subtle.sign("HMAC", key, encode(address)));
  return [...bytes.slice(0, 12)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function checkLimit(db, visitor, kind) {
  const { count } = await db.prepare("SELECT COUNT(*) AS count FROM visits WHERE visitor = ? AND kind = ?").bind(visitor, kind).first();
  if (count >= DAILY[kind]) throw new Refusal(429, "That is enough for today. Come back tomorrow!");
}
const visit = (db, visitor, kind, ref) =>
  db.prepare("INSERT INTO visits (visitor, kind, ref, day) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING").bind(visitor, kind, ref, today());

async function listSongs(db, sort) {
  const order = sort === "new" ? "id DESC" : "stars DESC, id DESC";
  const [songs, carts] = await db.batch([
    db.prepare(`SELECT id, seed, cart, settings, title, player, stars FROM songs ORDER BY ${order} LIMIT ${SHOWN}`),
    db.prepare("SELECT cart, songs, stars FROM carts"),
  ]);
  const unpack = (settings) => Object.fromEntries(settings.split(",").map((value, i) => [SETTINGS[i], value]));
  return { songs: songs.results.map((song) => ({ ...song, settings: unpack(song.settings) })), carts: carts.results };
}

async function addSong(db, visitor, { seed, cart, settings, title, player }) {
  whole(seed, 0, 2 ** 32 - 1);
  whole(title, 0, TITLES - 1);
  whole(player, 0, PLAYERS - 1);
  if (!CARTRIDGES.some(({ id }) => id === cart)) throw new Refusal(400, "Unknown cartridge.");
  const values = SETTINGS.map((name) => settings?.[name] ?? "any");
  if (!values.every((value, i) => ALLOWED[SETTINGS[i]].includes(value))) throw new Refusal(400, "Unknown setting.");
  while (values.length > FIRST && values.at(-1) === "any") values.pop();
  await checkLimit(db, visitor, "song");
  const { count } = await db.prepare("SELECT COUNT(*) AS count FROM visits WHERE kind = 'song'").first();
  if (count >= SONGS_A_DAY) throw new Refusal(429, "The jukebox is full for today. Come back tomorrow!");
  const packed = values.join(",");
  const added = await db.prepare(
    "INSERT INTO songs (seed, cart, settings, title, player) VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING RETURNING id",
  ).bind(seed, cart, packed, title, player).first();
  if (!added) {
    const { id } = await db.prepare("SELECT id FROM songs WHERE seed = ? AND cart = ? AND settings = ?").bind(seed, cart, packed).first();
    return { id, already: true };
  }
  await db.batch([
    visit(db, visitor, "song", added.id),
    db.prepare("INSERT INTO carts (cart, songs, stars) VALUES (?, 1, 0) ON CONFLICT (cart) DO UPDATE SET songs = songs + 1").bind(cart),
  ]);
  return { id: added.id };
}

async function addStar(db, visitor, id) {
  await checkLimit(db, visitor, "star");
  const song = await db.prepare("SELECT cart, stars FROM songs WHERE id = ?").bind(id).first();
  if (!song) throw new Refusal(404, "That song is gone.");
  const { meta } = await visit(db, visitor, "star", id).run();
  if (!meta.changes) return { stars: song.stars, already: true };
  await db.batch([
    db.prepare("UPDATE songs SET stars = stars + 1 WHERE id = ?").bind(id),
    db.prepare("UPDATE carts SET stars = stars + 1 WHERE cart = ?").bind(song.cart),
  ]);
  return { stars: song.stars + 1 };
}

const listTimes = async (db) =>
  ({ times: (await db.prepare(`SELECT player, time FROM times ORDER BY time, player LIMIT ${BOARD}`).all()).results });

async function addTime(db, visitor, { player, time }) {
  whole(player, 0, PLAYERS - 1);
  whole(time, FASTEST, 9999);
  await checkLimit(db, visitor, "time");
  await db.batch([
    db.prepare("INSERT INTO times (player, time) VALUES (?, ?) ON CONFLICT (player) DO UPDATE SET time = MIN(time, excluded.time)").bind(player, time),
    visit(db, visitor, "time", Date.now()),
  ]);
  return listTimes(db);
}

async function answer(request, db) {
  const { pathname, searchParams } = new URL(request.url);
  if (request.method === "GET") {
    if (pathname === "/songs") return listSongs(db, searchParams.get("sort"));
    if (pathname === "/times") return listTimes(db);
    throw new Refusal(404, "Nothing here.");
  }
  if (request.method !== "POST") throw new Refusal(405, "Not possible.");
  if (!SITES.test(request.headers.get("Origin") ?? "")) throw new Refusal(403, "Only from the Chipclimber site.");
  const text = await request.text();
  if (text.length > 1000) throw new Refusal(413, "Too long.");
  let body;
  try {
    body = JSON.parse(text);
  } catch {}
  if (!body || typeof body !== "object") throw new Refusal(400, "Not understood.");
  const star = pathname.match(/^\/songs\/(\d{1,12})\/star$/);
  if (!star && !["/songs", "/times"].includes(pathname)) throw new Refusal(404, "Nothing here.");
  const visitor = await visitorOf(request, db);
  if (star) return addStar(db, visitor, Number(star[1]));
  return pathname === "/songs" ? addSong(db, visitor, body) : addTime(db, visitor, body);
}

export default {
  async fetch(request, { DB }) {
    const origin = request.headers.get("Origin") ?? "";
    const headers = {
      "Access-Control-Allow-Origin": SITES.test(origin) ? origin : "https://niclasko.github.io",
      "Access-Control-Allow-Headers": "Content-Type",
      "Access-Control-Max-Age": "86400",
      "Cache-Control": "no-store",
      Vary: "Origin",
    };
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers });
    try {
      return Response.json(await answer(request, DB), { headers });
    } catch (error) {
      if (!(error instanceof Refusal)) console.error(error);
      const known = error instanceof Refusal;
      return Response.json({ error: known ? error.message : "Something broke. Try again later." }, { status: known ? error.status : 500, headers });
    }
  },
  async scheduled(event, { DB }) {
    await DB.batch(["visits", "keys"].map((table) => DB.prepare(`DELETE FROM ${table} WHERE day < ?`).bind(today())));
  },
};
