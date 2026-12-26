// "Climb along": melody notes become ice crystals, and jumping on the beat catches them.
// Times are in seconds. Positions count bars, so 3.5 is halfway through the fourth bar.

export const JUMP = 0.36; // how long a jump lasts
const REST = 0.3; // on the ground before the next jump, so timing beats mashing
const LATE = 0.1; // a jump this late still counts
const GAPS = { calm: 1.1, medium: 0.95, busy: 0.8, frantic: 0.7 }; // between crystals

// Picks well-spaced melody notes, strong beats first. The end of a bar is left free for the climb.
export function pickCrystals(notes, barSeconds, energy) {
  const melody = notes.filter((n) => n.voice < 2);
  const pool = (melody.length ? melody : notes.filter((n) => n.voice === 2)).filter((n) => n.start >= 2 && n.start <= 24);
  const strength = (n) => (n.start % 8 === 0 ? 0 : n.start % 4 === 0 ? 1 : 2) + n.voice / 2;
  const chosen = [];
  for (const note of [...pool].sort((a, b) => strength(a) - strength(b) || a.start - b.start)) {
    const free = chosen.every((c) => Math.abs(c.at - note.start / 32) * barSeconds >= GAPS[energy]);
    if (free) chosen.push({ at: note.start / 32, pitch: note.pitch, caught: [false, false], passed: false });
  }
  return chosen.sort((a, b) => a.at - b.at);
}

export class Game {
  // `notesAt(floor)` gives the notes of the bar played on that floor, or undefined if not written yet.
  constructor({ players, energy, barSeconds, notesAt }) {
    Object.assign(this, { players, energy, barSeconds, notesAt });
    this.floors = new Map();
    this.jumps = [-Infinity, -Infinity];
    this.reset();
  }

  reset() {
    this.total = 0;
    this.caught = [0, 0];
  }

  crystals(floor) {
    if (!this.floors.has(floor)) {
      const notes = this.notesAt(floor);
      if (!notes) return [];
      this.floors.set(floor, pickCrystals(notes, this.barSeconds, this.energy));
      this.floors.delete(floor - 6);
    }
    return this.floors.get(floor);
  }

  // Returns a crystal if the jump was slightly late but still caught it.
  jump(player, position, now) {
    if (now - this.jumps[player] < JUMP + REST) return null;
    this.jumps[player] = now;
    const floor = Math.floor(position);
    const late = this.crystals(floor).find((c) => {
      const ago = (position - floor - c.at) * this.barSeconds;
      return c.passed && !c.caught[player] && ago >= 0 && ago <= LATE;
    });
    if (late) this.take(late, player);
    return late ?? null;
  }

  take(crystal, player) {
    crystal.caught[player] = true;
    this.caught[player]++;
  }

  // Handles every crystal reached since the last call. Returns the catches as [crystal, player].
  update(position, now) {
    const floor = Math.floor(position), catches = [];
    for (const crystal of this.crystals(floor)) {
      if (crystal.passed || position - floor < crystal.at) continue;
      crystal.passed = true;
      this.total++;
      for (let player = 0; player < this.players; player++) {
        if (now - this.jumps[player] > JUMP) continue;
        this.take(crystal, player);
        catches.push([crystal, player]);
      }
    }
    return catches;
  }

  // Height of a jump from 0 to 1.
  height(player, now) {
    const share = (now - this.jumps[player]) / JUMP;
    return share >= 0 && share <= 1 ? Math.sin(Math.PI * share) : 0;
  }

  score() {
    return this.players === 1
      ? `${this.caught[0]} of ${this.total}`
      : `P1 ${this.caught[0]} : ${this.caught[1]} P2`;
  }
}
