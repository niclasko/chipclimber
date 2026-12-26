// A small software version of the NES sound chip: two pulse waves, a 4-bit triangle and LFSR noise.

const DUTY = [0.125, 0.25, 0.5, 0.75];
const LEVELS = [3 / 15, 6 / 15, 9 / 15, 13 / 15];
const NOISE_PERIODS = [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068];
const NOISE_CLOCK = 1789773;
const GAIN = [0.16, 0.16, 0.21, 0.12];

const frequency = (pitch) => 440 * 2 ** ((pitch - 69) / 12);

// Smooths the pulse edges so high notes do not produce harsh digital aliasing.
function edge(phase, increment) {
  if (phase < increment) {
    const t = phase / increment;
    return t + t - t * t - 1;
  }
  if (phase > 1 - increment) {
    const t = (phase - 1) / increment;
    return t * t + t + t + 1;
  }
  return 0;
}

export class Synth {
  // `step` is NES frames per sixteenth note, and a bar has 32 units of half a sixteenth.
  constructor(sampleRate, step) {
    this.rate = sampleRate;
    this.unit = (step / 2 / 60) * sampleRate;
    this.bar = 0;
    this.voices = [0, 1, 2, 3].map(() => ({ note: null, age: 0, end: 0, phase: 0, level: 0 }));
    this.shift = 1;
    this.noiseClock = 0;
  }

  renderBar(notes) {
    const start = Math.round(this.bar * 32 * this.unit);
    const size = Math.round((this.bar + 1) * 32 * this.unit) - start;
    const out = new Float32Array(size);
    for (let v = 0; v < 4; v++) {
      const queue = notes.filter((n) => n.voice === v).sort((a, b) => a.start - b.start);
      this.renderVoice(v, queue, out);
    }
    this.bar++;
    return out;
  }

  renderVoice(index, queue, out) {
    const voice = this.voices[index];
    const smoothing = 1 - Math.exp(-1 / (0.0012 * this.rate)); // avoids clicks between notes
    let next = 0;
    for (let i = 0; i < out.length; i++) {
      if (next < queue.length && i >= queue[next].start * this.unit) {
        voice.note = queue[next++];
        voice.age = 0;
        voice.end = voice.note.length * this.unit * 0.97;
      }
      const note = voice.note;
      const sounding = note && voice.age < voice.end;
      let target = 0;
      if (sounding) {
        target = index === 2 ? 1 : LEVELS[note.volume];
        const seconds = voice.age / this.rate;
        if (index === 3) target *= Math.exp(-seconds * (note.envelope === 1 ? 22 : 9));
        else if (index < 2 && note.envelope === 1) target *= 0.25 + 0.75 * Math.exp(-seconds * 7);
        else if (index < 2 && note.envelope === 2) target *= Math.min(1, 0.4 + seconds * 4);
        // The real chip only has 16 volume steps.
        if (index !== 2) target = Math.ceil(target * 15) / 15;
      }
      voice.level += (target - voice.level) * smoothing;
      if (note) {
        out[i] += this.wave(index, voice, note) * voice.level * GAIN[index];
        voice.age++;
      }
    }
  }

  wave(index, voice, note) {
    if (index === 3) {
      this.noiseClock += NOISE_CLOCK / NOISE_PERIODS[16 - note.pitch] / this.rate;
      let sum = 0, count = 0;
      while (this.noiseClock >= 1) {
        this.noiseClock--;
        const bit = (this.shift ^ (this.shift >> 1)) & 1;
        this.shift = (this.shift >> 1) | (bit << 14);
        sum += this.shift & 1 ? -1 : 1;
        count++;
      }
      if (count) voice.held = sum / count;
      return voice.held ?? 0;
    }
    const seconds = voice.age / this.rate;
    const vibrato = index < 2 && seconds > 0.25 ? 1 + 0.004 * Math.sin(2 * Math.PI * 5.5 * seconds) : 1;
    const increment = (frequency(note.pitch) * vibrato) / this.rate;
    voice.phase = (voice.phase + increment) % 1;
    if (index === 2) {
      const stair = Math.floor(voice.phase * 32);
      return (stair < 16 ? 15 - stair : stair - 16) / 7.5 - 1;
    }
    const duty = DUTY[note.duty];
    const value = voice.phase < duty ? 1 : -1;
    const smooth = edge(voice.phase, increment) - edge((voice.phase - duty + 1) % 1, increment);
    return value + smooth - (2 * duty - 1); // removes the DC offset of narrow pulses
  }
}

export function toWav(chunks, sampleRate) {
  const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const view = new DataView(new ArrayBuffer(44 + length * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, length * 2, true);
  let at = 44;
  for (const chunk of chunks) {
    for (const value of chunk) {
      view.setInt16(at, Math.max(-1, Math.min(1, value)) * 32767, true);
      at += 2;
    }
  }
  return new Blob([view], { type: "audio/wav" });
}
