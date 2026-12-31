# Chipclimber

Type a mood, get an 8-bit song. Chipclimber is a small transformer that composes NES-style chiptunes. It trains in under an hour on a laptop GPU and runs entirely in the browser.

**[Play with it here](https://niclasko.github.io/chipclimber/)** | [Model on Hugging Face](https://huggingface.co/niclasko/chipclimber)

The name is a nod to climbing an icy mountain in 1986. "Chip" is for chiptune, music made by a console's sound chip.

## Use it

Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first, then:

```
pip install -e .
chipclimber train --minutes 45
chipclimber generate --scene boss --mode minor --energy frantic --bpm 160
```

| Command | What it does |
|---|---|
| `chipclimber prepare` | Downloads and tokenizes the dataset (`train` does this for you) |
| `chipclimber train` | Trains within a time budget and keeps the best checkpoint |
| `chipclimber generate` | Writes new songs as MIDI files to `songs/` |
| `chipclimber evaluate` | Scores the model on unseen games and checks for copied melodies |
| `chipclimber export` | Writes the browser model to `docs/model.bin` |
| `chipclimber words` | Relearns the word table in `docs/words.json` (needs `pip install model2vec`) |
| `chipclimber collection` | Rebuilds the song lists in `docs/collection.json` and `docs/scores.json` (titles and measurements, no music) |
| `chipclimber serve` | Runs the web app at http://localhost:8000. Its collection page can also play the original songs, from your own copy of the dataset |

### Cartridges

The console on the web page switches between models. They are listed in [docs/cartridges.js](docs/cartridges.js): a new one needs an entry there and its file. Song links remember their cartridge, so a published model file should never change.

Pocket Climber is the original trained further with only the weights -1, 0 and +1, after [MatMul-free language modeling](https://arxiv.org/abs/2406.02528). It is 1.8 MB instead of 7.7:

```
chipclimber train --ternary --minutes 20 --start-from runs/chipclimber/best.pt --checkpoint runs/pocket/best.pt
chipclimber export --checkpoint runs/pocket/best.pt --out docs/pocket.bin
```

World Tour learned from 10,110 public domain scores before the NES songs. Put `PDMX.csv` and the unpacked `mid` folder from [PDMX](https://zenodo.org/records/14984509) in `data/pdmx`, then:

```
chipclimber scores
chipclimber train --data data/pdmx --minutes 25 --checkpoint runs/scores/best.pt
chipclimber train --minutes 40 --start-from runs/scores/best.pt --checkpoint runs/world/best.pt
chipclimber export --checkpoint runs/world/best.pt --out docs/world.bin
```

World Tour Pocket is made from it in the same way as Pocket Climber.

Encore plans which bars come back before writing them, and Maestro also plans a chord for every bar ([plan.py](chipclimber/plan.py)). Both start from World Tour:

```
chipclimber train --minutes 20 --extras plan recall --start-from runs/world/best.pt --checkpoint runs/encore/best.pt
chipclimber train --minutes 20 --extras plan chords recall --start-from runs/world/best.pt --checkpoint runs/maestro/best.pt
```

Storyteller also learns labels for returning melodies, bass and rhythm, and keeps them in view for every note:

```
chipclimber train --minutes 20 --extras plan chords labels recall --start-from runs/world/best.pt --checkpoint runs/story/best.pt
chipclimber train --minutes 20 --extras plan chords labels recall reminder --start-from runs/story/best.pt --checkpoint runs/storyteller/best.pt
```

Virtuoso is Storyteller after practising on its own songs, with points for melodies that return ([rehearse.py](chipclimber/rehearse.py)):

```
chipclimber rehearse --start-from runs/storyteller/best.pt --checkpoint runs/virtuoso/best.pt
```

### Tune it on the greatest hits

`chipclimber studio` opens a page on your own computer with three steps: train some more on about 100 of the best-loved tunes in the training songs, compare the result with the current model, and judge both in a blind final. The current model is kept. On Windows you can also double-click `studio.cmd`.

The tunes are listed in [hits.txt](chipclimber/hits.txt), so change them as you like. The steps also exist as commands: `hits` and `compare`. The comparison uses simple music theory, with ranges taken from real NES songs, so both chaos and endless repetition lose points.

Add `--help` to any command for its options. NVIDIA, AMD (ROCm), Apple and CPU are detected automatically.

For AMD Ryzen AI Max (Radeon 8060S or 8050S) on Windows, this PyTorch build works:

```
pip install --pre torch --index-url https://rocm.nightlies.amd.com/v2/gfx1151/
```

No GPU? Open [notebooks/train_in_cloud.ipynb](notebooks/train_in_cloud.ipynb) in Kaggle or [Google Colab](https://colab.research.google.com/github/niclasko/chipclimber/blob/main/notebooks/train_in_cloud.ipynb).

## How it works

1. **Tokens.** Each song is snapped to a beat grid and written bar by bar, with all four NES voices (two pulses, triangle, noise) interleaved so the model hears them together. Pulse width, volume and envelope are kept.
2. **Controls.** Every song starts with labels: scene, key, tempo, density, length, register, drums, note length and more. Scenes come from track titles, the rest is measured from the music. Guidance makes the model follow them.
3. **Model.** A causal transformer with 7.6M parameters, rotary positions and SwiGLU. Training songs are randomly transposed and cropped.
4. **Browser.** The weights are stored as 8-bit integers and run by a small hand-written WebAssembly kernel. There are no libraries, and composing needs no server.
5. **Prompts.** The web page turns your words into controls. A hand-written list covers common moods, places, speeds and game titles, and a table learned from track titles covers 21,000 other words. It reads words, not sentences.

## Results

On games the model never saw, the loss is 0.99 per token (test split). In 120 songs with random labels:

| Label | Song matches | Luck |
|---|---|---|
| Register (low, middle, high) | 69% | 33% |
| Note length | 63% | 33% |
| Drums | 58% | 33% |
| Exact key | 51% | 4% |
| Major or minor | 63% | 50% |

Density ranges from 4 notes per second (calm) to 21 (frantic). The scene label, harmony color and melody motion have little or no effect. Melodies of 8 notes or more that also occur in the training songs make up 0.1% of the generated melody, against 3% in real songs from unseen games. About 8% of songs get stuck repeating a few notes, against 2% of real songs.

## Jukebox and Rambo board

These two need a place to store things, so there is a small service in [service](service): one Cloudflare Worker with a D1 database, on the free plan. It stores no text from visitors. A song is its seed, settings and cartridge, and titles and names are positions in the fixed lists in [docs/social.js](docs/social.js). To limit repeat votes it keeps a scrambled form of the internet address, which is deleted every night. If the service is down, everything else keeps working.

```
cd service
npx wrangler deploy
npx wrangler d1 execute chipclimber --remote --command "DELETE FROM times WHERE player = 123"
```

Deploy it again after adding a cartridge or words, since it checks every value against the same lists as the page.

## Layout

```
chipclimber/   tokenizer, data, model, training, generation, export, command line
docs/          the web app, served by GitHub Pages
service/       the jukebox and high scores, on Cloudflare
notebooks/     training on free cloud GPUs
tests/         run with: pytest
```

## Data and credits

Trained on [NES-MDB](https://github.com/chrisdonahue/nesmdb) by Chris Donahue, Huanru Henry Mao and Julian McAuley: transcriptions of soundtracks from 397 NES games. Those compositions belong to their owners and are not included here. The World Tour scores come from [PDMX](https://zenodo.org/records/14984509) by Phillip Long, Zachary Novack, Taylor Berg-Kirkpatrick and Julian McAuley ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The code is MIT licensed. The pixel font is Press Start 2P, under the SIL Open Font License.

This is a fan project and is not affiliated with or endorsed by Nintendo.

Niclas Kjäll-Ohlsson, 2025-2026.
