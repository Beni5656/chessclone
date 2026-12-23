# ChessClone — play against yourself

A chess bot trained on one person's own games, so it plays like them — their openings,
their style, and their typical mistakes.

Built on top of [Maia](https://github.com/CSSLab), a human-like chess model from the
University of Toronto / Cornell / Microsoft. Maia predicts what a human at a given rating
would play. ChessClone fine-tunes it on a single player's games and measures how much
better it predicts *that* player.

## Status

| Milestone | Description | Status |
|---|---|---|
| 1 | Download a player's games (Chess.com public API) | done |
| 2 | Baseline: how well does generic Maia predict me? | done (51.7%) |
| 3 | Prepare train/test data (split by time) | done |
| 4 | Fine-tune (CPU locally, or Kaggle GPU) | done |
| 5 | Evaluate personal vs. generic | done (53.9% vs 51.0%) |
| Demo | Play the clone in the browser (`web/`) | built, runs locally |
| 6 | Deploy as a Lichess bot | todo |

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows   (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pip install --no-deps maia2   # its exact version pins don't build on Python 3.13+
pip install -e .
```

## Milestone 1 — get the games

Games come from Chess.com's official [Published-Data API](https://www.chess.com/news/view/published-data-api)
(read-only, no login, not scraping).

```bash
python -m chessclone.download beni0995                 # -> data/beni0995.pgn
python -m chessclone.games data/beni0995.pgn beni0995  # loop over every move, print summary
```

Current dataset (Dec 2026): **1,626 standard games, 45,652 of my moves**, 2022-09 to 2026-12
(931 blitz, 434 rapid, 260 bullet, 1 classical). 130 variant games (bughouse, Chess960,
King of the Hill, odds) are excluded and reported by the downloader.

## Milestone 2 — baseline: generic Maia-2

[Maia-2](https://github.com/CSSLab/maia2) takes a position plus the ratings of both players
and outputs a probability for every legal move. **Move-match accuracy** = how often its
single most likely move is the move I actually played.

```bash
python -m chessclone.baseline data/beni0995.pgn beni0995 --models blitz rapid --offsets 0 200 400
```

Notes:
- Maia-2 expects *Lichess* ratings; Chess.com ratings are on a different scale, so the
  script tries adding a fixed offset to both players' ratings.
- Maia-2 was trained only on moves after move 10 (`first_n_moves: 10` in its config), so
  its opening predictions are weak: an obvious place for a personal model to win.

**Result: generic Maia-2 predicts my moves 51.7% of the time** (rapid model, Chess.com
rating +400, all 45,652 moves). Full sweep: [results/beni0995_baseline.md](results/beni0995_baseline.md).

## Milestone 3 — train / validation / test split

```bash
python -m chessclone.prepare data/beni0995.pgn beni0995   # -> data/splits/
```

Whole games are split by date: the newest 15% are the **test** set (only used for final
results), the 10% before that are **validation** (used to pick the epoch and settings),
everything older is **train**.

| split | games | moves | dates | median rating |
|---|---|---|---|---|
| train | 1,219 | 33,248 | 2022-09-13 to 2026-09-20 | 1130 |
| val | 163 | 4,878 | 2026-09-20 to 2026-10-16 | 1169 |
| test | 244 | 7,526 | 2026-10-17 to 2026-12-20 | 1315 |

## Milestone 4 — fine-tune

```bash
python -m chessclone.finetune --train data/splits/beni0995_train.csv \
    --val data/splits/beni0995_val.csv --out models/personal/beni0995_full.pt \\
    --model-type rapid --elo-offset 400
```

Continues training the pretrained Maia-2 weights on my training moves (small learning
rate, early stopping on validation accuracy). Maia-2 is small enough (23M parameters) to
fine-tune on a laptop CPU in about an hour; `notebooks/kaggle_finetune.ipynb` runs the same
script on a free Kaggle GPU, which is faster for the learning-curve experiments.

## Milestone 5 — evaluate

```bash
python -m chessclone.evaluate --test data/splits/beni0995_test.csv \
    --generic rapid:400 --personal full=models/personal/beni0995_full.pt
```

**Result on the 244 most recent (held-out) games, 7,526 moves:**

| | generic Maia-2 | personal model |
|---|---|---|
| **all moves** | 51.0% | **53.9%** |
| opening (moves 1-10) | 42.3% | **52.2%** |
| middlegame | 54.0% | 54.0% |
| endgame | 56.4% | 55.8% |
| clock > 3 min | 47.0% | **54.1%** |
| clock < 10 s | 50.6% | 51.2% |

- The personal model predicts **+2.9 percentage points** more of my moves
  (95% bootstrap CI over games: +2.2 to +3.7).
- Almost all of the gain is in the **opening** (+9.9 points), where generic Maia-2 was
  never trained. After move 10 the two models are tied (54.7% vs 55.0%): with ~1,200
  training games, fine-tuning learned my repertoire but not (yet) my middlegame style.
- Fine-tuning: 4 epochs on 1,219 games (best validation epoch), ~15 min/epoch on a laptop CPU.

Full breakdown: [results/beni0995_test_eval.md](results/beni0995_test_eval.md).

### How many games do you need?

Fine-tuned on only my N most recent training games (`bash scripts/learning_curve.sh beni0995`),
evaluated on the same 7,526 test moves:

| training games | 0 (generic) | 50 | 200 | 500 | 1,000 | 1,219 (all) |
|---|---|---|---|---|---|---|
| all moves | 51.0% | 51.2% | **53.7%** | 53.1% | 53.7% | **53.9%** |
| opening | 42.3% | 43.9% | 52.3% | 50.5% | 51.6% | 52.2% |
| middlegame + endgame | 55.0% | 54.6% | 54.4% | 54.4% | 54.7% | 54.7% |

- **~200 games captures almost the whole gain**; more data barely helps with this recipe.
- The gain is the opening repertoire, which a few hundred games are enough to learn.
- Caveat: the N-game subsets are the *most recent* N games, so smaller sets are also closer
  in time to the test games, which may flatter them slightly.

Full breakdown: [results/beni0995_learning_curve.md](results/beni0995_learning_curve.md).

**Next:** experiments aimed at the middlegame (e.g. freezing early layers, lower learning
rate for longer), then Milestone 6 (Lichess bot).

## Web demo: play the clone in your browser

`web/` is a static site: the personal model runs client-side with
[ONNX Runtime Web](https://onnxruntime.ai), so it needs no server.

```bash
python -m chessclone.export_onnx models/personal/beni0995_full.pt --out web/model \
    --val data/splits/beni0995_val.csv      # -> web/model/model.onnx (21 MB) + meta.json
cd web && python -m http.server 8765       # open http://127.0.0.1:8765
```

- The export stores weights as 8-bit integers (84 MB -> 21 MB). On 2,000 validation
  positions the int8 model's accuracy equals the PyTorch model's (52.5%).
- `web/js/encode.js` reproduces Maia-2's input encoding in JavaScript;
  `tests/js/encode.test.mjs` checks it against Python on 8,717 positions (0 mismatches).
- `tests/js/e2e.test.mjs` plays moves in headless Chrome and checks the clone replies.
- "Like a human" mode samples from the moves covering the top 90% of probability, so games
  vary without moves the clone would almost never play.
