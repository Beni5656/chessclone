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
| 2 | Baseline: how well does generic Maia predict me? | todo |
| 3 | Prepare train/test data (split by time) | todo |
| 4 | Fine-tune on Kaggle GPU | todo |
| 5 | Evaluate personal vs. generic | todo |
| 6 | Deploy as a Lichess bot | todo |

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows   (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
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
