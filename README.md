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
| 1 | Download a player's games (Chess.com public API) | in progress |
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
