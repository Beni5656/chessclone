"""Milestone 2: how well does generic (un-personalized) Maia-2 predict my moves?

"Move-match accuracy" = fraction of my moves where the model's single most likely move
is exactly the move I played.

Maia-2 expects Lichess ratings; Chess.com ratings are on a different scale, so we also
try adding a fixed offset to both players' ratings ("elo offset") and report each.

Writes one CSV per (model, offset) to data/predictions/ with a row per move, so later
milestones can slice the same predictions by game phase, clock, and train/test split.

Usage:
    python -m chessclone.baseline data/beni0995.pgn beni0995 --models blitz rapid --offsets 0 200 400
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import chess
import pandas as pd
import torch
from tqdm import tqdm

from chessclone import maia
from chessclone.games import iter_player_moves, moves_table

PRED_DIR = Path("data/predictions")


def run_model(net, encoded: list[maia.Encoded], black: list[bool], batch_size: int, desc: str) -> pd.DataFrame:
    rows = []
    for i in tqdm(range(0, len(encoded), batch_size), desc=desc, unit="batch"):
        rows.extend(maia.predict_encoded(net, encoded[i : i + batch_size], black[i : i + batch_size]))
    return pd.DataFrame([dataclasses.asdict(r) for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("username")
    parser.add_argument("--models", nargs="+", default=["blitz"], choices=["blitz", "rapid"])
    parser.add_argument("--offsets", nargs="+", type=int, default=[0])
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    moves = list(iter_player_moves(args.pgn, args.username))
    meta = moves_table(moves)
    black = [m.game.player_color == chess.BLACK for m in moves]

    t0 = time.time()
    base_encoded = [maia.encode(m.fen, m.game.player_elo, m.game.opponent_elo, m.move_uci) for m in tqdm(moves, desc="encode")]
    print(f"encoded {len(base_encoded)} positions in {time.time() - t0:.0f}s")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for model_type in args.models:
        net = maia.load(model_type)
        for offset in args.offsets:
            encoded = [
                dataclasses.replace(
                    e,
                    elo_self=maia.map_to_category(m.game.player_elo + offset, maia.ELO_DICT),
                    elo_oppo=maia.map_to_category(m.game.opponent_elo + offset, maia.ELO_DICT),
                )
                for e, m in zip(base_encoded, moves)
            ]
            preds = run_model(net, encoded, black, args.batch_size, desc=f"{model_type} +{offset}")
            df = pd.concat([meta, preds], axis=1)
            df["correct"] = df["top_move"] == df["played"]
            out = PRED_DIR / f"generic_{model_type}_offset{offset}.csv"
            df.to_csv(out, index=False)
            acc = df["correct"].mean()
            summary.append({"model": model_type, "offset": offset, "accuracy": acc, "moves": len(df)})
            print(f"{model_type:6s} offset {offset:+5d}: move-match accuracy {acc:.2%}  -> {out}")

    print()
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
