"""Milestone 3: turn games into (position, move I played) examples, split by time.

Split rules
- Whole games go to exactly one split (moves from one game are never shared).
- Ordered by when the game ended: oldest -> train, then val, newest -> test.
  * test: the most recent `--test-frac` of games. Only touched for final results.
  * val:  the games just before test. Used during fine-tuning to decide when to stop
          and to pick settings, so the test set stays truly unseen.
  * train: everything older.

Output: data/splits/<username>_{train,val,test}.csv, one row per move with the
position (FEN), the move played (UCI) and context (ratings, clock, phase info).

Usage:
    python -m chessclone.prepare data/beni0995.pgn beni0995
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from chessclone.games import iter_player_moves, moves_table

SPLIT_DIR = Path("data/splits")


def split_by_time(df: pd.DataFrame, test_frac: float, val_frac: float) -> dict[str, pd.DataFrame]:
    games = df.groupby("game_id")["end_time"].first().sort_values(kind="stable")
    n = len(games)
    n_test = round(n * test_frac)
    n_val = round(n * val_frac)
    if n_test == 0 or n_val == 0 or n_test + n_val >= n:
        raise ValueError(f"Bad split sizes for {n} games: test={n_test}, val={n_val}")

    ids = {
        "train": set(games.index[: n - n_test - n_val]),
        "val": set(games.index[n - n_test - n_val : n - n_test]),
        "test": set(games.index[n - n_test :]),
    }
    splits = {name: df[df["game_id"].isin(g)].reset_index(drop=True) for name, g in ids.items()}

    # Sanity checks: disjoint, complete, and in time order.
    assert not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"]) and not (ids["train"] & ids["test"])
    assert sum(len(s) for s in splits.values()) == len(df)
    assert splits["train"]["end_time"].max() <= splits["val"]["end_time"].min()
    assert splits["val"]["end_time"].max() <= splits["test"]["end_time"].min()
    return splits


def describe(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, s in splits.items():
        games = s.groupby("game_id").first()
        rows.append(
            {
                "split": name,
                "games": len(games),
                "moves": len(s),
                "from": games["end_time"].min().date(),
                "to": games["end_time"].max().date(),
                "bullet": (games["time_class"] == "bullet").sum(),
                "blitz": (games["time_class"] == "blitz").sum(),
                "rapid": (games["time_class"] == "rapid").sum(),
                "median_elo": int(games["player_elo"].median()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("username")
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--val-frac", type=float, default=0.10)
    args = parser.parse_args()

    df = moves_table(list(iter_player_moves(args.pgn, args.username)))
    splits = split_by_time(df, args.test_frac, args.val_frac)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        out = SPLIT_DIR / f"{args.username.lower()}_{name}.csv"
        s.to_csv(out, index=False)
        print(f"wrote {out}")
    print()
    print(describe(splits).to_string(index=False))


if __name__ == "__main__":
    main()
