"""Milestone 5: personal model vs. generic Maia-2 on held-out (test) games.

Everything here is measured on the test split only: the most recent games, which no
model was trained or tuned on.

Breakdowns
- phase:  opening = move 1-10 (the range Maia-2 skipped in its own training);
          endgame = non-pawn material on board <= 26 (counting N/B=3, R=5, Q=9 for
          both sides; the starting position has 62); middlegame = everything else.
- clock:  the player's remaining time before the move.
- time class: bullet / blitz / rapid.

Usage:
    python -m chessclone.evaluate --test data/splits/beni0995_test.csv \
        --generic blitz:0 --personal full=models/personal/beni0995.pt
Writes results/<username>_<split>_eval.md and a per-move CSV to data/predictions/.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from chessclone import maia

ENDGAME_MATERIAL = 26
CLOCK_BINS = [0, 10, 30, 60, 180, float("inf")]
CLOCK_LABELS = ["<10s", "10-30s", "30-60s", "1-3min", ">3min"]


def phase(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        ["opening" if mv <= 10 else "endgame" if mat <= ENDGAME_MATERIAL else "middlegame" for mv, mat in zip(df["move_number"], df["material"])],
        index=df.index,
    )


@torch.no_grad()
def predict(net, df: pd.DataFrame, elo_offset: int, batch_size: int, desc: str) -> pd.DataFrame:
    enc = [maia.encode(r.fen, r.player_elo + elo_offset, r.opponent_elo + elo_offset, r.played) for r in df.itertuples(index=False)]
    black = [fen.split()[1] == "b" for fen in df["fen"]]
    preds = []
    for i in tqdm(range(0, len(enc), batch_size), desc=desc, unit="batch"):
        preds.extend(maia.predict_encoded(net, enc[i : i + batch_size], black[i : i + batch_size]))
    out = pd.DataFrame([dataclasses.asdict(p) for p in preds], index=df.index)
    out["correct"] = out["top_move"] == df["played"]
    return out


def breakdown(df: pd.DataFrame, models: list[str], by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    table = pd.DataFrame({"moves": g.size()})
    for m in models:
        table[m] = g[f"{m}_correct"].mean()
    return table


def fmt(table: pd.DataFrame, models: list[str]) -> str:
    t = table.copy()
    for m in models:
        t[m] = t[m].map(lambda x: f"{x:.1%}")
    return t.to_markdown()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--generic", nargs="+", default=["blitz:0"], help="TYPE:OFFSET, e.g. blitz:200")
    p.add_argument("--personal", nargs="*", default=[], help="LABEL=PATH to a fine-tuned checkpoint")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    df = pd.read_csv(args.test, parse_dates=["end_time"])
    df["phase"] = phase(df)
    df["clock"] = pd.cut(df["clock_seconds"], CLOCK_BINS, labels=CLOCK_LABELS, right=False)
    username, split = args.test.stem.rsplit("_", 1)

    models: list[str] = []
    for spec in args.generic:
        model_type, offset = spec.split(":")
        name = f"generic_{model_type}{int(offset):+d}"
        preds = predict(maia.load(model_type), df, int(offset), args.batch_size, name)
        df[f"{name}_correct"] = preds["correct"]
        df[f"{name}_played_prob"] = preds["played_prob"]
        models.append(name)
    for spec in args.personal:
        label, path = spec.split("=", 1)
        net, meta = maia.load_personal(Path(path))
        name = f"personal_{label}"
        preds = predict(net, df, int(meta["elo_offset"]), args.batch_size, name)
        df[f"{name}_correct"] = preds["correct"]
        df[f"{name}_played_prob"] = preds["played_prob"]
        models.append(name)
        print(f"{name}: {meta['n_train_games']} train games, best epoch {meta['epoch']}, elo offset {meta['elo_offset']}")

    overall = pd.DataFrame({"moves": [len(df)], **{m: [df[f"{m}_correct"].mean()] for m in models}}, index=["all"])
    sections = {
        "Overall": overall,
        "By game phase": breakdown(df, models, "phase").reindex(["opening", "middlegame", "endgame"]),
        "By clock before the move": breakdown(df, models, "clock"),
        "By time class": breakdown(df, models, "time_class"),
    }
    games = df["game_id"].nunique()
    lines = [
        f"# Evaluation: {username}",
        "",
        f"Split `{split}`: {games} games, {len(df)} moves "
        f"({df['end_time'].min():%Y-%m-%d} to {df['end_time'].max():%Y-%m-%d}). "
        "Metric: move-match accuracy (model's top move == move actually played).",
        "",
    ]
    for title, table in sections.items():
        lines += [f"## {title}", "", fmt(table, models), ""]
    report = "\n".join(lines)
    print(report)

    out = args.out or Path("results") / f"{username}_{split}_eval.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    pred_path = Path("data/predictions") / f"{username}_{split}_eval.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pred_path, index=False)
    print(f"\nwrote {out} and {pred_path}")


if __name__ == "__main__":
    main()
