"""Milestone 4: fine-tune pretrained Maia-2 on one player's moves.

Fine-tuning = start from the already-trained generic Maia-2 weights and keep training
them, with a small learning rate, on only this player's (position -> move) examples.

- Loss: cross-entropy over *legal* moves only (same masking as at prediction time).
- After every epoch (= one full pass over the training examples) we measure
  move-match accuracy on the validation split and keep the best checkpoint.
- Stops early when validation accuracy hasn't improved for `--patience` epochs.
- The test split is never read here.

Runs on CPU or a CUDA GPU (Kaggle). Usage:
    python -m chessclone.finetune --train data/splits/beni0995_train.csv \
        --val data/splits/beni0995_val.csv --out models/personal/beni0995.pt \
        --model-type blitz --elo-offset 200
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from chessclone import maia


@dataclass
class Tensors:
    """A whole split encoded as tensors (compact dtypes; converted per batch)."""

    boards: torch.Tensor  # (N, 18, 8, 8) bool
    elo_self: torch.Tensor  # (N,) long
    elo_oppo: torch.Tensor  # (N,) long
    legal: torch.Tensor  # (N, n_moves) bool
    target: torch.Tensor  # (N,) long

    def __len__(self) -> int:
        return len(self.target)


def encode_split(df: pd.DataFrame, elo_offset: int, desc: str) -> Tensors:
    enc = [
        maia.encode(r.fen, r.player_elo + elo_offset, r.opponent_elo + elo_offset, r.played)
        for r in tqdm(df.itertuples(index=False), total=len(df), desc=f"encode {desc}")
    ]
    return Tensors(
        boards=torch.stack([e.board for e in enc]).bool(),
        elo_self=torch.tensor([e.elo_self for e in enc]),
        elo_oppo=torch.tensor([e.elo_oppo for e in enc]),
        legal=torch.stack([e.legal_mask for e in enc]).bool(),
        target=torch.tensor([e.move_index for e in enc]),
    )


def most_recent_games(df: pd.DataFrame, n_games: int) -> pd.DataFrame:
    """Keep only the n most recent games (for the 'how much data do I need' curve)."""
    games = df.groupby("game_id")["end_time"].first().sort_values(kind="stable")
    if n_games > len(games):
        raise ValueError(f"Asked for {n_games} games but the training split only has {len(games)}")
    keep = set(games.index[-n_games:])
    return df[df["game_id"].isin(keep)].reset_index(drop=True)


def batch_logits(net, t: Tensors, idx: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    logits, _, _ = net(
        t.boards[idx].float().to(device),
        t.elo_self[idx].to(device),
        t.elo_oppo[idx].to(device),
    )
    legal = t.legal[idx].to(device)
    return logits.masked_fill(~legal, -1e9), t.target[idx].to(device)


@torch.no_grad()
def evaluate(net, t: Tensors, device, batch_size: int) -> dict[str, float]:
    net.eval()
    correct, nll, n = 0, 0.0, 0
    for start in range(0, len(t), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(t)))
        logits, target = batch_logits(net, t, idx, device)
        correct += (logits.argmax(-1) == target).sum().item()
        nll += F.cross_entropy(logits, target, reduction="sum").item()
        n += len(idx)
    return {"accuracy": correct / n, "loss": nll / n}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-type", choices=["blitz", "rapid"], default="blitz")
    p.add_argument("--elo-offset", type=int, default=0, help="added to Chess.com ratings to approximate Lichess")
    p.add_argument("--max-train-games", type=int, default=None, help="use only the N most recent training games")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    print(f"device: {device}")

    train_df = pd.read_csv(args.train, parse_dates=["end_time"])
    val_df = pd.read_csv(args.val, parse_dates=["end_time"])
    if args.max_train_games is not None:
        train_df = most_recent_games(train_df, args.max_train_games)
    n_train_games = train_df["game_id"].nunique()
    print(f"train: {n_train_games} games, {len(train_df)} moves | val: {val_df['game_id'].nunique()} games, {len(val_df)} moves")

    train_t = encode_split(train_df, args.elo_offset, "train")
    val_t = encode_split(val_df, args.elo_offset, "val")

    net = maia.load(args.model_type, device=str(device))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    start_metrics = evaluate(net, val_t, device, args.batch_size)
    print(f"epoch 0 (generic Maia-2): val acc {start_metrics['accuracy']:.2%}  val loss {start_metrics['loss']:.4f}")
    history.append({"epoch": 0, "train_loss": None, **{f"val_{k}": v for k, v in start_metrics.items()}})
    best_acc, best_epoch, since_best = start_metrics["accuracy"], 0, 0

    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch: int, metrics: dict) -> None:
        torch.save(
            {
                "model_state_dict": net.state_dict(),
                "model_type": args.model_type,
                "elo_offset": args.elo_offset,
                "epoch": epoch,
                "val_metrics": metrics,
                "n_train_games": n_train_games,
                "args": {k: str(v) for k, v in vars(args).items()},
            },
            args.out,
        )

    save(0, start_metrics)  # so a run that never improves still leaves a (generic) model

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        perm = torch.randperm(len(train_t))
        total, n = 0.0, 0
        for start in tqdm(range(0, len(perm), args.batch_size), desc=f"epoch {epoch}", leave=False):
            idx = perm[start : start + args.batch_size]
            logits, target = batch_logits(net, train_t, idx, device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)

        metrics = evaluate(net, val_t, device, args.batch_size)
        history.append({"epoch": epoch, "train_loss": total / n, **{f"val_{k}": v for k, v in metrics.items()}})
        print(
            f"epoch {epoch}: train loss {total / n:.4f} | val acc {metrics['accuracy']:.2%} "
            f"val loss {metrics['loss']:.4f} | {time.time() - t0:.0f}s"
        )

        if metrics["accuracy"] > best_acc:
            best_acc, best_epoch, since_best = metrics["accuracy"], epoch, 0
            save(epoch, metrics)
        else:
            since_best += 1
            if since_best >= args.patience:
                print(f"no improvement for {args.patience} epochs, stopping")
                break

    hist_path = args.out.with_suffix(".history.json")
    hist_path.write_text(json.dumps({"best_epoch": best_epoch, "best_val_accuracy": best_acc, "history": history}, indent=2))
    print(f"best epoch {best_epoch}: val acc {best_acc:.2%} (generic: {start_metrics['accuracy']:.2%}) -> {args.out}")


if __name__ == "__main__":
    main()
