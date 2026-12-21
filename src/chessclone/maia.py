"""Thin wrapper around the open-source Maia-2 model (github.com/CSSLab/maia2).

Maia-2 is a neural network that, given a position and the ratings of the player to move
and their opponent, outputs a probability for every legal move: "how likely is a human
at this rating to play this?". Ratings are on the *Lichess* scale and are bucketed into
11 groups: <1100, 1100-1199, ..., 1900-1999, >=2000.

Important quirk: Maia-2 was trained only on moves after the first 10 moves of a game and
with >=30s on the clock (see first_n_moves / clock_threshold in its config). Its
opening predictions are therefore not representative of real players.

The model always sees the board from the side to move's perspective as White: if it is
Black's turn the board is mirrored, and so are the moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess
import torch
from maia2 import model as maia2_model
from maia2.utils import board_to_tensor, create_elo_dict, get_all_possible_moves, map_to_category, mirror_move

MODEL_DIR = Path("models/maia2")

ALL_MOVES: list[str] = get_all_possible_moves()
MOVE_INDEX: dict[str, int] = {m: i for i, m in enumerate(ALL_MOVES)}
ELO_DICT = create_elo_dict()


@dataclass(frozen=True)
class Encoded:
    board: torch.Tensor  # (18, 8, 8)
    elo_self: int  # rating bucket index
    elo_oppo: int
    legal_mask: torch.Tensor  # (n_moves,) 1 for legal moves
    move_index: int  # index of the played move in ALL_MOVES (mirrored frame)


def encode(fen: str, elo_self: int, elo_oppo: int, move_uci: str) -> Encoded:
    """Turn (position, ratings, played move) into the tensors Maia-2 consumes."""
    board = chess.Board(fen)
    black_to_move = board.turn == chess.BLACK
    if black_to_move:
        board = board.mirror()
        move_uci = mirror_move(move_uci)

    legal = torch.zeros(len(ALL_MOVES))
    legal_idx = [MOVE_INDEX[m.uci()] for m in board.legal_moves]
    if not legal_idx:
        raise ValueError(f"No legal moves in position {fen}")
    legal[legal_idx] = 1

    if move_uci not in MOVE_INDEX or legal[MOVE_INDEX[move_uci]] == 0:
        raise ValueError(f"Played move {move_uci} (mirrored={black_to_move}) is not legal in {fen}")

    return Encoded(
        board=board_to_tensor(board),
        elo_self=map_to_category(elo_self, ELO_DICT),
        elo_oppo=map_to_category(elo_oppo, ELO_DICT),
        legal_mask=legal,
        move_index=MOVE_INDEX[move_uci],
    )


def load(model_type: str = "blitz", device: str = "cpu") -> torch.nn.Module:
    """Load pretrained Maia-2 ('blitz' or 'rapid'); downloads weights on first use."""
    m = maia2_model.from_pretrained(type=model_type, device=device, save_root=str(MODEL_DIR))
    m.eval()
    return m


def load_personal(path: Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Load a fine-tuned checkpoint written by chessclone.finetune.
    Returns (network, checkpoint metadata without the weights)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = load(ckpt["model_type"], device="cpu")
    net.load_state_dict(ckpt.pop("model_state_dict"))
    net.to(device).eval()
    return net, ckpt


@dataclass(frozen=True)
class Prediction:
    top_move: str  # model's most likely move (real, un-mirrored UCI)
    top_prob: float
    played_prob: float  # probability the model gave to the move actually played
    played_rank: int  # 1 = the played move was the model's top choice


@torch.no_grad()
def predict_encoded(net: torch.nn.Module, items: Sequence[Encoded], black_to_move: Sequence[bool]) -> list[Prediction]:
    """Run one batch through the network."""
    device = next(net.parameters()).device
    boards = torch.stack([e.board for e in items]).to(device)
    elo_s = torch.tensor([e.elo_self for e in items], device=device)
    elo_o = torch.tensor([e.elo_oppo for e in items], device=device)
    legal = torch.stack([e.legal_mask for e in items]).to(device).bool()
    played = torch.tensor([e.move_index for e in items], device=device)

    logits, _, _ = net(boards, elo_s, elo_o)
    probs = logits.masked_fill(~legal, float("-inf")).softmax(dim=-1)

    top_p, top_i = probs.max(dim=-1)
    played_p = probs.gather(1, played[:, None]).squeeze(1)
    rank = (probs > played_p[:, None]).sum(dim=-1) + 1

    out = []
    for i in range(len(items)):
        top = ALL_MOVES[top_i[i].item()]
        out.append(
            Prediction(
                top_move=mirror_move(top) if black_to_move[i] else top,
                top_prob=top_p[i].item(),
                played_prob=played_p[i].item(),
                played_rank=int(rank[i].item()),
            )
        )
    return out
