"""Loop through every move of every game in a PGN file.

The central record is `PlayerMove`: one decision the target player made —
the position they faced, the move they chose, and context (clock, ratings, ...).

Usage (prints a summary of the dataset):
    python -m chessclone.games data/beni0995.pgn beni0995
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import pandas as pd


class PGNError(RuntimeError):
    pass


@dataclass(frozen=True)
class GameInfo:
    game_id: str  # Chess.com link, unique per game
    end_time: datetime  # UTC; used for the train/test time split
    player_color: chess.Color
    player_elo: int
    opponent_elo: int
    base_seconds: int  # time control, e.g. 180 for "180+2"
    increment_seconds: int
    time_class: str  # bullet / blitz / rapid / classical
    result: str  # "1-0", "0-1", "1/2-1/2"


@dataclass(frozen=True)
class PlayerMove:
    game: GameInfo
    ply: int  # half-move index from the start (0 = White's first move)
    fen: str  # position BEFORE the move
    move_uci: str  # the move the player chose, e.g. "e2e4"
    clock_seconds: float | None  # player's clock BEFORE the move (None if missing)
    material: int  # non-pawn, non-king material on board (for phase detection)

    @property
    def move_number(self) -> int:
        return self.ply // 2 + 1


def time_class(base: int, inc: int) -> str:
    """Chess.com's bucketing: estimated duration = base + 40 * increment."""
    est = base + 40 * inc
    if est < 180:
        return "bullet"
    if est < 600:
        return "blitz"
    if est < 1800:
        return "rapid"
    return "classical"


def _parse_time_control(tc: str, game_id: str) -> tuple[int, int]:
    # "180+2" -> (180, 2); "600" -> (600, 0). Daily games look like "1/86400".
    if "/" in tc:
        raise PGNError(f"{game_id}: daily/correspondence time control {tc!r} is not supported")
    base, _, inc = tc.partition("+")
    return int(base), int(inc or 0)


PIECE_VALUES = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def non_pawn_material(board: chess.Board) -> int:
    return sum(len(board.pieces(p, c)) * v for p, v in PIECE_VALUES.items() for c in chess.COLORS)


def _game_info(game: chess.pgn.Game, username: str) -> GameInfo:
    h = game.headers
    game_id = h.get("Link", "<no link>")
    white, black = h["White"].lower(), h["Black"].lower()
    if username == white:
        color = chess.WHITE
    elif username == black:
        color = chess.BLACK
    else:
        raise PGNError(f"{game_id}: {username!r} is neither White ({white}) nor Black ({black})")

    base, inc = _parse_time_control(h["TimeControl"], game_id)
    end = datetime.strptime(f"{h['EndDate']} {h['EndTime']}", "%Y.%m.%d %H:%M:%S")
    my_elo, their_elo = (h["WhiteElo"], h["BlackElo"]) if color == chess.WHITE else (h["BlackElo"], h["WhiteElo"])
    return GameInfo(
        game_id=game_id,
        end_time=end,
        player_color=color,
        player_elo=int(my_elo),
        opponent_elo=int(their_elo),
        base_seconds=base,
        increment_seconds=inc,
        time_class=time_class(base, inc),
        result=h["Result"],
    )


def iter_games(pgn_path: Path) -> Iterator[chess.pgn.Game]:
    with open(pgn_path, encoding="utf-8") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            if game.errors:
                link = game.headers.get("Link", "<no link>")
                raise PGNError(f"{link}: python-chess reported parse errors: {game.errors}")
            yield game


def iter_player_moves(pgn_path: Path, username: str) -> Iterator[PlayerMove]:
    """Yield every move the given player made, in every game, oldest game first."""
    username = username.lower()
    for game in iter_games(pgn_path):
        info = _game_info(game, username)
        board = game.board()
        for ply, node in enumerate(game.mainline()):
            if board.turn == info.player_color:
                yield PlayerMove(
                    game=info,
                    ply=ply,
                    fen=board.fen(),
                    move_uci=node.move.uci(),
                    # %clk on a node is the mover's clock AFTER that move, so the
                    # time they had while deciding is their previous own reading.
                    clock_seconds=_clock_before(node, info.base_seconds),
                    material=non_pawn_material(board),
                )
            board.push(node.move)


def _clock_before(node: chess.pgn.ChildNode, base_seconds: int) -> float | None:
    """The mover's clock just before this move = their clock reading after their
    previous move (two plies back). On their first move, the full base time.
    None only if the PGN has no %clk annotation there."""
    prev_own = node.parent.parent if node.parent is not None else None
    if prev_own is None or not isinstance(prev_own, chess.pgn.ChildNode):
        return float(base_seconds)
    return prev_own.clock()


def moves_table(moves: list[PlayerMove]) -> pd.DataFrame:
    """Per-move metadata that every prediction file shares."""
    return pd.DataFrame(
        {
            "game_id": [m.game.game_id for m in moves],
            "end_time": [m.game.end_time for m in moves],
            "time_class": [m.game.time_class for m in moves],
            "base_seconds": [m.game.base_seconds for m in moves],
            "player_elo": [m.game.player_elo for m in moves],
            "opponent_elo": [m.game.opponent_elo for m in moves],
            "ply": [m.ply for m in moves],
            "move_number": [m.move_number for m in moves],
            "clock_seconds": [m.clock_seconds for m in moves],
            "material": [m.material for m in moves],
            "fen": [m.fen for m in moves],
            "played": [m.move_uci for m in moves],
        }
    )


def summarize(pgn_path: Path, username: str) -> None:
    games: dict[str, GameInfo] = {}
    n_moves = 0
    missing_clock = 0
    for m in iter_player_moves(pgn_path, username):
        games[m.game.game_id] = m.game
        n_moves += 1
        missing_clock += m.clock_seconds is None
    infos = list(games.values())
    print(f"games:  {len(infos)}")
    print(f"moves by {username}: {n_moves}  (missing clock reading: {missing_clock})")
    print(f"date range: {min(g.end_time for g in infos):%Y-%m-%d} .. {max(g.end_time for g in infos):%Y-%m-%d}")
    print("by time class:", dict(Counter(g.time_class for g in infos).most_common()))
    print("as white/black:", Counter("white" if g.player_color else "black" for g in infos))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("username")
    args = parser.parse_args()
    summarize(args.pgn, args.username)


if __name__ == "__main__":
    main()
