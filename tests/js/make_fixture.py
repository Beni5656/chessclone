"""Write tests/js/fixture.json: Python's encoding of every position in a sample of games,
produced by exactly the training-time path (chessclone.maia.encode on board.fen()).

Usage:  python tests/js/make_fixture.py data/beni0995.pgn
"""

import json
import sys
from pathlib import Path

from chessclone import maia
from chessclone.games import iter_games

pgn, out = Path(sys.argv[1]), Path(__file__).with_name("fixture.json")
games = []
for gi, game in enumerate(iter_games(pgn)):
    if gi % 10:
        continue
    board, moves, positions = game.board(), [], []
    for node in game.mainline():
        e = maia.encode(board.fen(), 1500, 1500, node.move.uci())
        positions.append({"nz": e.board.flatten().nonzero().flatten().tolist(), "legal": e.legal_mask.nonzero().flatten().tolist()})
        moves.append(node.move.uci())
        board.push(node.move)
    games.append({"moves": moves, "positions": positions})
    if len(games) == 150:
        break
out.write_text(json.dumps({"moves_vocab": maia.ALL_MOVES, "games": games}))
print(f"wrote {sum(len(g['positions']) for g in games)} positions to {out}")
