"""Milestone 1: download a player's games from the Chess.com Published-Data API.

This is Chess.com's official, read-only public API (no login, no scraping):
    https://www.chess.com/news/view/published-data-api

Layout written to disk:
    data/raw/<username>/<YYYY-MM>.json   raw monthly archive, exactly as returned
    data/<username>.pgn                  all standard-chess games, oldest first

Usage:
    python -m chessclone.download beni0995
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.chess.com/pub/player/{user}/games/archives"
# Chess.com asks API clients to identify themselves with a User-Agent.
HEADERS = {"User-Agent": "chessclone (personal research project)"}
DATA_DIR = Path("data")


class DownloadError(RuntimeError):
    pass


def _get_json(url: str, retries: int = 3) -> dict:
    """GET a JSON URL. Retries on rate limiting (429), crashes loudly on anything else."""
    for attempt in range(1, retries + 1):
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429 and attempt < retries:
            wait = 5 * attempt
            print(f"  rate limited on {url}, waiting {wait}s (attempt {attempt}/{retries})")
            time.sleep(wait)
            continue
        raise DownloadError(f"GET {url} failed with HTTP {resp.status_code}: {resp.text[:200]}")
    raise DownloadError(f"GET {url} still rate limited after {retries} attempts")


def list_archives(user: str) -> list[str]:
    """Return the monthly archive URLs for a user, oldest first."""
    data = _get_json(API.format(user=user.lower()))
    if "archives" not in data:
        raise DownloadError(f"Unexpected archives response for {user!r}: {data}")
    return data["archives"]


def _month_key(archive_url: str) -> str:
    # ".../games/2024/09" -> "2024-09"
    year, month = archive_url.rstrip("/").split("/")[-2:]
    return f"{year}-{month}"


def download_raw(user: str, refresh_current_month: bool = True) -> Path:
    """Download every monthly archive to data/raw/<user>/. Already-downloaded months are
    reused, except the current month, which may have gained games since."""
    raw_dir = DATA_DIR / "raw" / user.lower()
    raw_dir.mkdir(parents=True, exist_ok=True)
    this_month = datetime.now(timezone.utc).strftime("%Y-%m")

    archives = list_archives(user)
    print(f"{user}: {len(archives)} monthly archives")
    for url in archives:
        key = _month_key(url)
        path = raw_dir / f"{key}.json"
        if path.exists() and not (refresh_current_month and key == this_month):
            continue
        data = _get_json(url)
        path.write_text(json.dumps(data), encoding="utf-8")
        print(f"  {key}: {len(data.get('games', []))} games")
    return raw_dir


def build_pgn(user: str) -> Path:
    """Combine the raw monthly archives into one PGN of standard-chess games, oldest first.
    Every game that is left out is reported with its reason."""
    raw_dir = DATA_DIR / "raw" / user.lower()
    files = sorted(raw_dir.glob("*.json"))
    if not files:
        raise DownloadError(f"No raw archives in {raw_dir}; run the download first.")

    kept: list[tuple[int, str]] = []
    skipped: dict[str, int] = {}
    for f in files:
        for g in json.loads(f.read_text(encoding="utf-8"))["games"]:
            rules = g.get("rules")
            if rules != "chess":
                reason = f"variant={rules}"
            elif "pgn" not in g:
                reason = "no pgn field"
            else:
                kept.append((g["end_time"], g["pgn"].strip()))
                continue
            skipped[reason] = skipped.get(reason, 0) + 1

    kept.sort(key=lambda t: t[0])
    out = DATA_DIR / f"{user.lower()}.pgn"
    out.write_text("\n\n".join(pgn for _, pgn in kept) + "\n", encoding="utf-8")

    print(f"Wrote {len(kept)} standard games to {out}")
    for reason, n in sorted(skipped.items()):
        print(f"  skipped {n} games: {reason}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username", help="Chess.com username")
    args = parser.parse_args()
    download_raw(args.username)
    build_pgn(args.username)


if __name__ == "__main__":
    main()
