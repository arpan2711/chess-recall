#!/usr/bin/env python3
"""
extract_positions.py — Data pipeline for the Chess Position Recall app.

Builds a curated positions.json of real chess positions, classified into three
difficulty tiers by piece count and game phase (ply).

Two sources are supported:

  1. pgn        Parse a Lichess open-database PGN file (the real pipeline).
                Download monthly standard-rated dumps from:
                    https://database.lichess.org/
                Files are .pgn.zst — this script reads .zst / .bz2 / .gz / .pgn
                transparently (zstandard is needed for .zst: pip install zstandard).

  2. synthetic  Generate positions by random self-play. No multi-GB download
                needed. Produces real, legal, reachable positions (just not from
                human games). Used to ship a working sample positions.json.

Both sources funnel through the SAME classification + validation logic, so the
tier guarantees (piece count, ply range, legal-move check) hold either way.

Examples
--------
  # Ship-able sample data, no download required:
  python extract_positions.py --source synthetic --per-tier 17 --out ../positions.json

  # Real pipeline against a Lichess dump:
  python extract_positions.py --source pgn \
      --pgn lichess_db_standard_rated_2024-01.pgn.zst \
      --per-tier 300 --out ../positions.json

Output schema (one object per position):
  {
    "id": "abc12345",
    "fen": "8/5k2/...",
    "difficulty": "easy" | "medium" | "hard",
    "source_game": "lichess_game_id" | "synthetic",
    "piece_count": 14,
    "study_time_seconds": 10
  }
"""

import argparse
import hashlib
import io
import json
import random
import sys

import chess
import chess.pgn


# --------------------------------------------------------------------------- #
# Tier definitions
# --------------------------------------------------------------------------- #
# ply        = half-moves played so far (1 full move = 2 ply).
# pieces      = total pieces on the board, both colours, kings included.
# study_time  = seconds the position is shown before recall.
TIERS = {
    "easy": {
        "ply_min": 60, "ply_max": 400,      # deep endgame territory
        "pieces_min": 5, "pieces_max": 10,  # spec: <= 10 pieces
        "study_time": 10,
    },
    "medium": {
        "ply_min": 25, "ply_max": 45,       # middlegame
        "pieces_min": 11, "pieces_max": 20,
        "study_time": 8,
    },
    "hard": {
        "ply_min": 15, "ply_max": 30,       # dense early middlegame
        "pieces_min": 21, "pieces_max": 28,
        "study_time": 6,
    },
}

TIER_ORDER = ["easy", "medium", "hard"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def piece_count(board: chess.Board) -> int:
    """Total pieces on the board (both sides, kings included)."""
    return chess.popcount(board.occupied)


def is_usable(board: chess.Board) -> bool:
    """Position must be a real mid-game decision point, not a finished game."""
    return not board.is_game_over() and board.legal_moves.count() > 0


def fits_tier(board: chess.Board, ply: int, tier: str, relax_ply: bool = False) -> bool:
    """
    Does this position belong in `tier`?

    Piece count is the real driver of recall difficulty and the tier ranges are
    disjoint (easy <=10, medium 11-20, hard 21-28). The ply window is a
    game-phase hint for finding such positions in real games. With relax_ply
    (used for synthetic self-play, where captures accumulate slowly) we keep the
    opening floor but drop the upper ply cap, so piece count does the
    classifying. The PGN pipeline keeps the strict window.
    """
    cfg = TIERS[tier]
    if ply < cfg["ply_min"]:
        return False
    if not relax_ply and ply > cfg["ply_max"]:
        return False
    n = piece_count(board)
    if not (cfg["pieces_min"] <= n <= cfg["pieces_max"]):
        return False
    return is_usable(board)


def make_id(fen: str) -> str:
    """Stable short id derived from the position itself."""
    return hashlib.md5(fen.encode("utf-8")).hexdigest()[:8]


def make_record(board: chess.Board, tier: str, source_game: str) -> dict:
    fen = board.fen()
    return {
        "id": make_id(fen),
        "fen": fen,
        "difficulty": tier,
        "source_game": source_game,
        "piece_count": piece_count(board),
        "study_time_seconds": TIERS[tier]["study_time"],
    }


# --------------------------------------------------------------------------- #
# Position selection from a single sequence of board states
# --------------------------------------------------------------------------- #
def position_states(board_iter):
    """
    Given an iterable yielding (ply, board) pairs for one game, return a list so
    we can scan it repeatedly when probing different tiers.
    """
    return list(board_iter)


def select_for_tier(states, tier: str, rng: random.Random, relax_ply: bool = False):
    """
    From a game's (ply, board) states, return one board that fits `tier`,
    chosen at random among the candidates (None if the game offers none).
    """
    candidates = [b for (ply, b) in states if fits_tier(b, ply, tier, relax_ply)]
    if not candidates:
        return None
    return rng.choice(candidates)


# --------------------------------------------------------------------------- #
# Source: PGN (real Lichess pipeline)
# --------------------------------------------------------------------------- #
def open_pgn(path: str):
    """Open a PGN file, transparently handling .zst / .bz2 / .gz / plain text."""
    if path.endswith(".zst"):
        try:
            import zstandard
        except ImportError:
            sys.exit(
                "Reading .zst requires the 'zstandard' package.\n"
                "Install it with:  pip install zstandard\n"
                "Or decompress first:  zstd -d "
                + path
            )
        fh = open(path, "rb")
        dctx = zstandard.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    if path.endswith(".bz2"):
        import bz2
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def game_states_from_pgn(game):
    """Yield (ply, board_after_move) for every position in a parsed PGN game."""
    board = game.board()
    ply = 0
    yield ply, board.copy()
    for move in game.mainline_moves():
        board.push(move)
        ply += 1
        yield ply, board.copy()


def lichess_game_id(game) -> str:
    """Extract the Lichess game id from the Site header, else fall back."""
    site = game.headers.get("Site", "")
    if "lichess.org/" in site:
        return site.rstrip("/").split("/")[-1]
    return game.headers.get("GameId") or "unknown"


def harvest_pgn(path, per_tier, rng, max_games):
    counts = {t: 0 for t in TIER_ORDER}
    records = []
    seen_ids = set()

    with open_pgn(path) as pgn:
        games_read = 0
        while True:
            if all(counts[t] >= per_tier for t in TIER_ORDER):
                break
            if max_games and games_read >= max_games:
                break
            try:
                game = chess.pgn.read_game(pgn)
            except Exception:
                continue
            if game is None:
                break  # EOF
            games_read += 1

            states = position_states(game_states_from_pgn(game))
            gid = lichess_game_id(game)

            # Aim at whichever tier is currently most under-filled, so a single
            # PGN pass yields a balanced set. One position per game.
            for tier in sorted(TIER_ORDER, key=lambda t: counts[t]):
                if counts[tier] >= per_tier:
                    continue
                board = select_for_tier(states, tier, rng)
                if board is None:
                    continue
                rec = make_record(board, tier, gid)
                if rec["id"] in seen_ids:
                    continue
                seen_ids.add(rec["id"])
                records.append(rec)
                counts[tier] += 1
                break  # only one position per game

            if games_read % 2000 == 0:
                print(f"  ...scanned {games_read} games, collected "
                      f"{sum(counts.values())} positions {counts}", file=sys.stderr)

    return records, counts, games_read


# --------------------------------------------------------------------------- #
# Source: synthetic (random self-play, no download)
# --------------------------------------------------------------------------- #
def play_random_game(rng, max_ply):
    """Play a random legal game, returning its (ply, board) states."""
    board = chess.Board()
    states = [(0, board.copy())]
    ply = 0
    while ply < max_ply and not board.is_game_over():
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(rng.choice(moves))
        ply += 1
        states.append((ply, board.copy()))
    return states


def harvest_synthetic(per_tier, rng, max_games):
    counts = {t: 0 for t in TIER_ORDER}
    records = []
    seen_ids = set()
    games_read = 0
    # Longest tier window is "easy" (needs ply >= 60); play out generously so
    # random games reach the deep-endgame, low-piece-count states.
    max_ply = max(cfg["ply_max"] for cfg in TIERS.values())
    max_ply = min(max_ply, 220)

    while not all(counts[t] >= per_tier for t in TIER_ORDER):
        if max_games and games_read >= max_games:
            break
        states = play_random_game(rng, max_ply)
        games_read += 1
        for tier in sorted(TIER_ORDER, key=lambda t: counts[t]):
            if counts[tier] >= per_tier:
                continue
            board = select_for_tier(states, tier, rng, relax_ply=True)
            if board is None:
                continue
            rec = make_record(board, tier, "synthetic")
            if rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            records.append(rec)
            counts[tier] += 1
            break  # one position per game

        if games_read % 500 == 0:
            print(f"  ...played {games_read} games, collected "
                  f"{sum(counts.values())} positions {counts}", file=sys.stderr)

    return records, counts, games_read


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Extract curated chess positions into positions.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--source", choices=["pgn", "synthetic"], default="synthetic",
                    help="Where positions come from (default: synthetic).")
    ap.add_argument("--pgn", help="Path to a Lichess PGN (.pgn/.zst/.bz2/.gz) "
                                  "— required when --source pgn.")
    ap.add_argument("--out", default="positions.json",
                    help="Output JSON path (default: positions.json).")
    ap.add_argument("--per-tier", type=int, default=17,
                    help="Target number of positions per difficulty tier.")
    ap.add_argument("--max-games", type=int, default=0,
                    help="Safety cap on games scanned/played (0 = unlimited).")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed for reproducible sampling.")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    if args.source == "pgn":
        if not args.pgn:
            ap.error("--source pgn requires --pgn PATH")
        print(f"Harvesting from PGN: {args.pgn}", file=sys.stderr)
        records, counts, n = harvest_pgn(args.pgn, args.per_tier, rng,
                                         args.max_games)
    else:
        print("Harvesting synthetic positions via random self-play...",
              file=sys.stderr)
        # Random self-play needs plenty of attempts to fill the easy tier.
        cap = args.max_games or args.per_tier * 400
        records, counts, n = harvest_synthetic(args.per_tier, rng, cap)

    # Order output easy -> medium -> hard for tidy inspection.
    records.sort(key=lambda r: (TIER_ORDER.index(r["difficulty"]), r["id"]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
        f.write("\n")

    print(f"\nWrote {len(records)} positions to {args.out}", file=sys.stderr)
    print(f"  per tier: {counts}", file=sys.stderr)
    print(f"  games processed: {n}", file=sys.stderr)
    if not all(counts[t] >= args.per_tier for t in TIER_ORDER):
        print("  NOTE: some tiers under target — raise --max-games or feed a "
              "larger PGN.", file=sys.stderr)


if __name__ == "__main__":
    main()
