"""A CPU-sized, alternating-turn REINFORCE chess policy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import chess

FEATURES = ("capture_value", "promotion_gain", "check", "castle", "centrality", "pawn_advance")
VALUES = (0, 1, 3, 3, 5, 9, 0)
INITIAL = (0.0,) * len(FEATURES)


def features(board, move):
    victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    rank = chess.square_rank(move.to_square)
    file = chess.square_file(move.to_square)
    advance = rank if board.turn else 7 - rank
    return (VALUES[victim or 0] / 9, (VALUES[move.promotion] - 1) / 8 if move.promotion else 0,
            int(board.gives_check(move)), int(board.is_castling(move)),
            1 - (abs(3.5 - rank) + abs(3.5 - file)) / 7,
            advance / 7 if board.piece_type_at(move.from_square) == chess.PAWN else 0)


def sample(board, weights, rng):
    moves = list(board.legal_moves)
    rows = [features(board, move) for move in moves]
    logits = [sum(w * x for w, x in zip(weights, row)) for row in rows]
    peak = max(logits)
    mass = [math.exp(v - peak) for v in logits]
    index = rng.choices(range(len(moves)), weights=mass)[0]
    total = sum(mass)
    gradient = [chosen - sum(p * x for p, x in zip(mass, column)) / total
                for chosen, column in zip(rows[index], zip(*rows))]
    return moves[index], rows[index], gradient


def greedy_move(board, rng):
    """Take a mate in one, then prefer material gain and checks. Randomize ties."""
    best = -1
    choices = []
    for move in board.legal_moves:
        row = features(board, move)
        score = 9 * row[0] + 8 * row[1] + 0.25 * row[2]
        if row[2]:
            board.push(move)
            if board.is_checkmate():
                score = 100
            board.pop()
        if score > best:
            best, choices = score, []
        if score == best:
            choices.append((move, row))
    move, row = rng.choice(choices)
    return move, row, []


def episode(white, black, rng, max_plies):
    board = chess.Board()
    trajectory = []
    for _ in range(max_plies):
        side = board.turn
        weights = white if side else black
        if weights is None:
            move, row, gradient = greedy_move(board, rng)
        else:
            move, row, gradient = sample(board, weights, rng)
        board.push(move)
        outcome = board.outcome()
        reward = 0.10 * (row[0] + row[1])
        if outcome and outcome.winner is not None:
            reward += 1 if outcome.winner == side else -1
        trajectory.append((reward, gradient))
        if outcome:
            return trajectory, board.result()
    return trajectory, "cutoff"


def update(weights, trajectory, rate, gamma=0.97):
    # Each next reward is from the opponent's perspective.
    returns = 0.0
    delta = [0.0] * len(weights)
    for reward, gradient in reversed(trajectory):
        returns = reward - gamma * returns
        for j, value in enumerate(gradient):
            delta[j] += returns * value
    return [w + rate * d for w, d in zip(weights, delta)]


def load(path):
    obj = json.loads(Path(path).read_text())
    values = obj["weights"]
    if obj["features"] != list(FEATURES) or len(values) != len(FEATURES) or not all(map(math.isfinite, values)):
        raise ValueError("Incompatible self-play checkpoint")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--baseline", choices=("random", "greedy"), default="random", help="evaluation opponent")
    parser.add_argument("--rate", type=float, default=0.08)
    args = parser.parse_args()
    if min(args.games, args.max_plies) < 1 or not 0 < args.rate <= 1:
        parser.error("games and max-plies must be positive, rate in (0, 1]")
    rng = random.Random(args.seed)
    counts = Counter()
    if args.mode == "train":
        weights = list(INITIAL)
        for _ in range(args.games):
            trajectory, result = episode(weights, weights, rng, args.max_plies)
            weights = update(weights, trajectory, args.rate)
            counts[result] += 1
        args.checkpoint.write_text(json.dumps(dict(features=FEATURES, weights=weights,
            games=args.games, seed=args.seed, max_plies=args.max_plies, rate=args.rate), indent=2) + "\n")
    else:
        weights = load(args.checkpoint)
        opponent = INITIAL if args.baseline == "random" else None
        for i in range(args.games):
            white = i % 2 == 0
            _, result = episode(weights if white else opponent, opponent if white else weights, rng, args.max_plies)
            if result in ("1-0", "0-1"):
                result = "win" if (result == "1-0") == white else "loss"
            counts[result] += 1
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
