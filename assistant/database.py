"""
Module 6 - Persistence layer (SQLite).

This file was referenced by app.py (`import database`) but never actually
existed in the project, which is why `python app.py` failed immediately
with `ModuleNotFoundError: No module named 'database'`.

Storage: a single SQLite file, chess_coach.db, created next to this file
on first run. No external DB server required - just drop this file in
next to app.py and it works.

Schema:
  players       - one row per player, tracks Elo
  profiles      - one row per player, the Module 5 weakness_profile (P) +
                  consecutive_counts + current homework motif list
  game_records  - one row PER GAME (append-only), used to build the
                  progress timeline / dashboard. Also stores the full
                  per-move breakdown (moves_detail) so a future "game
                  history" screen can show move-by-move quality/cp_loss/
                  motifs without needing a schema change later.
"""

import os
import json
import math
from pathlib import Path
from hashlib import sha256
import sqlite3

def default_db():
    root = Path(__file__).resolve().parent
    legacy = root / "chess_coach.db"
    personal = root / "player_games.db"
    # Existing users keep their own history. A pristine checkout contains a demo DB.
    if not personal.exists() and legacy.exists():
        with legacy.open("rb") as db:
            if legacy.stat().st_size != 94208 or sha256(db.read()).hexdigest() != (
                "bf56a02a0485c5ecbdd0a8ded6c91820688c8c1f6198252ceff6b32ca89197a3"
            ):
                return legacy
    return personal


DB_PATH = os.getenv("SHARPY_DB") or default_db()

NUM_MOTIFS = 10
MOTIF_NAMES = [
    "hanging_piece", "missed_fork", "king_safety_collapse", "back_rank_weakness",
    "missed_pin_skewer", "time_pressure_blunder", "defensive_inaccuracy",
    "offensive_miss", "tactical_blindness", "positional_misjudgment",
]

STARTING_ELO = 1200.0
K_FACTOR = 32.0


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = _conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS players (
            player_id INTEGER PRIMARY KEY,
            elo REAL NOT NULL DEFAULT 1200
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS profiles (
            player_id INTEGER PRIMARY KEY,
            weakness_profile TEXT NOT NULL,
            consecutive_counts TEXT NOT NULL,
            homework TEXT NOT NULL DEFAULT '[]',
            sliders TEXT,
            engine_config TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_records (
            game_id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id INTEGER NOT NULL,
            played_at TEXT DEFAULT CURRENT_TIMESTAMP,
            moves TEXT NOT NULL,
            motif_vector TEXT NOT NULL,
            accuracy_pct REAL,
            acpl REAL,
            phase_acpl TEXT,
            elo_after REAL,
            moves_detail TEXT
        )
    """)
    conn.commit()

    # safety net: if an older chess_coach.db already exists without these
    # columns (e.g. from a partial earlier run), add them rather than crash
    existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(profiles)")}
    for col in ("sliders", "engine_config"):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE profiles ADD COLUMN {col} TEXT")
    game_cols = {row["name"] for row in conn.execute("PRAGMA table_info(game_records)")}
    for col in ("moves_detail", "start_fen", "opponent", "session_id", "response", "next_focus", "focus_feedback"):
        if col not in game_cols:
            conn.execute(f"ALTER TABLE game_records ADD COLUMN {col} TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS focus_rewards (
        player_id INTEGER NOT NULL, motif INTEGER NOT NULL, trials INTEGER NOT NULL,
        total_reward REAL NOT NULL, PRIMARY KEY(player_id, motif))""")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS game_session ON game_records(player_id, session_id)")
    conn.commit()
    conn.close()


def get_or_create_player(player_id: int) -> dict:
    conn = _conn()
    row = conn.execute("SELECT * FROM players WHERE player_id=?", (player_id,)).fetchone()
    if row is None:
        conn.execute("INSERT OR IGNORE INTO players (player_id, elo) VALUES (?, ?)", (player_id, STARTING_ELO))
        conn.commit()
        result = {"player_id": player_id, "elo": STARTING_ELO}
    else:
        result = dict(row)
    conn.close()
    return result


def get_profile(player_id: int):
    """Returns (weakness_profile: list[float] len 10, counts: list[int] len 10)."""
    conn = _conn()
    row = conn.execute("SELECT * FROM profiles WHERE player_id=?", (player_id,)).fetchone()
    conn.close()
    if row is None:
        return [0.0] * NUM_MOTIFS, [0] * NUM_MOTIFS
    return json.loads(row["weakness_profile"]), json.loads(row["consecutive_counts"])


def compute_elo(old_elo: float, result: float, engine_elo: float, k: float = K_FACTOR) -> float:
    """Standard Elo update. result: 1.0 win / 0.5 draw / 0.0 loss (player's side)."""
    expected = 1.0 / (1.0 + math.pow(10, (engine_elo - old_elo) / 400.0))
    return round(old_elo + k * (result - expected), 1)


def training_state(player_id, session_id):
    conn = _conn()
    try:
        conn.execute("BEGIN")
        row = conn.execute("SELECT response FROM game_records WHERE player_id=? AND session_id=?",
                           (player_id, session_id)).fetchone()
        version = last_game(conn, player_id)
        profile = conn.execute("SELECT * FROM profiles WHERE player_id=?", (player_id,)).fetchone()
        weakness = json.loads(profile["weakness_profile"]) if profile else [0.0] * NUM_MOTIFS
        counts = json.loads(profile["consecutive_counts"]) if profile else [0] * NUM_MOTIFS
        return version, weakness, counts, json.loads(row["response"]) if row else None
    finally:
        conn.close()


def last_game(conn, player_id):
    return conn.execute("SELECT MAX(game_id) FROM game_records WHERE player_id=?", (player_id,)).fetchone()[0]


def choose_focus(profile, rows):
    """UCB1 over the motifs in this player's active weakness profile."""
    candidates = [i for i, score in enumerate(profile) if score >= 0.01]
    if not candidates:
        return None
    stats = {row["motif"]: row for row in rows}
    trials = sum(row["trials"] for row in rows)
    def priority(i):
        if i not in stats:
            return (float("inf"), profile[i])
        n = stats[i]["trials"]
        # Raw change is in [-1, 1]. Scale the mean to [0, 1] for UCB1.
        mean = (1 + stats[i]["total_reward"] / n) / 2
        return (mean + math.sqrt(2 * math.log(max(1, trials)) / n), profile[i])
    return max(candidates, key=priority)


def finish_game(data, report, version):
    conn = _conn()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT response FROM game_records WHERE player_id=? AND session_id=?",
                               (data.player_id, data.session_id)).fetchone()
            if row:
                return json.loads(row["response"])
            if last_game(conn, data.player_id) != version:
                return None  # Another game committed while the bridge was analyzing.
            conn.execute("INSERT OR IGNORE INTO players(player_id) VALUES (?)", (data.player_id,))
            elo = None
            if data.result is not None and data.opponent == "stockfish":
                player = conn.execute("SELECT elo FROM players WHERE player_id=?", (data.player_id,)).fetchone()
                config = conn.execute("SELECT engine_config FROM profiles WHERE player_id=?", (data.player_id,)).fetchone()
                previous = json.loads(config[0]) if config and config[0] else {}
                strength = data.played_elo or previous.get("uci_elo", 1320)
                elo = compute_elo(player[0], data.result, strength)
                conn.execute("UPDATE players SET elo=? WHERE player_id=?", (elo, data.player_id))
            conn.execute("""
                INSERT INTO profiles(player_id, weakness_profile, consecutive_counts, homework, sliders, engine_config)
                VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(player_id) DO UPDATE SET
                    weakness_profile=excluded.weakness_profile, consecutive_counts=excluded.consecutive_counts,
                    homework=excluded.homework, sliders=excluded.sliders, engine_config=excluded.engine_config
            """, (data.player_id, *(json.dumps(report[k]) for k in
                   ("new_profile", "updated_counts", "homework_motifs", "sliders", "engine_config"))))
            feedback = None
            if data.focus_game_id is not None:
                source = conn.execute("SELECT next_focus, motif_vector FROM game_records "
                                      "WHERE game_id=? AND player_id=?",
                                      (data.focus_game_id, data.player_id)).fetchone()
                if source and source["next_focus"] is not None:
                    motif = int(source["next_focus"])
                    previous = json.loads(source["motif_vector"])[motif]
                    reward = previous - report["motif_vector"][motif]
                    conn.execute("""INSERT INTO focus_rewards VALUES (?, ?, 1, ?)
                        ON CONFLICT(player_id, motif) DO UPDATE SET trials=trials+1,
                        total_reward=total_reward+excluded.total_reward""",
                        (data.player_id, motif, reward))
                    feedback = {"source_game_id": data.focus_game_id, "motif": MOTIF_NAMES[motif], "reward": reward}
            rows = conn.execute("SELECT * FROM focus_rewards WHERE player_id=?", (data.player_id,)).fetchall()
            focus = choose_focus(report["new_profile"], rows)
            response = {k: report[k] for k in ("accuracy_pct", "acpl", "blunders", "mistakes", "inaccuracies",
                                               "phase_acpl", "sliders", "engine_config", "homework_motifs")}
            response.update(success=True, elo=elo, focus_feedback=feedback)
            conn.execute("""
                INSERT INTO game_records(player_id, moves, motif_vector, accuracy_pct, acpl, phase_acpl,
                    elo_after, moves_detail, start_fen, opponent, session_id, response, next_focus, focus_feedback)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (data.player_id, json.dumps(data.moves), json.dumps(report["motif_vector"]),
                  report["accuracy_pct"], report["acpl"], json.dumps(report["phase_acpl"]), elo,
                  json.dumps(report.get("moves")), data.start_fen, data.opponent, data.session_id,
                  json.dumps(response), focus, json.dumps(feedback)))
            return response
    finally:
        conn.close()


def get_player_dashboard(player_id: int) -> dict:
    conn = _conn()
    player_row = conn.execute("SELECT * FROM players WHERE player_id=?", (player_id,)).fetchone()
    elo = player_row["elo"] if player_row else STARTING_ELO

    games = conn.execute(
        "SELECT game_id, played_at, accuracy_pct, acpl, elo_after FROM game_records "
        "WHERE player_id=? ORDER BY game_id ASC", (player_id,)
    ).fetchall()
    timeline = [dict(g) for g in games]

    prof_row = conn.execute("SELECT * FROM profiles WHERE player_id=?", (player_id,)).fetchone()
    if prof_row:
        weakness = json.loads(prof_row["weakness_profile"])
        homework = json.loads(prof_row["homework"]) if prof_row["homework"] else []
        sliders = json.loads(prof_row["sliders"]) if prof_row["sliders"] else [0.0] * 5
        engine_config = json.loads(prof_row["engine_config"]) if prof_row["engine_config"] else None
    else:
        weakness = [0.0] * NUM_MOTIFS
        homework = []
        sliders = [0.0] * 5
        engine_config = None
    last = conn.execute("SELECT game_id, next_focus FROM game_records WHERE player_id=? "
                        "ORDER BY game_id DESC LIMIT 1", (player_id,)).fetchone()
    practice_focus = None
    if last and last["next_focus"] is not None:
        practice_focus = {"source_game_id": last["game_id"], "motif": MOTIF_NAMES[int(last["next_focus"])]}
    heatmap = [{"motif": MOTIF_NAMES[i], "score": weakness[i]} for i in range(NUM_MOTIFS)]

    conn.close()
    return {
        "practice_focus": practice_focus, "elo": elo, "timeline": timeline, "heatmap": heatmap, "homework": homework,
        "sliders": sliders, "engine_config": engine_config,
    }


def list_games(player_id: int):
    conn = _conn()
    rows = conn.execute(
        "SELECT game_id, played_at, accuracy_pct, acpl, elo_after FROM game_records "
        "WHERE player_id=? ORDER BY game_id DESC", (player_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_game(game_id: int):
    conn = _conn()
    row = conn.execute("SELECT * FROM game_records WHERE game_id=?", (game_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    result = dict(row)
    result["moves"] = json.loads(result["moves"])
    result["motif_vector"] = json.loads(result["motif_vector"])
    result["phase_acpl"] = json.loads(result["phase_acpl"])
    result["moves_detail"] = json.loads(result["moves_detail"]) if result.get("moves_detail") else None
    return result
