import os
import json
import subprocess
from pathlib import Path
from typing import Literal
import shutil
import random
import chess
import selfplay
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai

import database

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
database.init_db()

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["null", "http://localhost:8000", "http://127.0.0.1:8000"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = os.path.dirname(__file__)
ENGINE_DIR = os.path.join(BASE_DIR, "engine")
bridge_name = "chess_bridge.exe" if os.name == "nt" else "chess_bridge"
EXE_PATH = os.getenv("SHARPY_BRIDGE", os.path.join(ENGINE_DIR, "build", bridge_name))
policy = selfplay.load(os.getenv("SHARPY_POLICY", Path(BASE_DIR) / "selfplay.json"))


@app.get("/")
def board_page():
    return FileResponse(Path(BASE_DIR) / "frontend" / "index.html")


class GameRequest(BaseModel):
    player_id: int = 1
    opponent: Literal["stockfish", "selfplay"] = "stockfish"
    played_elo: int | None = Field(default=None, ge=100, le=4000)
    start_fen: str = chess.STARTING_FEN
    moves: list[str] = Field(min_length=1)

    def replay(self):
        try:
            board = chess.Board(self.start_fen)
            if not board.is_valid():
                raise ValueError("Invalid initial board")
            for move in self.moves:
                if chess.Move.from_uci(move) not in board.legal_moves:
                    raise ValueError(f"Illegal move {move}")
                board.push_uci(move)
            return board
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


class AnalyzeRequest(GameRequest):
    time_spent_seconds: float = -1.0  # how long the player spent on the LAST move


class EndgameRequest(GameRequest):
    focus_game_id: int | None = None
    session_id: str | None = Field(default=None, max_length=100)
    times: list[float | None] = Field(default_factory=list)
    result: Literal[0.0, 0.5, 1.0] | None = None      # 1.0 win / 0.5 draw / 0.0 loss, from the player's side. Omit to skip Elo update.


class ChatRequest(BaseModel):
    message: str
    fen: str


class CoachNoteRequest(BaseModel):
    coaching_prompt: str
    fallback_note: str = ""


def is_quota_error(exc: Exception) -> bool:
    """Gemini's free tier raises a 429 RESOURCE_EXHAUSTED when the daily
    request quota (currently as low as 20/day on some free-tier projects)
    is used up. Retrying immediately won't help - the quota resets daily,
    not per-minute - so we detect it and fail over to the engine-only
    fallback_note instead of retrying."""
    text = str(exc)
    return "RESOURCE_EXHAUSTED" in text or "429" in text or "quota" in text.lower()


def call_gemini(prompt: str) -> tuple[str | None, str]:
    """Returns (note, source). source is 'gemini', 'quota_exceeded', or 'error'."""
    if client is None:
        return None, "disabled"
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        return response.text.strip(), "gemini"
    except Exception as e:
        if is_quota_error(e):
            print(f"[Gemini] Daily quota exhausted, using fallback: {e}")
            return None, "quota_exceeded"
        print(f"[Gemini] Call failed, using fallback: {e}")
        return None, "error"


def run_engine(args: list[str], data: GameRequest, elo=1320) -> dict:
    """Runs chess_bridge.exe with the given args (cwd = engine/, so the
    binary's relative 'stockfish.exe' path resolves), parses the JSON
    it prints to stdout, and returns it as a dict."""
    stockfish = os.getenv("STOCKFISH_PATH") or shutil.which("stockfish") or (
        os.path.join(ENGINE_DIR, "stockfish.exe") if os.name == "nt" else "/usr/games/stockfish")
    env = dict(os.environ, STOCKFISH_PATH=stockfish, SHARPY_START_FEN=chess.Board(data.start_fen).fen(),
               SHARPY_ELO=str(int(elo)))
    if isinstance(data, EndgameRequest):
        env["SHARPY_TIMES"] = ",".join(str(t if t is not None else -1) for t in data.times[:len(data.moves)])
    if data.opponent == "selfplay":
        env["SHARPY_SKIP_REPLY"] = "1"
    try:
        result = subprocess.run([EXE_PATH, *args], capture_output=True, text=True,
                                cwd=ENGINE_DIR, env=env, timeout=300 if args[0] == "--endgame" else 30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"success": False, "error": str(exc)}
    if result.returncode:
        return {"success": False, "error": result.stderr.strip()[-500:] or "bridge_failed"}
    if result.stderr:
        print(f"[engine stderr]\n{result.stderr}")

    raw = result.stdout
    start = raw.find('{')
    end = raw.rfind('}')
    if start == -1 or end == -1:
        print(f"NO JSON FOUND IN ENGINE OUTPUT. Raw stdout was:\n{raw!r}")
        return {"success": False, "error": "no_json"}
    try:
        report = json.loads(raw[start:end + 1])
    except Exception as e:
        print(f"JSON PARSE ERROR: {e}. Raw output was:\n{raw}")
        return {"success": False, "error": "bad_json"}

    if not report.get("success", True):
        print(f"Engine reported failure: {report}")
    return report


FAST_PATH_FIELDS = [
    "move_number", "san", "quality", "color", "cp_loss", "eval_cp",
    "mover_is_white", "motifs", "best_alternative", "best_alternative_pv",
    "coaching_prompt", "fallback_note", "engine_move",
]

ENDGAME_FIELDS = [
    "accuracy_pct", "acpl", "blunders", "mistakes", "inaccuracies", "phase_acpl",
    "sliders", "engine_config", "new_profile", "updated_counts", "homework_motifs",
    "motif_vector",
]


@app.post("/analyze")
def analyze(data: AnalyzeRequest):
    """FAST PATH - called after every move the player makes. Analyzes ONLY
    that last move and gets the engine's reply move in the same call."""
    board = data.replay()
    moves = data.moves
    print(f"\nAnalyzing move {len(moves)}: {moves[-1] if moves else '(none)'}")

    # main.cpp's fast path signature is: <time_spent_seconds> <move1> ... <moveN>
    # time_spent_seconds MUST come first or the C++ side misparses the move list.
    args = [str(data.time_spent_seconds)] + moves
    config = database.get_player_dashboard(data.player_id)["engine_config"] or {}
    report = run_engine(args, data, data.played_elo or config.get("uci_elo", 1320))

    if not report.get("success"):
        return {
            "success": False,
            "quality": "Error",
            "cp_loss": 0,
            "ai_note": "Engine communication failed: " + report.get("error", "unknown error"),
            "best_alternative": "-",
            "engine_move": None,
        }

    missing = [f for f in FAST_PATH_FIELDS if f not in report]
    if missing:
        print(f"ENGINE OUTPUT MISSING FIELDS {missing}. This almost always means "
              f"chess_bridge.exe was not rebuilt from the latest main.cpp / "
              f"module4_coach.h - rebuild it and try again.")
        return {
            "success": False,
            "quality": "Error",
            "cp_loss": 0,
            "ai_note": f"Engine output is missing fields {missing} - rebuild chess_bridge.exe.",
            "best_alternative": "-",
            "engine_move": None,
        }

    if board.is_game_over():
        report["engine_move"] = None
    elif data.opponent == "selfplay":
        report["engine_move"] = selfplay.sample(board, policy, random)[0].uci()
    elif report["engine_move"] not in {m.uci() for m in board.legal_moves}:
        return {"success": False, "ai_note": "Engine returned no legal reply."}

    last_move = board.pop()
    last_san = board.san(last_move)

    # IMPORTANT: we deliberately do NOT call Gemini here. That call can take
    # a few seconds (or hit the daily quota), and this endpoint needs to
    # return fast so the board/eval-bar/analysis panel update instantly and
    # the bot's reply move plays without delay. The frontend calls
    # /coach-note right after this resolves to fill in the AI note
    # asynchronously, using coaching_prompt/fallback_note below.
    return {
        "success": True,
        "move_number": report["move_number"],
        "san": last_san,
        "quality": report["quality"],
        "color": report["color"],
        "cp_loss": report["cp_loss"],
        "eval_cp": report["eval_cp"],
        "mover_is_white": report["mover_is_white"],
        "motifs": report["motifs"],
        "is_top_engine_choice": report.get("is_top_engine_choice", False),
        "best_alternative": report["best_alternative"],
        "best_alternative_pv": report["best_alternative_pv"],
        "coaching_prompt": report["coaching_prompt"],
        "fallback_note": report["fallback_note"],
        "engine_move": report["engine_move"],
        "played_elo": report.get("played_elo") or None,
        "total_moves": len(moves),
    }


@app.post("/coach-note")
def coach_note(data: CoachNoteRequest):
    """Called right after /analyze resolves. Does the (slow / quota-limited)
    Gemini call and returns just the coaching note, so it never blocks the
    board update or the engine's reply move."""
    note, source = call_gemini(data.coaching_prompt)
    if note is None:
        note = data.fallback_note or "No note available for this move."
    return {"ai_note": note, "source": source}


@app.post("/endgame")
def endgame(data: EndgameRequest):
    """SLOW PATH - call ONCE when a game ends. Runs full-game analysis,
    updates personalization (Module 5), persists everything to the
    database (Module 6), and returns the new sliders/Elo/homework."""
    data.replay()
    version, p_old, counts, cached = database.training_state(data.player_id, data.session_id)
    if cached:
        return cached

    p_old_csv = ",".join(str(v) for v in p_old)
    counts_csv = ",".join(str(v) for v in counts)

    args = ["--endgame", p_old_csv, counts_csv] + data.moves
    report = run_engine(args, data)

    if not report.get("success", True):
        return {"success": False, "error": report.get("error", "engine_failed")}

    missing = [f for f in ENDGAME_FIELDS if f not in report]
    if missing:
        print(f"ENDGAME OUTPUT MISSING FIELDS {missing}. Rebuild chess_bridge.exe "
              f"from the latest main.cpp - the --endgame path needs new_profile/"
              f"homework_motifs/etc. that older builds don't emit.")
        return {"success": False, "error": f"missing_fields:{missing}"}

    review_board = chess.Board(data.start_fen)
    for uci, detail in zip(data.moves, report.get("moves", [])):
        move = chess.Move.from_uci(uci)
        detail["san"] = review_board.san(move)
        review_board.push(move)
    response = database.finish_game(data, report, version)
    if response is None:
        return {"success": False, "error": "Player history changed during analysis. Retry this game."}
    return response


@app.get("/profile/{player_id}")
def profile(player_id: int):
    database.get_or_create_player(player_id)
    return database.get_player_dashboard(player_id)

@app.get("/games/{player_id}")
def games_list(player_id: int):
    return {"games": database.list_games(player_id)}


@app.get("/game/{game_id}")
def game_detail(game_id: int):
    game = database.get_game(game_id)
    if game is None:
        return {"success": False, "error": "not_found"}
    return {"success": True, "game": game}

@app.post("/chat")
def chat(request: ChatRequest):
    prompt = (
        "You are a friendly chess coach chatting live with a student during a game. "
        f"Current board FEN: {request.fen}. Keep answers short (1-3 sentences) and "
        f"conversational.\n\nStudent asks: {request.message}"
    )
    note, source = call_gemini(prompt)
    if note is not None:
        return {"reply": note, "source": source}
    if source == "quota_exceeded":
        return {
            "reply": "I'm out of AI coaching quota for today (free tier limit reached). "
                     "The move-by-move engine analysis will keep working fine - live chat "
                     "will be back once the quota resets.",
            "source": source,
        }
    return {
        "reply": "Sorry, I couldn't reach the coaching AI just now. Try again in a moment.",
        "source": source,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
