"""Integration checks. Build the bridge and set STOCKFISH_PATH before running."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
from fastapi.testclient import TestClient


class CoachTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.config = patch.dict(os.environ, SHARPY_DB=str(Path(cls.temp.name) / "test.db"), GEMINI_API_KEY="")
        cls.config.start()
        cls.addClassCleanup(cls.config.stop)
        import app
        cls.client = TestClient(app.app)

    def test_live_opponents(self):
        board = chess.Board()
        board.push_uci("e2e4")
        for opponent in ("stockfish", "selfplay"):
            with self.subTest(opponent=opponent):
                data = self.client.post("/analyze", json={"moves": ["e2e4"], "opponent": opponent}).json()
                self.assertTrue(data["success"], data)
                self.assertIn(chess.Move.from_uci(data["engine_move"]), board.legal_moves)

    def test_illegal_history(self):
        self.assertEqual(self.client.post("/analyze", json={"moves": ["e2e5"]}).status_code, 422)

    def test_no_key_fallback(self):
        data = self.client.post("/coach-note", json={"coaching_prompt": "hi", "fallback_note": "test"}).json()
        self.assertEqual(data, {"source": "disabled", "ai_note": "test"})

    def test_nonstandard_position_and_retry(self):
        # White gives mate on move 40. The RL opponent has no calibrated Elo.
        fen = "7k/8/5KQ1/8/8/8/8/8 w - - 0 40"
        payload = dict(player_id=4, opponent="selfplay", start_fen=fen, moves=["g6g7"])
        analysis = self.client.post("/analyze", json=payload).json()
        self.assertEqual(analysis["move_number"], 40)
        self.assertIsNone(analysis["engine_move"])
        payload.update(result=1, session_id="test-session")
        response = self.client.post("/endgame", json=payload).json()
        self.assertTrue(response["success"])
        self.assertEqual(self.client.post("/endgame", json=payload).json(), response)
        profile = self.client.get("/profile/4").json()
        self.assertEqual(len(profile["timeline"]), 1)
        self.assertEqual(profile["elo"], 1200)
        game = self.client.get("/game/" + str(profile["timeline"][0]["game_id"])).json()["game"]
        self.assertEqual(game["start_fen"], fen)

    def test_focus_feedback_is_personal_and_credited_once(self):
        import database
        payload = dict(player_id=31, moves="f2f3 e7e5 g2g4 d8h4".split(), session_id="first")
        self.client.post("/endgame", json=payload).raise_for_status()
        focus = self.client.get("/profile/31").json()["practice_focus"]
        self.assertIsNotNone(focus)
        self.assertIsNone(self.client.get("/profile/32").json()["practice_focus"])
        payload.update(session_id="second", focus_game_id=focus["source_game_id"])
        result = self.client.post("/endgame", json=payload).json()
        self.assertEqual(result["focus_feedback"]["motif"], focus["motif"])
        self.assertEqual(result, self.client.post("/endgame", json=payload).json())
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            self.assertEqual(conn.execute("SELECT sum(trials) FROM focus_rewards WHERE player_id=31").fetchone()[0], 1)
        profile = [0.2, 0.1] + [0] * 8
        self.assertEqual(database.choose_focus(profile, []), 0)
        self.assertEqual(database.choose_focus(profile, [{"motif": 0, "trials": 1, "total_reward": 1}]), 1)

    def test_only_white_contributes_to_profile(self):
        payload = dict(player_id=7, moves="f2f3 e7e5 g2g4 d8h4".split(), result=0)
        result = self.client.post("/endgame", json=payload).json()
        game_id = self.client.get("/games/7").json()["games"][0]["game_id"]
        detail = self.client.get(f"/game/{game_id}").json()["game"]["moves_detail"]
        self.assertEqual(len(detail), 4)
        self.assertEqual(result["acpl"], sum(m["cp_loss"] for m in detail[::2]) / 2)
        self.assertTrue(all("time_pressure_blunder" not in m["motifs"] for m in detail))


if __name__ == "__main__":
    unittest.main()
