import random
import unittest

import chess
import selfplay


class SelfPlayTest(unittest.TestCase):
    def test_policy_moves_are_legal_and_do_not_change_the_board(self):
        board = chess.Board()
        rng = random.Random(5)
        for _ in range(30):
            fen = board.fen()
            move, _, _ = selfplay.sample(board, selfplay.INITIAL, rng)
            self.assertEqual(board.fen(), fen)
            self.assertIn(move, board.legal_moves)
            board.push(move)

    def test_policy_gradient_sign_for_both_sides(self):
        # Black wins on ply two. Its choice should gain weight, White's should lose weight.
        trajectory = [(0, [1, 0]), (1, [0, 1])]
        self.assertEqual(selfplay.update([0, 0], trajectory, rate=1, gamma=0.5), [-0.5, 1])

    def test_seeded_selfplay_updates_policy(self):
        def train_one():
            history, _ = selfplay.episode(selfplay.INITIAL, selfplay.INITIAL, random.Random(4), 120)
            return selfplay.update(selfplay.INITIAL, history, 0.08)
        self.assertNotEqual(train_one(), list(selfplay.INITIAL))
        self.assertEqual(train_one(), train_one())

    def test_en_passant_and_underpromotion_features(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        self.assertEqual(selfplay.features(board, board.parse_uci("e5d6"))[0], 1/9)
        board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(selfplay.features(board, board.parse_uci("a7a8n"))[1], 2/8)


if __name__ == "__main__":
    unittest.main()
