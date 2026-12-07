# Sharpybot

Sharpybot is a chess coach for a human playing White. It includes a standalone C++ UCI engine, a Stockfish-backed game analyst, a self-play opponent, and a coaching policy that learns from each player's history.

| Component | What it learns or does | Where it runs |
| --- | --- | --- |
| Custom engine | Bitboard move generation, alpha-beta search and an NNUE fitted to labeled position evaluations | Standalone UCI engine for a chess GUI |
| Move policy | A six-weight REINFORCE policy learns from games against itself | Choose **Self-play RL** before your first move |
| Game analyst | Stockfish evaluates positions at depth 12. Rules classify losses and infer likely motifs | Both web opponent modes |
| Practice focus | A per-player UCB1 bandit selects a weakness to practice. The next completed practice game provides feedback | Coach panel and SQLite |
| Explanations | Engine-generated notes with optional Gemini wording | Web coach |

## Run the coach

Use Python 3.10+, CMake, a C++17 toolchain and a Stockfish executable. The bridge must be built from the current source. Build the standalone engine separately if you also want a UCI opponent in a desktop chess GUI.

From the repository root on Windows, Linux or WSL, with your Python environment active:

```sh
python -m pip install -r assistant/requirements.txt
cmake -S assistant/engine -B assistant/engine/build
cmake --build assistant/engine/build --config Release
python assistant/app.py
```

Open [the local coach](http://127.0.0.1:8000). On Windows put Stockfish at `assistant/engine/stockfish.exe` or set `$env:STOCKFISH_PATH` in PowerShell to the absolute executable path. Linux searches PATH and then `/usr/games/stockfish`. Keep the files supplied with your Stockfish distribution together. The frontend loads React and Babel from a CDN. A Gemini key is optional. Starting with `?player=2` opens a second local profile. This is a local demo with selectable profiles and no login.

Choose **Self-play RL** or **Stockfish** before the first move. Both use Stockfish for analysis. Only Stockfish games update the practice Elo estimate. Stockfish advertises its supported rating range during startup. The backend clamps the requested rating to that range. This estimate depends on the engine version, depth and machine.

The default database for fresh clones is `assistant/player_games.db`. A modified legacy `chess_coach.db` is reused when there is no new database. Set `SHARPY_DB` to select an explicit file. Legacy reports retain their original metrics. For new reports accuracy is the fraction of White moves losing at most 10 cp. ACPL averages nonnegative losses after clipping each position score to ±1000 cp so a mate sentinel does not dominate a game.

## Self-play experiment

From the repository root:

```sh
python assistant/selfplay.py train my_policy.json --games 160 --seed 17 --max-plies 160
python assistant/selfplay.py evaluate my_policy.json --games 100 --seed 1013 --max-plies 512 --baseline random
python assistant/selfplay.py evaluate my_policy.json --games 100 --seed 1013 --max-plies 512 --baseline greedy
```

The environment is standard chess. Actions are legal moves in the current position. A softmax samples moves using capture value, promotion gain, check, castling, centrality and pawn advancement. Training begins at zero weights. Each recorded action receives a gradient equal to its feature vector minus the policy-weighted average over legal moves. Both sides share the weights. A win gives +1 for the winning mover. Captures and promotions supply smaller material rewards. The return uses `G_t = r_t - 0.97 G_(t+1)` because the other side acts next. Weights update after each episode. A draw or a ply cutoff adds no outcome bonus. The evaluator reports cutoffs separately. Training writes a new checkpoint. Set `SHARPY_POLICY` to its absolute path and restart the API to play it.

The shipped checkpoint used 160 self-play games, seed 17, 160 plies and learning rate 0.08. Only 14 training games reached a natural ending. The two evaluation sets below alternated colors, used seed 1013 and allowed up to 512 plies per game.

| Opponent | Wins | Losses | Draws | Cutoffs |
| --- | ---: | ---: | ---: | ---: |
| Uniform random legal moves | 27 | 0 | 69 | 4 |
| Mate in one, then material gain and check, with random tie-breaking | 0 | 39 | 61 | 0 |

These results characterize one small training run. The agent struggles against even a one-ply tactical opponent. Its weights are shared across players. Useful next experiments include multiple training seeds, a terminal-reward-only ablation, longer episodes and evaluation against frozen earlier checkpoints.

## Personalized practice

The existing weakness vector is an exponential moving average of motif rates in White's moves. The original fixed slider matrix still supplies proposed settings and homework. In Stockfish mode the web opponent uses the difficulty target. The other style sliders describe the heuristic profile.

A separate bandit chooses one **practice focus** per player from motifs with a weakness score of at least 0.01. It tries previously untested motifs first, breaking ties by weakness. Then it uses each motif's mean reward plus the UCB1 exploration bonus. The coach displays the focus before a standard-start game. A completed game credits the focus that was shown at its start. Reward is the previous game's rate for that motif minus the new game's rate, measured per White move. Each credited assignment, source game and reward is stored. Retrying a browser save with the same game ID credits it once.

A lower motif rate in one game can also reflect a different opening, opponent, or fewer opportunities. Assess the teaching claim with repeated players and a fixed weakest-motif control. Track opportunity-normalized errors on held-out positions if you can label those opportunities.

## Standalone engine and supervised NNUE

Use `bash run-sharpybot.sh` on Linux/WSL or `.\run-sharpybot.ps1` with MinGW on Windows. Use the reported executable and its adjacent `model.bin` in a UCI GUI. The web analyst expects Stockfish's UCI strength options.

With PyTorch, pandas and NumPy installed, `python models/train.py --csv lichess-evals.csv --batch-size 128` trains the NNUE. Supply FEN and White-perspective evaluation columns with a header. The script reports MSE on a deterministic position-level holdout. Exact evaluation-data provenance and original training logs are absent from this checkout. A game-level or deduplicated split is preferable for measuring generalization. Export with `python models/export.py model.pt model.bin`. Record the data version and investigate float-versus-quantized evaluation error before replacing the shipped network.

## Verification

```sh
ctest --test-dir engine/build --output-on-failure
cd assistant
python -m unittest -v test_selfplay test_coach
```

The CTest targets 197,281 legal leaf positions from the initial board at depth four and 97,862 from Kiwipete at depth three. The Python tests use a temporary database and require the current native coach bridge and Stockfish. They exercise both opponents, game replay, focus credit, retry behavior, optional coaching, and the alternating-player reward sign.

## Remaining issues

- Tactical motifs are inferred from evaluation swings, PV length and move number. Validate them against labeled chess positions before treating a named fork, pin or hanging piece as established.
- Imported games need more coverage for Black-to-move starts. The live UI supports practice as White.
- Endgame replay launches many engine searches. Long games can hit the five-minute timeout. Persisting evaluations as moves are played would reduce both waiting and repeated work.
- The standalone UCI search is synchronous, so the loop cannot process an asynchronous stop during a long search. Search-level repetition and draw adjudication also need dedicated coverage.
- The repo includes sample databases and old Windows binaries. Build the current sources and benchmark the intended target OS. The C++ move-generation checks cover specific positions. Larger perft suites, tactical tests and cross-platform CI would broaden coverage.
