# Appendix scripts of Part 5

Each script reproduces one claim of the post with 16 seeds (except `transfer.py`: the appendix table's seeds 1-3).

| Claim | Script | Hardware |
|---|---|---|
| `pong.py`: beats the computer after half a second, 16 points after ~1 second | `python run_flashrl.py` | RTX |
| CPU: Pong in 8 seconds | `python run_flashrl.py cpu` | CPU |
| rl_games: 19 points in ~2 minutes at `.0`, 6 points at `.25` | `python run_rl_games.py` (own venv, see below) | RTX |
| Appendix: Transfer to Real Atari Pong | `python transfer.py` (needs `pip install ale-py gymnasium`) | RTX |

`run_flashrl.py` reports points as the progress bar's plot shows them (mean of the last 10% of epochs, sampled actions).

Times depend on the machine: the post's are an RTX 5090 and a Ryzen 5950X (16 cores), each alone on the machine.

## rl_games

[rl_games](https://github.com/Denys88/rl_games)' "Pong in 2 minutes" is PPO on [envpool](https://github.com/sail-sg/envpool)
with its config [`ppo_pong_envpool.yaml`](https://github.com/Denys88/rl_games/blob/master/rl_games/configs/atari/ppo_pong_envpool.yaml).
Setup in its own venv (rl_games pins its own torch and gymnasium; Python 3.12, commit `8b63c3c`, envpool 1.2.7):

```sh
python3.12 -m venv .venv_rlg && . .venv_rlg/bin/activate
pip install "rl_games @ git+https://github.com/Denys88/rl_games@8b63c3c" envpool tensorboard torch==2.14.1
python run_rl_games.py
```

`torch==2.14.1` matters: with torch 2.15 + triton 3.9 the same run does not learn (seed 1 ends at -1 instead of 19 points).

[`run_rl_games.py`](run_rl_games.py) loads that config from the installed rl_games, trains both variants with 16 seeds
(each run in a fresh process, ~2.5 min) and prints the results from rl_games' own reward log.
Checkpoints and logs go to `rl_games_runs/` (~1.3 GB). It adds these lines to the config:

| Config | Added line | Why |
|---|---|---|
| both | `max_lr = 1e-2` | rl_games 2.0 lowered the adaptive lr schedule's ceiling to 1e-3; rl_games' own warning says to set 1e-2 for the old behavior that "Pong in 2 minutes" was tuned with |
| `sticky` | `repeat_action_probability = .25` | sticky actions, which envpool turns off by default |

Nothing else changes: same network, PPO hparams, number of envs and stopping rule (mean reward of 20 or 250 epochs).
