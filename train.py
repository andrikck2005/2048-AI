"""Train the 2048 DQN agent without opening the Pygame interface.

Examples:
    python train.py --episodes 1000
    python train.py --episodes 0  # keep training until Ctrl+C
"""

import argparse
import random
import time
from collections import deque

import numpy as np

from agent import DQNAgent
from game import Game2048


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or a positive integer")
    return parsed


def run_training(args):
    random.seed(args.seed)
    np.random.seed(args.seed)

    first_game = Game2048(seed=args.seed)
    agent = DQNAgent(first_game.state_size, 4, seed=args.seed)
    recent_scores = deque(maxlen=100)
    episode = 0
    total_steps = 0
    started_at = time.time()

    print(
        f"Headless 2048 training started | device={agent.device} | "
        f"episodes={'unlimited' if args.episodes == 0 else args.episodes} | "
        "checkpoint=2048_ai.pt",
        flush=True,
    )

    try:
        while args.episodes == 0 or episode < args.episodes:
            game = Game2048(seed=args.seed + episode)
            episode_reward = 0.0
            episode_steps = 0

            while not game.done:
                action = agent.act(game.state())
                old_score = game.score
                moved = game.move(action)
                next_state = game.state()

                reward = (game.score - old_score) / 32.0
                reward += 0.05 if moved else -0.2

                # game.state_before_move is the exact state used to choose this action.
                agent.remember(
                    game.state_before_move,
                    next_state,
                    action,
                    reward,
                    game.done,
                )
                agent.train()
                episode_reward += reward
                episode_steps += 1
                total_steps += 1

            agent.finish_episode(episode_reward)
            episode += 1
            recent_scores.append(game.score)

            if episode % args.log_every == 0 or episode == 1:
                elapsed = time.time() - started_at
                average_score = float(np.mean(recent_scores))
                print(
                    f"episode {episode}"
                    f" | score={game.score}"
                    f" | best_tile={game.best_tile}"
                    f" | steps={episode_steps}"
                    f" | avg_score_{len(recent_scores)}={average_score:.1f}"
                    f" | epsilon={agent.epsilon:.3f}"
                    f" | train_steps={agent.train_steps}"
                    f" | elapsed={elapsed / 60:.1f} min",
                    flush=True,
                )

            if episode % args.save_every == 0:
                agent.save()
                print(f"Checkpoint saved: 2048_ai.pt (episode {episode})", flush=True)

    except KeyboardInterrupt:
        print("\nTraining interrupted; saving checkpoint...", flush=True)

    agent.save()
    print(
        f"Training finished | episodes={episode} | environment_steps={total_steps} "
        f"| train_steps={agent.train_steps} | checkpoint=2048_ai.pt",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train the 2048 DQN agent in headless mode (without Pygame)."
    )
    parser.add_argument(
        "--episodes",
        type=non_negative_int,
        default=1000,
        help="Number of games to train; use 0 to train until Ctrl+C (default: 1000).",
    )
    parser.add_argument(
        "--save-every",
        type=positive_int,
        default=25,
        help="Save a checkpoint every N completed games (default: 25).",
    )
    parser.add_argument(
        "--log-every",
        type=positive_int,
        default=10,
        help="Print training progress every N completed games (default: 10).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
