"""有时限的自我对弈、优化、检查点保存及评估循环。"""

import argparse
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch

from gomoku.evaluation import (
    ArenaResult,
    MCTSPlayer,
    evaluate_players_paired,
    load_openings,
)
from gomoku.network import ModelConfig, PolicyValueNetwork, TorchEvaluator, select_device
from gomoku.search import MCTS, MCTSConfig, UniformEvaluator
from gomoku.selfplay import (
    SelfPlayConfig,
    SelfPlayDeadlineExceeded,
    generate_self_play_game,
)
from gomoku.training.checkpoint import restore_trainer, save_checkpoint
from gomoku.training.data import ReplayBuffer, load_samples, save_samples
from gomoku.training.trainer import Trainer, TrainerConfig


@dataclass(frozen=True, slots=True)
class RunConfig:
    seed: int = 20260825
    generations: int = 1
    self_play_games: int = 16
    selfplay_opening_fraction: float = 0.0
    training_steps: int = 300
    evaluation_games: int = 4
    evaluation_opening_moves: int = 4
    evaluation_openings_path: str | None = None
    replay_capacity: int = 50_000
    promotion_score: float = 0.5
    promotion_min_color_wins: int = 1
    baseline_score: float = 0.5
    baseline_min_color_wins: int = 1
    max_iteration_minutes: float = 25.0
    training_device: str = "auto"
    inference_device: str = "cpu"
    run_directory: str = "runs/strength"
    initial_checkpoint_path: str | None = None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    model: ModelConfig
    search: MCTSConfig
    selfplay: SelfPlayConfig
    training: TrainerConfig
    run: RunConfig

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as config_file:
        values = tomllib.load(config_file)
    return ExperimentConfig(
        model=ModelConfig(**values.get("model", {})),
        search=MCTSConfig(**values.get("search", {})),
        selfplay=SelfPlayConfig(**values.get("selfplay", {})),
        training=TrainerConfig(**values.get("training", {})),
        run=RunConfig(**values.get("run", {})),
    )


def run_experiment(config: ExperimentConfig) -> Path:
    run_dir = Path(config.run.run_directory).resolve()
    checkpoint_dir = run_dir / "checkpoints"
    data_dir = run_dir / "selfplay"
    metrics_path = run_dir / "metrics.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluation_openings = (
        load_openings(
            Path(config.run.evaluation_openings_path),
            board_size=config.selfplay.board_size,
            win_length=config.selfplay.win_length,
        )
        if config.run.evaluation_openings_path
        else None
    )

    rng = np.random.default_rng(config.run.seed)
    torch.manual_seed(config.run.seed)
    training_device = select_device(config.run.training_device)
    inference_device = select_device(config.run.inference_device)
    print(
        f"training_device={training_device} inference_device={inference_device} "
        f"run={run_dir}",
        flush=True,
    )

    model = PolicyValueNetwork(config.model)
    trainer = Trainer(model, config.training, training_device)
    replay = ReplayBuffer(config.run.replay_capacity)
    best_path = checkpoint_dir / "best.pt"
    latest_path = checkpoint_dir / "latest.pt"
    start_generation = 1

    existing_shards = sorted(data_dir.glob("generation-*.npz"))
    for shard in existing_shards:
        replay.extend(load_samples(shard))

    if best_path.exists():
        checkpoint = restore_trainer(best_path, trainer)
        completed_generation = int(checkpoint["generation"])
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8") as metrics_file:
                completed_generations = [
                    int(json.loads(line)["generation"])
                    for line in metrics_file
                    if line.strip()
                ]
            if completed_generations:
                completed_generation = max(
                    completed_generation,
                    *completed_generations,
                )
        start_generation = completed_generation + 1
        print(
            f"resumed best_generation={checkpoint['generation']} "
            f"next_generation={start_generation} samples={len(replay)}",
            flush=True,
        )
    else:
        if config.run.initial_checkpoint_path:
            initial_path = Path(config.run.initial_checkpoint_path)
            if not initial_path.exists():
                raise FileNotFoundError(
                    f"initial checkpoint not found: {initial_path}"
                )
            source_checkpoint = restore_trainer(initial_path, trainer)
            print(
                f"initialized from={initial_path.resolve()} "
                f"source_generation={source_checkpoint['generation']}",
                flush=True,
            )
        save_checkpoint(
            best_path,
            trainer,
            generation=0,
            experiment_config=config.as_dict(),
        )

    for generation in range(
        start_generation,
        start_generation + config.run.generations,
    ):
        # 为每一代派生出可复现且各不相同的随机流，避免恢复运行后
        # 重复生成第一代的对局。
        rng = np.random.default_rng(config.run.seed + generation)
        iteration_started = monotonic()
        iteration_deadline = (
            iteration_started + config.run.max_iteration_minutes * 60.0
        )
        selfplay_deadline = iteration_started + (
            config.run.max_iteration_minutes * 60.0 * 0.68
        )
        training_deadline = iteration_started + (
            config.run.max_iteration_minutes * 60.0 * 0.86
        )
        incumbent_state = {
            key: value.detach().cpu().clone()
            for key, value in trainer.model.state_dict().items()
        }

        selfplay_model = PolicyValueNetwork(config.model)
        selfplay_model.load_state_dict(incumbent_state)
        evaluator = TorchEvaluator(selfplay_model, inference_device)
        mcts = MCTS(evaluator, config.search)
        generation_samples = []
        game_summaries = []
        opening_game_count = round(
            config.run.self_play_games * config.run.selfplay_opening_fraction
        )
        opening_game_indices = (
            set(
                int(index)
                for index in rng.choice(
                    config.run.self_play_games,
                    size=opening_game_count,
                    replace=False,
                )
            )
            if evaluation_openings and opening_game_count
            else set()
        )

        for game_index in range(config.run.self_play_games):
            initial_state = (
                evaluation_openings[int(rng.integers(len(evaluation_openings)))]
                if game_index in opening_game_indices and evaluation_openings
                else None
            )
            try:
                game = generate_self_play_game(
                    mcts,
                    config.selfplay,
                    rng,
                    initial_state=initial_state,
                    deadline=selfplay_deadline,
                )
            except SelfPlayDeadlineExceeded:
                print("self-play time budget reached; unfinished game discarded", flush=True)
                break
            generation_samples.extend(game.samples)
            game_summaries.append(
                {
                    "outcome": game.outcome.value,
                    "moves": len(game.moves),
                    "seconds": game.duration_seconds,
                    "opening_moves": initial_state.move_count if initial_state else 0,
                }
            )
            print(
                f"generation={generation} selfplay={game_index + 1} "
                f"opening={initial_state.move_count if initial_state else 0} "
                f"moves={len(game.moves)} seconds={game.duration_seconds:.1f}",
                flush=True,
            )

        if not generation_samples:
            raise RuntimeError("self-play produced no complete training games")

        generation_samples_tuple = tuple(generation_samples)
        save_samples(
            data_dir / f"generation-{generation:04d}.npz",
            generation_samples_tuple,
        )
        replay.extend(generation_samples_tuple)
        train_metrics = trainer.train(
            replay,
            config.run.training_steps,
            rng,
            deadline=training_deadline,
        )
        print(
            f"trained steps={train_metrics.completed_steps} "
            f"policy_loss={train_metrics.policy_loss:.4f} "
            f"value_loss={train_metrics.value_loss:.4f}",
            flush=True,
        )
        save_checkpoint(
            latest_path,
            trainer,
            generation=generation,
            experiment_config=config.as_dict(),
        )

        incumbent_model = PolicyValueNetwork(config.model)
        incumbent_model.load_state_dict(incumbent_state)
        candidate_model = PolicyValueNetwork(config.model)
        candidate_model.load_state_dict(
            {
                key: value.detach().cpu()
                for key, value in trainer.model.state_dict().items()
            }
        )
        candidate_player = MCTSPlayer(
            MCTS(TorchEvaluator(candidate_model, inference_device), config.search)
        )
        incumbent_player = MCTSPlayer(
            MCTS(TorchEvaluator(incumbent_model, inference_device), config.search)
        )
        arena = evaluate_players_paired(
            candidate_player,
            incumbent_player,
            games=config.run.evaluation_games,
            board_size=config.selfplay.board_size,
            win_length=config.selfplay.win_length,
            opening_moves=config.run.evaluation_opening_moves,
            openings=evaluation_openings,
            rng=rng,
            deadline=iteration_deadline,
        )
        arena_passed = (
            arena.games == config.run.evaluation_games
            and arena.score_rate >= config.run.promotion_score
            and arena.black_wins >= config.run.promotion_min_color_wins
            and arena.white_wins >= config.run.promotion_min_color_wins
        )
        if arena_passed:
            baseline_player = MCTSPlayer(
                MCTS(UniformEvaluator(), config.search)
            )
            baseline_arena = evaluate_players_paired(
                candidate_player,
                baseline_player,
                games=config.run.evaluation_games,
                board_size=config.selfplay.board_size,
                win_length=config.selfplay.win_length,
                opening_moves=config.run.evaluation_opening_moves,
                openings=evaluation_openings,
                rng=rng,
                deadline=iteration_deadline,
            )
        else:
            baseline_arena = ArenaResult(games=0, wins=0, losses=0, draws=0)
        promoted = (
            arena_passed
            and baseline_arena.games == config.run.evaluation_games
            and baseline_arena.score_rate >= config.run.baseline_score
            and baseline_arena.black_wins >= config.run.baseline_min_color_wins
            and baseline_arena.white_wins >= config.run.baseline_min_color_wins
        )
        if promoted:
            save_checkpoint(
                checkpoint_dir / f"best-generation-{generation:04d}.pt",
                trainer,
                generation=generation,
                experiment_config=config.as_dict(),
            )
            save_checkpoint(
                best_path,
                trainer,
                generation=generation,
                experiment_config=config.as_dict(),
            )
        else:
            restore_trainer(best_path, trainer)

        metrics = {
            "generation": generation,
            "training_device": str(training_device),
            "inference_device": str(inference_device),
            "elapsed_seconds": monotonic() - iteration_started,
            "selfplay_games": len(game_summaries),
            "selfplay_samples": len(generation_samples_tuple),
            "mean_game_seconds": float(
                np.mean([item["seconds"] for item in game_summaries])
            ),
            "training": asdict(train_metrics),
            "arena": asdict(arena),
            "arena_score": arena.score_rate,
            "arena_black_score": arena.black_score_rate,
            "arena_white_score": arena.white_score_rate,
            "baseline_arena": asdict(baseline_arena),
            "baseline_score": baseline_arena.score_rate,
            "baseline_black_score": baseline_arena.black_score_rate,
            "baseline_white_score": baseline_arena.white_score_rate,
            "promoted": promoted,
        }
        with metrics_path.open("a", encoding="utf-8") as metrics_file:
            metrics_file.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        print(json.dumps(metrics, ensure_ascii=False), flush=True)

    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    run_experiment(load_experiment_config(arguments.config))


if __name__ == "__main__":
    main()
