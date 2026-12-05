from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.comet.training.trainer import CometTrainer
from src.data import (
    ContinualLearningDataset,
    create_continual_loaders,
)


def _deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _set_global_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(override_path: Optional[str]) -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parent
    base_cfg_path = project_root / "configs" / "base_config.yaml"

    if not base_cfg_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_cfg_path}")

    with base_cfg_path.open("r") as f:
        base_cfg = yaml.safe_load(f) or {}

    if override_path:
        override_file = Path(override_path)
        if not override_file.exists():
            raise FileNotFoundError(f"Override config not found: {override_file}")
        with override_file.open("r") as f:
            override_cfg = yaml.safe_load(f) or {}
        _deep_update(base_cfg, override_cfg)

    return base_cfg


def _make_collate_fn(class_names: List[str]):
    def collate_fn(batch: List[Tuple[torch.Tensor, int]]):
        images, labels = zip(*batch)
        images_tensor = torch.stack(images, dim=0)
        labels_tensor = torch.as_tensor(labels, dtype=torch.long)
        texts = list(class_names)
        return images_tensor, labels_tensor, texts

    return collate_fn


def _parse_task_checkpoint_id(path: Path) -> Optional[int]:
    m = re.match(r"task_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else None


def _select_checkpoint_from_experiment_dir(experiment_dir: Path) -> Path:
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Experiment dir not found: {experiment_dir}")
    if not experiment_dir.is_dir():
        raise ValueError(f"Experiment dir is not a directory: {experiment_dir}")

    task_ckpts = list(experiment_dir.glob("task_*.pt"))
    parsed: List[Tuple[int, Path]] = []
    for p in task_ckpts:
        tid = _parse_task_checkpoint_id(p)
        if tid is not None:
            parsed.append((tid, p))
    if parsed:
        parsed.sort(key=lambda x: x[0])
        return parsed[-1][1]

    any_ckpts = list(experiment_dir.glob("*.pt"))
    if not any_ckpts:
        raise FileNotFoundError(f"No checkpoints found in {experiment_dir} (expected task_*.pt or *.pt).")
    any_ckpts.sort(key=lambda p: p.stat().st_mtime)
    return any_ckpts[-1]


def _torch_load_any(path: Path, *, map_location: Any) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _disable_all_diagnostics(config: Dict[str, Any]) -> None:
    moe_cfg = config.setdefault("moe", {})
    if not isinstance(moe_cfg, dict):
        return
    gating_cfg = moe_cfg.setdefault("gating", {})
    if not isinstance(gating_cfg, dict):
        return

    gating_cfg["diagnostics"] = False

    diag_cfg = gating_cfg.get("diagnostics_config", {})
    if not isinstance(diag_cfg, dict):
        diag_cfg = {}
        gating_cfg["diagnostics_config"] = diag_cfg
    diag_cfg["force_log_first_n_calls"] = 0
    diag_cfg["log_in_train"] = False
    diag_cfg["log_alignment"] = False
    diag_cfg["log_batch_router"] = False
    diag_cfg["log_root_cause"] = False
    diag_cfg["save_to_file"] = False

    batch_router_cfg = gating_cfg.get("batch_router", {})
    if isinstance(batch_router_cfg, dict):
        batch_router_cfg["log"] = False
    uncertainty_cfg = gating_cfg.get("uncertainty_topk", {})
    if isinstance(uncertainty_cfg, dict):
        uncertainty_cfg["log"] = False


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run COMET continual learning. Optionally pass a single YAML path "
            "to override configs/base_config.yaml (argument > base_config.yaml)."
        )
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help=(
            "Optional path to a YAML config file. If provided, it overrides "
            "configs/base_config.yaml."
        ),
    )
    parser.add_argument(
        "--disable_expert_specialization_eval",
        action="store_true",
        help=(
            "Skip expert specialization evaluation (per-expert accuracy on all tasks). "
            "This can significantly speed up post-task evaluation."
        ),
    )
    parser.add_argument(
        "--disable_diagnostics",
        action="store_true",
        help=(
            "Disable diagnostic logging (routing/OOD debug prints and routing_diagnostics.jsonl). "
            "This forces moe.gating.diagnostics=false and disables diagnostics_config file logging."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a saved COMET checkpoint (.pt). If provided, training will resume from it.",
    )
    parser.add_argument(
        "--few_shot",
        type=int,
        default=None,
        help=(
            "Few-shot training: number of samples per class to keep for the TRAIN split only. "
            "Use -1 for full-shot (no subsampling). If omitted, uses config.dataset.few_shot."
        ),
    )
    parser.add_argument(
        "--few_shot_seed",
        type=int,
        default=None,
        help=(
            "Seed for deterministic few-shot sampling (TRAIN split only). "
            "If omitted, uses config.dataset.few_shot_seed."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed for training RNGs, including Python, NumPy, Torch, CUDA, "
            "and full-shot DataLoader shuffling."
        ),
    )
    parser.add_argument(
        "--experiment_dir",
        type=str,
        default=None,
        help=(
            "Experiment directory to resume from. You may pass either an absolute/relative path, "
            "or a directory NAME (e.g. 'expA') which will be resolved to <repo>/experiments/<NAME>. "
            "If the directory exists and contains task_*.pt checkpoints, training will resume from "
            "the latest checkpoint. If you pass a NAME and the directory does not exist (or contains "
            "no checkpoints), a NEW run will be started and saved under <repo>/experiments/<NAME>."
        ),
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help=(
            "Experiment directory NAME under <repo>/experiments/ (legacy alias for passing a NAME). "
            "Behavior matches --experiment_dir when given a NAME."
        ),
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    ckpt_path: Optional[Path] = None
    resume_dir: Optional[Path] = None
    checkpoint: Optional[Dict[str, Any]] = None
    new_experiment_name: Optional[str] = None

    candidate_dir: Optional[Path] = None
    candidate_name: Optional[str] = None
    if args.experiment_dir:
        p = Path(str(args.experiment_dir)).expanduser()
        if not p.is_absolute() and len(p.parts) == 1:
            candidate_name = str(p)
            candidate_dir = (project_root / "experiments" / p).resolve()
        else:
            candidate_dir = p.resolve()
            candidate_name = None
    elif args.experiment_name:
        candidate_name = str(args.experiment_name)
        candidate_dir = (project_root / "experiments" / candidate_name).resolve()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).expanduser().resolve()
        resume_dir = ckpt_path.parent
    elif candidate_dir is not None:
        if candidate_dir.exists():
            try:
                ckpt_path = _select_checkpoint_from_experiment_dir(candidate_dir)
                resume_dir = candidate_dir
            except FileNotFoundError:
                if candidate_name is not None:
                    new_experiment_name = candidate_name
                    ckpt_path = None
                    resume_dir = None
                else:
                    raise
        else:
            if candidate_name is not None:
                new_experiment_name = candidate_name
            else:
                raise FileNotFoundError(f"Experiment dir not found: {candidate_dir}")

    if ckpt_path is not None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        checkpoint = _torch_load_any(ckpt_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "config" not in checkpoint:
            raise ValueError(f"Invalid checkpoint format: missing 'config' in {ckpt_path}")
        config = dict(checkpoint["config"])
        if args.config:
            override_file = Path(args.config)
            if not override_file.exists():
                raise FileNotFoundError(f"Override config not found: {override_file}")
            with override_file.open("r") as f:
                override_cfg = yaml.safe_load(f) or {}
            _deep_update(config, override_cfg)
    else:
        config = load_config(args.config)

    if getattr(args, "few_shot", None) is not None:
        config.setdefault("dataset", {})["few_shot"] = int(args.few_shot)
    if getattr(args, "few_shot_seed", None) is not None:
        config.setdefault("dataset", {})["few_shot_seed"] = int(args.few_shot_seed)
    if getattr(args, "seed", None) is not None:
        config.setdefault("training", {})["seed"] = int(args.seed)

    if bool(getattr(args, "disable_diagnostics", False)):
        _disable_all_diagnostics(config)

    training_seed = config.get("training", {}).get("seed")
    if training_seed is not None:
        _set_global_seed(int(training_seed))

    compute_expert_specialization = not bool(getattr(args, "disable_expert_specialization_eval", False))
    config.setdefault("evaluation", {})["compute_expert_specialization"] = bool(compute_expert_specialization)

    log_level_str = config.get("logging", {}).get("level", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)
    logging.basicConfig(level=log_level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger = logging.getLogger("main")

    dataset_root_cfg = config["dataset"]["root_dir"]
    dataset_root_path = Path(dataset_root_cfg)
    if not dataset_root_path.is_absolute():
        project_root = Path(__file__).resolve().parent
        dataset_root_path = project_root / dataset_root_cfg
    dataset_root = str(dataset_root_path)
    dataset_sequence = config["continual_learning"]["datasets"]
    image_size = int(config["dataset"]['image_size'])
    batch_size = int(config["training"]['batch_size'])
    eval_batch_size = int(config["evaluation"]['batch_size'])
    num_workers = int(config["hardware"]['num_workers'])
    pin_memory = bool(config["hardware"]['pin_memory'])
    dataset_sampling_cfg = (
        config.get("dataset", {}).get("sampling", {}) if isinstance(config.get("dataset", {}), dict) else {}
    )

    few_shot = int(config.get("dataset", {}).get("few_shot", -1))
    few_shot_seed = int(config.get("dataset", {}).get("few_shot_seed", 42))
    use_official_test_split = bool(
        config.get("dataset", {}).get("use_official_test_split", True)
    )

    continual_ds = ContinualLearningDataset(
        root_dir=dataset_root,
        dataset_sequence=dataset_sequence,
        sampling_policies=dataset_sampling_cfg,
    )

    start_task = 0
    if ckpt_path is not None and resume_dir is not None:
        trainer = CometTrainer(config=config, experiment_dir=resume_dir)
        trainer.load_checkpoint(ckpt_path)
        try:
            completed_ids = sorted(int(k) for k in trainer.task_to_expert_mapping.keys())
            start_task = (max(completed_ids) + 1) if completed_ids else 0
        except Exception:
            start_task = 0
    else:
        if new_experiment_name is not None:
            trainer = CometTrainer(config=config, experiment_name=str(new_experiment_name), run_suffix=None)
        else:
            run_suffix = time.strftime("%Y%m%d_%H%M%S")
            trainer = CometTrainer(config=config, run_suffix=run_suffix)

    task_val_data: Dict[int, Tuple[DataLoader, List[str], str]] = {}
    task_train_data: Dict[int, Tuple[torch.utils.data.Dataset, List[str], str]] = {}
    for task_id, dataset_name in enumerate(dataset_sequence):
        train_loader, val_loader, class_names = create_continual_loaders(
            continual_dataset=continual_ds,
            task_id=task_id,
            batch_size=batch_size,
            val_split=0.2,
            num_workers=num_workers,
            pin_memory=pin_memory,
            transform_type="clip",
            image_size=image_size,
            use_official_test_split=use_official_test_split,
            few_shot=few_shot,
            few_shot_seed=few_shot_seed,
        )
        collate_fn = _make_collate_fn(class_names)
        val_loader = DataLoader(
            val_loader.dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            collate_fn=collate_fn,
        )
        task_val_data[task_id] = (val_loader, class_names, str(dataset_name))
        task_train_data[task_id] = (train_loader.dataset, class_names, str(dataset_name))

    logger.info("Starting continual learning over %d tasks", len(dataset_sequence))
    for task_id, dataset_name in enumerate(dataset_sequence):
        if task_id < start_task:
            logger.info("⏭️ Skipping task %d (already completed in checkpoint)", task_id)
            continue
        if task_id > 0:
            try:
                matrix_str = trainer.evaluator.format_task_performance_matrix_parens(
                    task_names=list(dataset_sequence),
                    as_percentage=True,
                    precision=2,
                    missing="",
                )
                if matrix_str:
                    print(matrix_str)
            except Exception as fmt_err:
                logger.warning("Failed to print performance matrix: %s", fmt_err)

        logger.info("\ud83c\udfaf Task %d: %s", task_id, dataset_name)

        train_dataset, class_names, _ = task_train_data[task_id]
        val_loader, class_names_val, _ = task_val_data[task_id]

        if class_names != class_names_val:
            logger.warning(
                "Class names for task %d differ between train and val datasets; "
                "using train class_names for collate_fn.",
                task_id,
            )

        collate_fn = _make_collate_fn(class_names)
        drop_last_train = len(train_dataset) >= batch_size
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last_train,
            collate_fn=collate_fn,
        )

        results = trainer.train_on_task(
            task_id=task_id,
            train_loader=train_loader,
            val_loader=val_loader,
            class_names=class_names,
            dataset_name=str(dataset_name),
            all_task_val_data=task_val_data,
        )
        logger.info(
            "\u2705 Completed task %d: expert=%s, accuracy=%.2f%%",
            task_id,
            results.get("expert_id", "n/a"),
            100.0 * results.get("evaluation_results", {}).get("moe_accuracy", 0.0),
        )

        eval_start = time.time()
        cl_results = trainer.evaluate_continual_learning(
            task_data_loaders=task_val_data,
            future_task_data=task_val_data,
            compute_expert_specialization=compute_expert_specialization,
        )
        eval_duration_s = time.time() - eval_start

        try:
            routing_diag_on = bool(config.get("moe", {}).get("gating", {}).get("diagnostics", False))
        except Exception:
            routing_diag_on = False

        if routing_diag_on and bool(compute_expert_specialization):
            try:
                out_path = Path(trainer.save_dir) / f"expert_specialization_after_task_{task_id}.json"
                row_raw = trainer.evaluator.task_performance_matrix.get(int(task_id), {}) or {}
                row = {}
                for k, v in row_raw.items():
                    try:
                        row[int(k)] = float(v)
                    except Exception:
                        continue

                snapshot = {
                    "after_task_id": int(task_id),
                    "after_dataset_name": str(dataset_name),
                    "expert_specialization": (cl_results or {}).get("expert_specialization", {}) or {},
                    "expert_to_tasks_mapping": (cl_results or {}).get("expert_to_tasks_mapping", {}) or {},
                    "task_performance_matrix_row": row,
                }
                with out_path.open("w") as f:
                    json.dump(snapshot, f, indent=2)
            except Exception as spec_save_err:
                logger.warning(
                    "Failed to save expert specialization snapshot after task %d: %s",
                    task_id,
                    spec_save_err,
                )

        print(
            f"Final Avg Accuracy: "
            f"{100.0 * cl_results.get('continual_learning_metrics', {}).get('average_accuracy', 0.0):.2f}% "
            f"| Active Experts: {cl_results.get('num_active_experts', 0)}"
        )
        row = trainer.evaluator.task_performance_matrix.get(task_id, {})
        print(
            f"Task period finished: task={task_id + 1}/{len(dataset_sequence)} ({dataset_name}) "
            f"| post-task eval={eval_duration_s:.1f}s | matrix_row_filled={len(row)}/{len(dataset_sequence)}"
        )

        trainer.save_checkpoint(checkpoint_name=f"task_{task_id}.pt")

    eval_json = Path(trainer.save_dir) / "evaluation_results.json"
    dedicated_expert_summary: Optional[Dict[str, Any]] = None
    try:
        diagnostics_on = bool(config.get("moe", {}).get("gating", {}).get("diagnostics", False))
    except Exception:
        diagnostics_on = False

    if diagnostics_on and bool(compute_expert_specialization):
        try:
            task_to_expert: Dict[int, str] = {}
            for expert_id, task_ids in trainer.expert_to_tasks_mapping.items():
                for tid in task_ids:
                    task_to_expert[int(tid)] = str(expert_id)

            expert_specs = {}
            try:
                expert_specs = (cl_results or {}).get("expert_specialization", {}) or {}
            except Exception:
                expert_specs = {}

            last_eval = int(max(trainer.evaluator.task_performance_matrix.keys()))
            last_row = trainer.evaluator.task_performance_matrix.get(last_eval, {}) or {}

            per_task: List[Dict[str, Any]] = []
            gaps_pp: List[float] = []

            for task_id, dataset_name in enumerate(dataset_sequence):
                dedicated_expert_id = task_to_expert.get(int(task_id), None)

                dedicated_acc: Optional[float] = None
                if dedicated_expert_id is not None and dedicated_expert_id in expert_specs:
                    spec = expert_specs[dedicated_expert_id] or {}
                    tp = spec.get("task_performance", {}) or {}
                    entry = tp.get(int(task_id), tp.get(str(task_id), None))
                    if isinstance(entry, dict):
                        try:
                            dedicated_acc = float(entry.get("accuracy", None))
                        except Exception:
                            dedicated_acc = None

                moe_final: Optional[float] = None
                try:
                    v = last_row.get(int(task_id), None)
                    moe_final = float(v) if v is not None else None
                except Exception:
                    moe_final = None

                routing_gap_pp: Optional[float] = None
                if dedicated_acc is not None and moe_final is not None:
                    routing_gap_pp = 100.0 * (dedicated_acc - moe_final)
                    gaps_pp.append(float(routing_gap_pp))

                per_task.append(
                    {
                        "task_id": int(task_id),
                        "dataset_name": str(dataset_name),
                        "dedicated_expert_id": dedicated_expert_id,
                        "dedicated_expert_accuracy": dedicated_acc,
                        "moe_final_accuracy": moe_final,
                        "routing_gap_pp": routing_gap_pp,
                    }
                )

            dedicated_expert_summary = {
                "last_eval_after_task": last_eval,
                "enabled_when": {
                    "moe_gating_diagnostics": diagnostics_on,
                    "compute_expert_specialization": bool(compute_expert_specialization),
                },
                "avg_routing_gap_pp": (sum(gaps_pp) / len(gaps_pp)) if gaps_pp else None,
                "per_task": per_task,
            }
        except Exception as dedicated_err:
            logger.warning("Failed to compute dedicated expert summary: %s", dedicated_err)

    trainer.evaluator.save_evaluation_results(
        save_path=eval_json,
        dedicated_expert_summary=dedicated_expert_summary,
    )

    try:
        # MTIL/ZSCL convention: Transfer/Avg/Last are MACRO (per-dataset mean, then mean
        # across datasets). Avg/Last come from the full matrix (it carries the seen-task
        # cells the fixed matrix lacks); Transfer is sourced from the own-class (fixed)
        # matrix below so it matches ZSCL's per-dataset zero-shot evaluation.
        summary = trainer.evaluator.compute_matrix_three_number_summary(
            task_names=list(dataset_sequence), macro=True
        )
        per_task = summary.get("per_task", [])
        avgs = summary.get("averages", {})

        logger.info("📊 End-of-run matrix summary (transfer / avg / final) per dataset:")
        for row in per_task:
            ds = str(row.get("dataset_name", "n/a"))
            tid = int(row.get("task_id", -1))
            tr = row.get("transfer", None)
            avg = row.get("avg", None)
            fin = row.get("final", None)

            def _fmt(x: object) -> str:
                return f"{100.0 * float(x):.2f}%" if x is not None else "n/a"

            logger.info(
                "  - task=%d dataset=%s | transfer=%s avg=%s final=%s",
                tid,
                ds,
                _fmt(tr),
                _fmt(avg),
                _fmt(fin),
            )

        def _fmt_avg(x: object) -> str:
            return f"{100.0 * float(x):.2f}%" if x is not None else "n/a"

        # Headline Transfer = own-class (fixed) macro, to match the MTIL/ZSCL "Transfer"
        # metric (per-dataset zero-shot accuracy on future tasks, averaged over datasets).
        fixed_summary = trainer.evaluator.compute_matrix_three_number_summary(
            task_names=list(dataset_sequence),
            matrix=trainer.evaluator.task_performance_matrix_fixed,
            macro=True,
        )
        transfer_zscl = fixed_summary.get("averages", {}).get("transfer", None)

        logger.info(
            "📈 Averages (MTIL/ZSCL macro) | transfer=%s (own-class) avg=%s final=%s",
            _fmt_avg(transfer_zscl),
            _fmt_avg(avgs.get("avg", None)),
            _fmt_avg(avgs.get("final", None)),
        )
    except Exception as summary_err:
        logger.warning("Failed to compute/log end-of-run matrix summary: %s", summary_err)

    try:
        perf_png = Path(trainer.save_dir) / "performance_matrix.png"
        trainer.evaluator.visualize_performance_matrix(save_path=perf_png)
    except Exception as viz_err:
        logger.warning("Performance matrix visualization failed: %s", viz_err)

    try:
        logger.info("\n%s", trainer.evaluator.format_task_performance_matrix(task_names=list(dataset_sequence)))
    except Exception as fmt_err:
        logger.warning("Failed to format performance matrix for logging: %s", fmt_err)


if __name__ == "__main__":
    main()
