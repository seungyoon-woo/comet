"""
CometTrainer: unified trainer for COMET (COllaborative Mixture-of-Expert Transfer).

This trainer implements the COMET framework for task-agnostic continual learning in Vision-Language Models. It uses a Mixture-of-Experts architecture with
autoencoder-based routing and contextual bandit for expert growth management.

Key Features:
- MoE architecture with TinyCLIP experts
- Autoencoder-based routing mechanism
- Contextual Multi-Armed Bandit for expert allocation
- Single/Dual teacher knowledge distillation from frozen CLIP
- Data-free continual learning
"""

from __future__ import annotations

import os
import json
import logging
import random
import time
import uuid
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from collections import defaultdict
from copy import deepcopy
import gc

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from ..core.teacher import TeacherModel
from ..core.student import StudentModel
from ..core.knowledge_distillation import KnowledgeDistillationManager
from ..core.moe import (
    MixtureOfExpertsModel,
    AutoencoderGatingNetwork,
)
from ..core.contextual_bandit import ExpertMergingBandit
from .merge_consolidation import (
    average_state_dicts,
    candidate_group_is_full,
    cos_loss,
    MEAN_SCOPES,
    evaluate_routed_merge_drops,
    kl_soft,
    resolve_consolidation_init,
)
from ...data import VLMDataset, get_clip_transforms, create_reference_dataloaders, create_infinite_reference_dataloaders
from ..utils.task_handler import TaskHandler
from ..evaluation.evaluator import CometEvaluator

logger = logging.getLogger(__name__)


class CometTrainer:
    def __init__(
        self,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
        experiment_name: Optional[str] = None,
        run_suffix: Optional[str] = None,
        experiment_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._is_resumed_run: bool = False
        if experiment_dir is not None:
            self.save_dir = Path(experiment_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.experiment_name = self.save_dir.name
            self._is_resumed_run = True
        else:
            cfg_name = config['experiment']['name']
            self.experiment_name = experiment_name or cfg_name or f"comet_{int(time.time())}"

            dual_teachers = config['teacher']['use_dual_teachers']
            frozen_data = config['knowledge_distillation']['frozen_distillation']
            unfrozen_data = config['knowledge_distillation']['unfrozen_distillation']
            ogd_data = config['knowledge_distillation']['ogd_hook']
            self.experiment_name += f""

            if run_suffix is not None:
                suffix = str(run_suffix).strip()
                if suffix:
                    self.experiment_name += f"_{suffix}"

        self.save_dir = Path(config["experiment"]["save_dir"]) / self.experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.config.setdefault("experiment", {})["run_dir"] = str(self.save_dir.resolve())

        config_path = self.save_dir / "config.yaml"
        if self._is_resumed_run and config_path.exists():
            resume_cfg_path = self.save_dir / "config_resume.yaml"
            with open(resume_cfg_path, "w") as f:
                yaml.dump(config, f, indent=2)
        else:
            with open(config_path, "w") as f:
                yaml.dump(config, f, indent=2)

        mb_cfg = self.config.get("moe", {}).get("expert_allocation", {}).get("merge_bandit", {})
        log_cfg = mb_cfg.get("logging", {}) if isinstance(mb_cfg, dict) else {}
        self._merge_bandit_log_enabled: bool = bool(isinstance(log_cfg, dict) and log_cfg.get("enabled", False))
        self._merge_bandit_log_filename: str = str(log_cfg.get("filename", "merge_bandit_events.jsonl")) if isinstance(log_cfg, dict) else "merge_bandit_events.jsonl"
        self._merge_bandit_log_path: Path = self.save_dir / self._merge_bandit_log_filename
        self._merge_bandit_log_context_vectors: bool = bool(log_cfg.get("log_context_vectors", True)) if isinstance(log_cfg, dict) else True
        self._merge_bandit_log_candidates: bool = bool(log_cfg.get("log_candidates", True)) if isinstance(log_cfg, dict) else True
        self._merge_bandit_log_bandit_weights: bool = bool(log_cfg.get("log_bandit_weights", True)) if isinstance(log_cfg, dict) else True
        self._merge_bandit_log_nearswap_stats: bool = bool(log_cfg.get("log_nearswap_stats", True)) if isinstance(log_cfg, dict) else True
        self._merge_bandit_log_similarity_components: bool = bool(log_cfg.get("log_similarity_components", False)) if isinstance(log_cfg, dict) else False
        self._merge_bandit_log_config_snapshot: bool = bool(log_cfg.get("log_config_snapshot", False)) if isinstance(log_cfg, dict) else False
        self._merge_bandit_log_candidate_bandit_scores: bool = bool(log_cfg.get("log_candidate_bandit_scores", False)) if isinstance(log_cfg, dict) else False
        self._merge_bandit_candidate_bandit_scores_top_k: int = int(log_cfg.get("candidate_bandit_scores_top_k", 0)) if isinstance(log_cfg, dict) else 0
        self._merge_bandit_log_bandit_updates: bool = bool(log_cfg.get("log_bandit_updates", False)) if isinstance(log_cfg, dict) else False
        self._merge_bandit_log_bandit_score_terms: bool = bool(log_cfg.get("log_bandit_score_terms", False)) if isinstance(log_cfg, dict) else False

        self._merge_bandit_logged_config_snapshot: bool = False
        self._merge_bandit_current_decision_id: Optional[str] = None

        self._last_nearswap_stats: Optional[Dict[str, Any]] = None
        self._last_merge_diagnostics: Optional[Dict[str, Any]] = None

        # Online merge-then-consolidate (port of the 2026-10-04 post-hoc recipe). Transient per decision.
        self._consolidated_merge_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._consolidation_init_hints: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._routed_baseline_cache: Dict[Tuple[int, Optional[int]], float] = {}
        self._current_task_train_loader: Optional[DataLoader] = None
        self._last_consolidation_diagnostics: Optional[Dict[str, Any]] = None

        self.global_step = 0
        self.current_task_id = 0
        self.task_metadata: Dict[int, Dict[str, Any]] = {}
        self.task_to_expert_mapping: Dict[int, Union[str, int]] = {}
        self.expert_to_tasks_mapping: Dict[Union[str, int], List[int]] = defaultdict(list)
        self.expert_usage_count: Dict[Union[str, int], int] = defaultdict(int)
        self.expert_creation_counter = 0
        self.expert_initial_states: Dict[Union[str, int], Dict[str, torch.Tensor]] = {}

        self.task_performance: Dict[int, Dict[str, float]] = {}
        self.expert_performance: Dict[Union[str, int], Dict[str, float]] = {}

        self._task_val_data_for_safety: Optional[Dict[int, Tuple[DataLoader, List[str], str]]] = None

        self._setup_logging()
        self._initialize_models()
        self._initialize_moe_components()
        self._initialize_autoencoder_components()
        self._initialize_contextual_bandit()
        self._initialize_reference_dataloaders()

        try:
            self._maybe_log_merge_bandit_config_snapshot()
        except Exception:
            pass

        logger.info(f"🚀 CometTrainer initialized: {self.experiment_name} on {self.device}")

    def _setup_logging(self) -> None:
        if self.config["logging"]["tensorboard"]["enabled"]:
            log_dir = Path(self.config["experiment"]["log_dir"]) / self.experiment_name
            self.tb_writer = SummaryWriter(log_dir=str(log_dir))
        else:
            self.tb_writer = None

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to append jsonl log to {path}: {e}")

    def _log_merge_bandit_event(self, event: Dict[str, Any]) -> None:
        if not self._merge_bandit_log_enabled:
            return
        payload: Dict[str, Any] = dict(event)
        payload.setdefault("ts", float(time.time()))
        payload.setdefault("experiment_name", str(self.experiment_name))
        if payload.get("decision_id", None) is None and getattr(self, "_merge_bandit_current_decision_id", None):
            payload["decision_id"] = str(self._merge_bandit_current_decision_id)
        self._append_jsonl(self._merge_bandit_log_path, payload)

    def _maybe_log_merge_bandit_config_snapshot(self) -> None:
        if not self._merge_bandit_log_enabled:
            return
        if not self._merge_bandit_log_config_snapshot:
            return
        if self._merge_bandit_logged_config_snapshot:
            return

        mb = self.config.get("moe", {}).get("expert_allocation", {}).get("merge_bandit", {})
        cb = self.config.get("moe", {}).get("expert_allocation", {}).get("contextual_bandit", {})
        mb_dict = dict(mb) if isinstance(mb, dict) else {}
        cb_dict = dict(cb) if isinstance(cb, dict) else {}

        cfg_payload = {"merge_bandit": mb_dict, "contextual_bandit": cb_dict}
        try:
            raw = json.dumps(cfg_payload, sort_keys=True, default=str).encode("utf-8")
            cfg_hash = hashlib.sha1(raw).hexdigest()[:12]
        except Exception:
            cfg_hash = None

        bandit_state = None
        try:
            bandit_state = self.expert_bandit.get_state()
        except Exception:
            bandit_state = None

        self._log_merge_bandit_event(
            {
                "event": "config_snapshot",
                "config_hash": cfg_hash,
                "merge_bandit": mb_dict,
                "contextual_bandit": cb_dict,
                "bandit_state_init": bandit_state,
            }
        )
        self._merge_bandit_logged_config_snapshot = True

    def _initialize_models(self) -> None:
        self.teacher_model = TeacherModel(config=self.config, model_name=self.config["teacher"]["model_name"], device=self.device)
        if self.config["teacher"]["use_dual_teachers"]:
            self.unfrozen_teacher_model = TeacherModel(config=self.config, model_name=self.config["teacher"]["model_name"], device=self.device, freeze_parameters=False)
        else:
            self.unfrozen_teacher_model = None

        kd_config = self.config["knowledge_distillation"]
        self.kd_enabled = kd_config["enabled"]

        if self.kd_enabled:
            self.kd_manager = KnowledgeDistillationManager(config=self.config, device=self.device)
            logger.info(f"📚 Frozen Teacher KD enabled with temperature={kd_config['temperature']}")

            if kd_config['orthogonal_projection']['use_precomputed']:
                logger.info("📊 Pre-computed PCA enabled - will load dataset-specific files during training")

            if self.config["teacher"]["use_dual_teachers"]:
                unfrozen_kd_config = self._create_unfrozen_teacher_kd_config()
                self.unfrozen_kd_manager = KnowledgeDistillationManager(config=unfrozen_kd_config, device=self.device)
                logger.info(f"📚 Unfrozen Teacher KD enabled with custom configuration")
                self._log_dual_teacher_kd_differences()
            else:
                self.unfrozen_kd_manager = None
        else:
            self.kd_manager = None
            self.unfrozen_kd_manager = None
            logger.info("📚 Knowledge Distillation disabled")

        logger.info(
            f"🎓 Teacher Model: {self.teacher_model.model_name} "
            f"({self.teacher_model.num_parameters:,} params)"
        )

    def _initialize_moe_components(self) -> None:
        moe_config = self.config["moe"]
        gating_config = moe_config["gating"]

        gating_cfg = {
            "type": gating_config["type"],
            "temperature": gating_config["temperature"],
            "sharpness_gamma": gating_config['sharpness_gamma'],
            "reconstruction_threshold": gating_config['reconstruction_threshold'],
            "confidence_threshold": gating_config['confidence_threshold'],
        }

        if gating_cfg["type"] == "autoencoder":
            moe_config["use_autoencoder_gating"] = True
            logger.info("🔧 Autoencoder gating enabled")

        task_handler = None
        if self.config["task_handler"]["enabled"]:
            task_handler = TaskHandler(config=self.config)
            logger.info("📋 Task handler initialized")

        self.moe_model = MixtureOfExpertsModel(
            config=self.config,
            base_clip_model=self.teacher_model,
            device=self.device,
            task_handler=task_handler,
            use_sparse_training=moe_config["use_sparse_training"],
            use_sparse_inference=moe_config["use_sparse_inference"],
            top_k_training=moe_config["top_k_training"],
            top_k_inference=moe_config["top_k_inference"],
            entropy_regularization_weight=moe_config["entropy_regularization_weight"],
            load_balancing_weight=moe_config["load_balancing_weight"],
        )

        logger.info(
            f"🎯 MoE initialized: ensemble={moe_config['ensemble_method']}, "
            f"sparse_training={moe_config['use_sparse_training']}, "
            f"top_k={moe_config['top_k_inference']}"
        )

        if hasattr(self, 'tb_writer'):
            self.moe_model.tb_writer = self.tb_writer
            self.moe_model.dense_sparse_manager.tb_writer = self.tb_writer

        self.evaluator = CometEvaluator(
            moe_model=self.moe_model,
            config=self.config,
            device=self.device,
            experiment_name=self.experiment_name,
        )

    def _initialize_autoencoder_components(self) -> None:
        self.autoencoders: Dict[Union[str, int], AutoencoderGatingNetwork] = {}

        autoencoder_config = self.config["moe"]["gating"]["autoencoder"]
        self.use_autoencoder_gating = autoencoder_config["enabled"]
        self.use_feature_based = autoencoder_config["use_feature_based"]
        self.use_disjoint_training = autoencoder_config["use_disjoint_training"]
        self.autoencoder_iterations = autoencoder_config["autoencoder_iterations"]
        self.autoencoder_lr = autoencoder_config["learning_rate"]

    def _initialize_contextual_bandit(self) -> None:
        bandit_config = self.config["moe"]["expert_allocation"]["contextual_bandit"]

        reward_weights = {
            "accuracy": bandit_config["accuracy"],
            "forgetting": bandit_config["forgetting"],
            "expert_similarity": bandit_config["expert_similarity"],
            "complexity_penalty": bandit_config["complexity_penalty"],
            "task_count_penalty": bandit_config.get("task_count_penalty", 0.0),
        }

        exploration_bonus = float(bandit_config['exploration_bonus'])
        merge_threshold = float(bandit_config['merge_threshold'])

        self.expert_bandit = ExpertMergingBandit(
            reward_weights=reward_weights,
            exploration_bonus=exploration_bonus,
            merge_threshold=merge_threshold,
            freeze_updates=bool(bandit_config.get("freeze_updates", False)),
        )

        merge_config = self.config["moe"]["expert_allocation"]['merge_bandit']
        self.merge_similarity_threshold = merge_config["similarity_threshold"]
        self.merge_requires_bandit = merge_config["merge_requires_bandit"]
        self.merge_mode = str(merge_config.get("mode", "bandit")).strip().lower()

        self.merge_strategy = merge_config["merge_strategy"]
        self.merge_weight_alpha = merge_config["merge_weight_alpha"]

        pre_gate_cfg = merge_config.get("pre_gate", {}) if isinstance(merge_config, dict) else {}
        self.merge_pre_gate_top_k = int(pre_gate_cfg.get("top_k", 0)) if isinstance(pre_gate_cfg, dict) else 0

        sim_cfg = merge_config.get("similarity", {}) if isinstance(merge_config, dict) else {}
        weights_cfg = sim_cfg.get("weights", {}) if isinstance(sim_cfg, dict) else {}
        self.merge_similarity_max_batches = int(sim_cfg.get("max_batches", 2)) if isinstance(sim_cfg, dict) else 2
        self.merge_similarity_use_gating_corr = bool(sim_cfg.get("use_gating_corr", True)) if isinstance(sim_cfg, dict) else True
        self.merge_similarity_gating_corr_warmup_tasks = int(sim_cfg.get("gating_corr_warmup_tasks", 0)) if isinstance(sim_cfg, dict) else 0
        self.merge_similarity_weights = {
            "cross_perf": float(weights_cfg.get("cross_perf", 1.0)) if isinstance(weights_cfg, dict) else 1.0,
            "centroid_sim": float(weights_cfg.get("centroid_sim", 1.0)) if isinstance(weights_cfg, dict) else 1.0,
            "gating_corr": float(weights_cfg.get("gating_corr", 1.0)) if isinstance(weights_cfg, dict) else 1.0,
        }

        logger.info(f"🎯 Bandit merge parameters: threshold={merge_threshold:.3f}, exploration_bonus={exploration_bonus:.3f}")

        logger.info(
            f"🎰 Contextual bandit initialized with weights: "
            f"accuracy={bandit_config['accuracy']}, "
            f"forgetting={bandit_config['forgetting']}, "
            f"similarity={bandit_config['expert_similarity']}, "
            f"complexity={bandit_config['complexity_penalty']}"
        )
        logger.info(
            f"🔀 Expert merge strategy: {self.merge_strategy}"
            + (" (using merge_count-based weighting)" if self.merge_strategy == "weight_averaging" else "")
        )

    def _create_unfrozen_teacher_kd_config(self) -> Dict[str, Any]:
        unfrozen_config = deepcopy(self.config)
        kd_unfrozen = unfrozen_config['knowledge_distillation']

        kd_unfrozen['use_base_distillation'] = False
        kd_unfrozen['use_relational_distillation'] = False
        kd_unfrozen['affinity_distillation']['image']['enabled'] = self.config["knowledge_distillation"]["affinity_distillation"]["image"]["enabled"]
        kd_unfrozen['affinity_distillation']['text']['enabled'] = self.config["knowledge_distillation"]["affinity_distillation"]["text"]["enabled"]
        kd_unfrozen['affinity_distillation']['cross_modal']['enabled'] = self.config["knowledge_distillation"]["affinity_distillation"]["cross_modal"]["enabled"]
        kd_unfrozen['use_vision_attention_transfer'] = False
        kd_unfrozen['use_text_attention_transfer'] = False
        kd_unfrozen['use_feature_distillation'] = False
        kd_unfrozen['use_regularization_distillation'] = False
        kd_unfrozen['orthogonal_projection']['image']['enabled'] = self.config["knowledge_distillation"]["orthogonal_projection"]["image"]["enabled"]
        kd_unfrozen['orthogonal_projection']['text']['enabled'] = self.config["knowledge_distillation"]["orthogonal_projection"]["text"]["enabled"]
        kd_unfrozen['orthogonal_projection']['cross_modal']['enabled'] = self.config["knowledge_distillation"]["orthogonal_projection"]["cross_modal"]["enabled"]

        return unfrozen_config

    def _log_dual_teacher_kd_differences(self) -> None:
        if not self.unfrozen_kd_manager:
            return

        frozen_config = self.kd_manager.config["knowledge_distillation"]
        unfrozen_config = self.unfrozen_kd_manager.config["knowledge_distillation"]

        logger.info("🎭 Dual Teacher KD Configuration Comparison:")

        compare_keys = [
            "use_base_distillation",
            "use_relational_distillation",
            "use_vision_attention_transfer",
            "use_text_attention_transfer",
            "use_feature_distillation",
            "use_regularization_distillation",
        ]

        differences = []
        for key in compare_keys:
            frozen_val = frozen_config.get(key, False)
            unfrozen_val = unfrozen_config.get(key, False)
            if frozen_val != unfrozen_val:
                differences.append(f"   {key}: Frozen={frozen_val}, Unfrozen={unfrozen_val}")

        if differences:
            logger.info("   Differences found:")
            for diff in differences:
                logger.info(diff)
        else:
            logger.info("   No differences - using same configuration for both teachers")

    def _initialize_reference_dataloaders(self) -> None:
        self.reference_image_loader = None
        self.reference_text_loader = None

        kd_config = self.config['knowledge_distillation']
        use_reference = kd_config['use_reference_distillation']

        if use_reference and self.kd_enabled:
            try:
                ref_config = kd_config['reference']
                image_data_dir = ref_config['image_data_dir']
                text_csv_path = ref_config['text_csv_path']
                text_column = ref_config['text_column']
                batch_size = self.config['training']['batch_size']

                image_transforms = get_clip_transforms()['val']

                max_classes = ref_config['max_classes']
                imagenet_mode = ref_config['imagenet_mode']

                self.reference_image_loader, self.reference_text_loader = create_infinite_reference_dataloaders(
                    image_data_dir=image_data_dir,
                    text_csv_path=text_csv_path,
                    batch_size=batch_size,
                    image_transforms=image_transforms,
                    max_images=ref_config['max_images'],
                    max_texts=ref_config['max_texts'],
                    text_column=text_column,
                    max_classes=max_classes,
                    imagenet_mode=imagenet_mode,
                )

                logger.info(f"🔄 Reference dataloaders initialized:")
                logger.info(f"   - Images: {image_data_dir}")
                logger.info(f"   - Texts: {text_csv_path}")
                logger.info(f"   - Batch size: {batch_size}")
                if max_classes is not None:
                    logger.info(f"   - Max classes: {max_classes}")
                if imagenet_mode:
                    logger.info(f"   - ImageNet mode: enabled")

            except Exception as e:
                logger.warning(f"⚠️ Failed to initialize reference dataloaders: {e}")
                logger.warning("   Reference distillation will be disabled")
                self.reference_image_loader = None
                self.reference_text_loader = None
        else:
            logger.info("📋 Reference distillation disabled")

    def _format_dataset_prompts(self, dataset_name: str, class_names: List[str]) -> List[str]:
        th = getattr(getattr(self, "moe_model", None), "task_handler", None)
        if th is not None and hasattr(th, "format_dataset_prompts"):
            try:
                return list(th.format_dataset_prompts(str(dataset_name), list(class_names)))
            except Exception:
                pass

        task_cfg = self.config.get("task_handler", {}) if isinstance(self.config, dict) else {}
        default_tmpl = str(task_cfg.get("prompt_template", "a photo of a {}.")) if isinstance(task_cfg, dict) else "a photo of a {}."
        templates = task_cfg.get("dataset_templates", {}) if isinstance(task_cfg, dict) else {}

        tmpl = default_tmpl
        ds = str(dataset_name)
        try:
            if isinstance(templates, dict):
                if ds in templates:
                    tmpl = str(templates[ds])
                else:
                    for k, v in templates.items():
                        if str(k).lower() == ds.lower():
                            tmpl = str(v)
                            break
        except Exception:
            tmpl = default_tmpl

        prompts: List[str] = []
        for cname in (class_names or []):
            clean = str(cname).replace("_", " ").strip()
            try:
                prompts.append(str(tmpl).format(clean))
            except Exception:
                prompts.append(f"{tmpl} {clean}".strip())
        return prompts

    def _load_dataset_specific_pca(self, dataset_name: str) -> None:
        kd_config = self.config["knowledge_distillation"]

        ds = dataset_name.lower()

        if kd_config['orthogonal_projection']['image']['enabled']:
            img_pca_file = kd_config['precomputed_image_pca_file'].format(ds)
            if os.path.exists(img_pca_file):
                self.kd_manager.load_precomputed_pca_modality(img_pca_file, modality="image")
                logger.info(f"📊 Loaded image PCA from: {img_pca_file}")
            else:
                logger.warning(f"⚠️ Image PCA file not found: {img_pca_file}")

        if kd_config['orthogonal_projection']['text']['enabled']:
            txt_pca_file = kd_config['precomputed_text_pca_file'].format(ds)
            if os.path.exists(txt_pca_file):
                self.kd_manager.load_precomputed_pca_modality(txt_pca_file, modality="text")
                logger.info(f"📊 Loaded text PCA from: {txt_pca_file}")
            else:
                logger.warning(f"⚠️ Text PCA file not found: {txt_pca_file}")

        if not kd_config['orthogonal_projection']['image']['enabled'] and not kd_config['orthogonal_projection']['text']['enabled']:
            pca_file = kd_config['precomputed_pca_file'].format(ds)
            if os.path.exists(pca_file):
                self.kd_manager.load_precomputed_pca(pca_file)
                logger.info(f"📊 Loaded combined image+text PCA from: {pca_file}")
            else:
                logger.debug(f"No precomputed PCA file at {pca_file} (only used by orthogonal projection)")

        cross_modal_enabled = bool(kd_config['orthogonal_projection']['cross_modal']['enabled'])
        cross_modal_pca_file = kd_config['precomputed_cross_modal_pca_file'].format(ds)

        if cross_modal_enabled:
            if os.path.exists(cross_modal_pca_file):
                self.kd_manager.load_precomputed_cross_modal_pca(cross_modal_pca_file)
                logger.info(f"📊 Loaded cross-modal PCA from: {cross_modal_pca_file}")
            else:
                logger.warning(f"⚠️ Cross-modal PCA file not found: {cross_modal_pca_file}")

    def _select_warmstart_source(
        self,
        train_loader: DataLoader,
        class_names: List[str],
    ) -> Optional[str]:
        """Pick the best-suited existing expert to warm-start a new expert from.

        Config-gated by moe.expert_allocation.warm_start.{enabled, mode}. Returns an
        expert_id to copy encoder weights from, or None (fresh init) when disabled, on
        the first task, or on any failure. mode='similar' (default) picks the existing
        expert most confident on the new task's data; mode='previous' picks the most
        recently created expert (cumulative-adaptation chain).
        """
        ws_cfg = (
            self.config.get("moe", {})
            .get("expert_allocation", {})
            .get("warm_start", {})
        )
        if not ws_cfg.get("enabled", False):
            return None

        experts = self.moe_model.expert_manager.experts
        if not experts:
            return None  # first task: nothing to warm-start from

        def _by_recency(eids):
            def _idx(e):
                try:
                    return int(str(e).split("_")[-1])
                except ValueError:
                    return -1
            return sorted(eids, key=_idx)

        mode = ws_cfg.get("mode", "similar")
        if mode == "previous":
            src = _by_recency(experts.keys())[-1]
            logger.info(f"🔥 Warm-start source (previous): {src}")
            return src

        # mode == "similar": most confident existing expert on the new task's data
        try:
            import torch
            max_batches = int(ws_cfg.get("select_batches", 3))
            scores: Dict[str, float] = {}
            with torch.no_grad():
                for eid, expert in experts.items():
                    # previous experts may be CPU-offloaded; place on-device for scoring then restore
                    try:
                        orig_dev = next(expert.parameters()).device
                    except StopIteration:
                        orig_dev = self.device
                    expert.to(self.device)
                    expert.eval()
                    conf_sum, n = 0.0, 0
                    try:
                        for bi, batch in enumerate(train_loader):
                            if bi >= max_batches:
                                break
                            images = batch[0].to(self.device)
                            out = expert(images, class_names=class_names)
                            logits = out.get("logits_per_image", out.get("logits")) if isinstance(out, dict) else out
                            if logits is None:
                                continue
                            conf_sum += logits.softmax(dim=-1).max(dim=-1).values.sum().item()
                            n += images.size(0)
                    finally:
                        expert.to(orig_dev)  # restore offload placement
                    scores[eid] = (conf_sum / n) if n else 0.0
            if not scores:
                return _by_recency(experts.keys())[-1]
            src = max(scores, key=scores.get)
            logger.info(
                f"🔥 Warm-start source (similar): {src} "
                f"(conf={scores[src]:.3f}; scores={ {k: round(v,3) for k,v in scores.items()} })"
            )
            return src
        except Exception as e:
            fallback = _by_recency(experts.keys())[-1]
            logger.warning(f"Warm-start 'similar' selection failed ({e}); falling back to previous={fallback}")
            return fallback

    def train_on_task(
        self,
        task_id: int,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
        all_task_val_data: Optional[Dict[int, Tuple[DataLoader, List[str], str]]] = None,
    ) -> Dict[str, Any]:
        logger.info(f"🎯 Starting training on task {task_id}: {dataset_name}")
        self.current_task_id = int(task_id)
        self._current_task_train_loader = train_loader

        if all_task_val_data is not None:
            self._task_val_data_for_safety = all_task_val_data

        self.task_metadata[task_id] = {
            "dataset_name": dataset_name,
            "class_names": class_names,
            "num_classes": len(class_names),
            "start_time": time.time(),
        }

        if self.kd_enabled and self.config["knowledge_distillation"]["orthogonal_projection"]["use_precomputed"]:
            self._load_dataset_specific_pca(dataset_name)

        expert_id = f"expert_{self.expert_creation_counter}"
        self.expert_creation_counter += 1

        warm_start_from = self._select_warmstart_source(train_loader, class_names)

        new_expert = self.moe_model.add_expert(
            expert_id=expert_id,
            task_id=task_id,
            num_classes=len(class_names),
            class_names=class_names,
            dataset_name=dataset_name,
            warm_start_from=warm_start_from,
        )
        try:
            self.expert_initial_states[expert_id] = deepcopy(new_expert.state_dict())
        except Exception:
            self.expert_initial_states[expert_id] = {}

        if self.use_autoencoder_gating and self.use_disjoint_training:
            autoencoder = self._create_and_train_autoencoder(
                expert_id, train_loader, class_names
            )
            self.autoencoders[expert_id] = autoencoder
            self.moe_model.add_expert_autoencoder(expert_id, autoencoder)

        if self.use_autoencoder_gating and self.use_disjoint_training and expert_id in self.autoencoders:
            dsm = self.moe_model.dense_sparse_manager
            autoencoder = self.autoencoders[expert_id]

            self._offload_inactive_components_before_training(expert_id)

            _, total_iterations, _, _ = self._resolve_training_schedule(
                train_loader,
                dataset_name=dataset_name,
            )

            training_stats = dsm.train_expert_with_frozen_autoencoder(
                expert=new_expert,
                autoencoder=autoencoder,
                train_loader=train_loader,
                val_loader=val_loader,
                class_names=class_names,
                expert_id=expert_id,
                dataset_name=dataset_name,
                all_experts=self.moe_model.expert_manager.experts,
                all_autoencoders=self.moe_model.get_expert_autoencoders(),
                teacher_model=self.teacher_model,
                unfrozen_teacher_model=self.unfrozen_teacher_model,
                kd_manager=self.kd_manager if self.kd_enabled else None,
                unfrozen_kd_manager=self.unfrozen_kd_manager if self.kd_enabled else None,
                reference_image_loader=self.reference_image_loader,
                reference_text_loader=self.reference_text_loader,
                task_id_for_logging=task_id,
                total_iterations=total_iterations,
                log_every=self.config["training"]['log_every_n_iterations'],
                eval_every=self.config["training"]['eval_every_n_iterations'],
                all_datasets=self.config['continual_learning']['datasets'],
                enable_future_task_eval=self.config["continual_learning"]['enable_future_task_eval']
            )
            final_metrics = self._evaluate_expert(
                new_expert,
                val_loader,
                class_names,
                dataset_name=dataset_name,
            )
            training_results = {
                "expert_id": expert_id,
                "metrics": final_metrics,
                "training_history": {},
                "best_val_accuracy": training_stats["best_val_accuracy"],
            }
        else:
            training_results = self._train_expert(
                expert_id=expert_id,
                expert=new_expert,
                train_loader=train_loader,
                val_loader=val_loader,
                class_names=class_names,
                task_id=task_id,
            )

        allocation_decision = self._decide_expert_allocation(
            expert_id=expert_id,
            task_id=task_id,
            training_results=training_results,
            val_loader=val_loader,
        )

        final_expert_id = self._execute_allocation_decision(
            expert_id=expert_id,
            task_id=task_id,
            allocation_decision=allocation_decision,
        )
        self._clear_merge_consolidation_caches()

        self.task_to_expert_mapping[task_id] = final_expert_id
        self.expert_to_tasks_mapping[final_expert_id].append(task_id)
        self.expert_usage_count[final_expert_id] += 1

        try:
            self.moe_model.expert_manager.register_task_to_expert(
                expert_id=final_expert_id,
                task_id=task_id,
                num_classes=len(class_names),
                class_names=class_names,
            )
        except Exception as meta_err:
            logger.warning(f"Failed to register current task {task_id} to expert {final_expert_id}: {meta_err}")

        self.task_performance[task_id] = training_results["metrics"]

        try:
            ci_mode = bool(self.config.get("evaluation", {}).get("ci_mode", False))
            ci_dedup = bool(self.config.get("evaluation", {}).get("ci_deduplicate", True))
        except Exception:
            ci_mode = False
            ci_dedup = True

        eval_results: Dict[str, Any]
        if ci_mode:
            seen_task_data: Optional[Dict[int, Tuple[DataLoader, List[str], str]]] = None
            if all_task_val_data is not None:
                try:
                    seen_task_data = {
                        int(tid): tpl
                        for tid, tpl in all_task_val_data.items()
                        if int(tid) <= int(task_id)
                    }
                except Exception:
                    seen_task_data = None
            else:
                cached = getattr(self, "_task_val_data_for_safety", None)
                if isinstance(cached, dict):
                    try:
                        seen_task_data = {
                            int(tid): tpl
                            for tid, tpl in cached.items()
                            if int(tid) <= int(task_id)
                        }
                    except Exception:
                        seen_task_data = None

            if seen_task_data and int(task_id) in seen_task_data:
                eval_results = self.evaluator.evaluate_current_task_class_incremental(
                    task_id=int(task_id),
                    val_loader=val_loader,
                    class_names=class_names,
                    dataset_name=dataset_name,
                    task_data=seen_task_data,
                    deduplicate=ci_dedup,
                    expert_id=final_expert_id,
                )
            else:
                logger.warning(
                    "ci_mode=true but no seen-task val data available; falling back to task-aware eval for task %d",
                    int(task_id),
                )
                eval_results = self.evaluator.evaluate_current_task(
                    task_id=task_id,
                    val_loader=val_loader,
                    class_names=class_names,
                    dataset_name=dataset_name,
                    expert_id=final_expert_id,
                )
        else:
            eval_results = self.evaluator.evaluate_current_task(
                task_id=task_id,
                val_loader=val_loader,
                class_names=class_names,
                dataset_name=dataset_name,
                expert_id=final_expert_id,
            )

        end_time = time.time()
        self.task_metadata[task_id]["end_time"] = end_time
        self.task_metadata[task_id]["training_duration"] = end_time - self.task_metadata[task_id]["start_time"]

        print(
            f"✅ Task {task_id} training completed: "
            f"expert={final_expert_id}, moe_acc={eval_results['moe_accuracy']:.2%}, expert_acc={eval_results['expert_accuracy']:.2%}"
        )

        if self.use_autoencoder_gating and self.reference_image_loader is not None:
            all_autoencoders = self.moe_model.get_expert_autoencoders()
            if all_autoencoders:
                logger.info("🔄 Updating background statistics after task training...")
                self.moe_model.dense_sparse_manager.compute_background_statistics(
                    all_autoencoders,
                    self.reference_image_loader,
                    max_batches=100
                )
                logger.info("✅ Background statistics updated for all autoencoders")

        try:
            memory_cfg = self.config.get("memory_management", {})
            if (
                memory_cfg.get("enable_memory_management", False)
                and memory_cfg.get("enable_expert_cpu_offload", False)
            ):
                self._offload_inactive_experts(active_expert_id=final_expert_id)
        except Exception as offload_err:
            logger.warning(f"Expert CPU offload skipped due to error: {offload_err}")

        return {
            "task_id": task_id,
            "expert_id": final_expert_id,
            "allocation_decision": allocation_decision,
            "metrics": training_results["metrics"],
            "evaluation_results": eval_results,
            "training_duration": self.task_metadata[task_id]["training_duration"],
        }

    def _offload_inactive_experts(
        self,
        active_expert_id: Union[str, int],
    ) -> None:

        if not torch.cuda.is_available():
            return

        memory_cfg = self.config.get("memory_management", {})
        if not memory_cfg.get("enable_memory_management", False):
            return
        if not memory_cfg.get("enable_expert_cpu_offload", False):
            return

        expert_manager = getattr(self.moe_model, "expert_manager", None)
        if expert_manager is None or not hasattr(expert_manager, "experts"):
            return

        offloaded_experts = 0
        for expert_id, expert in expert_manager.experts.items():
            if expert_id == active_expert_id:
                continue
            try:
                param_device = next(expert.parameters()).device
            except StopIteration:
                continue

            if param_device.type == "cuda":
                expert.to("cpu")
                offloaded_experts += 1

        offloaded_autoencoders = 0
        if hasattr(self, "autoencoders") and self.autoencoders:
            active_str = str(active_expert_id)
            active_int: Optional[int] = None
            if isinstance(active_expert_id, int):
                active_int = active_expert_id
            elif isinstance(active_expert_id, str) and active_expert_id.startswith("expert_"):
                try:
                    active_int = int(active_expert_id.replace("expert_", ""))
                except ValueError:
                    active_int = None

            for ae_id, autoencoder in self.autoencoders.items():
                is_active = False

                if str(ae_id) == active_str:
                    is_active = True
                elif active_int is not None:
                    try:
                        if int(ae_id) == active_int:
                            is_active = True
                    except (TypeError, ValueError):
                        pass

                if is_active:
                    continue

                try:
                    ae_device = next(autoencoder.parameters()).device
                except StopIteration:
                    continue

                if ae_device.type == "cuda":
                    autoencoder.to("cpu")
                    offloaded_autoencoders += 1

        if (offloaded_experts > 0 or offloaded_autoencoders > 0) and memory_cfg.get("enable_logging", False):
            logger.info(
                f"💤 Offloaded {offloaded_experts} inactive expert(s) and "
                f"{offloaded_autoencoders} autoencoder(s) to CPU "
                f"after training task expert {active_expert_id}"
            )

        if memory_cfg.get("aggressive_memory_cleanup", False):
            torch.cuda.empty_cache()
        if memory_cfg.get("gc_collect_frequency", 0) > 0:
            gc.collect()

    def _offload_inactive_components_before_training(
        self,
        active_expert_id: Union[str, int],
    ) -> None:
        if not torch.cuda.is_available():
            return

        memory_cfg = self.config.get("memory_management", {})
        enable_logging = memory_cfg.get("enable_logging", False)

        offloaded_experts = 0
        offloaded_autoencoders = 0

        active_str = str(active_expert_id)
        active_int: Optional[int] = None
        if isinstance(active_expert_id, int):
            active_int = active_expert_id
        elif isinstance(active_expert_id, str) and active_expert_id.startswith("expert_"):
            try:
                active_int = int(active_expert_id.replace("expert_", ""))
            except ValueError:
                active_int = None

        expert_manager = getattr(self.moe_model, "expert_manager", None)
        if expert_manager is not None and hasattr(expert_manager, "experts"):
            for exp_id, expert in expert_manager.experts.items():
                if str(exp_id) == active_str:
                    continue
                if active_int is not None:
                    try:
                        exp_id_int = (
                            int(exp_id.replace("expert_", ""))
                            if isinstance(exp_id, str) and exp_id.startswith("expert_")
                            else int(exp_id)
                        )
                        if exp_id_int == active_int:
                            continue
                    except (TypeError, ValueError):
                        pass

                try:
                    param_device = next(expert.parameters()).device
                except StopIteration:
                    continue

                if param_device.type == "cuda":
                    expert.to("cpu")
                    offloaded_experts += 1

        if hasattr(self, "autoencoders") and self.autoencoders:
            for ae_id, autoencoder in self.autoencoders.items():
                is_active = False
                if str(ae_id) == active_str:
                    is_active = True
                elif active_int is not None:
                    try:
                        ae_id_int = (
                            int(ae_id.replace("expert_", ""))
                            if isinstance(ae_id, str) and ae_id.startswith("expert_")
                            else int(ae_id)
                        )
                        if ae_id_int == active_int:
                            is_active = True
                    except (TypeError, ValueError):
                        pass

                if is_active:
                    continue

                try:
                    ae_device = next(autoencoder.parameters()).device
                except StopIteration:
                    continue

                if ae_device.type == "cuda":
                    autoencoder.to("cpu")
                    offloaded_autoencoders += 1

        if offloaded_experts > 0 or offloaded_autoencoders > 0:
            torch.cuda.empty_cache()
            gc.collect()

            if enable_logging:
                logger.info(
                    f"🧹 Pre-training cleanup: Offloaded {offloaded_experts} inactive expert(s) "
                    f"and {offloaded_autoencoders} autoencoder(s) to CPU before training {active_expert_id}"
                )

        if hasattr(self, "teacher_model") and self.teacher_model is not None:
            self.teacher_model.to(self.device)
        if hasattr(self, "unfrozen_teacher_model") and self.unfrozen_teacher_model is not None:
            self.unfrozen_teacher_model.to(self.device)

    def _create_and_train_autoencoder(
        self,
        expert_id: Union[str, int],
        train_loader: DataLoader,
        class_names: List[str],
    ) -> AutoencoderGatingNetwork:
        config_feature_dim = self.config["moe"]["gating"]["autoencoder"]["feature_dim"]

        input_dim = getattr(self.teacher_model, "vision_embed_dim", None)
        if not isinstance(input_dim, int) or input_dim <= 0:
            try:
                if hasattr(self.teacher_model, "model") and hasattr(self.teacher_model.model, "visual") and hasattr(self.teacher_model.model.visual, "output_dim"):
                    input_dim = int(self.teacher_model.model.visual.output_dim)
            except Exception:
                input_dim = None
        if not isinstance(input_dim, int) or input_dim <= 0:
            input_dim = int(getattr(self.teacher_model, "embed_dim", 512))

        if input_dim != config_feature_dim:
            logger.warning(
                f"⚠️  Teacher model vision_embed_dim ({input_dim}) differs from config feature_dim ({config_feature_dim}). "
                f"Using config value ({config_feature_dim}) as source of truth."
            )
            input_dim = config_feature_dim

        autoencoder = AutoencoderGatingNetwork(
            config=self.config,
            input_dim=input_dim,
            latent_dim=self.config["moe"]["gating"]["autoencoder"]["latent_dim"],
            teacher_model=self.teacher_model,
            device=self.device,
        )

        logger.info(
            f"🔧 Training autoencoder for expert {expert_id} with input_dim={input_dim}, "
            f"latent_dim={self.config['moe']['gating']['autoencoder']['latent_dim']}, "
            f"using teacher features for reconstruction"
        )

        if hasattr(self.moe_model, "dense_sparse_manager"):
            training_stats = self.moe_model.dense_sparse_manager.train_autoencoder_only(
                autoencoder=autoencoder,
                train_loader=train_loader,
                reference_loader=self.reference_image_loader,
                num_iterations=self.autoencoder_iterations,
            )
        else:
            use_mixed_precision = self.config['training'].get('use_mixed_precision', False)
            training_stats = autoencoder.train_autoencoder(
                train_loader=train_loader,
                reference_loader=self.reference_image_loader,
                num_iterations=self.autoencoder_iterations,
                learning_rate=self.autoencoder_lr,
                use_mixed_precision=use_mixed_precision,
            )

        logger.info(
            f"✅ Autoencoder training completed: "
            f"final_loss={training_stats.get('final_loss', 'N/A'):.4f}"
        )

        return autoencoder

    def _resolve_training_schedule(
        self,
        train_loader: DataLoader,
        dataset_name: Optional[str] = None,
    ) -> Tuple[str, int, Optional[int], Optional[int]]:
        train_cfg = self.config.get("training", {}) if isinstance(self.config, dict) else {}
        training_type_raw = train_cfg.get("training_type", "iteration")
        training_type = str(training_type_raw).lower()

        if training_type in {"iteration", "iter", "iters", "step", "steps"}:
            return "iteration", int(train_cfg["total_iterations"]), None, None

        if training_type in {"epoch", "epochs"}:
            default_epochs = int(train_cfg.get("total_epochs", 1))
            epochs_by_dataset_raw = train_cfg.get("epochs_by_dataset", {})
            epochs_by_dataset: Dict[str, int] = {}
            if isinstance(epochs_by_dataset_raw, dict):
                for k, v in epochs_by_dataset_raw.items():
                    epochs_by_dataset[str(k).lower()] = int(v)

            if dataset_name is None:
                total_epochs = default_epochs
            else:
                total_epochs = epochs_by_dataset.get(str(dataset_name).lower(), default_epochs)
            if total_epochs <= 0:
                raise ValueError(
                    f"training.total_epochs must be > 0 for epoch training, got {total_epochs}"
                )

            steps_per_epoch = len(train_loader)
            if steps_per_epoch <= 0:
                raise ValueError(
                    "epoch training requires len(train_loader) > 0. "
                    "Hint: set drop_last=False and/or reduce batch_size, especially for few-shot."
                )

            total_iterations = total_epochs * steps_per_epoch
            return "epoch", int(total_iterations), int(steps_per_epoch), int(total_epochs)

        raise ValueError(f"Unknown training.training_type={training_type_raw!r}")

    def _train_expert(
        self,
        expert_id: Union[str, int],
        expert: StudentModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_names: List[str],
        task_id: int,
    ) -> Dict[str, Any]:

        train_config = self.config["training"]
        dataset_name_for_schedule = self.task_metadata.get(task_id, {}).get("dataset_name")
        dataset_name = str(
            dataset_name_for_schedule
            or self.task_metadata.get(task_id, {}).get("dataset_name")
            or ""
        )
        text_prompts = self._format_dataset_prompts(dataset_name, class_names)
        schedule_type, total_iterations, steps_per_epoch, total_epochs = self._resolve_training_schedule(
            train_loader,
            dataset_name=dataset_name_for_schedule,
        )

        dsm = self.moe_model.dense_sparse_manager
        optimizer, scheduler = dsm._create_optimizer_and_scheduler(
            [p for p in expert.parameters() if p.requires_grad],
            dataset_name=dataset_name,
        )

        metrics = defaultdict(list)
        best_accuracy = 0.0

        use_mixed_precision = train_config['use_mixed_precision']
        if use_mixed_precision:
            dtype_str = train_config['mixed_precision_dtype']
            dtype = torch.float16 if dtype_str == 'float16' else torch.bfloat16
            scaler = torch.amp.GradScaler(enabled=True, device='cuda')
            logger.info(f"🔥 Mixed precision enabled with {dtype_str}")
        else:
            dtype = torch.float32
            scaler = torch.amp.GradScaler(enabled=False, device='cuda')

        if schedule_type == "epoch" and steps_per_epoch is not None and total_epochs is not None:
            logger.info(
                f"🏋️ Training expert {expert_id} for {total_epochs} epochs "
                f"({total_iterations} steps, {steps_per_epoch} steps/epoch)"
            )
        else:
            logger.info(f"🏋️ Training expert {expert_id} for {total_iterations} iterations")

        expert.train()
        train_iter = iter(train_loader)
        for iteration in range(total_iterations):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                images, labels, texts = batch
            elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                images, labels = batch
                texts = None
            else:
                images = batch[0] if isinstance(batch, (list, tuple)) else batch
                labels = batch[1] if (isinstance(batch, (list, tuple)) and len(batch) > 1) else None
                texts = None
            images = images.to(self.device)
            labels = labels.to(self.device) if labels is not None else labels

            output_attentions = (
                self.kd_enabled
                and self.kd_manager is not None
                and (
                    self.config['knowledge_distillation']['use_vision_attention_transfer']
                    or self.config['knowledge_distillation']['use_text_attention_transfer']
                )
            )

            with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                student_outputs = expert(
                    images,
                    class_names=text_prompts,
                    use_template=False,
                    output_attentions=output_attentions,
                    return_intermediate_features=False,
                )
                if labels is None:
                    raise ValueError("Expected (images, labels) or (images, labels, texts) in training batch")
                loss = self._compute_base_loss(student_outputs, labels)

                if self.kd_enabled and self.kd_manager:
                    with torch.no_grad():
                        teacher_outputs = self.teacher_model(
                            images,
                            texts=text_prompts,
                            use_template=False,
                            output_attentions=output_attentions,
                        )

                    kd_losses = self.kd_manager.compute_loss(student_outputs, teacher_outputs)

                    for loss_name, loss_value in kd_losses.items():
                        if loss_value is not None and loss_value.requires_grad:
                            loss = loss + loss_value
                            metrics[f"kd_{loss_name}"].append(loss_value.item())

            optimizer.zero_grad()
            scaler.scale(loss).backward()

            if train_config['grad_clip'] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    expert.parameters(), train_config["grad_clip"]
                )

            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()

            metrics["loss"].append(loss.item())
            metrics["learning_rate"].append(optimizer.param_groups[0]["lr"])

            if (iteration + 1) % train_config["log_every_n_iterations"] == 0:
                avg_loss = np.mean(metrics["loss"][-50:])
                if schedule_type == "epoch" and steps_per_epoch and total_epochs:
                    epoch = (iteration // steps_per_epoch) + 1
                    step_in_epoch = (iteration % steps_per_epoch) + 1
                    prefix = (
                        f"Epoch {epoch}/{total_epochs} | "
                        f"Step {step_in_epoch}/{steps_per_epoch} | "
                        f"Global {iteration + 1}/{total_iterations}"
                    )
                else:
                    prefix = f"Iteration {iteration + 1}/{total_iterations}"
                logger.info(
                    f"{prefix}: loss={avg_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}"
                )

                if self.tb_writer:
                    self.tb_writer.add_scalar(
                        f"train/{expert_id}/loss", avg_loss, self.global_step
                    )

            if (iteration + 1) % train_config["eval_every_n_iterations"] == 0:
                val_metrics = self._evaluate_expert(
                    expert,
                    val_loader,
                    class_names,
                    dataset_name=dataset_name,
                )
                metrics["val_accuracy"].append(val_metrics["accuracy"])

                if val_metrics["accuracy"] > best_accuracy:
                    best_accuracy = val_metrics["accuracy"]

                if schedule_type == "epoch" and steps_per_epoch and total_epochs:
                    epoch = (iteration // steps_per_epoch) + 1
                    logger.info(
                        f"Validation accuracy (epoch {epoch}/{total_epochs}): {val_metrics['accuracy']:.2%} "
                        f"(best: {best_accuracy:.2%})"
                    )
                else:
                    logger.info(
                        f"Validation accuracy: {val_metrics['accuracy']:.2%} "
                        f"(best: {best_accuracy:.2%})"
                    )

                if self.tb_writer:
                    self.tb_writer.add_scalar(
                        f"task_{task_id}/evaluation/current_task_accuracy",
                        val_metrics["accuracy"] * 100.0,
                        self.global_step
                    )
            if (iteration + 1) % (train_config["log_every_n_iterations"] * 2) == 0:
                if self.config['continual_learning']['enable_future_task_eval']:
                    all_datasets = self.config['continual_learning']['datasets']
                    if all_datasets:
                        try:
                            future_task_results = self.moe_model.dense_sparse_manager._evaluate_future_task_transfer_accuracy(
                                current_task_id=task_id,
                                all_datasets=all_datasets,
                                expert=expert,
                                all_experts=self.moe_model.expert_manager.experts,
                                all_autoencoders=self.moe_model.get_expert_autoencoders(),
                            )
                            if future_task_results:
                                future_accuracies = []
                                for dataset_name, accuracy in future_task_results.items():
                                    print(f"🔮 Future task transfer - {dataset_name}: {accuracy * 100:.2f}%")
                                    metrics[f"future_{dataset_name}_accuracy"].append(float(accuracy))
                                    future_accuracies.append(float(accuracy))

                                if future_accuracies and self.tb_writer:
                                    avg_future_accuracy = sum(future_accuracies) / len(future_accuracies)
                                    self.tb_writer.add_scalar(
                                        f"task_{task_id}/evaluation/future_task_average_accuracy",
                                        avg_future_accuracy * 100.0,
                                        self.global_step
                                    )
                        except Exception as e:
                            logger.warning(f"Future task transfer evaluation failed: {e}")

            self.global_step += 1

        final_metrics = self._evaluate_expert(
            expert,
            val_loader,
            class_names,
            dataset_name=dataset_name,
        )
        final_metrics["best_accuracy"] = best_accuracy

        return {
            "expert_id": expert_id,
            "metrics": final_metrics,
            "training_history": dict(metrics),
        }

    def _build_decision_record(
        self,
        *,
        task_id: int,
        expert_id: Union[str, int],
        final_action: str,
        bandit_action: Optional[str],
        bandit_score: Optional[float],
        bandit_threshold: Optional[float],
        override_reason: Optional[str],
        reason: Optional[str],
        best_candidate: Optional[Dict[str, Any]],
        candidates_evaluated: List[Dict[str, Any]],
        features: Optional[Dict[str, float]],
        bandit_terms: Optional[Dict[str, float]],
        bandit_weights: Optional[Dict[str, float]],
        safety: Optional[Dict[str, Any]],
        context_vectors: Optional[Dict[str, List[float]]],
        diagnostics: Optional[Dict[str, Any]],
        reward: Optional[float] = None,
        reward_details: Optional[Dict[str, Any]] = None,
        bandit_state_before: Optional[Dict[str, Any]] = None,
        bandit_state_after: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a fixed-schema decision record for both the return dict and JSONL log."""
        ds_name: Optional[str] = None
        try:
            ds_name = str(self.config.get("continual_learning", {}).get("datasets", [])[int(task_id)])
        except Exception:
            ds_name = None

        n_passed = sum(1 for c in candidates_evaluated if c.get("passed_threshold", False))
        top_sim = max((float(c.get("similarity", 0.0)) for c in candidates_evaluated), default=None)

        margin: Optional[float] = None
        if bandit_score is not None and bandit_threshold is not None:
            margin = abs(float(bandit_score) - float(bandit_threshold))

        record: Dict[str, Any] = {
            "event": "allocation_decision",
            "task_id": int(task_id),
            "dataset_name": ds_name,
            "source_expert_id": str(expert_id),
            "num_experts": self.moe_model.expert_manager.num_experts,

            "bandit_score": bandit_score,
            "bandit_threshold": bandit_threshold,
            "bandit_action": bandit_action,
            "bandit_margin": margin,

            "features": features,
            "bandit_terms": bandit_terms,
            "bandit_weights": bandit_weights,

            "safety": safety,

            "final_action": final_action,
            "override_reason": override_reason,
            "reason": reason,

            "best_candidate": (
                dict(best_candidate) if isinstance(best_candidate, dict) else best_candidate
            ),
            "candidates_summary": {
                "total": len(candidates_evaluated),
                "passed_threshold": n_passed,
                "top_similarity": top_sim,
            },
            "candidates_evaluated": (
                candidates_evaluated if self._merge_bandit_log_candidates else None
            ),

            "reward": reward,
            "reward_details": reward_details,
            "bandit_state_before": bandit_state_before,
            "bandit_state_after": bandit_state_after,

            "context_vectors": context_vectors,
            "diagnostics": diagnostics,
        }

        decision: Dict[str, Any] = {
            "action": final_action,
            "expert_id": expert_id,
            "reason": reason,
            "candidates_evaluated": candidates_evaluated,
            "bandit_score": bandit_score,
            "best_candidate": best_candidate,
            "diagnostics": {
                **(diagnostics or {}),
                "bandit_score": bandit_score,
                "bandit_merge_threshold": bandit_threshold,
                "bandit_action": bandit_action,
                "override_reason": override_reason,
                **({"feat_similarity": features["similarity"],
                    "feat_overlap": features["overlap"],
                    "feat_angle_score": features["angle_score"],
                    "feat_forgetting_proxy": features["mixed_drop"],
                    "feat_complexity_term": features["complexity_term"],
                    "merge_signal": features["merge_signal"],
                    } if features else {}),
                **({"safety_enabled": safety.get("enabled", False),
                    "safety_max_drop_pp": safety.get("source_limit_pp"),
                    "safety_max_target_drop_pp": safety.get("target_limit_pp"),
                    "safety_post_merge_drop_pp": safety.get("source_drop_pp"),
                    "safety_target_worst_drop_pp": safety.get("target_worst_drop_pp"),
                    "safety_target_worst_dataset": safety.get("target_worst_dataset"),
                    "safety_other_worst_drop_pp": safety.get("other_worst_drop_pp"),
                    "safety_other_worst_dataset": safety.get("other_worst_dataset"),
                    "safety_screened_task_ids": safety.get("screened_task_ids"),
                    "safety_blocked_by": override_reason if override_reason and override_reason.startswith("safety") else None,
                    "safety_confirm_post_merge_drop_pp": safety.get("confirm_source_drop_pp"),
                    "safety_target_confirm_drop_pp": safety.get("confirm_target_drop_pp"),
                    "safety_mean_drop_pp": safety.get("mean_drop_pp"),
                    "safety_max_mean_drop_pp": safety.get("mean_limit_pp"),
                    "safety_mean_ok": safety.get("mean_ok"),
                    "safety_other_ok": safety.get("other_ok"),
                    "safety_other_limit_pp": safety.get("other_limit_pp"),
                    "consolidation_init": safety.get("consolidation_init"),
                    } if safety else {}),
            },
        }
        if final_action == "merge" and best_candidate is not None:
            decision["merge_with"] = best_candidate.get("expert_id")
            decision["similarity"] = best_candidate.get("similarity")
            decision["expected_reward"] = reward

        if self._merge_bandit_log_enabled:
            self._log_merge_bandit_event(record)

        return decision

    def _merges_accepted_so_far(self) -> int:
        """Number of merges accepted in this run = tasks absorbed into an existing expert's group."""
        return int(sum(max(0, len(tasks) - 1) for tasks in self.expert_to_tasks_mapping.values()))

    def _merge_cap_reason(self) -> Optional[str]:
        """Return a human-readable reason when `safety.max_merges_per_run` (0 = unlimited) is exhausted."""
        safety_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {}) or {}
        cap = int(safety_cfg.get("max_merges_per_run", 0) or 0)
        if cap <= 0:
            return None
        done = self._merges_accepted_so_far()
        if done < cap:
            return None
        return f"merge cap reached ({done}/{cap} merges accepted this run)"

    def _evaluate_candidate_safety(
        self,
        *,
        expert_id: Union[str, int],
        candidate_expert_id: Union[str, int],
        task_id: int,
        val_loader: DataLoader,
        training_results: Dict[str, Any],
        bandit_score: float,
        bandit_threshold: float,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate merge safety for a single candidate expert.

        Returns a safety_record dict with standard fields: enabled, mode, protect,
        source_drop_pp, source_limit_pp, source_ok, target_worst_drop_pp,
        target_worst_dataset, target_limit_pp, target_ok, would_block,
        confirm_source_drop_pp, confirm_target_drop_pp.
        """
        safety_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {})
        safety_enabled = bool(safety_cfg.get("enabled", False))
        safety_mode = str(safety_cfg.get("mode", "proxy")).strip().lower()

        protect_raw = safety_cfg.get("protect", "source")
        protect = str(protect_raw).strip().lower()
        if protect not in ("source", "target", "both"):
            protect = "source"
        protect_source = protect in ("source", "both")
        protect_target = protect in ("target", "both")

        max_drop_pp = float(safety_cfg.get("max_source_drop_pp", 10.0))
        max_target_drop_pp = float(safety_cfg.get("max_target_drop_pp", 0.0) or 0.0)
        confirm_on_merge = bool(safety_cfg.get("confirm_on_merge", False))

        ctx_diag = context.get("diagnostics", {}) if isinstance(context, dict) else {}
        if not isinstance(ctx_diag, dict):
            ctx_diag = {}

        safety_record: Dict[str, Any] = {
            "enabled": safety_enabled,
            "mode": safety_mode,
            "protect": protect,
            "source_drop_pp": None,
            "source_limit_pp": max_drop_pp,
            "source_ok": True,
            "target_worst_drop_pp": None,
            "target_worst_dataset": None,
            "target_limit_pp": max_target_drop_pp,
            "target_ok": True,
            "other_worst_drop_pp": None,
            "other_worst_dataset": None,
            "other_ok": True,
            "would_block": False,
            "confirm_source_drop_pp": None,
            "confirm_target_drop_pp": None,
        }

        should_run_safety = bool(
            safety_enabled
            and (
                (protect_source and float(max_drop_pp) > 0.0)
                or (protect_target and float(max_target_drop_pp) > 0.0)
            )
        )
        if not should_run_safety:
            return safety_record

        eval_max_batches_raw = safety_cfg.get("eval_max_batches", None)
        try:
            if eval_max_batches_raw is None:
                eval_max_batches = int(self.config["moe"]["expert_allocation"]["merge_bandit"].get("dev_max_batches", 3))
            else:
                eval_max_batches = int(eval_max_batches_raw)
        except Exception:
            eval_max_batches = 3
        eval_max_batches_opt = None if eval_max_batches <= 0 else int(eval_max_batches)

        confirm_raw = safety_cfg.get("confirm_eval_max_batches", None)
        confirm_margin_pp = float(safety_cfg.get("confirm_margin_pp", 0.0) or 0.0)
        confirm_eval_opt: Optional[int] = None
        if confirm_raw is not None:
            try:
                cv = int(confirm_raw)
                confirm_eval_opt = None if cv <= 0 else int(cv)
            except Exception:
                confirm_eval_opt = None

        drop_pp: Optional[float] = None
        target_worst_drop_pp: Optional[float] = None
        target_worst_task_id: Optional[int] = None
        target_worst_dataset: Optional[str] = None
        target_expert_id_str = str(candidate_expert_id)
        baseline_source_acc_full: Optional[float] = None

        if safety_mode in ("post_merge_full_moe", "full_moe", "routed"):
            recompute_bg = bool(safety_cfg.get("recompute_background_stats", True))
            bg_mb = int(safety_cfg.get("bg_stats_max_batches", eval_max_batches_opt or 50) or 50)
            self._evaluate_candidate_safety_full_moe(
                safety_record=safety_record,
                new_expert_id=expert_id,
                target_expert_id=candidate_expert_id,
                source_task_id=task_id,
                source_val_loader=val_loader,
                protect_source=protect_source,
                protect_target=protect_target,
                max_source_drop_pp=max_drop_pp,
                max_target_drop_pp=max_target_drop_pp,
                eval_max_batches=eval_max_batches_opt,
                recompute_background_stats=recompute_bg,
                bg_stats_max_batches=bg_mb,
            )
        elif safety_mode in ("post_merge_eval", "post_merge", "actual", "hard"):
            if protect_source and float(max_drop_pp) > 0.0:
                baseline_source_acc: Optional[float] = None
                try:
                    baseline_source_acc = float(training_results.get("metrics", {}).get("accuracy", None))
                except Exception:
                    baseline_source_acc = None
                baseline_source_acc_full = baseline_source_acc

                if eval_max_batches_opt is not None:
                    try:
                        _expert = self.moe_model.expert_manager.get_expert(expert_id)
                        if _expert is not None:
                            _cn = self.task_metadata[int(task_id)]["class_names"]
                            _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                            baseline_source_acc = float(self._evaluate_expert_only_accuracy_limited(
                                _expert, val_loader, _cn, dataset_name=_ds, max_batches=eval_max_batches_opt,
                            ))
                    except Exception:
                        baseline_source_acc = baseline_source_acc_full

                if baseline_source_acc is None:
                    try:
                        _expert = self.moe_model.expert_manager.get_expert(expert_id)
                        if _expert is not None:
                            _cn = self.task_metadata[int(task_id)]["class_names"]
                            _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                            baseline_source_acc = float(self._evaluate_expert_only_accuracy_limited(
                                _expert, val_loader, _cn, dataset_name=_ds, max_batches=eval_max_batches_opt,
                            ))
                    except Exception:
                        baseline_source_acc = None

                post_acc: Optional[float] = None
                try:
                    post_acc = self._estimate_post_merge_source_accuracy(
                        new_expert_id=expert_id,
                        existing_expert_id=candidate_expert_id,
                        task_id=task_id, val_loader=val_loader, max_batches=eval_max_batches_opt,
                    )
                except Exception:
                    post_acc = None

                if baseline_source_acc is not None and post_acc is not None:
                    drop_pp = max(0.0, (float(baseline_source_acc) - float(post_acc)) * 100.0)
                    safety_record["source_drop_pp"] = float(drop_pp)
                    safety_record["source_ok"] = float(drop_pp) <= float(max_drop_pp)

            if protect_target and float(max_target_drop_pp) > 0.0:
                target_expert = self.moe_model.expert_manager.get_expert(target_expert_id_str)

                if target_expert is not None and self._task_val_data_for_safety is not None:
                    target_tasks_raw = self.expert_to_tasks_mapping.get(target_expert_id_str, [])
                    try:
                        target_task_ids = sorted({int(t) for t in (target_tasks_raw or [])})
                    except Exception:
                        target_task_ids = []

                    for t in target_task_ids:
                        payload = self._task_val_data_for_safety.get(int(t))
                        if payload is None:
                            continue
                        t_val_loader, t_class_names_map, t_dataset = payload
                        try:
                            t_class_names = list(self.task_metadata[int(t)]["class_names"])
                        except Exception:
                            t_class_names = list(t_class_names_map) if t_class_names_map is not None else []
                        if not t_class_names:
                            continue
                        try:
                            baseline_t = float(self._evaluate_expert_only_accuracy_limited(
                                target_expert, t_val_loader, t_class_names,
                                dataset_name=str(t_dataset), max_batches=eval_max_batches_opt,
                            ))
                        except Exception:
                            continue
                        try:
                            post_t = self._estimate_post_merge_source_accuracy(
                                new_expert_id=expert_id, existing_expert_id=target_expert_id_str,
                                task_id=int(t), val_loader=t_val_loader, max_batches=eval_max_batches_opt,
                            )
                        except Exception:
                            post_t = None
                        if post_t is None:
                            continue
                        drop_t = max(0.0, (float(baseline_t) - float(post_t)) * 100.0)
                        if target_worst_drop_pp is None or float(drop_t) > float(target_worst_drop_pp):
                            target_worst_drop_pp = float(drop_t)
                            target_worst_task_id = int(t)
                            target_worst_dataset = str(t_dataset)

                    if target_worst_drop_pp is not None:
                        safety_record["target_worst_drop_pp"] = float(target_worst_drop_pp)
                        safety_record["target_worst_dataset"] = target_worst_dataset
                        safety_record["target_ok"] = float(target_worst_drop_pp) <= float(max_target_drop_pp)

            # Confirm eval
            should_confirm = False
            likely_merge = bool(
                confirm_on_merge
                and (bandit_score is not None)
                and (float(bandit_score) > bandit_threshold)
            )
            if confirm_eval_opt is not None and confirm_eval_opt != eval_max_batches_opt:
                if likely_merge:
                    should_confirm = True
                elif (protect_source and drop_pp is not None and float(drop_pp) > float(max_drop_pp)):
                    should_confirm = (confirm_margin_pp <= 0.0) or (float(drop_pp) <= float(max_drop_pp) + float(confirm_margin_pp))
                elif (protect_target and target_worst_drop_pp is not None and float(target_worst_drop_pp) > float(max_target_drop_pp)):
                    should_confirm = (confirm_margin_pp <= 0.0) or (float(target_worst_drop_pp) <= float(max_target_drop_pp) + float(confirm_margin_pp))

            if should_confirm:
                if protect_source and float(max_drop_pp) > 0.0:
                    try:
                        _expert = self.moe_model.expert_manager.get_expert(expert_id)
                        _cn = self.task_metadata[int(task_id)]["class_names"]
                        _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                        baseline_confirm = float(self._evaluate_expert_only_accuracy_limited(
                            _expert, val_loader, _cn, dataset_name=_ds, max_batches=confirm_eval_opt,
                        )) if confirm_eval_opt is not None else baseline_source_acc_full
                        post_confirm = self._estimate_post_merge_source_accuracy(
                            new_expert_id=expert_id, existing_expert_id=candidate_expert_id,
                            task_id=task_id, val_loader=val_loader, max_batches=confirm_eval_opt,
                        )
                        if baseline_confirm is not None and post_confirm is not None:
                            drop_pp = max(0.0, (float(baseline_confirm) - float(post_confirm)) * 100.0)
                            safety_record["source_drop_pp"] = float(drop_pp)
                            safety_record["source_ok"] = float(drop_pp) <= float(max_drop_pp)
                            safety_record["confirm_source_drop_pp"] = float(drop_pp)
                    except Exception:
                        pass

                if (
                    protect_target
                    and float(max_target_drop_pp) > 0.0
                    and target_worst_task_id is not None
                    and self._task_val_data_for_safety is not None
                ):
                    try:
                        t_payload = self._task_val_data_for_safety.get(int(target_worst_task_id))
                        _tgt_expert = self.moe_model.expert_manager.get_expert(target_expert_id_str)
                        if _tgt_expert is not None and t_payload is not None:
                            t_val_loader, t_class_names_map, t_dataset = t_payload
                            try:
                                t_cn = list(self.task_metadata[int(target_worst_task_id)]["class_names"])
                            except Exception:
                                t_cn = list(t_class_names_map) if t_class_names_map is not None else []
                            if t_cn:
                                base_t_c = float(self._evaluate_expert_only_accuracy_limited(
                                    _tgt_expert, t_val_loader, t_cn, dataset_name=str(t_dataset), max_batches=confirm_eval_opt,
                                ))
                                post_t_c = self._estimate_post_merge_source_accuracy(
                                    new_expert_id=expert_id, existing_expert_id=target_expert_id_str,
                                    task_id=int(target_worst_task_id), val_loader=t_val_loader, max_batches=confirm_eval_opt,
                                )
                                if post_t_c is not None:
                                    target_worst_drop_pp = max(0.0, (float(base_t_c) - float(post_t_c)) * 100.0)
                                    safety_record["target_worst_drop_pp"] = float(target_worst_drop_pp)
                                    safety_record["target_ok"] = float(target_worst_drop_pp) <= float(max_target_drop_pp)
                                    safety_record["confirm_target_drop_pp"] = float(target_worst_drop_pp)
                    except Exception:
                        pass

            source_violation = bool(not safety_record["source_ok"])
            target_violation = bool(not safety_record["target_ok"])
            safety_record["would_block"] = bool(source_violation or target_violation)

        else:
            # Proxy mode
            if protect_source and float(max_drop_pp) > 0.0:
                gap: Optional[float] = ctx_diag.get("cross_coverage_gap")
                if gap is None:
                    gap = float(context["interaction"][3])
                if gap is not None:
                    gap_pp = float(gap) * 100.0
                    safety_record["source_drop_pp"] = gap_pp
                    safety_record["source_ok"] = gap_pp <= float(max_drop_pp)
                    safety_record["would_block"] = gap_pp > float(max_drop_pp)

        return safety_record

    def _decide_expert_allocation(
        self,
        expert_id: Union[str, int],
        task_id: int,
        training_results: Dict[str, Any],
        val_loader: DataLoader,
        allowed_candidates: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        try:
            self._merge_bandit_current_decision_id = (
                f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}_t{int(task_id)}_src{str(expert_id)}"
            )
        except Exception:
            self._merge_bandit_current_decision_id = None

        self._clear_merge_consolidation_caches()

        if self.moe_model.expert_manager.num_experts <= 1:
            return self._build_decision_record(
                task_id=task_id, expert_id=expert_id,
                final_action="keep", bandit_action=None, bandit_score=None,
                bandit_threshold=None, override_reason="first_expert",
                reason="First expert in the system",
                best_candidate=None, candidates_evaluated=[],
                features=None, bandit_terms=None, bandit_weights=None,
                safety=None, context_vectors=None, diagnostics=None,
            )

        merge_candidates: List[Dict[str, Any]] = []
        new_expert = self.moe_model.expert_manager.get_expert(expert_id)
        candidates_evaluated: List[Dict[str, Any]] = []

        protect_ids_raw = (
            self.config.get("moe", {})
            .get("expert_allocation", {})
            .get("merge_bandit", {})
            .get("protect_expert_ids", [])
        ) or []
        protect_ids_set = {str(p) for p in protect_ids_raw}
        max_tasks_per_expert = int(
            self.config.get("moe", {}).get("expert_allocation", {}).get("merge_bandit", {})
            .get("max_tasks_per_expert", 0) or 0
        )
        group_full_skipped: List[Dict[str, Any]] = []

        for existing_id, existing_expert in self.moe_model.expert_manager.get_all_experts().items():
            if existing_id == expert_id:
                continue
            if allowed_candidates is not None and existing_id not in allowed_candidates:
                continue
            if str(existing_id) in protect_ids_set:
                continue
            existing_tasks = [int(t) for t in self.expert_to_tasks_mapping.get(existing_id, [])]
            if candidate_group_is_full(len(existing_tasks), max_tasks_per_expert):
                # One merge per group: a target that already absorbed a task is not a candidate.
                group_full_skipped.append({"expert_id": str(existing_id), "tasks": existing_tasks})
                continue

            similarity_components: Optional[Dict[str, Any]] = None
            if self._merge_bandit_log_similarity_components:
                similarity, similarity_components = self._calculate_expert_similarity(
                    new_expert, existing_expert, val_loader, task_id, return_components=True
                )
            else:
                similarity = self._calculate_expert_similarity(
                    new_expert, existing_expert, val_loader, task_id
                )

            candidate_record: Dict[str, Any] = {
                "expert_id": existing_id,
                "similarity": similarity,
                "passed_threshold": similarity > self.merge_similarity_threshold,
            }
            if similarity_components is not None:
                candidate_record["similarity_components"] = similarity_components
            candidates_evaluated.append(candidate_record)

            if similarity > self.merge_similarity_threshold:
                merge_candidates.append({
                    "expert_id": existing_id,
                    "similarity": similarity,
                })

        if group_full_skipped:
            logger.info(
                "Merge candidates skipped (max_tasks_per_expert=%d): %s",
                max_tasks_per_expert, ", ".join(c["expert_id"] for c in group_full_skipped),
            )
            if self._merge_bandit_log_enabled:
                self._log_merge_bandit_event({
                    "event": "candidates_filtered",
                    "task_id": int(task_id),
                    "source_expert_id": str(expert_id),
                    "reason": "max_tasks_per_expert",
                    "max_tasks_per_expert": max_tasks_per_expert,
                    "skipped": group_full_skipped,
                })

        pre_gate_used = False
        if not merge_candidates:
            if self.merge_pre_gate_top_k > 0 and len(candidates_evaluated) > 0:
                top_k = int(self.merge_pre_gate_top_k)
                ranked = sorted(candidates_evaluated, key=lambda x: float(x.get("similarity", 0.0)), reverse=True)
                picked = ranked[:top_k]
                merge_candidates = [{"expert_id": c["expert_id"], "similarity": float(c["similarity"])} for c in picked]
                for c in merge_candidates:
                    c["passed_threshold"] = bool(float(c["similarity"]) > float(self.merge_similarity_threshold))
                pre_gate_used = True
            else:
                return self._build_decision_record(
                    task_id=task_id, expert_id=expert_id,
                    final_action="keep", bandit_action=None, bandit_score=None,
                    bandit_threshold=float(self.expert_bandit.merge_threshold) if self.merge_requires_bandit else None,
                    override_reason="no_candidates",
                    reason="No similar experts found",
                    best_candidate=None, candidates_evaluated=candidates_evaluated,
                    features=None, bandit_terms=None, bandit_weights=None,
                    safety=None, context_vectors=None, diagnostics=None,
                )

        merge_candidates.sort(key=lambda x: x["similarity"], reverse=True)
        best_candidate: Optional[Dict[str, Any]] = None

        if self.merge_strategy == "model_stock":
            merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("model_stock", {})
            angle_threshold = float(merge_cfg.get("angle_threshold_deg", 60.0))
            eps = float(merge_cfg.get("eps", 1e-12))
            new_state = new_expert.state_dict()
            best_mean_angle = 1.0e9
            for cand in merge_candidates:
                cand_id = cand["expert_id"]
                cand_expert = self.moe_model.expert_manager.get_expert(cand_id)
                cand_state = cand_expert.state_dict()
                angles: List[float] = []
                for k, w1 in cand_state.items():
                    if not torch.is_floating_point(w1):
                        continue
                    if k not in new_state:
                        continue
                    w2 = new_state[k]
                    if w1.shape != w2.shape:
                        continue
                    theta_deg, _ = self._compute_model_stock_angle_and_gamma(w1, w2, eps)
                    angles.append(theta_deg)
                if not angles:
                    continue
                mean_angle = float(sum(angles) / len(angles))
                if mean_angle < best_mean_angle:
                    best_mean_angle = mean_angle
                    best_candidate = {"expert_id": cand_id, "similarity": cand["similarity"], "mean_angle": mean_angle}
            if best_candidate is None or best_mean_angle > angle_threshold:
                reason = "No valid candidates for Model Stock merge" if best_candidate is None else f"Angle too large ({best_mean_angle:.1f}° > {angle_threshold:.1f}°)"
                return self._build_decision_record(
                    task_id=task_id, expert_id=expert_id,
                    final_action="keep", bandit_action=None, bandit_score=None,
                    bandit_threshold=float(self.expert_bandit.merge_threshold) if self.merge_requires_bandit else None,
                    override_reason="angle_gate", reason=reason,
                    best_candidate=best_candidate, candidates_evaluated=candidates_evaluated,
                    features=None, bandit_terms=None, bandit_weights=None,
                    safety=None, context_vectors=None, diagnostics=None,
                )
        else:
            best_candidate = merge_candidates[0]

        if self.merge_mode == "random":
            do_merge = random.random() < 0.5
            logger.info("Random merge mode: coin flip → %s", "MERGE" if do_merge else "KEEP")
            return self._build_decision_record(
                task_id=task_id, expert_id=expert_id,
                final_action="merge" if do_merge else "keep",
                bandit_action="merge" if do_merge else "keep",
                bandit_score=random.random(), bandit_threshold=0.5,
                override_reason=None,
                reason="Random coin flip (p=0.5)" if do_merge else "Random coin flip (p=0.5)",
                best_candidate=best_candidate, candidates_evaluated=candidates_evaluated,
                features=None, bandit_terms=None, bandit_weights=None,
                safety=None, context_vectors=None, diagnostics=None,
            )

        if not self.merge_requires_bandit:
            do_merge = best_candidate["similarity"] > self.merge_similarity_threshold
            return self._build_decision_record(
                task_id=task_id, expert_id=expert_id,
                final_action="merge" if do_merge else "keep",
                bandit_action=None, bandit_score=None, bandit_threshold=None,
                override_reason=None,
                reason=None if do_merge else "Similarity below threshold",
                best_candidate=best_candidate, candidates_evaluated=candidates_evaluated,
                features=None, bandit_terms=None, bandit_weights=None,
                safety=None, context_vectors=None, diagnostics=None,
            )

        # ── Non-model_stock + bandit: score-based selection with fallthrough ──
        if self.merge_strategy != "model_stock":
            bandit_threshold = float(self.expert_bandit.merge_threshold)

            # 2026-10-09 merge-count cap: once `safety.max_merges_per_run` merges have been accepted in
            # this run, keep every later expert without scoring/consolidating any candidate.
            cap_reason = self._merge_cap_reason()
            if cap_reason is not None:
                logger.info("🧮 Merge cap: %s → KEEP expert %s (task %d)", cap_reason, expert_id, int(task_id))
                return self._build_decision_record(
                    task_id=task_id, expert_id=expert_id,
                    final_action="keep", bandit_action=None, bandit_score=None,
                    bandit_threshold=bandit_threshold,
                    override_reason="merge_cap", reason=cap_reason,
                    best_candidate=merge_candidates[0], candidates_evaluated=candidates_evaluated,
                    features=None, bandit_terms=None, bandit_weights=None,
                    safety=None, context_vectors=None, diagnostics=None,
                )

            # Score ALL candidates with bandit (Bug 1 fix: rank by bandit score, not similarity)
            scored_candidates: List[Dict[str, Any]] = []
            for cand in merge_candidates:
                cand_id = cand.get("expert_id")
                if cand_id is None:
                    continue
                try:
                    ctx_i = self._prepare_bandit_context(
                        new_expert_id=expert_id, existing_expert_id=cand_id,
                        task_id=task_id, val_loader=val_loader,
                        training_results=training_results,
                    )
                    s_i = float(self.expert_bandit.score(ctx_i["source"], ctx_i["interaction"]))
                    explain_i = (
                        self.expert_bandit.explain_score(ctx_i["source"], ctx_i["interaction"])
                        if self._merge_bandit_log_bandit_score_terms else None
                    )
                    scored_candidates.append({
                        **cand,
                        "bandit_score": s_i,
                        "bandit_action": "merge" if s_i > bandit_threshold else "keep",
                        "bandit_explain": explain_i,
                        "context": ctx_i,
                    })
                except Exception:
                    continue

            # Log candidate bandit scores
            if self._merge_bandit_log_enabled and self._merge_bandit_log_candidate_bandit_scores and scored_candidates:
                self._log_merge_bandit_event({
                    "event": "candidate_bandit_scores",
                    "task_id": int(task_id),
                    "source_expert_id": str(expert_id),
                    "candidates_scored": [
                        {
                            "expert_id": str(sc["expert_id"]),
                            "similarity": float(sc.get("similarity", 0.0)),
                            "bandit_score": float(sc["bandit_score"]),
                            "bandit_action": sc["bandit_action"],
                            "bandit_explain": sc.get("bandit_explain"),
                        }
                        for sc in scored_candidates
                    ],
                })

            # Sort by bandit score descending (not similarity)
            scored_candidates.sort(key=lambda x: x["bandit_score"], reverse=True)

            # Try candidates in bandit-score order with safety fallthrough (Bug 2 fix)
            chosen_candidate: Optional[Dict[str, Any]] = None
            chosen_context: Optional[Dict[str, Any]] = None
            chosen_bandit_score: Optional[float] = None
            chosen_bandit_action: Optional[str] = None
            chosen_bandit_explain: Optional[Dict[str, Any]] = None
            chosen_safety: Optional[Dict[str, Any]] = None
            chosen_ctx_diag: Dict[str, Any] = {}
            final_action = "keep"
            override_reason: Optional[str] = None
            reason: Optional[str] = "Bandit recommends keeping separate"
            candidate_rank: Optional[int] = None
            fallthrough_log: List[Dict[str, Any]] = []
            _safety_sel_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {}) or {}
            max_candidates = int(_safety_sel_cfg.get("max_candidates_per_task", 0) or 0)
            select_best_passing = bool(_safety_sel_cfg.get("select_best_passing", False))
            early_accept_gain_pp = float(_safety_sel_cfg.get("early_accept_mean_gain_pp", 0.0) or 0.0)
            passing_candidates: List[Dict[str, Any]] = []
            candidates_tried = 0
            cap_reached = False

            for rank, scored_cand in enumerate(scored_candidates):
                if scored_cand["bandit_score"] <= bandit_threshold:
                    break  # All remaining are below threshold
                if max_candidates > 0 and candidates_tried >= max_candidates:
                    cap_reached = True
                    break
                candidates_tried += 1

                cand_info = {
                    "expert_id": scored_cand["expert_id"],
                    "similarity": scored_cand["similarity"],
                }
                cand_context = scored_cand["context"]
                cand_score = scored_cand["bandit_score"]

                # Evaluate merge safety for this candidate
                cand_safety = self._evaluate_candidate_safety(
                    expert_id=expert_id,
                    candidate_expert_id=scored_cand["expert_id"],
                    task_id=task_id,
                    val_loader=val_loader,
                    training_results=training_results,
                    bandit_score=cand_score,
                    bandit_threshold=bandit_threshold,
                    context=cand_context,
                )

                fallthrough_log.append({
                    "rank": rank,
                    "expert_id": str(scored_cand["expert_id"]),
                    "bandit_score": cand_score,
                    "source_drop_pp": cand_safety.get("source_drop_pp"),
                    "target_worst_drop_pp": cand_safety.get("target_worst_drop_pp"),
                    "other_worst_drop_pp": cand_safety.get("other_worst_drop_pp"),
                    "other_worst_dataset": cand_safety.get("other_worst_dataset"),
                    "mean_drop_pp": cand_safety.get("mean_drop_pp"),
                    "consolidation_init": cand_safety.get("consolidation_init"),
                    "would_block": bool(cand_safety.get("would_block", False)),
                })
                if not cand_safety["would_block"]:
                    passing_candidates.append({
                        "rank": rank, "cand_info": cand_info, "context": cand_context, "score": cand_score,
                        "explain": scored_cand.get("bandit_explain"), "safety": cand_safety,
                    })
                    mean_drop = cand_safety.get("mean_drop_pp")
                    if not select_best_passing or (
                        mean_drop is not None and -float(mean_drop) >= early_accept_gain_pp
                    ):
                        break  # legacy first-passing behaviour, or good enough to stop searching
                elif chosen_candidate is None:
                    # Keep first failing candidate's info for decision record logging
                    chosen_candidate = cand_info
                    chosen_context = cand_context
                    chosen_bandit_score = cand_score
                    chosen_bandit_action = "merge"
                    chosen_bandit_explain = scored_cand.get("bandit_explain")
                    chosen_safety = cand_safety
                    chosen_ctx_diag = cand_context.get("diagnostics", {}) if isinstance(cand_context, dict) else {}

            if passing_candidates:
                def _mean_gain(entry: Dict[str, Any]) -> float:
                    md = entry["safety"].get("mean_drop_pp")
                    return -float(md) if md is not None else float("-inf")

                # max() keeps the first maximum, so ties resolve in bandit-score order.
                best_entry = max(passing_candidates, key=_mean_gain) if select_best_passing else passing_candidates[0]
                chosen_candidate = best_entry["cand_info"]
                chosen_context = best_entry["context"]
                chosen_bandit_score = best_entry["score"]
                chosen_bandit_action = "merge"
                chosen_bandit_explain = best_entry["explain"]
                chosen_safety = best_entry["safety"]
                chosen_ctx_diag = chosen_context.get("diagnostics", {}) if isinstance(chosen_context, dict) else {}
                final_action = "merge"
                override_reason = None
                reason = None
                candidate_rank = int(best_entry["rank"])

            # Fallback: no candidates scored or none above threshold
            if chosen_candidate is None:
                if scored_candidates:
                    top = scored_candidates[0]
                    chosen_candidate = {"expert_id": top["expert_id"], "similarity": top["similarity"]}
                    chosen_context = top["context"]
                    chosen_bandit_score = top["bandit_score"]
                    chosen_bandit_action = top["bandit_action"]
                    chosen_bandit_explain = top.get("bandit_explain")
                    chosen_ctx_diag = top["context"].get("diagnostics", {}) if isinstance(top["context"], dict) else {}
                else:
                    chosen_candidate = merge_candidates[0]
                    try:
                        chosen_context = self._prepare_bandit_context(
                            new_expert_id=expert_id, existing_expert_id=chosen_candidate["expert_id"],
                            task_id=task_id, val_loader=val_loader, training_results=training_results,
                        )
                    except Exception:
                        chosen_context = {"source": np.array([0.0]), "interaction": np.array([0.0] * 6), "diagnostics": {}}
                    try:
                        chosen_bandit_score = float(self.expert_bandit.score(chosen_context["source"], chosen_context["interaction"]))
                    except Exception:
                        chosen_bandit_score = None
                    chosen_bandit_action = "keep"
                    chosen_ctx_diag = chosen_context.get("diagnostics", {}) if isinstance(chosen_context, dict) else {}

            # Determine override reason for safety-blocked merges
            if final_action != "merge" and chosen_bandit_action == "merge" and chosen_safety is not None:
                source_viol = not chosen_safety["source_ok"]
                target_viol = not chosen_safety["target_ok"]
                other_viol = not bool(chosen_safety.get("other_ok", True))
                mean_viol = not bool(chosen_safety.get("mean_ok", True))
                if source_viol and target_viol:
                    override_reason = "safety_both"
                elif source_viol:
                    override_reason = "safety_source"
                elif target_viol:
                    override_reason = "safety_target"
                elif other_viol:
                    override_reason = "safety_other"
                else:
                    override_reason = "safety_mean"
                parts: List[str] = []
                _src_limit = chosen_safety.get("source_limit_pp", 0.0)
                _tgt_limit = chosen_safety.get("target_limit_pp", 0.0)
                _mean_limit = chosen_safety.get("mean_limit_pp", 0.0) or 0.0
                if source_viol and chosen_safety.get("source_drop_pp") is not None:
                    parts.append(f"source drop {chosen_safety['source_drop_pp']:.1f}pp > {_src_limit:.1f}pp")
                if target_viol and chosen_safety.get("target_worst_drop_pp") is not None:
                    parts.append(f"target drop {chosen_safety['target_worst_drop_pp']:.1f}pp > {_tgt_limit:.1f}pp")
                if other_viol and chosen_safety.get("other_worst_drop_pp") is not None:
                    parts.append(
                        f"other-task drop {chosen_safety['other_worst_drop_pp']:.1f}pp "
                        f"({chosen_safety.get('other_worst_dataset') or '?'}) > {float(chosen_safety.get('other_limit_pp', 0.0) or 0.0):.1f}pp"
                    )
                if mean_viol and chosen_safety.get("mean_drop_pp") is not None:
                    parts.append(f"mean drop {chosen_safety['mean_drop_pp']:.2f}pp > {float(_mean_limit):.2f}pp")
                reason = "Safety override (bandit wanted merge): " + " | ".join(parts)
                if len(fallthrough_log) > 1:
                    reason += f" [{len(fallthrough_log)} candidates tried via fallthrough]"
                if cap_reached:
                    reason += f" [candidate cap {max_candidates} reached]"

            # Log fallthrough events
            if self._merge_bandit_log_enabled and fallthrough_log:
                self._log_merge_bandit_event({
                    "event": "candidate_fallthrough",
                    "task_id": int(task_id),
                    "source_expert_id": str(expert_id),
                    "candidates_tried": fallthrough_log,
                    "final_action": final_action,
                    "selected_rank": candidate_rank,
                    "cap_reached": cap_reached,
                    "max_candidates_per_task": max_candidates,
                    "select_best_passing": select_best_passing,
                })

            # Add candidate_rank to chosen_candidate for diagnostics
            if candidate_rank is not None and chosen_candidate is not None:
                chosen_candidate["candidate_rank"] = candidate_rank

            # Extract features from chosen candidate's context
            ic = chosen_context["interaction"]
            feat_sim = float(ic[0]) if len(ic) > 0 else 0.0
            feat_ov = float(ic[1]) if len(ic) > 1 else 0.0
            feat_ang = float(ic[2]) if len(ic) > 2 else 0.0
            feat_forget = float(ic[3]) if len(ic) > 3 else 0.0
            feat_comp = float(ic[4]) if len(ic) > 4 else 0.0
            feat_tc = float(ic[5]) if len(ic) > 5 else 0.0
            features: Dict[str, float] = {
                "similarity": feat_sim,
                "overlap": feat_ov,
                "angle_score": feat_ang,
                "mixed_drop": feat_forget,
                "complexity_term": feat_comp,
                "task_count_term": feat_tc,
                "merge_signal": 0.4 * feat_sim + 0.3 * feat_ov + 0.3 * feat_ang,
            }

            bandit_terms: Optional[Dict[str, float]] = None
            if chosen_bandit_explain is not None and "terms" in chosen_bandit_explain:
                bandit_terms = chosen_bandit_explain["terms"]

            bandit_weights_snap: Optional[Dict[str, float]] = None
            if self._merge_bandit_log_bandit_weights:
                bandit_weights_snap = {str(k): float(v) for k, v in self.expert_bandit.weights.items()}

            context_vectors: Optional[Dict[str, List[float]]] = None
            if self._merge_bandit_log_context_vectors:
                try:
                    context_vectors = {
                        "source": [float(x) for x in np.asarray(chosen_context["source"]).reshape(-1).tolist()],
                        "interaction": [float(x) for x in np.asarray(chosen_context["interaction"]).reshape(-1).tolist()],
                    }
                except Exception:
                    context_vectors = None

            # Default safety record if none was set
            if chosen_safety is None:
                _scfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {})
                chosen_safety = {
                    "enabled": bool(_scfg.get("enabled", False)),
                    "mode": str(_scfg.get("mode", "proxy")).strip().lower(),
                    "protect": str(_scfg.get("protect", "source")).strip().lower(),
                    "source_drop_pp": None,
                    "source_limit_pp": float(_scfg.get("max_source_drop_pp", 10.0)),
                    "source_ok": True,
                    "target_worst_drop_pp": None,
                    "target_worst_dataset": None,
                    "target_limit_pp": float(_scfg.get("max_target_drop_pp", 0.0) or 0.0),
                    "target_ok": True,
                    "would_block": False,
                    "confirm_source_drop_pp": None,
                    "confirm_target_drop_pp": None,
                }

            # Bandit update
            bandit_state_before: Optional[Dict[str, Any]] = None
            bandit_state_after: Optional[Dict[str, Any]] = None
            reward: Optional[float] = None
            reward_details: Optional[Dict[str, Any]] = None

            if self._merge_bandit_log_enabled and self._merge_bandit_log_bandit_updates:
                try:
                    bandit_state_before = self.expert_bandit.get_state()
                except Exception:
                    bandit_state_before = None

            if final_action == "merge":
                _protect = chosen_safety.get("protect", "source")
                _protect_source = _protect in ("source", "both")
                _limit = chosen_safety.get("source_limit_pp", 10.0)
                merge_reward = self._estimate_merge_reward(
                    new_expert_id=expert_id,
                    existing_expert_id=chosen_candidate["expert_id"],
                    task_id=task_id, val_loader=val_loader,
                    baseline_source_accuracy=float(training_results["metrics"]["accuracy"]),
                    max_source_drop=(_limit / 100.0) if (chosen_safety["enabled"] and _protect_source and _limit > 0.0) else None,
                    return_details=bool(self._merge_bandit_log_bandit_updates or self._merge_bandit_log_bandit_score_terms),
                )
                if isinstance(merge_reward, tuple) and len(merge_reward) == 2:
                    merge_reward, reward_details = float(merge_reward[0]), merge_reward[1]
                reward = float(merge_reward)
                self.expert_bandit.update(chosen_context["source"], chosen_context["interaction"], action="merge", reward=reward)
            else:
                reward = float(training_results["metrics"]["accuracy"])
                reward_details = {"keep_reward_accuracy": reward}
                self.expert_bandit.update(chosen_context["source"], chosen_context["interaction"], action="keep", reward=reward)

            if self._merge_bandit_log_enabled and self._merge_bandit_log_bandit_updates:
                try:
                    bandit_state_after = self.expert_bandit.get_state()
                except Exception:
                    bandit_state_after = None

            return self._build_decision_record(
                task_id=task_id, expert_id=expert_id,
                final_action=final_action,
                bandit_action=chosen_bandit_action, bandit_score=chosen_bandit_score,
                bandit_threshold=bandit_threshold, override_reason=override_reason,
                reason=reason,
                best_candidate=chosen_candidate, candidates_evaluated=candidates_evaluated,
                features=features, bandit_terms=bandit_terms,
                bandit_weights=bandit_weights_snap,
                safety=chosen_safety,
                context_vectors=context_vectors,
                diagnostics=chosen_ctx_diag,
                reward=reward, reward_details=reward_details,
                bandit_state_before=bandit_state_before, bandit_state_after=bandit_state_after,
            )

        # ── Model stock + bandit: single-candidate flow (existing) ──
        if self._merge_bandit_log_enabled and self._merge_bandit_log_candidate_bandit_scores:
            try:
                top_k_log = int(self._merge_bandit_candidate_bandit_scores_top_k)
            except Exception:
                top_k_log = 0
            cand_list = list(merge_candidates)[:top_k_log] if top_k_log > 0 else list(merge_candidates)
            scored: List[Dict[str, Any]] = []
            for cand in cand_list:
                cand_id = cand.get("expert_id")
                if cand_id is None:
                    continue
                try:
                    ctx_i = self._prepare_bandit_context(
                        new_expert_id=expert_id, existing_expert_id=cand_id,
                        task_id=task_id, val_loader=val_loader, training_results=training_results,
                    )
                    s_i = float(self.expert_bandit.score(ctx_i["source"], ctx_i["interaction"]))
                    explain_i = self.expert_bandit.explain_score(ctx_i["source"], ctx_i["interaction"]) if self._merge_bandit_log_bandit_score_terms else None
                    scored.append({
                        "expert_id": str(cand_id),
                        "similarity": float(cand.get("similarity", 0.0)),
                        "bandit_score": float(s_i),
                        "bandit_action": "merge" if s_i > self.expert_bandit.merge_threshold else "keep",
                        "bandit_explain": explain_i,
                    })
                except Exception:
                    continue
            if scored:
                self._log_merge_bandit_event({
                    "event": "candidate_bandit_scores",
                    "task_id": int(task_id),
                    "source_expert_id": str(expert_id),
                    "candidates_scored": scored,
                })

        context = self._prepare_bandit_context(
            new_expert_id=expert_id,
            existing_expert_id=best_candidate["expert_id"],
            task_id=task_id, val_loader=val_loader, training_results=training_results,
        )
        ctx_diag = context.get("diagnostics", {}) if isinstance(context, dict) else {}
        if not isinstance(ctx_diag, dict):
            ctx_diag = {}

        bandit_score: Optional[float] = None
        try:
            bandit_score = float(self.expert_bandit.score(context["source"], context["interaction"]))
        except Exception:
            bandit_score = None

        bandit_threshold = float(self.expert_bandit.merge_threshold)
        bandit_action = self.expert_bandit.recommend_action(context["source"], context["interaction"])

        bandit_explain: Optional[Dict[str, Any]] = None
        if self._merge_bandit_log_bandit_score_terms:
            try:
                bandit_explain = self.expert_bandit.explain_score(context["source"], context["interaction"])
            except Exception:
                bandit_explain = None

        ic = context["interaction"]
        feat_sim = float(ic[0]) if len(ic) > 0 else 0.0
        feat_ov = float(ic[1]) if len(ic) > 1 else 0.0
        feat_ang = float(ic[2]) if len(ic) > 2 else 0.0
        feat_forget = float(ic[3]) if len(ic) > 3 else 0.0
        feat_comp = float(ic[4]) if len(ic) > 4 else 0.0
        feat_tc = float(ic[5]) if len(ic) > 5 else 0.0
        features: Dict[str, float] = {
            "similarity": feat_sim,
            "overlap": feat_ov,
            "angle_score": feat_ang,
            "mixed_drop": feat_forget,
            "complexity_term": feat_comp,
            "task_count_term": feat_tc,
            "merge_signal": 0.4 * feat_sim + 0.3 * feat_ov + 0.3 * feat_ang,
        }

        bandit_terms: Optional[Dict[str, float]] = None
        if bandit_explain is not None and "terms" in bandit_explain:
            bandit_terms = bandit_explain["terms"]

        bandit_weights_snap: Optional[Dict[str, float]] = None
        if self._merge_bandit_log_bandit_weights:
            bandit_weights_snap = {str(k): float(v) for k, v in self.expert_bandit.weights.items()}

        context_vectors: Optional[Dict[str, List[float]]] = None
        if self._merge_bandit_log_context_vectors:
            try:
                context_vectors = {
                    "source": [float(x) for x in np.asarray(context["source"]).reshape(-1).tolist()],
                    "interaction": [float(x) for x in np.asarray(context["interaction"]).reshape(-1).tolist()],
                }
            except Exception:
                context_vectors = None

        safety_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {})
        safety_enabled = bool(safety_cfg.get("enabled", False))
        safety_mode = str(safety_cfg.get("mode", "proxy")).strip().lower()

        protect_raw = safety_cfg.get("protect", "source")
        protect = str(protect_raw).strip().lower()
        if protect not in ("source", "target", "both"):
            protect = "source"
        protect_source = protect in ("source", "both")
        protect_target = protect in ("target", "both")

        max_drop_pp = float(safety_cfg.get("max_source_drop_pp", 10.0))
        max_target_drop_pp = float(safety_cfg.get("max_target_drop_pp", 0.0) or 0.0)
        confirm_on_merge = bool(safety_cfg.get("confirm_on_merge", False))

        safety_record: Dict[str, Any] = {
            "enabled": safety_enabled,
            "mode": safety_mode,
            "protect": protect,
            "source_drop_pp": None,
            "source_limit_pp": max_drop_pp,
            "source_ok": True,
            "target_worst_drop_pp": None,
            "target_worst_dataset": None,
            "target_limit_pp": max_target_drop_pp,
            "target_ok": True,
            "other_worst_drop_pp": None,
            "other_worst_dataset": None,
            "other_ok": True,
            "would_block": False,
            "confirm_source_drop_pp": None,
            "confirm_target_drop_pp": None,
        }

        should_run_safety = bool(
            safety_enabled
            and (
                (protect_source and float(max_drop_pp) > 0.0)
                or (protect_target and float(max_target_drop_pp) > 0.0)
            )
        )

        eval_max_batches_opt: Optional[int] = None
        confirm_eval_opt: Optional[int] = None
        confirm_margin_pp: float = 0.0
        drop_pp: Optional[float] = None
        target_worst_drop_pp: Optional[float] = None

        if should_run_safety:
            eval_max_batches_raw = safety_cfg.get("eval_max_batches", None)
            try:
                if eval_max_batches_raw is None:
                    eval_max_batches = int(self.config["moe"]["expert_allocation"]["merge_bandit"].get("dev_max_batches", 3))
                else:
                    eval_max_batches = int(eval_max_batches_raw)
            except Exception:
                eval_max_batches = 3
            eval_max_batches_opt = None if eval_max_batches <= 0 else int(eval_max_batches)

            confirm_raw = safety_cfg.get("confirm_eval_max_batches", None)
            confirm_margin_pp = float(safety_cfg.get("confirm_margin_pp", 0.0) or 0.0)
            if confirm_raw is not None:
                try:
                    cv = int(confirm_raw)
                    confirm_eval_opt = None if cv <= 0 else int(cv)
                except Exception:
                    confirm_eval_opt = None

            if safety_mode in ("post_merge_full_moe", "full_moe", "routed"):
                tgt_full_moe = str(best_candidate["expert_id"]) if isinstance(best_candidate, dict) else None
                recompute_bg = bool(safety_cfg.get("recompute_background_stats", True))
                bg_mb = int(safety_cfg.get("bg_stats_max_batches", eval_max_batches_opt or 50) or 50)
                self._evaluate_candidate_safety_full_moe(
                    safety_record=safety_record,
                    new_expert_id=expert_id,
                    target_expert_id=tgt_full_moe,
                    source_task_id=task_id,
                    source_val_loader=val_loader,
                    protect_source=protect_source,
                    protect_target=protect_target,
                    max_source_drop_pp=max_drop_pp,
                    max_target_drop_pp=max_target_drop_pp,
                    eval_max_batches=eval_max_batches_opt,
                    recompute_background_stats=recompute_bg,
                    bg_stats_max_batches=bg_mb,
                )
            elif safety_mode in ("post_merge_eval", "post_merge", "actual", "hard"):
                if protect_source and float(max_drop_pp) > 0.0:
                    baseline_source_acc: Optional[float] = None
                    try:
                        baseline_source_acc = float(training_results.get("metrics", {}).get("accuracy", None))
                    except Exception:
                        baseline_source_acc = None
                    baseline_source_acc_full = baseline_source_acc

                    if eval_max_batches_opt is not None:
                        try:
                            _expert = self.moe_model.expert_manager.get_expert(expert_id)
                            if _expert is not None:
                                _cn = self.task_metadata[int(task_id)]["class_names"]
                                _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                                baseline_source_acc = float(self._evaluate_expert_only_accuracy_limited(
                                    _expert, val_loader, _cn, dataset_name=_ds, max_batches=eval_max_batches_opt,
                                ))
                        except Exception:
                            baseline_source_acc = baseline_source_acc_full

                    if baseline_source_acc is None:
                        try:
                            _expert = self.moe_model.expert_manager.get_expert(expert_id)
                            if _expert is not None:
                                _cn = self.task_metadata[int(task_id)]["class_names"]
                                _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                                baseline_source_acc = float(self._evaluate_expert_only_accuracy_limited(
                                    _expert, val_loader, _cn, dataset_name=_ds, max_batches=eval_max_batches_opt,
                                ))
                        except Exception:
                            baseline_source_acc = None

                    post_acc: Optional[float] = None
                    try:
                        post_acc = self._estimate_post_merge_source_accuracy(
                            new_expert_id=expert_id,
                            existing_expert_id=best_candidate["expert_id"],
                            task_id=task_id, val_loader=val_loader, max_batches=eval_max_batches_opt,
                        )
                    except Exception:
                        post_acc = None

                    if baseline_source_acc is not None and post_acc is not None:
                        drop_pp = max(0.0, (float(baseline_source_acc) - float(post_acc)) * 100.0)
                        safety_record["source_drop_pp"] = float(drop_pp)
                        safety_record["source_ok"] = float(drop_pp) <= float(max_drop_pp)

                if protect_target and float(max_target_drop_pp) > 0.0:
                    target_expert_id_str = str(best_candidate.get("expert_id")) if isinstance(best_candidate, dict) else None
                    target_expert = self.moe_model.expert_manager.get_expert(target_expert_id_str) if target_expert_id_str else None

                    if target_expert is not None and self._task_val_data_for_safety is not None and target_expert_id_str is not None:
                        target_tasks_raw = self.expert_to_tasks_mapping.get(target_expert_id_str, [])
                        try:
                            target_task_ids = sorted({int(t) for t in (target_tasks_raw or [])})
                        except Exception:
                            target_task_ids = []

                        target_worst_task_id: Optional[int] = None
                        target_worst_dataset: Optional[str] = None

                        for t in target_task_ids:
                            payload = self._task_val_data_for_safety.get(int(t))
                            if payload is None:
                                continue
                            t_val_loader, t_class_names_map, t_dataset = payload
                            try:
                                t_class_names = list(self.task_metadata[int(t)]["class_names"])
                            except Exception:
                                t_class_names = list(t_class_names_map) if t_class_names_map is not None else []
                            if not t_class_names:
                                continue
                            try:
                                baseline_t = float(self._evaluate_expert_only_accuracy_limited(
                                    target_expert, t_val_loader, t_class_names,
                                    dataset_name=str(t_dataset), max_batches=eval_max_batches_opt,
                                ))
                            except Exception:
                                continue
                            try:
                                post_t = self._estimate_post_merge_source_accuracy(
                                    new_expert_id=expert_id, existing_expert_id=target_expert_id_str,
                                    task_id=int(t), val_loader=t_val_loader, max_batches=eval_max_batches_opt,
                                )
                            except Exception:
                                post_t = None
                            if post_t is None:
                                continue
                            drop_t = max(0.0, (float(baseline_t) - float(post_t)) * 100.0)
                            if target_worst_drop_pp is None or float(drop_t) > float(target_worst_drop_pp):
                                target_worst_drop_pp = float(drop_t)
                                target_worst_task_id = int(t)
                                target_worst_dataset = str(t_dataset)

                        if target_worst_drop_pp is not None:
                            safety_record["target_worst_drop_pp"] = float(target_worst_drop_pp)
                            safety_record["target_worst_dataset"] = target_worst_dataset
                            safety_record["target_ok"] = float(target_worst_drop_pp) <= float(max_target_drop_pp)

                # Confirm eval
                should_confirm = False
                likely_merge = bool(
                    confirm_on_merge
                    and (bandit_score is not None)
                    and (float(bandit_score) > bandit_threshold)
                )
                if confirm_eval_opt is not None and confirm_eval_opt != eval_max_batches_opt:
                    if likely_merge:
                        should_confirm = True
                    elif (protect_source and drop_pp is not None and float(drop_pp) > float(max_drop_pp)):
                        should_confirm = (confirm_margin_pp <= 0.0) or (float(drop_pp) <= float(max_drop_pp) + float(confirm_margin_pp))
                    elif (protect_target and target_worst_drop_pp is not None and float(target_worst_drop_pp) > float(max_target_drop_pp)):
                        should_confirm = (confirm_margin_pp <= 0.0) or (float(target_worst_drop_pp) <= float(max_target_drop_pp) + float(confirm_margin_pp))

                if should_confirm:
                    if protect_source and float(max_drop_pp) > 0.0:
                        try:
                            _expert = self.moe_model.expert_manager.get_expert(expert_id)
                            _cn = self.task_metadata[int(task_id)]["class_names"]
                            _ds = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
                            baseline_confirm = float(self._evaluate_expert_only_accuracy_limited(
                                _expert, val_loader, _cn, dataset_name=_ds, max_batches=confirm_eval_opt,
                            )) if confirm_eval_opt is not None else baseline_source_acc_full
                            post_confirm = self._estimate_post_merge_source_accuracy(
                                new_expert_id=expert_id, existing_expert_id=best_candidate["expert_id"],
                                task_id=task_id, val_loader=val_loader, max_batches=confirm_eval_opt,
                            )
                            if baseline_confirm is not None and post_confirm is not None:
                                drop_pp = max(0.0, (float(baseline_confirm) - float(post_confirm)) * 100.0)
                                safety_record["source_drop_pp"] = float(drop_pp)
                                safety_record["source_ok"] = float(drop_pp) <= float(max_drop_pp)
                                safety_record["confirm_source_drop_pp"] = float(drop_pp)
                        except Exception:
                            pass

                    if (
                        protect_target
                        and float(max_target_drop_pp) > 0.0
                        and target_worst_task_id is not None
                        and self._task_val_data_for_safety is not None
                    ):
                        try:
                            t_payload = self._task_val_data_for_safety.get(int(target_worst_task_id))
                            _tgt_expert = self.moe_model.expert_manager.get_expert(target_expert_id_str)
                            if _tgt_expert is not None and t_payload is not None and target_expert_id_str is not None:
                                t_val_loader, t_class_names_map, t_dataset = t_payload
                                try:
                                    t_cn = list(self.task_metadata[int(target_worst_task_id)]["class_names"])
                                except Exception:
                                    t_cn = list(t_class_names_map) if t_class_names_map is not None else []
                                if t_cn:
                                    base_t_c = float(self._evaluate_expert_only_accuracy_limited(
                                        _tgt_expert, t_val_loader, t_cn, dataset_name=str(t_dataset), max_batches=confirm_eval_opt,
                                    ))
                                    post_t_c = self._estimate_post_merge_source_accuracy(
                                        new_expert_id=expert_id, existing_expert_id=target_expert_id_str,
                                        task_id=int(target_worst_task_id), val_loader=t_val_loader, max_batches=confirm_eval_opt,
                                    )
                                    if post_t_c is not None:
                                        target_worst_drop_pp = max(0.0, (float(base_t_c) - float(post_t_c)) * 100.0)
                                        safety_record["target_worst_drop_pp"] = float(target_worst_drop_pp)
                                        safety_record["target_ok"] = float(target_worst_drop_pp) <= float(max_target_drop_pp)
                                        safety_record["confirm_target_drop_pp"] = float(target_worst_drop_pp)
                        except Exception:
                            pass

                source_violation = bool(not safety_record["source_ok"])
                target_violation = bool(not safety_record["target_ok"])
                safety_record["would_block"] = bool(source_violation or target_violation)

            else:
                if protect_source and float(max_drop_pp) > 0.0:
                    gap: Optional[float] = ctx_diag.get("cross_coverage_gap")
                    if gap is None:
                        gap = float(context["interaction"][3])
                    if gap is not None:
                        gap_pp = float(gap) * 100.0
                        safety_record["source_drop_pp"] = gap_pp
                        safety_record["source_ok"] = gap_pp <= float(max_drop_pp)
                        safety_record["would_block"] = gap_pp > float(max_drop_pp)

        final_action = bandit_action
        override_reason: Optional[str] = None
        reason: Optional[str] = None

        if bandit_action == "merge" and safety_record["would_block"]:
            final_action = "keep"
            source_viol = not safety_record["source_ok"]
            target_viol = not safety_record["target_ok"]
            other_viol = not bool(safety_record.get("other_ok", True))
            mean_viol = not bool(safety_record.get("mean_ok", True))
            if source_viol and target_viol:
                override_reason = "safety_both"
            elif source_viol:
                override_reason = "safety_source"
            elif target_viol:
                override_reason = "safety_target"
            elif other_viol:
                override_reason = "safety_other"
            else:
                override_reason = "safety_mean"
            parts: List[str] = []
            if source_viol and safety_record["source_drop_pp"] is not None:
                parts.append(f"source drop {safety_record['source_drop_pp']:.1f}pp > {max_drop_pp:.1f}pp")
            if target_viol and safety_record["target_worst_drop_pp"] is not None:
                parts.append(f"target drop {safety_record['target_worst_drop_pp']:.1f}pp > {max_target_drop_pp:.1f}pp")
            if other_viol and safety_record.get("other_worst_drop_pp") is not None:
                parts.append(
                    f"other-task drop {safety_record['other_worst_drop_pp']:.1f}pp "
                    f"({safety_record.get('other_worst_dataset') or '?'}) > {float(safety_record.get('other_limit_pp', 0.0) or 0.0):.1f}pp"
                )
            if mean_viol and safety_record.get("mean_drop_pp") is not None:
                parts.append(f"mean drop {safety_record['mean_drop_pp']:.2f}pp > {float(safety_record.get('mean_limit_pp', 0.0) or 0.0):.2f}pp")
            reason = "Safety override (bandit wanted merge): " + " | ".join(parts)

        elif bandit_action == "keep":
            reason = "Bandit recommends keeping separate"

        bandit_state_before: Optional[Dict[str, Any]] = None
        bandit_state_after: Optional[Dict[str, Any]] = None
        reward: Optional[float] = None
        reward_details: Optional[Dict[str, Any]] = None

        if self._merge_bandit_log_enabled and self._merge_bandit_log_bandit_updates:
            try:
                bandit_state_before = self.expert_bandit.get_state()
            except Exception:
                bandit_state_before = None

        if final_action == "merge":
            merge_reward = self._estimate_merge_reward(
                new_expert_id=expert_id,
                existing_expert_id=best_candidate["expert_id"],
                task_id=task_id, val_loader=val_loader,
                baseline_source_accuracy=float(training_results["metrics"]["accuracy"]),
                max_source_drop=(max_drop_pp / 100.0) if (safety_enabled and protect_source and max_drop_pp > 0.0) else None,
                return_details=bool(self._merge_bandit_log_bandit_updates or self._merge_bandit_log_bandit_score_terms),
            )
            if isinstance(merge_reward, tuple) and len(merge_reward) == 2:
                merge_reward, reward_details = float(merge_reward[0]), merge_reward[1]
            reward = float(merge_reward)
            self.expert_bandit.update(context["source"], context["interaction"], action="merge", reward=reward)
        else:
            reward = float(training_results["metrics"]["accuracy"])
            reward_details = {"keep_reward_accuracy": reward}
            self.expert_bandit.update(context["source"], context["interaction"], action="keep", reward=reward)

        if self._merge_bandit_log_enabled and self._merge_bandit_log_bandit_updates:
            try:
                bandit_state_after = self.expert_bandit.get_state()
            except Exception:
                bandit_state_after = None

        return self._build_decision_record(
            task_id=task_id, expert_id=expert_id,
            final_action=final_action,
            bandit_action=bandit_action, bandit_score=bandit_score,
            bandit_threshold=bandit_threshold, override_reason=override_reason,
            reason=reason,
            best_candidate=best_candidate, candidates_evaluated=candidates_evaluated,
            features=features, bandit_terms=bandit_terms,
            bandit_weights=bandit_weights_snap,
            safety=safety_record,
            context_vectors=context_vectors,
            diagnostics=ctx_diag,
            reward=reward, reward_details=reward_details,
            bandit_state_before=bandit_state_before, bandit_state_after=bandit_state_after,
        )

    @torch.no_grad()
    def _evaluate_expert_only_accuracy_limited(
        self,
        expert: StudentModel,
        dev_loader: DataLoader,
        class_names: List[str],
        *,
        dataset_name: Optional[str] = None,
        max_batches: Optional[int] = None,
    ) -> float:
        expert.eval()
        correct = 0
        total = 0
        processed = 0

        text_prompts = self._format_dataset_prompts(str(dataset_name or ""), class_names)

        for batch in dev_loader:
            if max_batches is not None and processed >= int(max_batches):
                break
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                images, labels, _texts = batch
            elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(
                    "dev_loader must yield (images, labels) or (images, labels, texts) batches"
                )
            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = expert.zero_shot_classify(
                images,
                texts=text_prompts,
                use_template=False,
                output_attentions=False,
                return_intermediate_features=False,
            )

            probs = outputs.get("probs")
            if probs is None and outputs.get("logits_per_image") is not None:
                probs = F.softmax(outputs["logits_per_image"], dim=-1)
            if probs is None:
                image_embeds = F.normalize(outputs["image_embeds"], p=2, dim=-1)
                text_embeds = F.normalize(outputs["text_embeds"], p=2, dim=-1)
                sims = image_embeds @ text_embeds.t()
                probs = F.softmax(sims, dim=-1)

            preds = probs.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
            processed += 1

        return float(correct / total) if total > 0 else 0.0

    @torch.no_grad()
    def _estimate_post_merge_source_accuracy(
        self,
        *,
        new_expert_id: Union[str, int],
        existing_expert_id: Union[str, int],
        task_id: int,
        val_loader: DataLoader,
        max_batches: Optional[int] = None,
    ) -> Optional[float]:
        new_expert = self.moe_model.expert_manager.get_expert(new_expert_id)
        existing_expert = self.moe_model.expert_manager.get_expert(existing_expert_id)
        if new_expert is None or existing_expert is None:
            return None

        temp_expert = deepcopy(existing_expert)
        state_new = new_expert.state_dict()
        state_exist = existing_expert.state_dict()

        merged_state: Dict[str, torch.Tensor]

        if self.merge_strategy == "weight_averaging":
            existing_merge_count = self.moe_model.expert_manager.get_merge_count(existing_expert_id)
            num_experts_in_existing = existing_merge_count + 1
            alpha = num_experts_in_existing / (num_experts_in_existing + 1)
            merged_state = {}
            for k in state_exist.keys():
                if k in state_new and state_new[k].shape == state_exist[k].shape:
                    merged_state[k] = alpha * state_exist[k] + (1 - alpha) * state_new[k]
                else:
                    merged_state[k] = state_exist[k]

        elif self.merge_strategy == "model_stock":
            merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("model_stock", {})
            angle_threshold = float(merge_cfg.get("angle_threshold_deg", 60.0))
            eps = float(merge_cfg.get("eps", 1e-12))
            merged_state = {}
            angles: List[float] = []
            gammas: List[float] = []
            for k in state_exist.keys():
                w1 = state_exist[k]
                if not torch.is_floating_point(w1):
                    merged_state[k] = w1
                    continue
                if k not in state_new:
                    return None
                w2 = state_new[k]
                if w1.shape != w2.shape:
                    return None
                w0 = self._get_w0_for_param(existing_expert_id, k, w1.shape, w1.dtype)
                theta_deg, gamma = self._compute_model_stock_angle_and_gamma(w1, w2, eps)
                angles.append(theta_deg)
                gammas.append(gamma)
                w12 = 0.5 * (w1 + w2)
                merged_state[k] = gamma * w12 + (1.0 - gamma) * w0
            mean_angle = float(sum(angles) / max(len(angles), 1)) if angles else 180.0
            if mean_angle > angle_threshold:
                return None

        elif self.merge_strategy == "task_arithmetic":
            init_new = self.expert_initial_states.get(new_expert_id, {})
            init_exist = self.expert_initial_states.get(existing_expert_id, {})
            task_vec_new = {}
            task_vec_exist = {}
            for k, w in state_new.items():
                if k in init_new and init_new[k].shape == w.shape:
                    task_vec_new[k] = w - init_new[k]
            for k, w in state_exist.items():
                if k in init_exist and init_exist[k].shape == w.shape:
                    task_vec_exist[k] = w - init_exist[k]
            composed = {}
            keys = set(task_vec_new.keys()) | set(task_vec_exist.keys())
            for k in keys:
                dv1 = task_vec_new.get(k)
                dv2 = task_vec_exist.get(k)
                if dv1 is not None and dv2 is not None:
                    composed[k] = dv1 + dv2
                elif dv1 is not None:
                    composed[k] = dv1
                elif dv2 is not None:
                    composed[k] = dv2
            base_state = init_exist if init_exist else state_exist
            merged_state = {}
            for k, w in base_state.items():
                if k in composed and composed[k].shape == w.shape:
                    merged_state[k] = w + composed[k]
                else:
                    merged_state[k] = w

        elif self.merge_strategy == "nearswap":
            ns_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("nearswap", {})
            t_base = float(ns_cfg.get("t", 0.01))
            t_eff = t_base
            if bool(ns_cfg.get("t_decay_with_merge_count", True)):
                existing_merge_count = self.moe_model.expert_manager.get_merge_count(existing_expert_id)
                exponent = float(ns_cfg.get("t_decay_exponent", 0.4))
                t_eff = t_base / ((1.0 + float(existing_merge_count)) ** exponent)
            merged_state = self._nearswap_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                t=t_eff,
                eps=float(ns_cfg.get("eps", 1e-12)),
                per_tensor_scale=bool(ns_cfg.get("per_tensor_scale", True)),
                alpha=float(ns_cfg.get("alpha", 0.9)),
                include_text=bool(ns_cfg.get("include_text", True)),
                text_t_multiplier=float(ns_cfg.get("text_t_multiplier", 0.1)),
                include_logit_scales=str(ns_cfg.get("include_logit_scales", "source")),
                max_weight=float(ns_cfg.get("max_weight", 1.0)),
                log_stats=False,
                use_layer_buckets=bool(ns_cfg.get("use_layer_buckets", False)),
                early_ratio=float(ns_cfg.get("early_ratio", 0.4)),
                late_ratio=float(ns_cfg.get("late_ratio", 0.7)),
                bucket_multipliers=ns_cfg.get("bucket_multipliers", {"early": 0.5, "mid": 0.75, "late": 1.0}),
                projection_multipliers=ns_cfg.get("projection_multipliers", {"visual_projection": 1.0, "text_projection": 0.4}),
            )
        elif self.merge_strategy == "ties":
            ties_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("ties", {})
            merged_state = self._ties_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                density=float(ties_cfg.get("density", 0.5)),
                scaling_factor=float(ties_cfg.get("scaling_factor", 1.0)),
                include_text=bool(ties_cfg.get("include_text", True)),
                text_density_multiplier=float(ties_cfg.get("text_density_multiplier", 1.0)),
                include_logit_scales=str(ties_cfg.get("include_logit_scales", "source")),
                log_stats=False,
            )
        elif self.merge_strategy == "dare":
            dare_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare", {})
            merged_state = self._dare_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                drop_rate=float(dare_cfg.get("drop_rate", 0.1)),
                scaling_factor=float(dare_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dare_cfg.get("rescale", True)),
                include_text=bool(dare_cfg.get("include_text", True)),
                include_logit_scales=str(dare_cfg.get("include_logit_scales", "source")),
                seed=dare_cfg.get("seed", None),
                log_stats=False,
            )
        elif self.merge_strategy == "dare_ties":
            dt_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare_ties", {})
            merged_state = self._dare_ties_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                drop_rate=float(dt_cfg.get("drop_rate", 0.1)),
                density=float(dt_cfg.get("density", 0.5)),
                scaling_factor=float(dt_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dt_cfg.get("rescale", True)),
                include_text=bool(dt_cfg.get("include_text", True)),
                include_logit_scales=str(dt_cfg.get("include_logit_scales", "source")),
                seed=dt_cfg.get("seed", None),
                log_stats=False,
            )
        else:
            return None

        temp_expert.load_state_dict(merged_state, strict=False)
        class_names = self.task_metadata[int(task_id)]["class_names"]
        return float(
            self._evaluate_expert_only_accuracy_limited(
                temp_expert,
                val_loader,
                class_names,
                dataset_name=str(self.task_metadata.get(int(task_id), {}).get("dataset_name", "")),
                max_batches=max_batches,
            )
        )

    @torch.no_grad()
    def _evaluate_moe_routed_limited(
        self,
        *,
        task_id: Optional[int],
        val_loader: DataLoader,
        class_names: List[str],
        max_batches: Optional[int] = None,
    ) -> Optional[float]:
        """Full-MoE-forward (routed) accuracy on one task, optionally capped at
        ``max_batches`` batches.

        Mirrors ``CometEvaluator.evaluate_moe_only``'s forward (autoencoder gating →
        OOD/LLR → top-k routing → expert mixing) so the number is directly comparable
        to the headline routed metrics. Returns ``None`` if no samples were scored.
        """
        self.moe_model.eval()
        try:
            prior_k = (
                self.evaluator._get_eval_prior_k()
                if getattr(self, "evaluator", None) is not None
                else 1.0
            )
        except Exception:
            prior_k = 1.0

        correct = 0
        total = 0
        processed = 0
        for batch in val_loader:
            if max_batches is not None and processed >= int(max_batches):
                break
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                images, labels = batch[0], batch[1]
            else:
                raise ValueError("val_loader must yield (images, labels[, texts]) batches")
            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = self.moe_model(
                images,
                task_id=task_id,
                class_names=class_names,
                training=False,
                prior_k_eval=prior_k,
            )
            probs = outputs.get("probs")
            if probs is None and outputs.get("logits_per_image") is not None:
                probs = F.softmax(outputs["logits_per_image"], dim=-1)
            if probs is None:
                continue
            preds = probs.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
            processed += 1

        return float(correct / total) if total > 0 else None

    # Mutable autoencoder calibration state rewritten in place by merge / bg-stat recompute.
    # (Everything else on an AE — encoder/decoder weights, the shared teacher submodule — is
    # never mutated by a merge, so it needs no snapshot.)
    _AE_CALIB_ATTRS: Tuple[str, ...] = (
        "error_mean",
        "error_std",
        "background_error_mean",
        "background_error_std",
        "gating_temperature",
        "weights",
    )

    def _snapshot_ae_calibration(
        self,
        ae: Any,
        store: Dict[int, Tuple[Any, Dict[str, Any]]],
    ) -> None:
        """Record (object, {attr: cloned value}) for one AE's mutable calibration state.

        Recurses into ``GroupedAutoencoder`` members. Each distinct object is captured once
        (keyed by ``id``) so the str-/int-keyed dicts that alias the same AE share one entry.
        """
        if ae is None:
            return
        key = id(ae)
        if key in store:
            return
        state: Dict[str, Any] = {}
        for attr in self._AE_CALIB_ATTRS:
            if hasattr(ae, attr):
                val = getattr(ae, attr)
                state[attr] = val.detach().clone() if torch.is_tensor(val) else val
        store[key] = (ae, state)
        members = getattr(ae, "autoencoders", None)
        if members is not None:
            for member in members:
                self._snapshot_ae_calibration(member, store)

    def _restore_ae_calibration(
        self,
        store: Optional[Dict[int, Tuple[Any, Dict[str, Any]]]],
    ) -> None:
        """Restore in place the calibration state captured by :meth:`_snapshot_ae_calibration`."""
        if not store:
            return
        for ae, state in store.values():
            for attr, val in state.items():
                cur = getattr(ae, attr, None)
                if (
                    torch.is_tensor(val)
                    and torch.is_tensor(cur)
                    and cur.shape == val.shape
                    and cur.dtype == val.dtype
                    and cur.device == val.device
                ):
                    cur.copy_(val)
                else:
                    setattr(ae, attr, val.clone() if torch.is_tensor(val) else val)

    def _snapshot_moe_for_merge(
        self,
        *,
        source_id: Union[str, int],
        target_id: Union[str, int],
    ) -> Optional[Dict[str, Any]]:
        """Snapshot exactly the state a merge (``source_id`` → ``target_id``) mutates, so
        it can be undone after a hypothetical full-MoE post-merge evaluation.

        ``adapt_to_task`` only sets ``current_task_classes`` (no params/buffers), so the
        only weight mutation is ``target.load_state_dict``; the source module itself is
        never mutated (only deleted from the ModuleDict), so we keep a live reference.
        """
        em = self.moe_model.expert_manager
        target_expert = em.get_expert(target_id)
        source_expert = em.get_expert(source_id)
        if target_expert is None or source_expert is None:
            return None
        dsm = getattr(self.moe_model, "dense_sparse_manager", None)
        moe_aes = getattr(self.moe_model, "expert_autoencoders", None)

        # The merge mutates autoencoder CALIBRATION state in place (merge_expert_autoencoders ->
        # recalibrate_members rewrites gating_temperature; compute_background_statistics rewrites
        # background_error_mean/std on every AE). We must NOT deepcopy the AE objects: each holds
        # the shared frozen CLIP teacher as a submodule (moe.py: self.teacher_model = teacher_model),
        # so deepcopy would clone the entire teacher per expert (GPU OOM) and break the
        # shared-by-reference invariant. Instead snapshot only the mutable calibration buffers/attrs
        # (recursing into GroupedAutoencoder members) and restore them in place onto the ORIGINAL
        # objects; the dict snapshots are shallow so restore re-points to the original AEs.
        ae_calibration: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
        if isinstance(self.autoencoders, dict):
            for ae in self.autoencoders.values():
                self._snapshot_ae_calibration(ae, ae_calibration)
        if moe_aes is not None:
            for ae in moe_aes.values():
                self._snapshot_ae_calibration(ae, ae_calibration)
        autoencoders_snap = dict(self.autoencoders) if isinstance(self.autoencoders, dict) else None
        moe_aes_snap = dict(moe_aes) if moe_aes is not None else None

        return {
            "ae_calibration": ae_calibration,
            "source_id": source_id,
            "target_id": target_id,
            "source_module": source_expert,
            "source_classes": list(getattr(source_expert, "current_task_classes", []) or []),
            "target_state": {k: v.detach().clone() for k, v in target_expert.state_dict().items()},
            "target_classes": list(getattr(target_expert, "current_task_classes", []) or []),
            "experts_order": list(em.experts.keys()),
            "expert_metadata": deepcopy(em.expert_metadata),
            "task_to_expert": dict(em.task_to_expert),
            "class_to_task_id": dict(em.class_to_task_id),
            "expert_merge_counts": dict(em.expert_merge_counts),
            "trainer_task_to_expert": dict(self.task_to_expert_mapping),
            "trainer_expert_to_tasks": {k: list(v) for k, v in self.expert_to_tasks_mapping.items()},
            "autoencoders": autoencoders_snap,
            "moe_expert_autoencoders": moe_aes_snap,
            "bg_mean": getattr(dsm, "background_error_mean", None) if dsm is not None else None,
            "bg_std": getattr(dsm, "background_error_std", None) if dsm is not None else None,
        }

    def _restore_moe_from_snapshot(self, snap: Optional[Dict[str, Any]]) -> None:
        """Undo a merge applied for a hypothetical full-MoE post-merge evaluation."""
        if not snap:
            return
        em = self.moe_model.expert_manager
        source_id = snap["source_id"]
        target_id = snap["target_id"]

        # Restore target expert weights + class prompts (source module is untouched).
        target_expert = em.experts.get(target_id, None) if hasattr(em.experts, "get") else None
        if target_expert is None:
            target_expert = em.get_expert(target_id)
        if target_expert is not None:
            target_expert.load_state_dict(snap["target_state"], strict=False)
            target_expert.current_task_classes = list(snap["target_classes"])

        # Rebuild the ModuleDict in its original order, re-inserting the deleted source.
        rebuilt = nn.ModuleDict()
        for eid in snap["experts_order"]:
            if eid == source_id:
                module = snap["source_module"]
                module.current_task_classes = list(snap["source_classes"])
                rebuilt[eid] = module
            elif eid in em.experts:
                rebuilt[eid] = em.experts[eid]
        em.experts = rebuilt

        em.expert_metadata = snap["expert_metadata"]
        em.task_to_expert = snap["task_to_expert"]
        em.class_to_task_id = snap["class_to_task_id"]
        em.expert_merge_counts = snap["expert_merge_counts"]

        self.task_to_expert_mapping = snap["trainer_task_to_expert"]
        self.expert_to_tasks_mapping = defaultdict(
            list, {k: list(v) for k, v in snap["trainer_expert_to_tasks"].items()}
        )

        if snap["autoencoders"] is not None:
            self.autoencoders = snap["autoencoders"]
        if snap["moe_expert_autoencoders"] is not None:
            self.moe_model.expert_autoencoders = snap["moe_expert_autoencoders"]

        # Revert in-place AE calibration mutations on the (re-pointed) original objects.
        self._restore_ae_calibration(snap.get("ae_calibration"))

        dsm = getattr(self.moe_model, "dense_sparse_manager", None)
        if dsm is not None:
            dsm.background_error_mean = snap["bg_mean"]
            dsm.background_error_std = snap["bg_std"]

    @torch.no_grad()
    def _estimate_post_merge_full_moe_accuracy(
        self,
        *,
        new_expert_id: Union[str, int],
        existing_expert_id: Union[str, int],
        eval_task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        eval_task_ids: Optional[List[int]] = None,
        max_batches: Optional[int] = None,
        recompute_background_stats: bool = True,
        bg_stats_max_batches: int = 100,
    ) -> Optional[Dict[int, float]]:
        """Apply the real merge (``new_expert_id`` → ``existing_expert_id``) to the live
        MoE, run the **full routed forward** over the requested tasks, then **restore** the
        model to its pre-merge state.

        Returns ``{task_id: routed_accuracy}`` (only tasks that scored ≥1 sample), or
        ``None`` if either expert is missing. The model is always restored, even on error.
        """
        em = self.moe_model.expert_manager
        if em.get_expert(new_expert_id) is None or em.get_expert(existing_expert_id) is None:
            return None

        if eval_task_ids is None:
            eval_task_ids = sorted(int(t) for t in eval_task_data.keys())

        snap = self._snapshot_moe_for_merge(source_id=new_expert_id, target_id=existing_expert_id)
        if snap is None:
            return None

        accuracies: Dict[int, float] = {}
        try:
            # Apply the merge with the exact primitives the live training path uses.
            self._merge_experts(new_expert_id, existing_expert_id)
            em.increment_merge_count(existing_expert_id, new_expert_id)
            self.moe_model.merge_expert_autoencoders(new_expert_id, existing_expert_id)
            if isinstance(self.autoencoders, dict):
                self.autoencoders.pop(new_expert_id, None)

            # Recompute background statistics so OOD-aware routing reflects the merged AE.
            if (
                recompute_background_stats
                and bool(getattr(self, "use_autoencoder_gating", False))
                and getattr(self, "reference_image_loader", None) is not None
            ):
                merged_aes = self.moe_model.get_expert_autoencoders()
                if merged_aes:
                    try:
                        self.moe_model.dense_sparse_manager.compute_background_statistics(
                            merged_aes, self.reference_image_loader, max_batches=int(bg_stats_max_batches)
                        )
                    except Exception as e:
                        logger.warning(
                            "post-merge full-MoE eval: background-stat recompute failed (%s); "
                            "using prior stats",
                            e,
                        )

            for tid in eval_task_ids:
                payload = eval_task_data.get(int(tid))
                if payload is None:
                    continue
                val_loader, cn_map, _ds = payload
                try:
                    cn = list(self.task_metadata[int(tid)]["class_names"])
                except Exception:
                    cn = list(cn_map) if cn_map is not None else []
                if not cn:
                    continue
                acc = self._evaluate_moe_routed_limited(
                    task_id=int(tid),
                    val_loader=val_loader,
                    class_names=cn,
                    max_batches=max_batches,
                )
                if acc is not None:
                    accuracies[int(tid)] = float(acc)
        finally:
            self._restore_moe_from_snapshot(snap)

        return accuracies

    @torch.no_grad()
    def _evaluate_candidate_safety_full_moe(
        self,
        *,
        safety_record: Dict[str, Any],
        new_expert_id: Union[str, int],
        target_expert_id: Optional[Union[str, int]],
        source_task_id: int,
        source_val_loader: DataLoader,
        protect_source: bool,
        protect_target: bool,
        max_source_drop_pp: float,
        max_target_drop_pp: float,
        eval_max_batches: Optional[int],
        recompute_background_stats: bool = True,
        bg_stats_max_batches: int = 100,
    ) -> Dict[str, Any]:
        """Populate ``safety_record`` with **routed** (full-MoE-forward) source/target drops.

        Baselines are measured under routing on the unmutated model; post-merge accuracies
        come from :meth:`_estimate_post_merge_full_moe_accuracy` (single mutate → eval all
        pair tasks → restore). Mirrors the expert-only safety path's record fields.
        """
        safety_record["routed"] = True
        if target_expert_id is None:
            return safety_record

        cache = getattr(self, "_task_val_data_for_safety", None)

        # Assemble the pair's eval-task map (source primary task + all target tasks).
        eval_task_data: Dict[int, Tuple[DataLoader, List[str], str]] = {}
        src_cn = list(self.task_metadata.get(int(source_task_id), {}).get("class_names", []) or [])
        src_ds = str(self.task_metadata.get(int(source_task_id), {}).get("dataset_name", ""))
        eval_task_data[int(source_task_id)] = (source_val_loader, src_cn, src_ds)

        target_task_ids: List[int] = []
        try:
            target_task_ids = sorted({int(t) for t in (self.expert_to_tasks_mapping.get(target_expert_id, []) or [])})
        except Exception:
            target_task_ids = []
        if cache is not None:
            for t in target_task_ids:
                if int(t) in eval_task_data:
                    continue
                payload = cache.get(int(t))
                if payload is not None:
                    eval_task_data[int(t)] = payload

        safety_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("safety", {}) or {}
        max_mean_drop_pp = float(safety_cfg.get("max_mean_drop_pp", 0.0) or 0.0)
        enforce_mean_limit = bool(safety_cfg.get("enforce_mean_limit", False))
        mean_scope = str(safety_cfg.get("mean_scope", "members") or "members").strip().lower()
        if mean_scope not in MEAN_SCOPES:
            raise ValueError(f"merge_bandit.safety.mean_scope must be one of {MEAN_SCOPES}, got {mean_scope!r}")
        screen_all_seen = bool(safety_cfg.get("screen_all_seen_tasks", False))
        _other_raw = safety_cfg.get("max_other_drop_pp", None)
        max_other_drop_pp = float(max_target_drop_pp) if _other_raw is None else float(_other_raw or 0.0)
        other_task_ids: List[int] = []
        if screen_all_seen and cache is not None:
            # Every already-trained task outside the pair: a merge can change *their* routing too
            # (2026-10-06: seed 42 lost 4.6 pp on Caltech101 at a Cars → Pet merge the member-only screen passed).
            for tid in sorted(int(t) for t in cache.keys()):
                if tid >= int(source_task_id) or tid in eval_task_data:
                    continue
                payload = cache.get(int(tid))
                if payload is None:
                    continue
                eval_task_data[int(tid)] = payload
                other_task_ids.append(int(tid))

        # Pre-merge routed baselines (unmutated model), cached for this allocation decision.
        baselines: Dict[int, float] = {}
        for tid, (vl, cn_map, _ds) in eval_task_data.items():
            cn = list(self.task_metadata.get(int(tid), {}).get("class_names", []) or [])
            if not cn:
                cn = list(cn_map) if cn_map is not None else []
            if not cn:
                continue
            b = self._routed_baseline(task_id=int(tid), val_loader=vl, class_names=cn, max_batches=eval_max_batches)
            if b is not None:
                baselines[int(tid)] = float(b)

        # Consolidation init hint (needs the pre-merge routed target accuracy); consumed by _merge_experts.
        if self._consolidation_cfg() is not None:
            hint = self._compute_consolidation_init_hint(
                new_expert_id=new_expert_id,
                target_expert_id=target_expert_id,
                target_task_ids=target_task_ids,
                routed_baselines=baselines,
                eval_max_batches=eval_max_batches,
            )
            safety_record["consolidation_init"] = hint.get("init")
            safety_record["target_routing_gap_pp"] = hint.get("gap_pp")

        # Post-merge routed accuracies (single mutate [+ consolidation] → eval → restore).
        self._last_consolidation_diagnostics = None
        post = self._estimate_post_merge_full_moe_accuracy(
            new_expert_id=new_expert_id,
            existing_expert_id=target_expert_id,
            eval_task_data=eval_task_data,
            eval_task_ids=list(eval_task_data.keys()),
            max_batches=eval_max_batches,
            recompute_background_stats=recompute_background_stats,
            bg_stats_max_batches=bg_stats_max_batches,
        ) or {}
        if self._last_consolidation_diagnostics is not None:
            safety_record["consolidation"] = {
                k: v for k, v in self._last_consolidation_diagnostics.items() if k != "history"
            }

        safety_record.update(
            evaluate_routed_merge_drops(
                baselines=baselines,
                post=post,
                source_task_id=int(source_task_id),
                target_task_ids=target_task_ids,
                protect_source=protect_source,
                protect_target=protect_target,
                max_source_drop_pp=float(max_source_drop_pp),
                max_target_drop_pp=float(max_target_drop_pp),
                max_mean_drop_pp=max_mean_drop_pp,
                dataset_names={
                    int(t): str(self.task_metadata.get(int(t), {}).get("dataset_name", "")) for t in baselines
                },
                other_task_ids=other_task_ids,
                max_other_drop_pp=max_other_drop_pp,
                mean_scope=mean_scope,
                enforce_mean_limit=enforce_mean_limit,
            )
        )
        safety_record["routed_baselines"] = {str(k): float(v) for k, v in baselines.items()}
        safety_record["routed_post_merge"] = {str(k): float(v) for k, v in post.items()}
        logger.info(
            "🛡️ Routed safety %s → %s | Δpp per task %s | mean drop %s (limit %.2f, %s) | source %s/%.1f | target %s/%.1f"
            " | other %s/%.1f (%s) | screened %d | block=%s",
            new_expert_id, target_expert_id,
            {str(self.task_metadata.get(int(t), {}).get("dataset_name", t)): round(v, 2)
             for t, v in safety_record.get("per_task_delta_pp", {}).items()},
            f"{safety_record['mean_drop_pp']:.2f}" if safety_record.get("mean_drop_pp") is not None else "n/a",
            max_mean_drop_pp,
            mean_scope,
            f"{safety_record['source_drop_pp']:.2f}" if safety_record.get("source_drop_pp") is not None else "n/a",
            float(max_source_drop_pp),
            f"{safety_record['target_worst_drop_pp']:.2f}" if safety_record.get("target_worst_drop_pp") is not None else "n/a",
            float(max_target_drop_pp),
            f"{safety_record['other_worst_drop_pp']:.2f}" if safety_record.get("other_worst_drop_pp") is not None else "n/a",
            float(max_other_drop_pp),
            safety_record.get("other_worst_dataset") or "-",
            len(safety_record.get("screened_task_ids", []) or []),
            safety_record["would_block"],
        )
        return safety_record

    # ────────────────────────────────────────────────────────────────────────
    # Merge-then-consolidate operator (online port of the 2026-10-04 post-hoc recipe)
    # ────────────────────────────────────────────────────────────────────────
    def _consolidation_cfg(self) -> Optional[Dict[str, Any]]:
        """``merge_bandit.consolidation`` when enabled, else ``None`` (legacy weight-only merge)."""
        cfg = (
            self.config.get("moe", {})
            .get("expert_allocation", {})
            .get("merge_bandit", {})
            .get("consolidation", None)
        )
        if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
            return None
        return cfg

    def _clear_merge_consolidation_caches(self) -> None:
        """Drop per-decision state: consolidated weights, init hints and routed baselines."""
        self._consolidated_merge_cache = {}
        self._consolidation_init_hints = {}
        self._routed_baseline_cache = {}
        self._last_consolidation_diagnostics = None

    def _safety_eval_max_batches(self) -> Optional[int]:
        mb_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"]
        raw = (mb_cfg.get("safety", {}) or {}).get("eval_max_batches", None)
        try:
            value = int(mb_cfg.get("dev_max_batches", 3)) if raw is None else int(raw)
        except Exception:
            value = 3
        return None if value <= 0 else int(value)

    def _task_eval_payload(self, task_id: int) -> Optional[Tuple[DataLoader, List[str], str]]:
        """(val_loader, class_names, dataset_name) for a task from the per-run val cache."""
        cache = getattr(self, "_task_val_data_for_safety", None)
        if not isinstance(cache, dict):
            return None
        payload = cache.get(int(task_id))
        if payload is None:
            return None
        vl, cn_map, dsn = payload
        cn = list(self.task_metadata.get(int(task_id), {}).get("class_names", []) or []) or list(cn_map or [])
        return vl, cn, str(dsn)

    def _routed_baseline(
        self,
        *,
        task_id: int,
        val_loader: DataLoader,
        class_names: List[str],
        max_batches: Optional[int],
    ) -> Optional[float]:
        """Routed accuracy of the unmutated model on one task, cached for the current allocation decision."""
        key = (int(task_id), None if max_batches is None else int(max_batches))
        if key in self._routed_baseline_cache:
            return self._routed_baseline_cache[key]
        acc = self._evaluate_moe_routed_limited(
            task_id=int(task_id), val_loader=val_loader, class_names=list(class_names), max_batches=max_batches
        )
        if acc is not None:
            self._routed_baseline_cache[key] = float(acc)
        return acc

    @torch.no_grad()
    def _compute_consolidation_init_hint(
        self,
        *,
        new_expert_id: Union[str, int],
        target_expert_id: Union[str, int],
        target_task_ids: List[int],
        routed_baselines: Dict[int, float],
        eval_max_batches: Optional[int],
    ) -> Dict[str, Any]:
        """Decide the merged expert's init for ``new_expert_id → target_expert_id`` and remember it.

        ``auto``: the target's largest routing gap (expert-only − routed accuracy, pp) over its tasks picks
        the parent average (gap ≥ ``auto_init_gap_pp``: the merge doubles as a routing fix, Caltech+Cars) or
        the older expert's own weights (intact target, Food+Pets / DTD+MNIST).
        """
        cfg = self._consolidation_cfg() or {}
        init_mode = str(cfg.get("init", "auto")).strip().lower()
        gap_threshold = float(cfg.get("auto_init_gap_pp", 1.0))
        per_task: Dict[str, Dict[str, Optional[float]]] = {}
        gap_pp: Optional[float] = None
        if init_mode == "auto":
            target_expert = self.moe_model.expert_manager.get_expert(target_expert_id)
            for t in [int(x) for x in target_task_ids]:
                payload = self._task_eval_payload(t)
                routed = routed_baselines.get(int(t))
                if payload is None or routed is None or target_expert is None:
                    continue
                vl, cn, dsn = payload
                expert_only = float(
                    self._evaluate_expert_only_accuracy_limited(
                        target_expert, vl, cn, dataset_name=dsn, max_batches=eval_max_batches
                    )
                )
                gap = 100.0 * (expert_only - float(routed))
                per_task[str(t)] = {"routed": float(routed), "expert_only": expert_only, "gap_pp": gap}
                gap_pp = gap if gap_pp is None else max(gap_pp, gap)
        init = resolve_consolidation_init(init_mode, gap_pp, gap_threshold)
        hint = {"init": init, "gap_pp": gap_pp, "gap_threshold_pp": gap_threshold, "per_task": per_task}
        self._consolidation_init_hints[(str(new_expert_id), str(target_expert_id))] = hint
        logger.info(
            "🧩 Consolidation init for %s → %s: %s (target routing gap=%s pp, threshold=%.2f)",
            new_expert_id, target_expert_id, init,
            f"{gap_pp:.2f}" if gap_pp is not None else "n/a", gap_threshold,
        )
        return hint

    def _apply_merge_consolidation(
        self,
        *,
        source_id: Union[str, int],
        target_id: Union[str, int],
        parent_a: Optional[StudentModel],
        parent_b: Optional[StudentModel],
        target_task_ids: List[int],
    ) -> None:
        """Replace the weight-only merge result on ``target_id`` by the consolidated expert.

        Re-uses the weights produced during this decision's safety pass when available, so the real merge
        is exactly what the safety check scored and costs no second optimisation.
        """
        cfg = self._consolidation_cfg()
        if cfg is None:
            return
        key = (str(source_id), str(target_id))
        merged = self.moe_model.expert_manager.get_expert(target_id)
        if merged is None:
            raise RuntimeError(f"consolidation: target expert {target_id} is missing")
        merged.to(self.device)
        cached = self._consolidated_merge_cache.get(key)
        if cached is not None and bool(cfg.get("reuse_safety_pass_weights", True)):
            merged.load_state_dict(cached["state"], strict=False)
            merged.eval()
            diag = dict(cached["diagnostics"])
            diag["reused_cached_weights"] = True
            self._last_consolidation_diagnostics = diag
            logger.info(
                "♻️ Consolidated weights for %s → %s re-used from the safety pass (init=%s)",
                source_id, target_id, diag.get("init"),
            )
            return
        if parent_a is None or parent_b is None:
            raise RuntimeError("consolidation: frozen parent snapshots are required")
        if self.reference_image_loader is None:
            raise RuntimeError(
                "merge consolidation needs the reference image loader "
                "(knowledge_distillation.use_reference_distillation)"
            )
        if self._current_task_train_loader is None:
            raise RuntimeError("merge consolidation needs the current task's train loader (set by train_on_task)")

        hint = self._consolidation_init_hints.get(key)
        if hint is None:
            eval_mb = self._safety_eval_max_batches()
            baselines: Dict[int, float] = {}
            for t in target_task_ids:
                payload = self._task_eval_payload(int(t))
                if payload is None:
                    continue
                vl, cn, _dsn = payload
                b = self._routed_baseline(task_id=int(t), val_loader=vl, class_names=cn, max_batches=eval_mb)
                if b is not None:
                    baselines[int(t)] = float(b)
            hint = self._compute_consolidation_init_hint(
                new_expert_id=source_id, target_expert_id=target_id, target_task_ids=target_task_ids,
                routed_baselines=baselines, eval_max_batches=eval_mb,
            )
        init = str(hint["init"])
        if init == "average":
            merged.load_state_dict(average_state_dicts(parent_a.state_dict(), parent_b.state_dict()), strict=False)
        elif init == "target":
            merged.load_state_dict(parent_a.state_dict(), strict=False)
        elif init == "source":
            merged.load_state_dict(parent_b.state_dict(), strict=False)
        else:
            raise ValueError(f"unknown consolidation init {init!r}")

        diag = self._consolidate_merged_expert(merged, parent_a, parent_b, target_task_ids=target_task_ids, cfg=cfg)
        diag.update({
            "init": init,
            "target_routing_gap_pp": hint.get("gap_pp"),
            "reused_cached_weights": False,
            "source_expert_id": str(source_id),
            "target_expert_id": str(target_id),
        })
        self._consolidated_merge_cache[key] = {
            "state": {k: v.detach().clone().cpu() for k, v in merged.state_dict().items()},
            "diagnostics": diag,
        }
        self._last_consolidation_diagnostics = diag
        if self._merge_bandit_log_enabled:
            self._log_merge_bandit_event({"event": "merge_consolidation", "task_id": int(self.current_task_id), **diag})

    def _consolidate_merged_expert(
        self,
        merged: StudentModel,
        parent_a: StudentModel,
        parent_b: StudentModel,
        *,
        target_task_ids: List[int],
        cfg: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Train ``merged`` on the current task while distilling both frozen parents into it.

        Per iteration (current-task batch ``x_b`` with labels, reference batch ``x_r``):
        CE(merged(x_b)) + w_src·[image / soft-label / text distillation from parent B on x_b]
        + Σ_{t ∈ target tasks} w_ref·[image / soft-label distillation from parent A on x_r with task-t prompts]
        + w_txt·[text-embedding distillation on task-t prompts] (+ w_tad·kd_manager losses, default 0).
        No images of the absorbed (older) tasks are used.
        """
        task_b = int(self.current_task_id)
        meta_b = self.task_metadata.get(task_b, {})
        class_names_b = [str(c) for c in meta_b.get("class_names", [])]
        ds_b = str(meta_b.get("dataset_name", ""))
        if not class_names_b:
            raise RuntimeError(f"consolidation: no class names registered for current task {task_b}")
        prompts_b = self._format_dataset_prompts(ds_b, class_names_b)
        a_prompts: Dict[int, Tuple[List[str], str]] = {}
        for t in [int(x) for x in target_task_ids]:
            meta = self.task_metadata.get(int(t), {})
            cn = [str(c) for c in meta.get("class_names", [])]
            dsn = str(meta.get("dataset_name", ""))
            if cn:
                a_prompts[int(t)] = (self._format_dataset_prompts(dsn, cn), dsn)
        if not a_prompts:
            raise RuntimeError(f"consolidation: target tasks {target_task_ids} have no registered class names")

        iters = int(cfg.get("iters", 1000))
        lr = float(cfg.get("lr", 1e-5))
        weight_decay = float(cfg.get("weight_decay", 5e-4))
        w = {
            k: float(cfg.get(k, d))
            for k, d in (
                ("w_ce", 1.0), ("w_tad", 0.0), ("w_ref_img", 20.0), ("w_ref_logit", 20.0), ("w_txt", 20.0),
                ("w_src_img", 5.0), ("w_src_logit", 5.0), ("w_src_txt", 5.0),
            )
        }
        kd_temp = float(cfg.get("kd_temp", 2.0))
        log_every = max(1, int(cfg.get("log_every", 100)))
        train_cfg = self.config["training"]
        use_amp = bool(train_cfg.get("use_mixed_precision", True)) and self.device.type == "cuda"
        amp_dtype = (
            torch.bfloat16 if str(train_cfg.get("mixed_precision_dtype", "bfloat16")) == "bfloat16" else torch.float16
        )
        grad_clip = float(train_cfg.get("grad_clip", 1.0))
        kd_on = bool(
            w["w_tad"] > 0 and getattr(self, "kd_enabled", False) and getattr(self, "kd_manager", None) is not None
        )

        # Finished experts are frozen by the training loop; consolidation fine-tunes the whole merged expert
        # (as the post-hoc recipe did on checkpoint-loaded experts) and restores the flags afterwards.
        prev_requires_grad = [(p, bool(p.requires_grad)) for p in merged.parameters()]
        for p, _ in prev_requires_grad:
            p.requires_grad_(True)
        params = [p for p, _ in prev_requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, iters), eta_min=lr / 2.0)
        train_iter = self._infinite_batches(self._current_task_train_loader)
        ref_iter = self.reference_image_loader
        history: List[Dict[str, float]] = []
        t0 = time.time()
        logger.info(
            "🛠️ Consolidating merged expert: %d iterations on %s, preserving %s | weights %s",
            iters, ds_b, ",".join(v[1] for v in a_prompts.values()), {k: v for k, v in w.items() if v > 0},
        )
        merged.train()
        try:
            with torch.enable_grad():
                for it in range(iters):
                    batch = next(train_iter)
                    images_b = batch[0].to(self.device, non_blocking=True)
                    labels_b = batch[1].to(self.device, non_blocking=True)
                    ref_batch = next(ref_iter)
                    ref_imgs = (ref_batch[0] if isinstance(ref_batch, (list, tuple)) else ref_batch).to(
                        self.device, non_blocking=True
                    )
                    terms: Dict[str, torch.Tensor] = {}
                    with torch.autocast(device_type=self.device.type, enabled=use_amp, dtype=amp_dtype):
                        out_b = merged(images_b, class_names=prompts_b, use_template=False)
                        terms["ce"] = w["w_ce"] * F.cross_entropy(out_b["logits_per_image"].float(), labels_b)
                        if kd_on:
                            with torch.no_grad():
                                teacher_out = self.teacher_model(
                                    images_b, texts=prompts_b, use_template=False, output_attentions=False
                                )
                            kd_sum = None
                            for v in self.kd_manager.compute_loss(out_b, teacher_out).values():
                                if v is not None and torch.is_tensor(v) and v.requires_grad:
                                    kd_sum = v if kd_sum is None else kd_sum + v
                            if kd_sum is not None:
                                terms["tad"] = w["w_tad"] * kd_sum
                        if w["w_src_img"] > 0 or w["w_src_logit"] > 0 or w["w_src_txt"] > 0:
                            with torch.no_grad():
                                b_out = parent_b(images_b, class_names=prompts_b, use_template=False)
                            if w["w_src_img"] > 0:
                                terms["src_img"] = w["w_src_img"] * cos_loss(out_b["image_embeds"], b_out["image_embeds"])
                            if w["w_src_logit"] > 0:
                                terms["src_logit"] = w["w_src_logit"] * kl_soft(
                                    out_b["logits_per_image"], b_out["logits_per_image"], kd_temp
                                )
                            if w["w_src_txt"] > 0:
                                terms["src_txt"] = w["w_src_txt"] * cos_loss(out_b["text_embeds"], b_out["text_embeds"])
                        for t, (prompts_a, _dsn) in a_prompts.items():
                            with torch.no_grad():
                                a_ref = parent_a(ref_imgs, class_names=prompts_a, use_template=False)
                            w_ref = merged(ref_imgs, class_names=prompts_a, use_template=False)
                            if w["w_ref_img"] > 0:
                                terms[f"ref_img_{t}"] = w["w_ref_img"] * cos_loss(w_ref["image_embeds"], a_ref["image_embeds"])
                            if w["w_ref_logit"] > 0:
                                terms[f"ref_logit_{t}"] = w["w_ref_logit"] * kl_soft(
                                    w_ref["logits_per_image"], a_ref["logits_per_image"], kd_temp
                                )
                            if w["w_txt"] > 0:
                                terms[f"txt_{t}"] = w["w_txt"] * cos_loss(w_ref["text_embeds"], a_ref["text_embeds"])
                        loss = sum(terms.values())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(params, grad_clip)
                    optimizer.step()
                    scheduler.step()
                    if it == 0 or (it + 1) % log_every == 0 or it + 1 == iters:
                        rec = {"iter": it + 1, "loss": float(loss.item()), **{k: float(v.item()) for k, v in terms.items()}}
                        history.append(rec)
                        logger.info(
                            "   consolidate %d/%d | loss=%.4f | %s | %.0fs",
                            it + 1, iters, rec["loss"],
                            " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k not in ("iter", "loss")),
                            time.time() - t0,
                        )
        finally:
            for p, flag in prev_requires_grad:
                p.requires_grad_(flag)
        merged.eval()
        self.moe_model.eval()
        del optimizer, scheduler, train_iter
        diag: Dict[str, Any] = {
            "iters": iters,
            "seconds": float(time.time() - t0),
            "current_task": ds_b,
            "target_tasks": [v[1] for v in a_prompts.values()],
            "history": history,
        }
        if bool(cfg.get("diag", True)):
            diag_mb_raw = cfg.get("diag_max_batches", None)
            diag_mb = self._safety_eval_max_batches() if diag_mb_raw is None else (
                None if int(diag_mb_raw) <= 0 else int(diag_mb_raw)
            )
            expert_only: Dict[str, float] = {}
            with torch.no_grad():
                for t in sorted({task_b, *[int(x) for x in a_prompts.keys()]}):
                    payload = self._task_eval_payload(int(t))
                    if payload is None:
                        continue
                    vl, cn, dsn = payload
                    expert_only[dsn] = float(
                        self._evaluate_expert_only_accuracy_limited(merged, vl, cn, dataset_name=dsn, max_batches=diag_mb)
                    )
            diag["expert_only_after"] = expert_only
            logger.info(
                "   consolidated expert-only accuracy: %s (%.0fs)",
                "  ".join(f"{k}={100 * v:.2f}" for k, v in expert_only.items()), time.time() - t0,
            )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return diag

    @staticmethod
    def _infinite_batches(loader: DataLoader):
        while True:
            for batch in loader:
                yield batch

    def _log_merge_decision_summary(
        self,
        expert_id: Union[str, int],
        task_id: int,
        decision: Dict[str, Any],
        *,
        experts_before: int,
        experts_after: int,
    ) -> None:
        """Print a concise, structured summary of the merge/keep decision."""
        action = str(decision.get("action", "?")).upper()
        reason = decision.get("reason")
        diag = decision.get("diagnostics") or {}
        bandit_score = diag.get("bandit_score", decision.get("bandit_score"))
        bandit_action = diag.get("bandit_action")
        override_reason = diag.get("override_reason")
        best_cand = decision.get("best_candidate") or decision.get("merge_with")
        candidates = decision.get("candidates_evaluated") or []

        ds_name: Optional[str] = None
        try:
            ds_name = str(self.config.get("continual_learning", {}).get("datasets", [])[int(task_id)])
        except Exception:
            ds_name = None
        header_task = f"Task {task_id}" + (f" ({ds_name})" if ds_name else "")

        lines: List[str] = []
        sep = "─" * 62

        lines.append(f"┌{sep}┐")
        if action == "MERGE":
            target_id = decision.get("merge_with", "?")
            lines.append(f"│ {action}  │ {header_task}  │  {expert_id} → {target_id}")
        else:
            lines.append(f"│ {action}  │ {header_task}  │  {expert_id} stays separate")

        if override_reason:
            lines.append(f"│ Override: {override_reason} (bandit wanted {bandit_action})")
        elif reason:
            lines.append(f"│ Reason: {reason}")

        lines.append(f"├{'─' * 62}┤")

        threshold = diag.get("bandit_merge_threshold")
        if threshold is None:
            try:
                threshold = float(self.expert_bandit.merge_threshold)
            except Exception:
                threshold = None
        if bandit_score is not None and threshold is not None:
            cmp = ">" if float(bandit_score) > float(threshold) else "≤"
            margin = abs(float(bandit_score) - float(threshold))
            lines.append(f"│ Bandit: {float(bandit_score):.3f} {cmp} {float(threshold):.3f} (margin={margin:.3f})")

        feat_sim = diag.get("feat_similarity")
        feat_ov = diag.get("feat_overlap")
        feat_ang = diag.get("feat_angle_score")
        merge_sig = diag.get("merge_signal")
        feat_forget = diag.get("feat_forgetting_proxy")
        feat_comp = diag.get("feat_complexity_term")

        if any(v is not None for v in [feat_sim, feat_ov, merge_sig]):
            p1: List[str] = []
            if feat_sim is not None:
                p1.append(f"Sim={float(feat_sim):.3f}")
            if feat_ov is not None:
                p1.append(f"Ov={float(feat_ov):.3f}")
            if feat_ang is not None:
                p1.append(f"Ang={float(feat_ang):.3f}")
            if merge_sig is not None:
                p1.append(f"Sig={float(merge_sig):.3f}")
            lines.append(f"│ Features: {', '.join(p1)}")
            p2: List[str] = []
            if feat_forget is not None:
                p2.append(f"Forget={float(feat_forget):.3f}")
            if feat_comp is not None:
                p2.append(f"Cmplx={float(feat_comp):.3f}")
            if p2:
                lines.append(f"│          {', '.join(p2)}")

        safety_enabled = diag.get("safety_enabled", False)
        src_drop = diag.get("safety_post_merge_drop_pp")
        src_max = diag.get("safety_max_drop_pp")
        tgt_worst = diag.get("safety_target_worst_drop_pp")
        tgt_max = diag.get("safety_max_target_drop_pp")
        tgt_ds = diag.get("safety_target_worst_dataset")

        if safety_enabled and (src_drop is not None or tgt_worst is not None):
            lines.append(f"├{'─' * 62}┤")
            if src_drop is not None:
                src_ok = "✓" if (src_max is not None and float(src_drop) <= float(src_max)) else "✗"
                lines.append(f"│ Source:  {float(src_drop):.1f}pp / {float(src_max):.1f}pp limit {src_ok}")
            if tgt_worst is not None:
                tgt_ok = "✓" if (tgt_max is not None and float(tgt_worst) <= float(tgt_max)) else "✗"
                tgt_label = f"Target ({tgt_ds})" if tgt_ds else "Target"
                lines.append(f"│ {tgt_label}: {float(tgt_worst):.1f}pp / {float(tgt_max):.1f}pp limit {tgt_ok}")
            other_worst = diag.get("safety_other_worst_drop_pp")
            if other_worst is not None:
                other_ds = diag.get("safety_other_worst_dataset")
                other_max = diag.get("safety_other_limit_pp")
                other_ok = "✓" if bool(diag.get("safety_other_ok", True)) else "✗"
                other_label = f"Other ({other_ds})" if other_ds else "Other"
                lines.append(f"│ {other_label}: {float(other_worst):.1f}pp / {float(other_max or 0.0):.1f}pp limit {other_ok}")
            mean_drop = diag.get("safety_mean_drop_pp")
            mean_max = diag.get("safety_max_mean_drop_pp")
            if mean_drop is not None:
                # the record's own verdict honours enforce_mean_limit (0.0 / negative limits can be binding)
                _mean_ok_rec = diag.get("safety_mean_ok")
                if _mean_ok_rec is None:
                    mean_live = mean_max is not None and float(mean_max) > 0.0
                    _mean_ok_rec = (not mean_live) or float(mean_drop) <= float(mean_max)
                mean_ok = "✓" if bool(_mean_ok_rec) else "✗"
                lines.append(f"│ Mean:    {float(mean_drop):.2f}pp drop / {float(mean_max or 0.0):.2f}pp limit {mean_ok}")
            consol_init = diag.get("consolidation_init")
            if consol_init:
                lines.append(f"│ Consolidation init: {consol_init}")

        lines.append(f"├{'─' * 62}┤")
        n_cands = len(candidates)
        n_passed = sum(1 for c in candidates if c.get("passed_threshold", False))
        lines.append(f"│ Experts: {experts_before} → {experts_after}  │  Candidates: {n_cands} eval, {n_passed} passed")

        if isinstance(best_cand, dict):
            cp: List[str] = [f"id={best_cand.get('expert_id', '?')}"]
            if best_cand.get("similarity") is not None:
                cp.append(f"sim={float(best_cand['similarity']):.3f}")
            if best_cand.get("mean_angle") is not None:
                cp.append(f"angle={float(best_cand['mean_angle']):.1f}°")
            lines.append(f"│ Best: {', '.join(cp)}")

        lines.append(f"└{sep}┘")
        logger.info("Merge decision summary:\n%s", "\n".join(lines))

    def _execute_allocation_decision(
        self,
        expert_id: Union[str, int],
        task_id: int,
        allocation_decision: Dict[str, Any],
    ) -> Union[str, int]:
        self.current_task_id = int(task_id)
        experts_before = self.moe_model.expert_manager.num_experts

        if allocation_decision["action"] == "keep":
            self._log_merge_decision_summary(
                expert_id, task_id, allocation_decision,
                experts_before=experts_before,
                experts_after=experts_before,
            )
            return expert_id

        elif allocation_decision["action"] == "merge":
            target_expert_id = allocation_decision["merge_with"]

            self._merge_experts(expert_id, target_expert_id)

            self.moe_model.expert_manager.increment_merge_count(target_expert_id, expert_id)

            self.moe_model.merge_expert_autoencoders(expert_id, target_expert_id)

            if expert_id in self.autoencoders:
                self.autoencoders.pop(expert_id)

            if self.use_autoencoder_gating and self.reference_image_loader is not None:
                merged_autoencoders = self.moe_model.get_expert_autoencoders()
                if merged_autoencoders:
                    logger.info("🔄 Recomputing background statistics after autoencoder merge...")
                    self.moe_model.dense_sparse_manager.compute_background_statistics(
                        merged_autoencoders,
                        self.reference_image_loader,
                        max_batches=100
                    )
                    logger.info("✅ Background statistics updated for merged autoencoder")

            experts_after = self.moe_model.expert_manager.num_experts
            self._log_merge_decision_summary(
                expert_id, task_id, allocation_decision,
                experts_before=experts_before,
                experts_after=experts_after,
            )

            return target_expert_id

        else:
            raise ValueError(f"Unknown allocation action: {allocation_decision['action']}")

    def _compute_base_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if "logits_per_image" not in outputs:
            raise ValueError("logits_per_image not found in outputs; ensure StudentModel.forward is called with class names to produce class logits.")
        logits = outputs["logits_per_image"]
        return F.cross_entropy(logits, labels)

    def _get_w0_for_param(
        self,
        expert_id: Union[str, int],
        key: str,
        expected_shape: torch.Size,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        init_state = self.expert_initial_states.get(expert_id, None)
        if init_state is None or key not in init_state:
            raise ValueError(f"Initial weights w0 for expert {expert_id} not found for parameter '{key}'.")
        w0 = init_state[key]
        if w0.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for parameter '{key}' when fetching w0: expected {expected_shape}, got {w0.shape}"
            )
        if not torch.is_floating_point(w0):
            raise ValueError(f"Non-floating parameter '{key}' encountered for w0.")
        return w0.to(device=self.device, dtype=dtype)

    def _compute_model_stock_angle_and_gamma(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
    ) -> Tuple[float, float]:

        a = w1.reshape(-1).to(dtype=torch.float32, device="cpu")
        b = w2.reshape(-1).to(dtype=torch.float32, device="cpu")
        denom = (a.norm(p=2) * b.norm(p=2)) + eps
        cos_theta = torch.clamp((a @ b) / denom, -1.0, 1.0).item()
        theta = float(np.degrees(np.arccos(cos_theta)))
        gamma = float((2.0 * cos_theta) / (1.0 + cos_theta + eps))
        return theta, gamma

    def _evaluate_expert(
        self,
        expert: StudentModel,
        data_loader: DataLoader,
        class_names: List[str],
        *,
        dataset_name: Optional[str] = None,
    ) -> Dict[str, float]:
        expert.eval()
        correct = 0
        total = 0

        text_prompts = self._format_dataset_prompts(str(dataset_name or ""), class_names)

        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    images, labels, _texts = batch
                elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                    images, labels = batch
                else:
                    raise ValueError(
                        "data_loader must yield (images, labels) or (images, labels, texts) batches"
                    )

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = expert.zero_shot_classify(
                    images,
                    texts=text_prompts,
                    use_template=False,
                    output_attentions=False,
                    return_intermediate_features=False,
                )
                probs = outputs.get("probs")
                if probs is None and outputs.get("logits_per_image") is not None:
                    probs = F.softmax(outputs["logits_per_image"], dim=-1)
                if probs is None:
                    raise ValueError("Expert evaluation: missing probs/logits_per_image in outputs")

                predictions = probs.argmax(dim=-1)
                correct += int((predictions == labels).sum().item())
                total += int(labels.size(0))

        accuracy = correct / total if total > 0 else 0.0

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }

    def _calculate_expert_similarity(
        self,
        expert1: StudentModel,
        expert2: StudentModel,
        val_loader: DataLoader,
        task_id: int,
        *,
        return_components: bool = False,
    ) -> Union[float, Tuple[float, Dict[str, Any]]]:
        class_names = self.task_metadata[task_id]["class_names"]

        ds_name = str(self.task_metadata.get(int(task_id), {}).get("dataset_name", ""))
        acc1 = self._evaluate_expert(expert1, val_loader, class_names, dataset_name=ds_name)["accuracy"]
        acc2 = self._evaluate_expert(expert2, val_loader, class_names, dataset_name=ds_name)["accuracy"]
        cross_perf = float((acc1 + acc2) / 2.0)

        weights_raw: Dict[str, Any] = getattr(
            self,
            "merge_similarity_weights",
            {"cross_perf": 1.0, "centroid_sim": 1.0, "gating_corr": 1.0},
        )
        w_cross = max(0.0, float(weights_raw.get("cross_perf", 1.0)))
        w_centroid = max(0.0, float(weights_raw.get("centroid_sim", 1.0)))
        w_gating = max(0.0, float(weights_raw.get("gating_corr", 1.0)))

        max_batches_cfg = int(getattr(self, "merge_similarity_max_batches", 2))
        max_batches = max(0, int(max_batches_cfg))
        warmup_tasks = int(getattr(self, "merge_similarity_gating_corr_warmup_tasks", 0))
        use_gating_corr_cfg = bool(getattr(self, "merge_similarity_use_gating_corr", True))

        compute_centroid = (w_centroid > 0.0) and (max_batches > 0)
        gating_corr_enabled = (
            (w_gating > 0.0)
            and use_gating_corr_cfg
            and (int(task_id) >= int(warmup_tasks))
            and (max_batches > 0)
        )

        centroid_sum_1: Optional[torch.Tensor] = None
        centroid_sum_2: Optional[torch.Tensor] = None
        total_count = 0
        gating_w_1: List[float] = []
        gating_w_2: List[float] = []

        experts_dict = self.moe_model.expert_manager.experts
        id1 = next((k for k, v in experts_dict.items() if v is expert1), None)
        id2 = next((k for k, v in experts_dict.items() if v is expert2), None)
        all_ids = list(experts_dict.keys())
        idx1 = all_ids.index(id1) if id1 in all_ids else -1
        idx2 = all_ids.index(id2) if id2 in all_ids else -1

        if compute_centroid or gating_corr_enabled:
            processed_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                        images = batch[0]
                    else:
                        images = batch

                    images = images.to(self.device)

                    if compute_centroid:
                        out1 = expert1(
                            images,
                            class_names=class_names,
                            output_attentions=False,
                            return_intermediate_features=False,
                        )
                        out2 = expert2(
                            images,
                            class_names=class_names,
                            output_attentions=False,
                            return_intermediate_features=False,
                        )

                        emb1 = out1["image_embeds"]
                        emb2 = out2["image_embeds"]

                        centroid_sum_1 = (
                            emb1.sum(dim=0)
                            if centroid_sum_1 is None
                            else centroid_sum_1 + emb1.sum(dim=0)
                        )
                        centroid_sum_2 = (
                            emb2.sum(dim=0)
                            if centroid_sum_2 is None
                            else centroid_sum_2 + emb2.sum(dim=0)
                        )
                        total_count += int(emb1.size(0))

                    if gating_corr_enabled:
                        try:
                            gw = self.moe_model._compute_gating_weights(images)
                            if idx1 >= 0 and idx1 < gw.size(1):
                                gating_w_1.extend([float(x) for x in gw[:, idx1].detach().cpu().tolist()])
                            if idx2 >= 0 and idx2 < gw.size(1):
                                gating_w_2.extend([float(x) for x in gw[:, idx2].detach().cpu().tolist()])
                        except Exception:
                            pass

                    processed_batches += 1
                    if processed_batches >= max_batches:
                        break

        centroid_sim = 0.0
        if compute_centroid and total_count > 0 and centroid_sum_1 is not None and centroid_sum_2 is not None:
            c1 = F.normalize(centroid_sum_1 / float(total_count), p=2, dim=-1)
            c2 = F.normalize(centroid_sum_2 / float(total_count), p=2, dim=-1)
            centroid_sim = float(F.cosine_similarity(c1.unsqueeze(0), c2.unsqueeze(0)).item())

        gating_corr = 0.0
        if gating_corr_enabled and len(gating_w_1) > 1 and len(gating_w_2) > 1 and len(gating_w_1) == len(gating_w_2):
            x = torch.tensor(gating_w_1, dtype=torch.float32)
            y = torch.tensor(gating_w_2, dtype=torch.float32)
            x = x - x.mean()
            y = y - y.mean()
            denom = (x.std(unbiased=False) * y.std(unbiased=False)).clamp_min(1e-12)
            gating_corr = float((x * y).mean() / denom)

        denom_w = w_cross + (w_centroid if compute_centroid else 0.0) + (w_gating if gating_corr_enabled else 0.0)
        combined_raw = (
            (w_cross * cross_perf)
            + ((w_centroid * centroid_sim) if compute_centroid else 0.0)
            + ((w_gating * gating_corr) if gating_corr_enabled else 0.0)
        ) / denom_w if denom_w > 0.0 else 0.0

        combined = float(max(-1.0, min(1.0, float(combined_raw))))
        if not return_components:
            return combined
        return (
            combined,
            {
                "cross_perf": float(cross_perf),
                "centroid_sim": float(centroid_sim),
                "gating_corr": float(gating_corr),
                "gating_corr_enabled": bool(gating_corr_enabled),
                "max_batches": int(max_batches),
                "weights": {
                    "cross_perf": float(w_cross),
                    "centroid_sim": float(w_centroid),
                    "gating_corr": float(w_gating),
                },
                "combined_raw": float(combined_raw),
                "combined": float(combined),
            },
        )

    def _prepare_bandit_context(
        self,
        new_expert_id: Union[str, int],
        existing_expert_id: Union[str, int],
        task_id: int,
        val_loader: DataLoader,
        training_results: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        source_context = np.array([
            training_results["metrics"]["accuracy"],
            0.9,
            0.1,
        ])

        new_expert = self.moe_model.expert_manager.get_expert(new_expert_id)
        existing_expert = self.moe_model.expert_manager.get_expert(existing_expert_id)

        similarity = self._calculate_expert_similarity(new_expert, existing_expert, val_loader, task_id)

        new_id_int = int(str(new_expert_id).replace('expert_', ''))
        existing_id_int = int(str(existing_expert_id).replace('expert_', ''))

        dense_sparse_mgr = self.moe_model.dense_sparse_manager
        gating_overlap = dense_sparse_mgr.compute_expert_overlap(new_id_int, existing_id_int)
        new_usage = dense_sparse_mgr.get_expert_usage_stats(new_id_int)
        existing_usage = dense_sparse_mgr.get_expert_usage_stats(existing_id_int)

        complementarity = 1.0 - gating_overlap

        angle_score = 1.0
        _strategies_with_angle = ("model_stock", "ties", "dare", "dare_ties")
        if self.merge_strategy in _strategies_with_angle:
            if self.merge_strategy == "model_stock":
                merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("model_stock", {})
            else:
                merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get(self.merge_strategy, {})
            angle_threshold = float(merge_cfg.get("angle_threshold_deg", 60.0))
            eps = float(merge_cfg.get("eps", 1e-12))
            angles: List[float] = []
            exist_state = existing_expert.state_dict()
            new_state = new_expert.state_dict()
            for k, w1 in exist_state.items():
                if not torch.is_floating_point(w1):
                    continue
                if k not in new_state:
                    continue
                w2 = new_state[k]
                if w1.shape != w2.shape:
                    continue
                theta_deg, _ = self._compute_model_stock_angle_and_gamma(w1, w2, eps)
                angles.append(theta_deg)
            if angles:
                mean_angle = float(sum(angles) / len(angles))
                angle_score = max(0.0, 1.0 - (mean_angle / angle_threshold))
                angle_score = min(1.0, angle_score)

        mb_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"]
        features_cfg = mb_cfg.get("features", {})
        use_similarity = bool(features_cfg.get("use_similarity", True))
        use_overlap = bool(features_cfg.get("use_overlap", True))
        use_angle = bool(features_cfg.get("use_angle", True))
        use_mixed_logits = bool(features_cfg.get("use_mixed_logits", True))
        use_cross_gap = bool(features_cfg.get("use_cross_coverage_gap", True))

        mixed_drop = 0.0
        mixed_logits_drop = 0.0
        acc_existing_on_task: Optional[float] = None
        acc_new_on_task: Optional[float] = None
        cross_coverage_gap: Optional[float] = None

        if use_cross_gap:
            try:
                acc_new_on_task = float(training_results["metrics"]["accuracy"])
            except Exception:
                acc_new_on_task = None

            try:
                max_batches = int(mb_cfg["dev_max_batches"])
                processed = 0
                correct = 0
                total = 0
                existing_expert.eval()
                with torch.no_grad():
                    for images, labels, texts in val_loader:
                        if processed >= max_batches:
                            break
                        images = images.to(self.device)
                        labels = labels.to(self.device)
                        outputs = existing_expert(images, texts)
                        image_embeds = F.normalize(outputs["image_embeds"], p=2, dim=-1)
                        text_embeds = F.normalize(outputs["text_embeds"], p=2, dim=-1)
                        similarity_logits = image_embeds @ text_embeds.t()
                        preds = similarity_logits.argmax(dim=-1)
                        correct += (preds == labels).sum().item()
                        total += labels.size(0)
                        processed += 1
                acc_existing_on_task = float(correct / total) if total > 0 else 0.0
            except Exception:
                acc_existing_on_task = None

            if acc_new_on_task is not None and acc_existing_on_task is not None:
                cross_coverage_gap = max(0.0, float(acc_new_on_task) - float(acc_existing_on_task))

        if use_mixed_logits:
            try:
                class_names = self.task_metadata[task_id]["class_names"]
                mix = self._evaluate_mixed_logits_accuracy(existing_expert, new_expert, val_loader, class_names, max_batches=int(mb_cfg['dev_max_batches']))
                mixed_logits_drop = float(mix.get("drop", 0.0))
            except Exception:
                mixed_logits_drop = 0.0

        if use_cross_gap and cross_coverage_gap is not None:
            mixed_drop = float(cross_coverage_gap)
        elif use_mixed_logits:
            mixed_drop = float(mixed_logits_drop)
        else:
                mixed_drop = 0.0

        num_experts = self.moe_model.expert_manager.num_experts
        capacity_target = float(mb_cfg["capacity_target"])
        if capacity_target > 0.0:
            complexity_term = min(1.0, float(num_experts) / capacity_target)
        else:
            complexity_term = 1.0

        bandit_cfg = self.config["moe"]["expert_allocation"].get("contextual_bandit", {})
        task_count_target = float(bandit_cfg.get("task_count_target", 3.0))

        existing_task_count = 1
        try:
            meta = self.moe_model.expert_manager.expert_metadata.get(str(existing_expert_id), {})
            tasks = meta.get("tasks", [])
            if isinstance(tasks, list):
                existing_task_count = len(tasks)
            else:
                existing_task_count = 1
        except Exception:
            try:
                existing_task_count = int(self.moe_model.expert_manager.get_merge_count(str(existing_expert_id))) + 1
            except Exception:
                existing_task_count = 1
        existing_task_count = max(1, int(existing_task_count))

        if task_count_target > 1.0:
            task_count_term = (float(existing_task_count) - 1.0) / (task_count_target - 1.0)
            task_count_term = max(0.0, min(1.0, float(task_count_term)))
        else:
            task_count_term = 0.0

        interaction_context = np.array([
            similarity if use_similarity else 0.0,
            gating_overlap if use_overlap else 0.0,
            angle_score if use_angle else 0.0,
            mixed_drop if (use_mixed_logits or use_cross_gap) else 0.0,
            complexity_term,
            task_count_term,
        ])

        logger.debug(
            f"Bandit context: similarity={similarity:.3f}, gating_overlap={gating_overlap:.3f}, "
            f"new_usage={new_usage['avg_weight']:.3f}, existing_usage={existing_usage['avg_weight']:.3f}"
        )

        return {
            "source": source_context,
            "interaction": interaction_context,
            "diagnostics": {
                "acc_existing_on_task": acc_existing_on_task,
                "acc_new_on_task": acc_new_on_task,
                "cross_coverage_gap": cross_coverage_gap,
                "mixed_logits_drop": mixed_logits_drop,
                "existing_task_count": existing_task_count,
                "task_count_term": task_count_term,
            },
        }

    @torch.no_grad()
    def _compute_pairwise_routing_metrics(
        self,
        expert_id_a: Union[str, int],
        expert_id_b: Union[str, int],
        task_id: int,
        dev_loader: DataLoader,
        max_batches: int = 3,
    ) -> Dict[str, float]:

        moe = self.moe_model
        all_ids = list(moe.expert_manager.experts.keys())
        try:
            idx_a = all_ids.index(str(expert_id_a))
        except Exception:
            idx_a = all_ids.index(f"expert_{int(str(expert_id_a).replace('expert_', ''))}")
        try:
            idx_b = all_ids.index(str(expert_id_b))
        except Exception:
            idx_b = all_ids.index(f"expert_{int(str(expert_id_b).replace('expert_', ''))}")

        weights_a: List[float] = []
        weights_b: List[float] = []
        co_top2_count = 0
        sample_count = 0

        processed = 0
        for batch in dev_loader:
            if processed >= max_batches:
                break
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(self.device)
            try:
                gw = moe._compute_gating_weights(images, task_id=task_id)  # [B, E]
            except Exception:
                continue
            if gw is None or gw.ndim != 2 or gw.size(1) < max(idx_a, idx_b) + 1:
                continue
            top2_idx = torch.topk(gw, k=min(2, gw.size(1)), dim=1).indices  # [B, 2]
            both_in_top2 = (top2_idx == idx_a).any(dim=1) & (top2_idx == idx_b).any(dim=1)
            co_top2_count += int(both_in_top2.sum().item())
            sample_count += gw.size(0)
            weights_a.extend(gw[:, idx_a].detach().cpu().tolist())
            weights_b.extend(gw[:, idx_b].detach().cpu().tolist())
            processed += 1

        co_top2 = float(co_top2_count / sample_count) if sample_count > 0 else 0.0

        p = torch.tensor(weights_a, dtype=torch.float32)
        q = torch.tensor(weights_b, dtype=torch.float32)
        if p.numel() > 0 and q.numel() > 0:
            p = (p / p.sum().clamp_min(1e-12)).clamp_min(1e-12)
            q = (q / q.sum().clamp_min(1e-12)).clamp_min(1e-12)
            kl_pq = float((p * (p / q).log()).sum().item())
            kl_qp = float((q * (q / p).log()).sum().item())
            sym_kl = 0.5 * (kl_pq + kl_qp)
        else:
            sym_kl = 1.0

        return {"co_top2": co_top2, "sym_kl": sym_kl}

    @torch.no_grad()
    def _evaluate_mixed_logits_accuracy(
        self,
        expert_a: StudentModel,
        expert_b: StudentModel,
        dev_loader: DataLoader,
        class_names: List[str],
        max_batches: int = 3,
    ) -> Dict[str, float]:

        expert_a.eval()
        expert_b.eval()
        correct_a = correct_b = correct_mix = 0
        total = 0
        processed = 0

        for images, labels, texts in dev_loader:
            if processed >= max_batches:
                break
            images = images.to(self.device)
            labels = labels.to(self.device)
            out_a = expert_a(images, class_names)
            out_b = expert_b(images, class_names)
            logits_a = out_a.get("logits_per_image")
            logits_b = out_b.get("logits_per_image")
            if logits_a is None or logits_b is None:
                continue
            logits_mix = 0.5 * (logits_a + logits_b)
            pred_a = logits_a.argmax(dim=-1)
            pred_b = logits_b.argmax(dim=-1)
            pred_mix = logits_mix.argmax(dim=-1)
            correct_a += (pred_a == labels).sum().item()
            correct_b += (pred_b == labels).sum().item()
            correct_mix += (pred_mix == labels).sum().item()
            total += labels.size(0)
            processed += 1

        acc_a = float(correct_a / total) if total > 0 else 0.0
        acc_b = float(correct_b / total) if total > 0 else 0.0
        acc_mix = float(correct_mix / total) if total > 0 else 0.0
        best_single = max(acc_a, acc_b)
        drop = max(0.0, best_single - acc_mix)
        return {"acc_a": acc_a, "acc_b": acc_b, "acc_mix": acc_mix, "best_single": best_single, "drop": drop}

    def _estimate_merge_reward(
        self,
        new_expert_id: Union[str, int],
        existing_expert_id: Union[str, int],
        task_id: int,
        val_loader: DataLoader,
        *,
        baseline_source_accuracy: Optional[float] = None,
        max_source_drop: Optional[float] = None,
        return_details: bool = False,
    ) -> float:

        new_expert = self.moe_model.expert_manager.get_expert(new_expert_id)
        existing_expert = self.moe_model.expert_manager.get_expert(existing_expert_id)

        state_new = new_expert.state_dict()
        state_exist = existing_expert.state_dict()

        temp_expert = deepcopy(existing_expert)
        merged_state = {}

        cached = self._consolidated_merge_cache.get((str(new_expert_id), str(existing_expert_id)))
        if cached is not None:
            logger.info(
                "Merge reward: using consolidated weights cached by the safety pass (%s → %s)",
                new_expert_id, existing_expert_id,
            )
            return self._merge_reward_from_state(
                temp_expert, cached["state"], task_id=task_id, val_loader=val_loader,
                baseline_source_accuracy=baseline_source_accuracy, max_source_drop=max_source_drop,
                return_details=return_details,
            )

        if self.merge_strategy == "weight_averaging":
            existing_merge_count = self.moe_model.expert_manager.get_merge_count(existing_expert_id)
            num_experts_in_existing = existing_merge_count + 1
            alpha = num_experts_in_existing / (num_experts_in_existing + 1)
            logger.debug(
                f"Estimating merge reward: existing represents {num_experts_in_existing} expert(s), "
                f"alpha={alpha:.4f}"
            )
            for k in state_exist.keys():
                if k in state_new and state_new[k].shape == state_exist[k].shape:
                    merged_state[k] = alpha * state_exist[k] + (1 - alpha) * state_new[k]
                else:
                    merged_state[k] = state_exist[k]

        elif self.merge_strategy == "model_stock":
            merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("model_stock", {})
            angle_threshold = float(merge_cfg.get("angle_threshold_deg", 60.0))
            eps = float(merge_cfg.get("eps", 1e-12))

            angles: List[float] = []
            gammas: List[float] = []

            for k in state_exist.keys():
                w1 = state_exist[k]
                if not torch.is_floating_point(w1):
                    merged_state[k] = w1
                    continue
                if k not in state_new:
                    raise ValueError(f"Parameter '{k}' missing in new expert during Model Stock reward estimation.")
                w2 = state_new[k]
                if w1.shape != w2.shape:
                    raise ValueError(f"Shape mismatch for parameter '{k}' during Model Stock reward estimation.")
                w0 = self._get_w0_for_param(existing_expert_id, k, w1.shape, w1.dtype)

                theta_deg, gamma = self._compute_model_stock_angle_and_gamma(w1, w2, eps)
                angles.append(theta_deg)
                gammas.append(gamma)

                w12 = 0.5 * (w1 + w2)
                merged_state[k] = gamma * w12 + (1.0 - gamma) * w0

            mean_angle = float(sum(angles) / max(len(angles), 1)) if angles else 180.0
            mean_gamma = float(sum(gammas) / max(len(gammas), 1)) if gammas else 0.0
            logger.debug(f"Model Stock (reward) mean_angle={mean_angle:.2f}°, mean_gamma={mean_gamma:.4f}")

            if mean_angle > angle_threshold:
                return -0.05

        elif self.merge_strategy == "task_arithmetic":
            init_new = self.expert_initial_states.get(new_expert_id, {})
            init_exist = self.expert_initial_states.get(existing_expert_id, {})

            task_vec_new = {}
            task_vec_exist = {}
            for k, w in state_new.items():
                if k in init_new and init_new[k].shape == w.shape:
                    task_vec_new[k] = w - init_new[k]
            for k, w in state_exist.items():
                if k in init_exist and init_exist[k].shape == w.shape:
                    task_vec_exist[k] = w - init_exist[k]

            composed = {}
            keys = set(task_vec_new.keys()) | set(task_vec_exist.keys())
            for k in keys:
                dv1 = task_vec_new.get(k)
                dv2 = task_vec_exist.get(k)
                if dv1 is not None and dv2 is not None:
                    composed[k] = dv1 + dv2
                elif dv1 is not None:
                    composed[k] = dv1
                elif dv2 is not None:
                    composed[k] = dv2

            base_state = init_exist if init_exist else state_exist
            for k, w in base_state.items():
                if k in composed and composed[k].shape == w.shape:
                    merged_state[k] = w + composed[k]
                else:
                    merged_state[k] = w
        elif self.merge_strategy == "nearswap":
            ns_cfg = self.config['moe']['expert_allocation']['merge_bandit'].get('nearswap', {})
            t_base = float(ns_cfg.get('t', 0.01))
            t_eff = t_base
            if bool(ns_cfg.get('t_decay_with_merge_count', True)):
                existing_merge_count = self.moe_model.expert_manager.get_merge_count(existing_expert_id)
                exponent = float(ns_cfg.get('t_decay_exponent', 0.4))
                t_eff = t_base / ((1.0 + float(existing_merge_count)) ** exponent)
            merged_state = self._nearswap_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                t=t_eff,
                eps=float(ns_cfg.get('eps', 1e-12)),
                per_tensor_scale=bool(ns_cfg.get('per_tensor_scale', True)),
                alpha=float(ns_cfg.get('alpha', 0.9)),
                include_text=bool(ns_cfg.get('include_text', True)),
                text_t_multiplier=float(ns_cfg.get('text_t_multiplier', 0.1)),
                include_logit_scales=str(ns_cfg.get('include_logit_scales', 'source')),
                max_weight=float(ns_cfg.get('max_weight', 1.0)),
                log_stats=bool(ns_cfg.get('log_stats', False)),
                use_layer_buckets=bool(ns_cfg.get('use_layer_buckets', False)),
                early_ratio=float(ns_cfg.get('early_ratio', 0.4)),
                late_ratio=float(ns_cfg.get('late_ratio', 0.7)),
                bucket_multipliers=ns_cfg.get('bucket_multipliers', {'early': 0.5, 'mid': 0.75, 'late': 1.0}),
                projection_multipliers=ns_cfg.get('projection_multipliers', {'visual_projection': 1.0, 'text_projection': 0.4}),
            )
        elif self.merge_strategy == "ties":
            ties_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("ties", {})
            merged_state = self._ties_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                density=float(ties_cfg.get("density", 0.5)),
                scaling_factor=float(ties_cfg.get("scaling_factor", 1.0)),
                include_text=bool(ties_cfg.get("include_text", True)),
                text_density_multiplier=float(ties_cfg.get("text_density_multiplier", 1.0)),
                include_logit_scales=str(ties_cfg.get("include_logit_scales", "source")),
                log_stats=False,
            )
        elif self.merge_strategy == "dare":
            dare_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare", {})
            merged_state = self._dare_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                drop_rate=float(dare_cfg.get("drop_rate", 0.1)),
                scaling_factor=float(dare_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dare_cfg.get("rescale", True)),
                include_text=bool(dare_cfg.get("include_text", True)),
                include_logit_scales=str(dare_cfg.get("include_logit_scales", "source")),
                seed=dare_cfg.get("seed", None),
                log_stats=False,
            )
        elif self.merge_strategy == "dare_ties":
            dt_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare_ties", {})
            merged_state = self._dare_ties_merge_state(
                tgt_state=state_exist,
                src_state=state_new,
                target_id=existing_expert_id,
                source_id=new_expert_id,
                drop_rate=float(dt_cfg.get("drop_rate", 0.1)),
                density=float(dt_cfg.get("density", 0.5)),
                scaling_factor=float(dt_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dt_cfg.get("rescale", True)),
                include_text=bool(dt_cfg.get("include_text", True)),
                include_logit_scales=str(dt_cfg.get("include_logit_scales", "source")),
                seed=dt_cfg.get("seed", None),
                log_stats=False,
            )
        else:
            raise ValueError(f"Unknown merge strategy: {self.merge_strategy}")

        return self._merge_reward_from_state(
            temp_expert, merged_state, task_id=task_id, val_loader=val_loader,
            baseline_source_accuracy=baseline_source_accuracy, max_source_drop=max_source_drop,
            return_details=return_details,
        )

    def _merge_reward_from_state(
        self,
        temp_expert: StudentModel,
        merged_state: Dict[str, torch.Tensor],
        *,
        task_id: int,
        val_loader: DataLoader,
        baseline_source_accuracy: Optional[float],
        max_source_drop: Optional[float],
        return_details: bool,
    ):
        """Bandit merge reward from a candidate merged state (expert-only accuracy on the source task)."""
        temp_expert.load_state_dict(merged_state, strict=False)

        metrics = self._evaluate_expert(
            temp_expert,
            val_loader,
            self.task_metadata[int(task_id)]["class_names"],
            dataset_name=str(self.task_metadata.get(int(task_id), {}).get("dataset_name", "")),
        )

        del temp_expert

        merged_acc = float(metrics.get("accuracy", 0.0))
        reward_base = float(merged_acc - 0.01)
        reward = float(reward_base)

        details: Dict[str, Any] = {
            "merged_acc": float(merged_acc),
            "reward_base": float(reward_base),
            "baseline_source_accuracy": float(baseline_source_accuracy) if baseline_source_accuracy is not None else None,
            "max_source_drop": float(max_source_drop) if max_source_drop is not None else None,
        }

        if baseline_source_accuracy is not None and max_source_drop is not None:
            try:
                drop = max(0.0, float(baseline_source_accuracy) - merged_acc)
                penalty = max(0.0, drop - float(max_source_drop))
                reward = float(reward - 5.0 * penalty)
                details["drop"] = float(drop)
                details["penalty"] = float(penalty)
                details["reward_penalty_coeff"] = 5.0
                details["reward_final"] = float(reward)
            except Exception:
                pass

        if return_details:
            return float(reward), details
        return float(reward)

    @torch.no_grad()
    def _nearswap_merge_state(
        self,
        tgt_state: Dict[str, torch.Tensor],
        src_state: Dict[str, torch.Tensor],
        *,
        t: float,
        eps: float = 1.0e-12,
        per_tensor_scale: bool = False,
        alpha: float = 0.25,
        include_text: bool = False,
        text_t_multiplier: float = 0.1,
        include_logit_scales: str = "target",
        max_weight: float = 1.0,
        log_stats: bool = False,
        use_layer_buckets: bool = False,
        early_ratio: float = 0.4,
        late_ratio: float = 0.7,
        bucket_multipliers: Optional[Dict[str, float]] = None,
        projection_multipliers: Optional[Dict[str, float]] = None,
    ) -> Dict[str, torch.Tensor]:

        self._last_nearswap_stats = None

        merged_state: Dict[str, torch.Tensor] = {}
        max_layer_idx = -1
        if use_layer_buckets:
            for k in tgt_state.keys():
                if "vision_model.encoder.layers." in k:
                    try:
                        idx_str = k.split("vision_model.encoder.layers.")[1].split(".")[0]
                        idx_val = int(idx_str)
                        if idx_val > max_layer_idx:
                            max_layer_idx = idx_val
                    except Exception:
                        continue
        total_layers = (max_layer_idx + 1) if max_layer_idx >= 0 else 0
        early_cut = int(early_ratio * total_layers) if total_layers > 0 else 0
        late_cut = int(late_ratio * total_layers) if total_layers > 0 else 0
        bm = bucket_multipliers or {"early": 0.6, "mid": 0.85, "late": 1.0}
        pm = projection_multipliers or {"visual_projection": 1.1, "text_projection": 0.5}

        total_params = 0
        weight_mean_accum = 0.0
        weight_gt_half_accum = 0.0

        def is_text_param(param_key: str) -> bool:
            return ("text_model" in param_key) or ("text_projection" in param_key)

        for key, w_tgt in tgt_state.items():
            w_src = src_state.get(key, None)

            if (w_src is None) or (w_tgt.shape != w_src.shape):
                merged_state[key] = w_tgt
                continue

            if not torch.is_floating_point(w_tgt):
                merged_state[key] = w_tgt
                continue

            if "logit_scale" in key:
                if include_logit_scales == "target":
                    merged_state[key] = w_tgt
                elif include_logit_scales == "source":
                    merged_state[key] = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                else:
                    merged_state[key] = 0.8 * w_tgt + 0.2 * w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                continue

            if (not include_text) and is_text_param(key):
                merged_state[key] = w_tgt
                continue

            w_src_cast = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
            diff = w_src_cast - w_tgt

            local_t = t
            if per_tensor_scale:
                median_abs = diff.abs().median().item()
                local_t = alpha * median_abs

            if is_text_param(key):
                local_t *= text_t_multiplier

            if use_layer_buckets and total_layers > 0 and "vision_model.encoder.layers." in key:
                try:
                    idx_str = key.split("vision_model.encoder.layers.")[1].split(".")[0]
                    idx_val = int(idx_str)
                    if idx_val < early_cut:
                        local_t *= float(bm.get("early", 0.6))
                    elif idx_val >= late_cut:
                        local_t *= float(bm.get("late", 1.0))
                    else:
                        local_t *= float(bm.get("mid", 0.85))
                except Exception:
                    pass

            if "visual_projection" in key:
                local_t *= float(pm.get("visual_projection", 1.0))
            if "text_projection" in key:
                local_t *= float(pm.get("text_projection", 1.0))

            weight = (local_t / (diff.abs() + eps)).clamp_(0.0, 1.0)
            if max_weight < 1.0:
                cap = torch.tensor(max_weight, dtype=weight.dtype, device=weight.device)
                weight = torch.minimum(weight, cap)
            merged = (weight * w_src_cast) + ((1.0 - weight) * w_tgt)
            merged_state[key] = merged

            if log_stats:
                total_params += 1
                try:
                    w_mean = float(weight.mean().item())
                    w_gt_half = float((weight > 0.5).float().mean().item())
                except Exception:
                    w_mean = 0.0
                    w_gt_half = 0.0
                weight_mean_accum += w_mean
                weight_gt_half_accum += w_gt_half

        if log_stats and total_params > 0:
            mean_w = float(weight_mean_accum / total_params)
            frac_gt_half = float(weight_gt_half_accum / total_params)
            self._last_nearswap_stats = {
                "params": int(total_params),
                "mean_weight": mean_w,
                "frac_weight_gt_half": frac_gt_half,
                "total_layers": int(total_layers),
                "early_cut": int(early_cut),
                "late_cut": int(late_cut),
            }
            logger.info(
                f"Nearswap stats: params={total_params}, mean(weight)={mean_w:.3f}, "
                f"frac(weight>0.5)={frac_gt_half:.3f}, total_layers={total_layers}, "
                f"early_cut={early_cut}, late_cut={late_cut}"
            )

        return merged_state

    @staticmethod
    def _approximate_quantile(
        tensor: torch.Tensor,
        q: float,
        max_samples: int = 1_000_000,
    ) -> torch.Tensor:
        """Compute an approximate quantile that works on arbitrarily large tensors.

        Uses torch.kthvalue (partial sort, O(n)) when feasible, and falls back
        to random sampling for tensors larger than *max_samples* elements.
        """
        flat = tensor.reshape(-1)
        n = flat.numel()
        if n == 0:
            return torch.tensor(0.0, dtype=tensor.dtype, device=tensor.device)

        if n > max_samples:
            # Random subsample → quantile on the sample
            indices = torch.randint(0, n, (max_samples,), device=flat.device)
            flat = flat[indices]
            n = max_samples

        k = max(1, min(n, int(round(q * n))))
        return flat.float().kthvalue(k).values

    @torch.no_grad()
    def _ties_merge_state(
        self,
        tgt_state: Dict[str, torch.Tensor],
        src_state: Dict[str, torch.Tensor],
        target_id: Union[str, int],
        source_id: Union[str, int],
        *,
        density: float = 0.5,
        scaling_factor: float = 1.0,
        include_text: bool = True,
        text_density_multiplier: float = 1.0,
        include_logit_scales: str = "source",
        log_stats: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """TIES merging (Yadav et al., NeurIPS 2023): Trim → Elect Sign → Disjoint Merge."""

        merged_state: Dict[str, torch.Tensor] = {}

        # Stats accumulators
        total_params = 0
        trim_survival_accum = 0.0
        sign_agree_accum = 0.0
        merged_norm_accum = 0.0

        def is_text_param(param_key: str) -> bool:
            return ("text_model" in param_key) or ("text_projection" in param_key)

        for key, w_tgt in tgt_state.items():
            w_src = src_state.get(key, None)

            if (w_src is None) or (w_tgt.shape != w_src.shape):
                merged_state[key] = w_tgt
                continue

            if not torch.is_floating_point(w_tgt):
                merged_state[key] = w_tgt
                continue

            if "logit_scale" in key:
                if include_logit_scales == "target":
                    merged_state[key] = w_tgt
                elif include_logit_scales == "source":
                    merged_state[key] = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                else:
                    merged_state[key] = 0.5 * w_tgt + 0.5 * w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                continue

            if (not include_text) and is_text_param(key):
                merged_state[key] = w_tgt
                continue

            w_src_cast = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)

            if w_tgt.numel() == 0:
                merged_state[key] = w_tgt
                continue

            # Fetch w0 for task vector computation
            try:
                w0 = self._get_w0_for_param(target_id, key, w_tgt.shape, w_tgt.dtype)
            except ValueError:
                merged_state[key] = w_tgt
                continue

            tau_tgt = w_tgt - w0
            tau_src = w_src_cast - w0

            # Effective density (optionally reduce for text params)
            eff_density = density
            if is_text_param(key):
                eff_density = min(1.0, density * text_density_multiplier)

            if eff_density <= 0.0:
                merged_state[key] = w0.clone()
                continue

            # 1. Trim: zero out bottom (1 - density) fraction by magnitude
            if eff_density < 1.0:
                thresh_tgt = self._approximate_quantile(tau_tgt.abs(), 1.0 - eff_density)
                thresh_src = self._approximate_quantile(tau_src.abs(), 1.0 - eff_density)
                trimmed_tgt = tau_tgt.where(tau_tgt.abs() >= thresh_tgt, torch.zeros_like(tau_tgt))
                trimmed_src = tau_src.where(tau_src.abs() >= thresh_src, torch.zeros_like(tau_src))
            else:
                trimmed_tgt = tau_tgt
                trimmed_src = tau_src

            # 2. Elect Sign: majority vote
            elected_sign = (trimmed_tgt.sign() + trimmed_src.sign()).sign()

            # 3. Disjoint Merge: average only values agreeing with elected sign
            agree_tgt = (trimmed_tgt.sign() == elected_sign) & (elected_sign != 0)
            agree_src = (trimmed_src.sign() == elected_sign) & (elected_sign != 0)
            sum_vals = trimmed_tgt.where(agree_tgt, torch.zeros_like(trimmed_tgt)) + \
                       trimmed_src.where(agree_src, torch.zeros_like(trimmed_src))
            count = agree_tgt.float() + agree_src.float()
            tau_merged = sum_vals / count.clamp(min=1.0)

            merged_state[key] = w0 + scaling_factor * tau_merged

            if log_stats:
                total_params += 1
                # Fraction of values surviving trim
                survive_tgt = float((trimmed_tgt != 0).float().mean().item())
                survive_src = float((trimmed_src != 0).float().mean().item())
                trim_survival_accum += 0.5 * (survive_tgt + survive_src)
                # Sign agreement rate
                both_nonzero = (trimmed_tgt != 0) & (trimmed_src != 0)
                if both_nonzero.any():
                    sign_agree_accum += float(
                        (trimmed_tgt.sign()[both_nonzero] == trimmed_src.sign()[both_nonzero]).float().mean().item()
                    )
                merged_norm_accum += float(tau_merged.float().norm(p=2).item())

        if log_stats and total_params > 0:
            logger.info(
                f"TIES stats: params={total_params}, "
                f"mean_trim_survival={trim_survival_accum / total_params:.3f}, "
                f"mean_sign_agreement={sign_agree_accum / total_params:.3f}, "
                f"mean_merged_norm={merged_norm_accum / total_params:.4f}"
            )

        return merged_state

    @torch.no_grad()
    def _dare_merge_state(
        self,
        tgt_state: Dict[str, torch.Tensor],
        src_state: Dict[str, torch.Tensor],
        target_id: Union[str, int],
        source_id: Union[str, int],
        *,
        drop_rate: float = 0.1,
        scaling_factor: float = 1.0,
        rescale: bool = True,
        include_text: bool = True,
        include_logit_scales: str = "source",
        seed: Optional[int] = None,
        log_stats: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """DARE merging: random Drop And REscale, then average task vectors."""

        merged_state: Dict[str, torch.Tensor] = {}

        total_params = 0
        drop_frac_accum = 0.0

        if seed is not None:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed)
        else:
            rng = None

        def is_text_param(param_key: str) -> bool:
            return ("text_model" in param_key) or ("text_projection" in param_key)

        rescale_factor = 1.0 / (1.0 - drop_rate) if (rescale and drop_rate < 1.0) else 1.0

        for key, w_tgt in tgt_state.items():
            w_src = src_state.get(key, None)

            if (w_src is None) or (w_tgt.shape != w_src.shape):
                merged_state[key] = w_tgt
                continue

            if not torch.is_floating_point(w_tgt):
                merged_state[key] = w_tgt
                continue

            if "logit_scale" in key:
                if include_logit_scales == "target":
                    merged_state[key] = w_tgt
                elif include_logit_scales == "source":
                    merged_state[key] = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                else:
                    merged_state[key] = 0.5 * w_tgt + 0.5 * w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                continue

            if (not include_text) and is_text_param(key):
                merged_state[key] = w_tgt
                continue

            w_src_cast = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)

            if w_tgt.numel() == 0:
                merged_state[key] = w_tgt
                continue

            try:
                w0 = self._get_w0_for_param(target_id, key, w_tgt.shape, w_tgt.dtype)
            except ValueError:
                merged_state[key] = w_tgt
                continue

            tau_tgt = w_tgt - w0
            tau_src = w_src_cast - w0

            # Generate random masks (keep_prob = 1 - drop_rate)
            keep_prob = 1.0 - drop_rate
            if rng is not None:
                mask_tgt = torch.bernoulli(torch.full(tau_tgt.shape, keep_prob), generator=rng).to(
                    dtype=tau_tgt.dtype, device=tau_tgt.device
                )
                mask_src = torch.bernoulli(torch.full(tau_src.shape, keep_prob), generator=rng).to(
                    dtype=tau_src.dtype, device=tau_src.device
                )
            else:
                mask_tgt = torch.bernoulli(torch.full_like(tau_tgt.float(), keep_prob)).to(dtype=tau_tgt.dtype)
                mask_src = torch.bernoulli(torch.full_like(tau_src.float(), keep_prob)).to(dtype=tau_src.dtype)

            # Drop and rescale
            rescaled_tgt = tau_tgt * mask_tgt * rescale_factor
            rescaled_src = tau_src * mask_src * rescale_factor

            # Average the two rescaled task vectors
            tau_merged = 0.5 * (rescaled_tgt + rescaled_src)

            merged_state[key] = w0 + scaling_factor * tau_merged

            if log_stats:
                total_params += 1
                drop_frac_accum += 0.5 * (
                    float((mask_tgt == 0).float().mean().item()) +
                    float((mask_src == 0).float().mean().item())
                )

        if log_stats and total_params > 0:
            logger.info(
                f"DARE stats: params={total_params}, "
                f"mean_drop_fraction={drop_frac_accum / total_params:.3f}, "
                f"rescale_factor={rescale_factor:.4f}"
            )

        return merged_state

    @torch.no_grad()
    def _dare_ties_merge_state(
        self,
        tgt_state: Dict[str, torch.Tensor],
        src_state: Dict[str, torch.Tensor],
        target_id: Union[str, int],
        source_id: Union[str, int],
        *,
        drop_rate: float = 0.1,
        density: float = 0.5,
        scaling_factor: float = 1.0,
        rescale: bool = True,
        include_text: bool = True,
        include_logit_scales: str = "source",
        seed: Optional[int] = None,
        log_stats: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """DARE-TIES hybrid: apply DARE drop+rescale, then TIES trim+elect+merge."""

        merged_state: Dict[str, torch.Tensor] = {}

        total_params = 0

        if seed is not None:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed)
        else:
            rng = None

        def is_text_param(param_key: str) -> bool:
            return ("text_model" in param_key) or ("text_projection" in param_key)

        rescale_factor = 1.0 / (1.0 - drop_rate) if (rescale and drop_rate < 1.0) else 1.0

        for key, w_tgt in tgt_state.items():
            w_src = src_state.get(key, None)

            if (w_src is None) or (w_tgt.shape != w_src.shape):
                merged_state[key] = w_tgt
                continue

            if not torch.is_floating_point(w_tgt):
                merged_state[key] = w_tgt
                continue

            if "logit_scale" in key:
                if include_logit_scales == "target":
                    merged_state[key] = w_tgt
                elif include_logit_scales == "source":
                    merged_state[key] = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                else:
                    merged_state[key] = 0.5 * w_tgt + 0.5 * w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)
                continue

            if (not include_text) and is_text_param(key):
                merged_state[key] = w_tgt
                continue

            w_src_cast = w_src.to(dtype=w_tgt.dtype, device=w_tgt.device)

            if w_tgt.numel() == 0:
                merged_state[key] = w_tgt
                continue

            try:
                w0 = self._get_w0_for_param(target_id, key, w_tgt.shape, w_tgt.dtype)
            except ValueError:
                merged_state[key] = w_tgt
                continue

            tau_tgt = w_tgt - w0
            tau_src = w_src_cast - w0

            # Step 1: DARE — random drop + rescale
            keep_prob = 1.0 - drop_rate
            if rng is not None:
                mask_tgt = torch.bernoulli(torch.full(tau_tgt.shape, keep_prob), generator=rng).to(
                    dtype=tau_tgt.dtype, device=tau_tgt.device
                )
                mask_src = torch.bernoulli(torch.full(tau_src.shape, keep_prob), generator=rng).to(
                    dtype=tau_src.dtype, device=tau_src.device
                )
            else:
                mask_tgt = torch.bernoulli(torch.full_like(tau_tgt.float(), keep_prob)).to(dtype=tau_tgt.dtype)
                mask_src = torch.bernoulli(torch.full_like(tau_src.float(), keep_prob)).to(dtype=tau_src.dtype)

            rescaled_tgt = tau_tgt * mask_tgt * rescale_factor
            rescaled_src = tau_src * mask_src * rescale_factor

            # Step 2: TIES — trim, elect sign, disjoint merge on rescaled task vectors
            if density < 1.0:
                thresh_tgt = self._approximate_quantile(rescaled_tgt.abs(), 1.0 - density)
                thresh_src = self._approximate_quantile(rescaled_src.abs(), 1.0 - density)
                trimmed_tgt = rescaled_tgt.where(rescaled_tgt.abs() >= thresh_tgt, torch.zeros_like(rescaled_tgt))
                trimmed_src = rescaled_src.where(rescaled_src.abs() >= thresh_src, torch.zeros_like(rescaled_src))
            else:
                trimmed_tgt = rescaled_tgt
                trimmed_src = rescaled_src

            elected_sign = (trimmed_tgt.sign() + trimmed_src.sign()).sign()

            agree_tgt = (trimmed_tgt.sign() == elected_sign) & (elected_sign != 0)
            agree_src = (trimmed_src.sign() == elected_sign) & (elected_sign != 0)
            sum_vals = trimmed_tgt.where(agree_tgt, torch.zeros_like(trimmed_tgt)) + \
                       trimmed_src.where(agree_src, torch.zeros_like(trimmed_src))
            count = agree_tgt.float() + agree_src.float()
            tau_merged = sum_vals / count.clamp(min=1.0)

            merged_state[key] = w0 + scaling_factor * tau_merged

            if log_stats:
                total_params += 1

        if log_stats and total_params > 0:
            logger.info(
                f"DARE-TIES stats: params={total_params}, "
                f"drop_rate={drop_rate:.3f}, density={density:.3f}, "
                f"rescale_factor={rescale_factor:.4f}"
            )

        return merged_state

    def _merge_experts(
        self,
        source_id: Union[str, int],
        target_id: Union[str, int],
    ) -> None:
        self._last_merge_diagnostics = None

        source_expert = self.moe_model.expert_manager.get_expert(source_id)
        target_expert = self.moe_model.expert_manager.get_expert(target_id)

        # Merge-then-consolidate: snapshot the frozen parents before any weight mutation (not needed
        # when this decision's safety pass already produced consolidated weights for the pair).
        consol_cfg = self._consolidation_cfg()
        consol_parent_a = consol_parent_b = None
        consol_target_tasks = [int(t) for t in self.expert_to_tasks_mapping.get(target_id, [])]
        if consol_cfg is not None and (str(source_id), str(target_id)) not in self._consolidated_merge_cache:
            consol_parent_a = deepcopy(target_expert).to(self.device).eval()
            consol_parent_b = deepcopy(source_expert).to(self.device).eval()
            for prm in list(consol_parent_a.parameters()) + list(consol_parent_b.parameters()):
                prm.requires_grad_(False)

        src_state = source_expert.state_dict()
        tgt_state = target_expert.state_dict()

        merged_state = {}

        if self.merge_strategy == "weight_averaging":
            target_merge_count = self.moe_model.expert_manager.get_merge_count(target_id)
            num_experts_in_target = target_merge_count + 1
            alpha = num_experts_in_target / (num_experts_in_target + 1)
            logger.info(
                f"🔀 Merging experts using weight averaging "
                f"(target represents {num_experts_in_target} expert(s), alpha={alpha:.4f}, "
                f"ratio={num_experts_in_target}:1)"
            )

            for k in tgt_state.keys():
                if k in src_state and src_state[k].shape == tgt_state[k].shape:
                    merged_state[k] = alpha * tgt_state[k] + (1 - alpha) * src_state[k]
                else:
                    merged_state[k] = tgt_state[k]

        elif self.merge_strategy == "model_stock":
            logger.info("🔀 Merging experts using Model Stock")
            merge_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("model_stock", {})
            eps = float(merge_cfg.get("eps", 1e-12))
            ratio_summary = merge_cfg.get("ratio_summary", "mean")

            angles: List[float] = []
            gammas: List[float] = []

            for k in tgt_state.keys():
                w1 = tgt_state[k]
                if not torch.is_floating_point(w1):
                    merged_state[k] = w1
                    continue
                if k not in src_state:
                    raise ValueError(f"Parameter '{k}' missing in source expert for Model Stock merge.")
                w2 = src_state[k]
                if w1.shape != w2.shape:
                    raise ValueError(f"Shape mismatch for parameter '{k}' during Model Stock merge.")

                w0 = self._get_w0_for_param(target_id, k, w1.shape, w1.dtype)
                theta_deg, gamma = self._compute_model_stock_angle_and_gamma(w1, w2, eps)
                angles.append(theta_deg)
                gammas.append(gamma)

                w12 = 0.5 * (w1 + w2)
                merged_state[k] = gamma * w12 + (1.0 - gamma) * w0

            mean_angle = float(sum(angles) / max(len(angles), 1)) if angles else 0.0
            if gammas:
                if ratio_summary == "mean":
                    mean_gamma = float(sum(gammas) / len(gammas))
                else:
                    mean_gamma = float(torch.tensor(gammas).median().item())
            else:
                mean_gamma = 0.0
            logger.info(f"Model Stock merge complete: mean_angle={mean_angle:.2f}°, mean_gamma={mean_gamma:.4f}")

        elif self.merge_strategy == "task_arithmetic":
            logger.info(f"🔀 Merging experts using Task Arithmetic")

            # Optional per-side scaling of the task vectors (Ilharco et al. lambda);
            # defaults to 1.0 (plain sum) so existing configs are byte-identical.
            ta_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("task_arithmetic", {}) or {}
            ta_lam_src = float(ta_cfg.get("scaling_factor", 1.0))
            ta_lam_tgt = float(ta_cfg.get("target_scaling_factor", ta_lam_src))
            logger.info(f"   task_arithmetic scaling: source={ta_lam_src:.3f}, target={ta_lam_tgt:.3f}")

            init_src = self.expert_initial_states.get(source_id, {})
            init_tgt = self.expert_initial_states.get(target_id, {})

            task_vec_src = {}
            for k, w in src_state.items():
                if k in init_src and init_src[k].shape == w.shape:
                    task_vec_src[k] = w - init_src[k]

            task_vec_tgt = {}
            for k, w in tgt_state.items():
                if k in init_tgt and init_tgt[k].shape == w.shape:
                    task_vec_tgt[k] = w - init_tgt[k]

            composed = {}
            keys = set(task_vec_src.keys()) | set(task_vec_tgt.keys())
            for k in keys:
                dv1 = task_vec_src.get(k)
                dv2 = task_vec_tgt.get(k)
                if dv1 is not None and dv2 is not None:
                    composed[k] = ta_lam_src * dv1 + ta_lam_tgt * dv2
                elif dv1 is not None:
                    composed[k] = ta_lam_src * dv1
                elif dv2 is not None:
                    composed[k] = ta_lam_tgt * dv2

            base_state = init_tgt if init_tgt else tgt_state
            for k, w in base_state.items():
                if k in composed and composed[k].shape == w.shape:
                    merged_state[k] = w + composed[k]
                else:
                    merged_state[k] = w
        elif self.merge_strategy == "nearswap":
            logger.info("🔀 Merging experts using Nearswap")
            ns_cfg = self.config['moe']['expert_allocation']['merge_bandit'].get('nearswap', {})
            eps = float(ns_cfg.get('eps', 1e-12))
            target_merge_count = int(self.moe_model.expert_manager.get_merge_count(target_id))
            angle_values: List[float] = []
            l2_ratios: List[float] = []

            for k, w_tgt in tgt_state.items():
                if not torch.is_floating_point(w_tgt):
                    continue
                w_src = src_state.get(k, None)
                if w_src is None or w_src.shape != w_tgt.shape:
                    continue

                theta_deg, _ = self._compute_model_stock_angle_and_gamma(w_tgt, w_src, eps)
                angle_values.append(theta_deg)

                diff = (w_tgt - w_src).reshape(-1)
                base_norm = w_tgt.reshape(-1).norm(p=2)
                l2_ratios.append(float(diff.norm(p=2) / (base_norm + eps)))

            mean_angle = float(sum(angle_values) / len(angle_values)) if angle_values else 0.0
            mean_l2_ratio = float(sum(l2_ratios) / len(l2_ratios)) if l2_ratios else 0.0

            logger.info(
                f"Nearswap merge diagnostics for {source_id} -> {target_id}: "
                f"mean_angle={mean_angle:.2f}°, mean_l2_ratio={mean_l2_ratio:.3f}, "
                f"target_merge_count={target_merge_count}"
            )

            t_base = float(ns_cfg.get('t', 0.01))
            t_eff = t_base
            if bool(ns_cfg.get('t_decay_with_merge_count', True)):
                exponent = float(ns_cfg.get('t_decay_exponent', 0.4))
                t_eff = t_base / ((1.0 + float(target_merge_count)) ** exponent)

            self._last_merge_diagnostics = {
                "merge_strategy": "nearswap",
                "task_id": int(getattr(self, "current_task_id", -1)),
                "source_expert_id": str(source_id),
                "target_expert_id": str(target_id),
                "target_merge_count": int(target_merge_count),
                "t_base": float(t_base),
                "t_eff": float(t_eff),
                "per_tensor_scale": bool(ns_cfg.get("per_tensor_scale", True)),
                "alpha": float(ns_cfg.get("alpha", 0.9)),
                "max_weight": float(ns_cfg.get("max_weight", 1.0)),
                "include_text": bool(ns_cfg.get("include_text", True)),
                "include_logit_scales": str(ns_cfg.get("include_logit_scales", "source")),
                "mean_angle_deg": float(mean_angle),
                "mean_l2_ratio": float(mean_l2_ratio),
            }
            merged_state = self._nearswap_merge_state(
                tgt_state=tgt_state,
                src_state=src_state,
                t=t_eff,
                eps=float(ns_cfg.get('eps', 1e-12)),
                per_tensor_scale=bool(ns_cfg.get('per_tensor_scale', True)),
                alpha=float(ns_cfg.get('alpha', 0.9)),
                include_text=bool(ns_cfg.get('include_text', True)),
                text_t_multiplier=float(ns_cfg.get('text_t_multiplier', 0.1)),
                include_logit_scales=str(ns_cfg.get('include_logit_scales', 'source')),
                max_weight=float(ns_cfg.get('max_weight', 1.0)),
                log_stats=bool(ns_cfg.get('log_stats', False)),
                use_layer_buckets=bool(ns_cfg.get('use_layer_buckets', False)),
                early_ratio=float(ns_cfg.get('early_ratio', 0.4)),
                late_ratio=float(ns_cfg.get('late_ratio', 0.7)),
                bucket_multipliers=ns_cfg.get('bucket_multipliers', {'early': 0.5, 'mid': 0.75, 'late': 1.0}),
                projection_multipliers=ns_cfg.get('projection_multipliers', {'visual_projection': 1.0, 'text_projection': 0.4}),
            )
            if self._merge_bandit_log_nearswap_stats and isinstance(self._last_merge_diagnostics, dict):
                if isinstance(self._last_nearswap_stats, dict):
                    self._last_merge_diagnostics["nearswap_weight_stats"] = dict(self._last_nearswap_stats)
                if self._merge_bandit_log_enabled:
                    ds_name: Optional[str] = None
                    try:
                        ds_name = str(self.config.get("continual_learning", {}).get("datasets", [])[int(getattr(self, "current_task_id", -1))])
                    except Exception:
                        ds_name = None
                    self._log_merge_bandit_event(
                        {
                            "event": "merge_executed",
                            "dataset_name": ds_name,
                            "task_id": int(getattr(self, "current_task_id", -1)),
                            "source_expert_id": str(source_id),
                            "target_expert_id": str(target_id),
                            "merge_diagnostics": dict(self._last_merge_diagnostics),
                        }
            )
        elif self.merge_strategy == "ties":
            logger.info("🔀 Merging experts using TIES")
            ties_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("ties", {})
            merged_state = self._ties_merge_state(
                tgt_state=tgt_state,
                src_state=src_state,
                target_id=target_id,
                source_id=source_id,
                density=float(ties_cfg.get("density", 0.5)),
                scaling_factor=float(ties_cfg.get("scaling_factor", 1.0)),
                include_text=bool(ties_cfg.get("include_text", True)),
                text_density_multiplier=float(ties_cfg.get("text_density_multiplier", 1.0)),
                include_logit_scales=str(ties_cfg.get("include_logit_scales", "source")),
                log_stats=bool(ties_cfg.get("log_stats", True)),
            )
        elif self.merge_strategy == "dare":
            logger.info("🔀 Merging experts using DARE")
            dare_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare", {})
            merged_state = self._dare_merge_state(
                tgt_state=tgt_state,
                src_state=src_state,
                target_id=target_id,
                source_id=source_id,
                drop_rate=float(dare_cfg.get("drop_rate", 0.1)),
                scaling_factor=float(dare_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dare_cfg.get("rescale", True)),
                include_text=bool(dare_cfg.get("include_text", True)),
                include_logit_scales=str(dare_cfg.get("include_logit_scales", "source")),
                seed=dare_cfg.get("seed", None),
                log_stats=bool(dare_cfg.get("log_stats", True)),
            )
        elif self.merge_strategy == "dare_ties":
            logger.info("🔀 Merging experts using DARE-TIES")
            dt_cfg = self.config["moe"]["expert_allocation"]["merge_bandit"].get("dare_ties", {})
            merged_state = self._dare_ties_merge_state(
                tgt_state=tgt_state,
                src_state=src_state,
                target_id=target_id,
                source_id=source_id,
                drop_rate=float(dt_cfg.get("drop_rate", 0.1)),
                density=float(dt_cfg.get("density", 0.5)),
                scaling_factor=float(dt_cfg.get("scaling_factor", 1.0)),
                rescale=bool(dt_cfg.get("rescale", True)),
                include_text=bool(dt_cfg.get("include_text", True)),
                include_logit_scales=str(dt_cfg.get("include_logit_scales", "source")),
                seed=dt_cfg.get("seed", None),
                log_stats=bool(dt_cfg.get("log_stats", True)),
            )
        else:
            raise ValueError(f"Unknown merge strategy: {self.merge_strategy}")

        target_expert.load_state_dict(merged_state, strict=False)

        source_tasks = self.expert_to_tasks_mapping.get(source_id, [])
        target_tasks = self.expert_to_tasks_mapping.get(target_id, [])

        for task_id in source_tasks:
            if task_id not in target_tasks:
                source_task_info = None
                if hasattr(self.moe_model.expert_manager, 'expert_metadata'):
                    source_metadata = self.moe_model.expert_manager.expert_metadata.get(source_id, {})
                    for task_info in source_metadata.get("tasks", []):
                        if task_info["task_id"] == task_id:
                            source_task_info = task_info
                            break

                if source_task_info:
                    self.moe_model.expert_manager.register_task_to_expert(
                        expert_id=target_id,
                        task_id=task_id,
                        num_classes=source_task_info["num_classes"],
                        class_names=source_task_info["class_names"]
                    )

                self.task_to_expert_mapping[task_id] = target_id
                self.expert_to_tasks_mapping[target_id].append(task_id)

        all_class_names = self.moe_model.expert_manager.get_expert_class_names_for_task(target_id, None)
        if all_class_names:
            target_expert.adapt_to_task(all_class_names)
            logger.info(f"Updated target expert {target_id} with combined class names: {len(all_class_names)} unique classes")

        if self.use_autoencoder_gating:
            if source_id in self.autoencoders and target_id in self.autoencoders:
                source_ae = self.autoencoders[source_id]
                target_ae = self.autoencoders[target_id]

                from ..core.moe import GroupedAutoencoder
                grouped = GroupedAutoencoder([target_ae, source_ae]).to(self.device)

                self.autoencoders[target_id] = grouped
                if self.moe_model.get_expert_autoencoders() is not None:
                    tgt_int = int(str(target_id).replace('expert_', '')) if isinstance(target_id, str) else int(target_id)
                    self.moe_model.expert_autoencoders[tgt_int] = grouped

        if consol_cfg is not None:
            self._apply_merge_consolidation(
                source_id=source_id,
                target_id=target_id,
                parent_a=consol_parent_a,
                parent_b=consol_parent_b,
                target_task_ids=consol_target_tasks,
            )
            del consol_parent_a, consol_parent_b

    def evaluate_continual_learning(
        self,
        task_data_loaders: Dict[int, Tuple[DataLoader, List[str], str]],
        future_task_data: Optional[Dict[str, Tuple[DataLoader, List[str]]]] = None,
        compute_expert_specialization: Optional[bool] = None,
    ) -> Dict[str, Any]:

        logger.info("📊 Starting comprehensive continual learning evaluation")

        current_task_id = max(self.task_to_expert_mapping.keys()) if self.task_to_expert_mapping else -1

        try:
            ci_mode = bool(self.config['evaluation']['ci_mode'])
            ci_dedup = bool(self.config['evaluation']['ci_deduplicate'])
        except Exception:
            ci_mode = False
            ci_dedup = True

        if ci_mode:
            all_tasks_results = self.evaluator.evaluate_class_incremental(
                task_data=task_data_loaders,
                current_task_id=current_task_id,
                deduplicate=ci_dedup,
            )
        else:
            all_tasks_results = self.evaluator.evaluate_all_tasks(
                task_data=task_data_loaders,
                current_task_id=current_task_id,
            )

        future_results = {}

        if future_task_data:
            if ci_mode:
                future_results = self.evaluator.evaluate_future_tasks_class_incremental(
                    seen_task_data=task_data_loaders,
                    future_task_data=future_task_data,
                    current_task_id=current_task_id,
                    deduplicate=ci_dedup,
                    include_future_labels=True,
                )
            else:
                future_results = self.evaluator.evaluate_future_tasks(
                    future_task_data=future_task_data,
                    current_task_id=current_task_id,
                )

        cl_metrics = self.evaluator.compute_continual_learning_metrics(
            task_data=task_data_loaders,
            current_task_id=current_task_id,
        )

        expert_specialization = {}
        if compute_expert_specialization is None:
            try:
                compute_expert_specialization = bool(
                    self.config.get("evaluation", {}).get("compute_expert_specialization", True)
                )
            except Exception:
                compute_expert_specialization = True

        if bool(compute_expert_specialization):
            for expert_id in self.moe_model.expert_manager.get_all_experts().keys():
                spec_results = self.evaluator.evaluate_expert_specialization(
                    expert_id=expert_id,
                    task_data=task_data_loaders,
                )
                expert_specialization[expert_id] = spec_results
        else:
            logger.info("⏭️ Skipping expert specialization evaluation (compute_expert_specialization=false)")

        results = {
            "current_task_id": current_task_id,
            "all_tasks_evaluation": all_tasks_results,
            "future_tasks_evaluation": future_results,
            "continual_learning_metrics": cl_metrics,
            "expert_specialization": expert_specialization,
            "num_active_experts": self.moe_model.expert_manager.num_experts,
            "expert_to_tasks_mapping": dict(self.expert_to_tasks_mapping),
        }

        logger.info(f"📈 Average accuracy: {cl_metrics['average_accuracy']:.2%}")
        logger.info(f"😰 Average forgetting: {cl_metrics['average_forgetting']:.2%}")
        logger.info(f"🧠 Active experts: {results['num_active_experts']}")

        if future_results:
            logger.info(
                f"🔮 Future task accuracy: "
                f"{future_results.get('average_future_accuracy', 0):.2%}"
            )

        return results

    def evaluate_current_progress(
        self,
        task_id: int,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
        all_task_data: Optional[Dict[int, Tuple[DataLoader, List[str], str]]] = None,
    ) -> Dict[str, Any]:

        logger.info(f"📊 Evaluating progress after task {task_id}")

        try:
            ci_mode = bool(self.config.get("evaluation", {}).get("ci_mode", False))
            ci_dedup = bool(self.config.get("evaluation", {}).get("ci_deduplicate", True))
        except Exception:
            ci_mode = False
            ci_dedup = True

        if ci_mode and all_task_data:
            seen_task_data = {
                int(tid): tpl for tid, tpl in all_task_data.items() if int(tid) <= int(task_id)
            }
            expert_id = self.task_to_expert_mapping.get(int(task_id), None)
            if expert_id is not None and int(task_id) in seen_task_data:
                current_results = self.evaluator.evaluate_current_task_class_incremental(
                    task_id=int(task_id),
                    val_loader=val_loader,
                    class_names=class_names,
                    dataset_name=dataset_name,
                    task_data=seen_task_data,
                    deduplicate=ci_dedup,
                    expert_id=expert_id,
                )
            else:
                current_results = self.evaluator.evaluate_current_task(
                    task_id=task_id,
                    val_loader=val_loader,
                    class_names=class_names,
                    dataset_name=dataset_name,
                    expert_id=expert_id,
                )
        else:
            expert_id = self.task_to_expert_mapping.get(int(task_id), None)
            current_results = self.evaluator.evaluate_current_task(
                task_id=task_id,
                val_loader=val_loader,
                class_names=class_names,
                dataset_name=dataset_name,
                expert_id=expert_id,
            )

        if all_task_data and self.config["continual_learning"]["eval_on_all_tasks"]:
            if ci_mode:
                all_results = self.evaluator.evaluate_class_incremental(
                    task_data=all_task_data,
                    current_task_id=int(task_id),
                    deduplicate=ci_dedup,
                )
            else:
                all_results = self.evaluator.evaluate_all_tasks(
                    task_data=all_task_data,
                    current_task_id=task_id,
                )
        else:
            all_results = {}

        return {
            "current_task_results": current_results,
            "all_tasks_results": all_results,
        }

    def save_checkpoint(
        self,
        checkpoint_name: Optional[str] = None,
    ) -> Path:
        if checkpoint_name is None:
            checkpoint_name = f"checkpoint_step_{self.global_step}.pt"

        checkpoint_path = self.save_dir / checkpoint_name

        checkpoint = {
            "global_step": self.global_step,
            "config": self.config,
            "task_metadata": self.task_metadata,
            "task_to_expert_mapping": self.task_to_expert_mapping,
            "expert_to_tasks_mapping": dict(self.expert_to_tasks_mapping),
            "expert_usage_count": dict(self.expert_usage_count),
            "expert_creation_counter": self.expert_creation_counter,
            "expert_initial_states": self.expert_initial_states,
            "task_performance": self.task_performance,
            "expert_performance": self.expert_performance,
            "moe_model_state": self.moe_model.state_dict(),
            "autoencoders_state": {
                k: v.state_dict() for k, v in self.autoencoders.items()
            },
            "expert_bandit_state": self.expert_bandit.get_state(),
            "rng_state": {
                "python_random": random.getstate(),
                "numpy_random": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "unfrozen_teacher_state": (
                self.unfrozen_teacher_model.state_dict()
                if getattr(self, "unfrozen_teacher_model", None) is not None
                else None
            ),
            "expert_manager_state": {
                "expert_merge_counts": dict(getattr(self.moe_model.expert_manager, "expert_merge_counts", {}) or {}),
                "expert_metadata": dict(getattr(self.moe_model.expert_manager, "expert_metadata", {}) or {}),
                "task_to_expert": dict(getattr(self.moe_model.expert_manager, "task_to_expert", {}) or {}),
                "class_to_task_id": dict(getattr(self.moe_model.expert_manager, "class_to_task_id", {}) or {}),
            },
            "evaluator_state": {
                "evaluation_history": self.evaluator.evaluation_history,
                "task_performance_matrix": self.evaluator.task_performance_matrix,
                # Checkpoint the de-confounded (own-class) and ZS-floor matrices too,
                # else a resumed run loses every transfer row before the resume point
                # (the raw matrix survives, so the loss is silent and biases Transfer).
                "task_performance_matrix_fixed": self.evaluator.task_performance_matrix_fixed,
                "task_performance_matrix_zs": getattr(self.evaluator, "task_performance_matrix_zs", {}),
                "expert_performance": dict(self.evaluator.expert_performance),
                "future_task_baselines": self.evaluator.future_task_baselines,
            },
        }

        # Durable atomic save: write to a temp file, fsync its DATA to disk, then
        # atomically rename into place and fsync the directory entry. Jobs can be
        # preempted and these checkpoints are multi-GB; a plain torch.save can be
        # truncated by a mid-write preemption, and even an atomic rename is not enough
        # on its own — if the temp file's data pages aren't flushed before the node is
        # reclaimed, the renamed file is left corrupt (observed: PytorchStreamReader
        # "invalid header or archive is corrupted" on a resumed run). fsync(data) before
        # rename + fsync(dir) after guarantees the on-disk checkpoint is either the prior
        # complete one or the fully-written new one — never a truncated hybrid.
        tmp_path = checkpoint_path.parent / (checkpoint_path.name + ".tmp")
        with open(tmp_path, "wb") as _f:
            torch.save(checkpoint, _f)
            _f.flush()
            os.fsync(_f.fileno())
        os.replace(tmp_path, checkpoint_path)
        try:
            _dir_fd = os.open(str(checkpoint_path.parent), os.O_DIRECTORY)
            try:
                os.fsync(_dir_fd)
            finally:
                os.close(_dir_fd)
        except (OSError, AttributeError):
            pass
        logger.info(f"💾 Saved checkpoint to {checkpoint_path}")

        return checkpoint_path

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
    ) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"📂 Loading checkpoint from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.global_step = checkpoint["global_step"]
        self.task_metadata = dict(checkpoint.get("task_metadata", {}) or {})
        self.task_to_expert_mapping = dict(checkpoint.get("task_to_expert_mapping", {}) or {})

        expert_to_tasks_raw = checkpoint.get("expert_to_tasks_mapping", {}) or {}
        if isinstance(expert_to_tasks_raw, dict):
            self.expert_to_tasks_mapping = defaultdict(
                list,
                {str(k): list(v) for k, v in expert_to_tasks_raw.items()},
            )
        else:
            self.expert_to_tasks_mapping = defaultdict(list)
        self.expert_usage_count = defaultdict(int, dict(checkpoint.get("expert_usage_count", {}) or {}))
        self.expert_creation_counter = int(checkpoint.get("expert_creation_counter", 0))
        self.expert_initial_states = dict(checkpoint.get("expert_initial_states", {}) or {})
        self.task_performance = dict(checkpoint.get("task_performance", {}) or {})
        self.expert_performance = dict(checkpoint.get("expert_performance", {}) or {})

        self.moe_model.expert_manager.experts = nn.ModuleDict()
        self.moe_model.expert_manager.expert_metadata = {}
        self.moe_model.expert_manager.task_to_expert = {}
        self.moe_model.expert_manager.class_to_task_id = {}
        self.moe_model.expert_manager.expert_merge_counts = {}

        expert_to_tasks: Dict[str, List[int]] = defaultdict(list)
        for task_id, expert_id in self.task_to_expert_mapping.items():
            expert_to_tasks[str(expert_id)].append(int(task_id))

        for expert_id, task_ids in expert_to_tasks.items():
            tids = sorted(task_ids)
            if not tids:
                continue
            first_tid = tids[0]
            meta0 = self.task_metadata.get(first_tid, {})
            class_names0 = [str(c) for c in meta0.get("class_names", [])]
            if not class_names0:
                raise ValueError(
                    f"Task {first_tid} has empty class_names; cannot restore expert {expert_id}."
                )

            self.moe_model.add_expert(
                expert_id=str(expert_id),
                task_id=int(first_tid),
                num_classes=len(class_names0),
                class_names=class_names0,
                dataset_name=str(meta0.get("dataset_name", f"task_{first_tid}")),
            )

            for tid in tids:
                meta = self.task_metadata.get(int(tid), {})
                class_names = [str(c) for c in meta.get("class_names", [])]
                self.moe_model.expert_manager.register_task_to_expert(
                    expert_id=str(expert_id),
                    task_id=int(tid),
                    num_classes=len(class_names),
                    class_names=class_names,
                )

            self.moe_model.expert_manager.expert_merge_counts[str(expert_id)] = 0

        mgr_state = checkpoint.get("expert_manager_state", {}) or {}
        if isinstance(mgr_state, dict):
            merge_counts = mgr_state.get("expert_merge_counts", None)
            if isinstance(merge_counts, dict):
                self.moe_model.expert_manager.expert_merge_counts.update(
                    {str(k): int(v) for k, v in merge_counts.items()}
                )

        moe_state = checkpoint.get("moe_model_state", {}) or {}
        if isinstance(moe_state, dict):
            incompatible = self.moe_model.load_state_dict(moe_state, strict=False)
            missing = list(getattr(incompatible, "missing_keys", []) or [])
            unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
            if missing or unexpected:
                logger.warning(
                    "Checkpoint load (strict=False): missing_keys=%d unexpected_keys=%d | "
                    "first_missing=%s | first_unexpected=%s",
                    len(missing), len(unexpected),
                    missing[:3] if missing else [],
                    unexpected[:3] if unexpected else [],
                )

        self.autoencoders = {}
        if getattr(self.moe_model, "expert_autoencoders", None) is not None:
            self.moe_model.expert_autoencoders = {}

        auto_state = checkpoint.get("autoencoders_state", {}) or {}
        if isinstance(auto_state, dict) and getattr(self.moe_model, "expert_autoencoders", None) is not None:
            from ..core.moe import GroupedAutoencoder

            input_dim = int(self.config["moe"]["gating"]["autoencoder"]["feature_dim"])
            latent_dim = int(self.config["moe"]["gating"]["autoencoder"]["latent_dim"])
            use_proto = bool(self.config["moe"]["gating"]["autoencoder"].get("use_prototype_energy", False))
            proto_beta = float(self.config["moe"]["gating"]["autoencoder"].get("prototype_energy_beta", 1.0))
            aggregation = str(self.config["moe"]["gating"].get("grouped_ae_aggregation", "max"))

            def _instantiate_autoencoder(state_dict: Dict[str, Any]) -> nn.Module:
                member_indices: set[int] = set()
                for key in state_dict.keys():
                    if not str(key).startswith("autoencoders."):
                        continue
                    parts = str(key).split(".")
                    if len(parts) >= 2 and parts[1].isdigit():
                        member_indices.add(int(parts[1]))

                if member_indices:
                    num_members = max(member_indices) + 1
                    members = [
                        AutoencoderGatingNetwork(
                            config=dict(self.config),
                            input_dim=input_dim,
                            latent_dim=latent_dim,
                            teacher_model=self.teacher_model,
                            use_prototype_energy=use_proto,
                            prototype_energy_beta=proto_beta,
                            device=self.device,
                        )
                        for _ in range(num_members)
                    ]
                    return GroupedAutoencoder(members, aggregation=aggregation).to(self.device)

                return AutoencoderGatingNetwork(
                    config=dict(self.config),
                    input_dim=input_dim,
                    latent_dim=latent_dim,
                    teacher_model=self.teacher_model,
                    use_prototype_energy=use_proto,
                    prototype_energy_beta=proto_beta,
                    device=self.device,
                ).to(self.device)

            for expert_id, ae_state_dict in auto_state.items():
                try:
                    module = _instantiate_autoencoder(ae_state_dict)
                    module.load_state_dict(ae_state_dict, strict=False)
                    module.to(self.device)
                    self.autoencoders[expert_id] = module
                    self.moe_model.add_expert_autoencoder(expert_id, module)
                except Exception as e:
                    logger.warning(
                        "Failed to restore autoencoder for expert %s: %s: %s",
                        expert_id,
                        type(e).__name__,
                        e,
                    )

        bandit_state = checkpoint.get("expert_bandit_state", {}) or {}
        if isinstance(bandit_state, dict):
            weights = bandit_state.get("weights", None)
            if isinstance(weights, dict):
                self.expert_bandit.weights = dict(weights)
            if "exploration_bonus" in bandit_state:
                try:
                    self.expert_bandit.exploration_bonus = float(bandit_state["exploration_bonus"])
                except Exception:
                    pass
            if "merge_threshold" in bandit_state:
                try:
                    self.expert_bandit.merge_threshold = float(bandit_state["merge_threshold"])
                except Exception:
                    pass
            if "step" in bandit_state and hasattr(self.expert_bandit, "_step"):
                try:
                    self.expert_bandit._step = int(bandit_state["step"])
                except Exception:
                    pass
            if "ema" in bandit_state and hasattr(self.expert_bandit, "_ema"):
                try:
                    self.expert_bandit._ema = float(bandit_state["ema"])
                except Exception:
                    pass
            if "w_max" in bandit_state and hasattr(self.expert_bandit, "_w_max"):
                try:
                    self.expert_bandit._w_max = float(bandit_state["w_max"])
                except Exception:
                    pass
            if "reward_history" in bandit_state and hasattr(self.expert_bandit, "_reward_history"):
                try:
                    self.expert_bandit._reward_history = [float(r) for r in bandit_state["reward_history"]]
                except Exception:
                    pass
            if "threshold_lr" in bandit_state and hasattr(self.expert_bandit, "_threshold_lr"):
                try:
                    self.expert_bandit._threshold_lr = float(bandit_state["threshold_lr"])
                except Exception:
                    pass
            if "threshold_min" in bandit_state and hasattr(self.expert_bandit, "_threshold_min"):
                try:
                    self.expert_bandit._threshold_min = float(bandit_state["threshold_min"])
                except Exception:
                    pass
            if "threshold_max" in bandit_state and hasattr(self.expert_bandit, "_threshold_max"):
                try:
                    self.expert_bandit._threshold_max = float(bandit_state["threshold_max"])
                except Exception:
                    pass

        rng_state = checkpoint.get("rng_state", None)
        if isinstance(rng_state, dict):
            try:
                random.setstate(rng_state["python_random"])
            except Exception as e:
                logger.warning(f"RNG restore: python_random failed: {type(e).__name__}: {e}")
            try:
                np.random.set_state(rng_state["numpy_random"])
            except Exception as e:
                logger.warning(f"RNG restore: numpy_random failed: {type(e).__name__}: {e}")
            try:
                torch.set_rng_state(rng_state["torch_cpu"])
            except Exception as e:
                logger.warning(f"RNG restore: torch_cpu failed: {type(e).__name__}: {e}")
            cuda_state = rng_state.get("torch_cuda", None)
            if torch.cuda.is_available() and cuda_state is not None:
                try:
                    torch.cuda.set_rng_state_all(cuda_state)
                except Exception as e:
                    logger.warning(f"RNG restore: torch_cuda failed: {type(e).__name__}: {e}")

        unfrozen_state = checkpoint.get("unfrozen_teacher_state", None)
        if (
            unfrozen_state is not None
            and getattr(self, "unfrozen_teacher_model", None) is not None
            and isinstance(unfrozen_state, dict)
        ):
            try:
                self.unfrozen_teacher_model.load_state_dict(unfrozen_state, strict=False)
            except Exception as e:
                logger.warning(
                    "Failed to restore unfrozen teacher weights: %s: %s",
                    type(e).__name__,
                    e,
                )

        if "evaluator_state" in checkpoint:
            eval_state = checkpoint["evaluator_state"]
            self.evaluator.evaluation_history = eval_state["evaluation_history"]
            self.evaluator.task_performance_matrix = defaultdict(dict, eval_state["task_performance_matrix"])
            # .get() for backward compat with checkpoints written before these matrices
            # were persisted (they will simply start empty and refill from the resume point).
            self.evaluator.task_performance_matrix_fixed = defaultdict(
                dict, eval_state.get("task_performance_matrix_fixed", {})
            )
            self.evaluator.task_performance_matrix_zs = defaultdict(
                dict, eval_state.get("task_performance_matrix_zs", {})
            )
            self.evaluator.expert_performance = defaultdict(dict, eval_state["expert_performance"])
            self.evaluator.future_task_baselines = eval_state["future_task_baselines"]

        logger.info(f"✅ Checkpoint loaded successfully")

    def __del__(self):
        if hasattr(self, "tb_writer") and self.tb_writer:
            self.tb_writer.close()
