"""Mixture of Experts (MoE) core components for continual learning."""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
from pathlib import Path
import json
import logging
import time
import numpy as np
import math
import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .student import StudentModel
from .teacher import TeacherModel

logger = logging.getLogger(__name__)


def should_refresh_cached_refs(
    cached_refs: Optional[List[nn.Module]],
    iteration: int,
    refresh_interval: int,
) -> bool:
    if cached_refs is None:
        return True
    if int(refresh_interval) <= 0:
        return False
    return ((int(iteration) - 1) % int(refresh_interval)) == 0


def should_apply_sacred_for_task(
    task_id: Optional[int],
    sacred_start_task: int,
) -> bool:
    """Return whether SACED training is active for the current task."""
    if int(sacred_start_task) == 0:
        return True
    if task_id is None:
        return False
    return int(task_id) >= int(sacred_start_task)


def apply_severity_topk_floor(
    base_top_k: int,
    *,
    severity: float,
    severity_threshold: Optional[float],
    min_top_k: int,
    num_experts: int,
) -> int:
    top_k = max(1, int(base_top_k))
    if severity_threshold is None or float(severity) < float(severity_threshold):
        return min(top_k, max(1, int(num_experts)))
    calibrated_top_k = max(top_k, int(min_top_k))
    return min(calibrated_top_k, max(1, int(num_experts)))


class SacredStepState:
    """Own SACrED graph references and detached per-step diagnostics."""

    def __init__(self) -> None:
        self.sacred_loss: Optional[torch.Tensor] = None
        self.sacred_losses: Optional[Dict[str, Any]] = None
        self.sacred_raw_loss: Optional[torch.Tensor] = None
        self.attempted_loss: Optional[float] = None
        self.applied_loss: float = 0.0
        self.status: str = "not_attempted"
        self.gradient_cosine: Optional[float] = None
        self.graph_cleanup_required: bool = False

    def record_losses(
        self,
        sacred_losses: Dict[str, Any],
        *,
        fallback_loss: torch.Tensor,
    ) -> None:
        self.sacred_losses = sacred_losses
        self.sacred_loss = sacred_losses.get("sacred_loss", fallback_loss)
        raw_loss = sacred_losses.get("sacred_raw_loss")
        self.sacred_raw_loss = raw_loss if isinstance(raw_loss, torch.Tensor) else None
        self.attempted_loss = float(self.sacred_loss.detach().item())
        self.status = "attempted"

    def mark_applied(self) -> None:
        self.applied_loss = self.attempted_loss if self.attempted_loss is not None else 0.0
        self.status = "applied"
        self.graph_cleanup_required = False

    def mark_not_applied(self, status: str) -> None:
        self.applied_loss = 0.0
        self.status = status
        self.graph_cleanup_required = self.sacred_loss is not None or self.sacred_losses is not None

    def release_graph_references(self) -> None:
        """Drop every retained SACrED graph owner while keeping scalar diagnostics."""
        self.sacred_loss = None
        self.sacred_losses = None
        self.sacred_raw_loss = None
        self.graph_cleanup_required = False


def evaluate_sacred_gradient_conflict_gate(
    non_sacred_loss: torch.Tensor,
    sacred_loss: torch.Tensor,
    optimizer: optim.Optimizer,
    *,
    threshold: float = 0.0,
    loss_scale: float = 1.0,
) -> Tuple[bool, Optional[float]]:
    """Return whether SACrED should be applied and its gradient cosine.

    The comparison is restricted to trainable parameters owned by ``optimizer``.
    ``torch.autograd.grad`` leaves ``param.grad`` unchanged. Applying the same
    AMP scale to both losses mirrors the final scaled backward without changing
    their cosine. Missing, zero-norm, or invalid gradients fail open.
    """
    try:
        threshold = float(threshold)
        if not math.isfinite(threshold):
            threshold = 0.0
        loss_scale = float(loss_scale)
        if not math.isfinite(loss_scale) or loss_scale <= 0.0:
            loss_scale = 1.0

        parameters: List[torch.Tensor] = []
        seen_parameter_ids: Set[int] = set()
        for group in optimizer.param_groups:
            for parameter in group.get("params", []):
                parameter_id = id(parameter)
                if parameter.requires_grad and parameter_id not in seen_parameter_ids:
                    parameters.append(parameter)
                    seen_parameter_ids.add(parameter_id)

        if (
            not parameters
            or not non_sacred_loss.requires_grad
            or not sacred_loss.requires_grad
        ):
            return True, None

        # GradScaler multiplies by an FP32 scale tensor. Mirror that promotion so
        # a large scale cannot overflow the scalar loss before backward begins.
        scaled_non_sacred_loss = non_sacred_loss.float() * loss_scale
        scaled_sacred_loss = sacred_loss.float() * loss_scale
        non_sacred_grads = torch.autograd.grad(
            scaled_non_sacred_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        sacred_grads = torch.autograd.grad(
            scaled_sacred_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )

        def _unscale_grads(
            gradients: Tuple[Optional[torch.Tensor], ...],
        ) -> List[Optional[torch.Tensor]]:
            unscaled_gradients: List[Optional[torch.Tensor]] = []
            for gradient in gradients:
                if gradient is None:
                    unscaled_gradients.append(None)
                    continue
                gradient = gradient.detach().float().div(loss_scale)
                unscaled_gradients.append(gradient)
            return unscaled_gradients

        non_sacred_grads = _unscale_grads(non_sacred_grads)
        sacred_grads = _unscale_grads(sacred_grads)

        non_sacred_partial_norms = [
            torch.linalg.vector_norm(gradient)
            for gradient in non_sacred_grads
            if gradient is not None
        ]
        sacred_partial_norms = [
            torch.linalg.vector_norm(gradient)
            for gradient in sacred_grads
            if gradient is not None
        ]
        if not non_sacred_partial_norms or not sacred_partial_norms:
            return True, None

        non_sacred_norm = torch.linalg.vector_norm(torch.stack(non_sacred_partial_norms))
        sacred_norm = torch.linalg.vector_norm(torch.stack(sacred_partial_norms))
        if (
            not bool(torch.isfinite(non_sacred_norm).item())
            or not bool(torch.isfinite(sacred_norm).item())
            or float(non_sacred_norm.item()) <= 0.0
            or float(sacred_norm.item()) <= 0.0
        ):
            return True, None

        cosine = torch.zeros((), device=non_sacred_norm.device, dtype=torch.float64)
        for non_sacred_grad, sacred_grad in zip(non_sacred_grads, sacred_grads):
            if non_sacred_grad is None or sacred_grad is None:
                continue
            cosine = cosine + (
                (non_sacred_grad / non_sacred_norm)
                * (sacred_grad / sacred_norm)
            ).sum(dtype=torch.float64)

        if not bool(torch.isfinite(cosine).item()):
            return True, None
        cosine_value = min(1.0, max(-1.0, float(cosine.item())))
        return cosine_value >= threshold, cosine_value
    except Exception as error:
        logger.warning("SACrED gradient-conflict gate failed open: %s", error)
        return True, None


def clamp_ood_zeroshot_fallback_blend(value: Any) -> float:
    """Return a finite OOD fallback blend coefficient in ``[0, 1]``.

    Invalid values fall back to ``1.0`` so an absent or malformed optional key
    preserves the historical hard-replacement behavior.
    """
    try:
        blend = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(blend):
        return 1.0
    return min(1.0, max(0.0, blend))


def blend_ood_zeroshot_probabilities(
    expert_probs: torch.Tensor,
    fallback_probs: torch.Tensor,
    blend: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Blend valid expert/frozen-ZS probabilities and return consistent outputs.

    The returned logits are normalized log-probabilities, so applying softmax to
    them reproduces the returned probabilities. Invalid, non-finite, negative,
    empty, or shape-mismatched inputs return ``None`` and let the caller retain
    the expert output.
    """
    if not isinstance(expert_probs, torch.Tensor) or not isinstance(fallback_probs, torch.Tensor):
        return None
    if expert_probs.ndim != 2 or fallback_probs.ndim != 2:
        return None
    if expert_probs.shape != fallback_probs.shape or expert_probs.numel() == 0:
        return None
    if not expert_probs.is_floating_point() or not fallback_probs.is_floating_point():
        return None

    beta = clamp_ood_zeroshot_fallback_blend(blend)
    work_dtype = (
        torch.float64
        if expert_probs.dtype == torch.float64 or fallback_probs.dtype == torch.float64
        else torch.float32
    )
    expert = expert_probs.to(dtype=work_dtype)
    fallback = fallback_probs.to(device=expert.device, dtype=work_dtype)
    if not bool(torch.isfinite(expert).all().item()) or not bool(torch.isfinite(fallback).all().item()):
        return None
    if bool((expert < 0).any().item()) or bool((fallback < 0).any().item()):
        return None

    expert_sums = expert.sum(dim=-1, keepdim=True)
    fallback_sums = fallback.sum(dim=-1, keepdim=True)
    if (
        not bool(torch.isfinite(expert_sums).all().item())
        or not bool(torch.isfinite(fallback_sums).all().item())
        or bool((expert_sums <= 0).any().item())
        or bool((fallback_sums <= 0).any().item())
    ):
        return None

    expert = expert / expert_sums
    fallback = fallback / fallback_sums
    mixed = expert.mul(1.0 - beta).add(fallback, alpha=beta)
    mixed_sums = mixed.sum(dim=-1, keepdim=True)
    if not bool(torch.isfinite(mixed).all().item()) or bool((mixed_sums <= 0).any().item()):
        return None

    mixed = mixed / mixed_sums
    # Prevent log(0) while keeping the result a normalized distribution.
    mixed = mixed.clamp_min(torch.finfo(work_dtype).tiny)
    mixed = mixed / mixed.sum(dim=-1, keepdim=True)
    logits = mixed.log()
    probs = F.softmax(logits, dim=-1)
    if not bool(torch.isfinite(logits).all().item()) or not bool(torch.isfinite(probs).all().item()):
        return None
    return logits, probs


def build_sacred_coactivation_payload(
    gating_weights: torch.Tensor,
    *,
    current_idx: int,
    ref_indices: Dict[str, int],
    top_k: int,
    training_only_empty_mask_soft_fallback: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    if gating_weights.ndimension() != 2:
        raise ValueError("Expected gating_weights to have shape [batch, experts]")
    if type(training_only_empty_mask_soft_fallback) is not bool:
        raise TypeError("training_only_empty_mask_soft_fallback must be a boolean")

    num_experts = int(gating_weights.shape[1])
    effective_top_k = max(1, min(int(top_k), num_experts))
    _, topk_indices = torch.topk(gating_weights, k=effective_top_k, dim=1)

    in_topk_cur = (topk_indices == int(current_idx)).any(dim=1)
    p_cur = gating_weights[:, int(current_idx)].clamp_min(0.0)

    coactivation_masks: Dict[str, torch.Tensor] = {}
    coactivation_weights: Dict[str, torch.Tensor] = {}
    ref_weights: Dict[str, torch.Tensor] = {}

    for ref_key, ref_idx in ref_indices.items():
        in_topk_ref = (topk_indices == int(ref_idx)).any(dim=1)
        co_mask = in_topk_cur & in_topk_ref
        has_hard_overlap = bool(co_mask.any().item())
        p_ref = gating_weights[:, int(ref_idx)].clamp_min(0.0)

        soft_weights = torch.sqrt((p_cur * p_ref).clamp_min(0.0))
        norm_basis = soft_weights[co_mask] if has_hard_overlap else soft_weights
        norm = norm_basis.mean().clamp_min(1e-8)
        soft_weights = (soft_weights / norm).clamp_min(0.0)

        overlap = co_mask.float().mean()
        coactivation_masks[ref_key] = (
            torch.ones_like(co_mask)
            if training_only_empty_mask_soft_fallback and not has_hard_overlap
            else co_mask
        )
        coactivation_weights[ref_key] = soft_weights
        ref_weights[ref_key] = overlap.mul(0.5).add(0.5)

    return coactivation_masks, coactivation_weights, ref_weights


def calibrated_router_compatibility_score(
    gating_weights: torch.Tensor,
    *,
    current_idx: int,
    candidate_idx: int,
) -> torch.Tensor:
    """Return candidate likelihood conditioned on current-expert likelihood."""
    if gating_weights.ndimension() != 2:
        raise ValueError("Expected gating_weights to have shape [batch, experts]")
    num_experts = int(gating_weights.shape[1])
    if not 0 <= int(current_idx) < num_experts:
        raise IndexError("current_idx is outside the expert dimension")
    if not 0 <= int(candidate_idx) < num_experts:
        raise IndexError("candidate_idx is outside the expert dimension")

    p_current = gating_weights[:, int(current_idx)].clamp_min(0.0)
    p_candidate = gating_weights[:, int(candidate_idx)].clamp_min(0.0)
    normalizer = p_current.sum().clamp_min(1e-8)
    return (p_current * p_candidate).sum() / normalizer


def _sacred_training_only_empty_mask_soft_fallback_enabled(
    config: Dict[str, Any],
) -> bool:
    kd_config = config.get("knowledge_distillation", {})
    if not isinstance(kd_config, dict):
        raise TypeError("knowledge_distillation must be a mapping")
    enabled = kd_config.get("sacred_training_only_empty_mask_soft_fallback", False)
    if type(enabled) is not bool:
        raise TypeError(
            "knowledge_distillation.sacred_training_only_empty_mask_soft_fallback "
            "must be a boolean"
        )
    return enabled


class DenseSparseManager:
    def __init__(
        self,
        config: Dict[str, Any],
        moe_model: "MixtureOfExpertsModel",
        device: Optional[torch.device] = None,
        tb_writer: Optional[Any] = None,
    ):
        self.config = config
        self.moe_model = moe_model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tb_writer = tb_writer

        self.use_sparse_training = self.config['moe']['use_sparse_training']
        self.use_sparse_inference = self.config['moe']['use_sparse_inference']
        self.max_active_experts = self.config['moe']['max_active_experts']
        self.top_k_training = self.config['moe']['top_k_training']
        self.top_k_inference = self.config['moe']['top_k_inference']
        self.top_k_inference_id = self.config['moe']['top_k_inference_id']
        self.top_k_inference_ood = self.config['moe']['top_k_inference_ood']
        self.entropy_regularization_weight = self.config['moe']['entropy_regularization_weight']
        self.load_balancing_weight = self.config['moe']['load_balancing_weight']
        self.use_autoencoder_gating = self.config['moe']['use_autoencoder_gating']

        self.gating_type = self.config['moe']['gating']['type']
        self.gating_temperature = self.config['moe']['gating']['temperature']
        self.gating_sharpness_gamma = self.config['moe']['gating']['sharpness_gamma']
        self.gating_reconstruction_threshold = self.config['moe']['gating']['reconstruction_threshold']
        self.gating_confidence_threshold = self.config['moe']['gating']['confidence_threshold']

        self.use_disjoint_training = self.config['moe']['gating']['autoencoder']['use_disjoint_training']
        self.use_pretrained_feature_extractor = self.config['moe']['gating']['autoencoder']['use_pretrained_feature_extractor']
        self.autoencoder_iterations = self.config['moe']['gating']['autoencoder']['autoencoder_iterations']
        self.autoencoder_learning_rate = self.config['moe']['gating']['autoencoder']['learning_rate']
        self.autoencoder_feature_dim = self.config['moe']['gating']['autoencoder']['feature_dim']

        self._in_training_mode = False
        self._current_expert_id = None

        self.background_error_mean = None
        self.background_error_std = None

        self._last_is_ood: bool = False
        self._last_ood_severity: float = 0.0

        self.grouped_ae_aggregation = self.config['moe']['gating']['grouped_ae_aggregation']
        self.grouped_ae_softmax_temperature = float(self.config['moe']['gating']['grouped_ae_softmax_temperature'])
        self.grouped_ae_softmax_ood_factor = float(self.config['moe']['gating']['grouped_ae_softmax_ood_factor'])

        from collections import deque
        self.gating_statistics = {}
        self.gating_stats_window_size = 100

        self._diagnostics_calls: int = 0
        self._in_forward_training: bool = False
        self._routing_file_calls: int = 0
        self._routing_file_calls_by_event: Dict[str, int] = {}
        self._routing_diag_error_logged: Set[str] = set()

    def _log_routing_diagnostics_error_once(self, key: str, exc: Exception) -> None:
        try:
            if key in self._routing_diag_error_logged:
                return
            self._routing_diag_error_logged.add(key)
        except Exception:
            return
        logger.warning(
            "Routing diagnostics logging failed (%s): %s: %s",
            key,
            type(exc).__name__,
            exc,
            exc_info=True,
        )

    def _get_routing_diagnostics_path(self) -> Optional[Path]:
        try:
            gating_cfg = self.config.get("moe", {}).get("gating", {}) if isinstance(self.config, dict) else {}
            diag_cfg = gating_cfg.get("diagnostics_config", {}) if isinstance(gating_cfg, dict) else {}
            if not (isinstance(diag_cfg, dict) and bool(diag_cfg.get("save_to_file", False))):
                return None

            exp_cfg = self.config.get("experiment", {}) if isinstance(self.config, dict) else {}
            run_dir = exp_cfg.get("run_dir", None) if isinstance(exp_cfg, dict) else None
            if not run_dir:
                return None

            file_name = str(diag_cfg.get("file_name", "routing_diagnostics.jsonl"))
            return (Path(str(run_dir)).expanduser().resolve() / file_name)
        except Exception:
            return None

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(record)
            payload.setdefault("ts", float(time.time()))
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.warning("Failed to write routing diagnostics to %s: %s", path, e)

    def _maybe_log_routing_record(self, record: Dict[str, Any]) -> None:
        path = self._get_routing_diagnostics_path()
        if path is None:
            return

        gating_cfg = self.config.get("moe", {}).get("gating", {}) if isinstance(self.config, dict) else {}
        diag_cfg = gating_cfg.get("diagnostics_config", {}) if isinstance(gating_cfg, dict) else {}
        log_in_train = bool(diag_cfg.get("log_in_train", False)) if isinstance(diag_cfg, dict) else False

        in_train_ctx = (
            bool(getattr(self, "_in_training_mode", False))
            or bool(getattr(self, "_in_forward_training", False))
            or bool(torch.is_grad_enabled())
        )
        if in_train_ctx and not log_in_train:
            return

        event = str(record.get("event", "") or "")

        try:
            min_experts = int(diag_cfg.get("min_num_experts_to_log", 1)) if isinstance(diag_cfg, dict) else 1
        except Exception:
            min_experts = 1
        if min_experts > 1:
            try:
                n = record.get("num_experts", None)
                if n is not None and int(n) < min_experts:
                    return
            except Exception:
                pass

        try:
            only_task_ids = diag_cfg.get("only_task_ids", None) if isinstance(diag_cfg, dict) else None
        except Exception:
            only_task_ids = None
        if isinstance(only_task_ids, list) and len(only_task_ids) > 0:
            try:
                allowed = {int(x) for x in only_task_ids}
                tid = record.get("task_id_for_gating", None)
                if tid is None or int(tid) not in allowed:
                    return
            except Exception:
                return

        if event == "batch_router":
            try:
                if isinstance(diag_cfg, dict) and (not bool(diag_cfg.get("log_batch_router", True))):
                    return
            except Exception:
                pass
            try:
                applied = record.get("applied", None)
                if applied is True and isinstance(diag_cfg, dict) and (not bool(diag_cfg.get("log_batch_router_applied_true", True))):
                    return
                if applied is False and isinstance(diag_cfg, dict) and (not bool(diag_cfg.get("log_batch_router_applied_false", True))):
                    return
            except Exception:
                pass

        elif event == "sparse_topk_selection":
            try:
                if isinstance(diag_cfg, dict) and (not bool(diag_cfg.get("log_sparse_topk_selection", True))):
                    return
            except Exception:
                pass
            try:
                selected = record.get("selected_expert_ids", [])
                n_selected = len(selected) if isinstance(selected, list) else 0
                is_multi = n_selected > 1
                is_ood = bool(record.get("is_ood", False))
                top_k_eff = record.get("top_k", None)
                top_k_eff_int = int(top_k_eff) if top_k_eff is not None else None

                allow = False
                if is_multi and bool(diag_cfg.get("log_sparse_topk_multi_expert", True)):
                    allow = True
                elif is_ood and bool(diag_cfg.get("log_sparse_topk_when_ood", True)):
                    allow = True
                elif (top_k_eff_int is not None and top_k_eff_int > 1) and bool(diag_cfg.get("log_sparse_topk_when_topk_gt1", True)):
                    allow = True
                elif (not is_multi) and bool(diag_cfg.get("log_sparse_topk_single_expert", True)):
                    allow = True

                if not allow:
                    return
            except Exception:
                return

        elif event == "gating_root_cause":
            try:
                if isinstance(diag_cfg, dict) and (not bool(diag_cfg.get("log_root_cause", True))):
                    return
            except Exception:
                pass
            try:
                if bool(diag_cfg.get("log_gating_root_cause_only_when_ood", False)):
                    ood_payload = record.get("ood", None)
                    if not (isinstance(ood_payload, dict) and bool(ood_payload.get("is_ood", False))):
                        return
            except Exception:
                pass

        try:
            every = int(diag_cfg.get("save_every_n_calls", 1)) if isinstance(diag_cfg, dict) else 1
        except Exception:
            every = 1
        try:
            by_event = diag_cfg.get("save_every_n_calls_by_event", None) if isinstance(diag_cfg, dict) else None
            if isinstance(by_event, dict) and event:
                every = int(by_event.get(event, every))
        except Exception:
            pass
        every = max(1, int(every))

        try:
            c = int(self._routing_file_calls_by_event.get(event, 0)) + 1
            self._routing_file_calls_by_event[event] = c
            if (c % every) != 0:
                return
        except Exception:
            self._routing_file_calls += 1
            if (self._routing_file_calls % every) != 0:
                return

        self._append_jsonl(path, record)

    @torch.no_grad()
    def compute_background_statistics(
        self,
        autoencoders: Dict[int, "AutoencoderGatingNetwork"],
        data_loader: DataLoader,
        max_batches: int = 100,
    ) -> None:

        if not autoencoders:
            logger.warning("No autoencoders provided for background statistics computation")
            return

        for autoencoder in autoencoders.values():
            autoencoder.eval()

        autoencoder_errors = {ae_id: [] for ae_id in autoencoders.keys()}

        logger.info(f"📊 Computing background statistics for {len(autoencoders)} autoencoders on shared batches (max: {max_batches})...")

        batch_count = 0
        with torch.no_grad():
            for batch in data_loader:
                if batch_count >= max_batches:
                    break
                data = batch[0] if isinstance(batch, (list, tuple)) else batch
                images = data.to(self.device)

                if images.dim() not in [3, 4]:
                    continue

                if images.dim() == 3:
                    images = images.unsqueeze(0)

                batch_count += 1

                for ae_id, autoencoder in autoencoders.items():
                    try:
                        if isinstance(autoencoder, GroupedAutoencoder):
                            errors = autoencoder.get_raw_reconstruction_error(images)
                        else:
                            errors = autoencoder.reconstruction_error(images)
                        autoencoder_errors[ae_id].append(errors)
                    except Exception as e:
                        logger.warning(f"Skipping batch for autoencoder {ae_id}: {e}")
                        continue

        logger.info(f"   Processed {batch_count} batches - computing per-autoencoder statistics...")

        method = str(self.config['moe']['gating']['background_stats']['method']).lower()
        clip_top = float(self.config['moe']['gating']['background_stats']['clip_top_percent'])
        ema_alpha = float(self.config['moe']['gating']['background_stats']['ema_alpha'])
        use_ema = bool(self.config['moe']['gating']['background_stats']['update_ema'])
        freeze_eval = bool(self.config['moe']['gating']['background_stats']['freeze_during_eval'])
        force_update_raw = self.config['moe']['gating']['background_stats'].get('force_update', True)
        force_update = bool(force_update_raw)
        allow_update = True if force_update else ((not freeze_eval) or bool(self._in_training_mode))

        def _robust_mu_sigma(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            med = x.median()
            mad = (x - med).abs().median()
            sigma = (mad * 1.4826).clamp(min=1e-6)
            return med, sigma

        def _clip_top_mu_sigma(x: torch.Tensor, top_p: float) -> Tuple[torch.Tensor, torch.Tensor]:
            if top_p <= 0.0:
                mu = x.mean()
                sigma = x.std().clamp(min=1e-6)
                return mu, sigma
            try:
                cutoff = torch.quantile(x, q=max(0.0, min(1.0, 1.0 - top_p)))
            except Exception:
                cutoff = x.max()
            x_clip = x[x <= cutoff]
            if x_clip.numel() < max(10, int(0.5 * x.numel())):
                x_clip = x
            mu = x_clip.mean()
            sigma = x_clip.std().clamp(min=1e-6)
            return mu, sigma

        for ae_id, autoencoder in autoencoders.items():
            if not autoencoder_errors[ae_id]:
                logger.warning(f"   ⚠️  No valid errors for autoencoder {ae_id}")
                continue

            errors = torch.cat(autoencoder_errors[ae_id], dim=0)
            log_errors = torch.log(torch.clamp(errors, min=1e-12)).to(self.device)

            if method == "robust":
                bg_mean, bg_std = _robust_mu_sigma(log_errors)
            elif method == "clip":
                bg_mean, bg_std = _clip_top_mu_sigma(log_errors, clip_top)
            else:
                bg_mean = log_errors.mean()
                bg_std = log_errors.std().clamp(min=1e-6)

            if hasattr(autoencoder, 'background_error_mean'):
                if allow_update:
                    if use_ema and torch.is_tensor(autoencoder.background_error_mean) and torch.is_tensor(autoencoder.background_error_std):
                        prev_mu = autoencoder.background_error_mean
                        prev_sigma = autoencoder.background_error_std
                        new_mu = (1.0 - ema_alpha) * prev_mu + ema_alpha * bg_mean
                        new_sigma = (1.0 - ema_alpha) * prev_sigma + ema_alpha * bg_std
                        autoencoder.background_error_mean = new_mu
                        autoencoder.background_error_std = new_sigma
                    else:
                        autoencoder.background_error_mean = bg_mean
                        autoencoder.background_error_std = bg_std

                logger.info(
                    f"   Autoencoder {ae_id}: bg_mean={bg_mean.item():.4f}, "
                    f"bg_std={bg_std.item():.4f}, samples={errors.size(0)}"
                )

            if isinstance(autoencoder, GroupedAutoencoder):
                autoencoder.set_calibration_params(
                    background_mean=float(bg_mean.item()),
                    background_std=float(bg_std.item()),
                    temperature=float(self.gating_temperature)
                )
                autoencoder.recalibrate_members(base_temperature=float(self.gating_temperature))

        all_errors = []
        for errors_list in autoencoder_errors.values():
            if errors_list:
                all_errors.extend(errors_list)

        if all_errors:
            all_errors_tensor = torch.cat(all_errors, dim=0)
            log_errors = torch.log(torch.clamp(all_errors_tensor, min=1e-12)).to(self.device)
            if method == "robust":
                g_mu, g_sigma = _robust_mu_sigma(log_errors)
            elif method == "clip":
                g_mu, g_sigma = _clip_top_mu_sigma(log_errors, clip_top)
            else:
                g_mu = log_errors.mean()
                g_sigma = log_errors.std().clamp(min=1e-6)

            if allow_update:
                if use_ema and (self.background_error_mean is not None) and (self.background_error_std is not None):
                    prev_mu = torch.tensor(float(self.background_error_mean), device=self.device)
                    prev_sigma = torch.tensor(float(self.background_error_std), device=self.device)
                    new_mu = (1.0 - ema_alpha) * prev_mu + ema_alpha * g_mu
                    new_sigma = (1.0 - ema_alpha) * prev_sigma + ema_alpha * g_sigma
                    self.background_error_mean = float(new_mu.item())
                    self.background_error_std = float(new_sigma.item())
                else:
                    self.background_error_mean = float(g_mu.item())
                    self.background_error_std = float(g_sigma.item())

            display_mu = float(self.background_error_mean) if self.background_error_mean is not None else float(g_mu.item())
            display_sigma = float(self.background_error_std) if self.background_error_std is not None else float(g_sigma.item())
            logger.info(
                f"✅ Global background stats - mean: {display_mu:.4f}, "
                f"std: {display_sigma:.4f} (aggregated from all autoencoders, "
                f"{batch_count} batches processed)"
            )

            try:
                assign_global = bool(self.config['moe']['gating']['background_stats'].get('assign_global_to_all', False))
            except Exception:
                assign_global = False
            if assign_global and allow_update:
                g_mu_val = float(display_mu)
                g_sigma_val = float(max(display_sigma, 1e-6))
                for ae_id, autoencoder in autoencoders.items():
                    try:
                        if isinstance(autoencoder, GroupedAutoencoder):
                            autoencoder.set_calibration_params(
                                background_mean=g_mu_val,
                                background_std=g_sigma_val,
                                temperature=float(self.gating_temperature),
                            )
                            autoencoder.recalibrate_members(base_temperature=float(self.gating_temperature))
                        elif hasattr(autoencoder, "background_error_mean") and hasattr(autoencoder, "background_error_std"):
                            autoencoder.background_error_mean = torch.tensor(g_mu_val, device=self.device)
                            autoencoder.background_error_std = torch.tensor(g_sigma_val, device=self.device)
                    except Exception as assign_err:
                        logger.warning(
                            "Failed to assign global background stats to autoencoder %s: %s",
                            ae_id,
                            assign_err,
                        )
                logger.info(
                    "✅ Assigned global background stats to all autoencoders (mean=%.4f, std=%.4f)",
                    g_mu_val,
                    g_sigma_val,
            )

    def set_expert_training_modes(self, all_experts: Dict[Union[str, int], "StudentModel"], current_expert_id: Union[str, int]):
        for expert_id, expert in all_experts.items():
            if str(expert_id) == str(current_expert_id):
                expert.train()
                for param in expert.parameters():
                    param.requires_grad = True
            else:
                expert.eval()
                for param in expert.parameters():
                    param.requires_grad = False

    def train_autoencoder_only(
        self,
        autoencoder: "AutoencoderGatingNetwork",
        train_loader: DataLoader,
        reference_loader: Optional[DataLoader] = None,
        num_iterations: int = 500,
    ) -> Dict[str, Any]:

        return autoencoder.train_autoencoder(
            train_loader=train_loader,
            reference_loader=reference_loader,
            num_iterations=num_iterations,
            learning_rate=self.autoencoder_learning_rate,
            use_mixed_precision=False,
        )

    def _select_similar_reference_experts(
        self,
        expert_id: Union[str, int],
        all_experts: nn.ModuleDict,
        all_autoencoders: Optional[Dict[int, "AutoencoderGatingNetwork"]],
        images: torch.Tensor,
        max_references: int = 3,
        reference_images: Optional[torch.Tensor] = None,
        reference_texts: Optional[List[str]] = None,
        teacher_model: Optional[Any] = None
    ) -> List[nn.Module]:
        if all_experts is None or len(all_experts) <= 1:
            return []

        current_expert_id_int = int(expert_id.replace('expert_', '')) if isinstance(expert_id, str) and 'expert_' in expert_id else int(expert_id)

        # SACED selection mode (configurable for EXP-6 ablation)
        selection_mode = self.config.get("knowledge_distillation", {}).get(
            "sacred_selection_mode", "full"
        )

        if selection_mode == "all_prior":
            # Use ALL prior experts as references (no selection)
            expert_key = f"expert_{current_expert_id_int}" if not isinstance(expert_id, str) or 'expert_' not in expert_id else expert_id
            return [exp for k, exp in all_experts.items() if str(k) != str(expert_key)][:max_references * 3]

        if selection_mode == "random":
            import random as _rand
            expert_key = f"expert_{current_expert_id_int}" if not isinstance(expert_id, str) or 'expert_' not in expert_id else expert_id
            others = [exp for k, exp in all_experts.items() if str(k) != str(expert_key)]
            _rand.shuffle(others)
            return others[:max_references]

        if reference_images is not None and reference_texts is not None and teacher_model is not None:
            try:
                all_expert_ids = list(self.moe_model.expert_manager.experts.keys())
                key_to_index = {str(k): i for i, k in enumerate(all_expert_ids)}
                if isinstance(expert_id, str):
                    current_key = expert_id
                else:
                    ek = f"expert_{int(expert_id)}"
                    current_key = ek if ek in all_expert_ids else str(expert_id)
                if current_key not in key_to_index:
                    current_key = next((k for k in all_expert_ids if str(current_expert_id_int) in str(k)), all_expert_ids[0])
                current_idx = key_to_index[current_key]

                gating_weights = self.moe_model._compute_gating_weights(reference_images, task_id=None, prior_k_eval=None)
                severity = float(getattr(self.moe_model, "_last_ood_severity", 0.0))
                severity_cfg = self.config.get("moe", {}).get("gating", {}).get("severity_topk_calibration", {})
                severity_threshold = (
                    severity_cfg.get("coactivation_severity_threshold", self.config['moe']['gating']['ood_tier2_threshold'])
                    if bool(severity_cfg.get("enabled", False))
                    else None
                )
                min_top_k = int(severity_cfg.get("min_top_k", 2)) if bool(severity_cfg.get("enabled", False)) else 2
                top_k = apply_severity_topk_floor(
                    1,
                    severity=severity,
                    severity_threshold=severity_threshold,
                    min_top_k=min_top_k,
                    num_experts=int(gating_weights.shape[1]),
                )

                _, topk_indices = torch.topk(gating_weights, k=min(top_k, gating_weights.shape[1]), dim=1)  # [B, K]

                student_key = current_key
                student_expert = all_experts[student_key]
                with torch.no_grad():
                    stu_out = student_expert.zero_shot_classify(
                        images=reference_images,
                        texts=reference_texts,
                        output_attentions=False,
                        return_intermediate_features=False
                    )
                    if 'probs' in stu_out and stu_out['probs'] is not None:
                        stu_probs = stu_out['probs']  # [B, C]
                    elif 'logits_per_image' in stu_out and stu_out['logits_per_image'] is not None:
                        stu_probs = F.softmax(stu_out['logits_per_image'], dim=-1)
                    else:
                        stu_probs = F.softmax(stu_out['logits'], dim=-1)
                    stu_top1 = stu_probs.argmax(dim=-1)  # [B]

                    base_out = teacher_model.zero_shot_classify(
                        images=reference_images,
                        texts=reference_texts,
                        output_attentions=False,
                        return_intermediate_features=False
                    )
                    base_probs = base_out['probs'] if 'probs' in base_out else F.softmax(base_out['logits_per_image'], dim=-1)

                candidates: List[Tuple[float, str, nn.Module]] = []
                B = reference_images.shape[0]

                for exp_key, candidate in all_experts.items():
                    if str(exp_key) == str(student_key):
                        continue
                    cand_idx = key_to_index.get(str(exp_key), None)
                    if cand_idx is None:
                        continue

                    if selection_mode in {
                        "router_likelihood",
                        "router_likelihood_only",
                    }:
                        score = float(
                            calibrated_router_compatibility_score(
                                gating_weights,
                                current_idx=current_idx,
                                candidate_idx=cand_idx,
                            ).item()
                        )
                        candidates.append((score, str(exp_key), candidate))
                        continue

                    in_topk_current = (topk_indices == current_idx).any(dim=1)  # [B]
                    in_topk_cand = (topk_indices == cand_idx).any(dim=1)  # [B]
                    co_mask = in_topk_current & in_topk_cand
                    overlap = float(co_mask.float().mean().item()) if B > 0 else 0.0

                    try:
                        original_device = next(candidate.parameters()).device
                        target_device = reference_images.device
                        if original_device != target_device:
                            candidate.to(target_device)

                        with torch.no_grad():
                            cand_out = candidate.zero_shot_classify(
                                images=reference_images,
                                texts=reference_texts,
                                output_attentions=False,
                                return_intermediate_features=False
                            )
                            if 'probs' in cand_out and cand_out['probs'] is not None:
                                cand_probs = cand_out['probs']  # [B, C]
                            elif 'logits_per_image' in cand_out and cand_out['logits_per_image'] is not None:
                                cand_probs = F.softmax(cand_out['logits_per_image'], dim=-1)
                            else:
                                cand_probs = F.softmax(cand_out['logits'], dim=-1)
                            cand_top1 = cand_probs.argmax(dim=-1)

                        if original_device != target_device:
                            candidate.to(original_device)

                        agreement = float((stu_top1 == cand_top1).float().mean().item()) if B > 0 else 0.0

                        row_cos = F.cosine_similarity(stu_probs, cand_probs, dim=-1)  # [B]
                        cs = float(row_cos.mean().item())
                        bridge_corrected = cs

                        # Configurable selection mode for ablation (EXP-6)
                        selection_mode = self.config.get("knowledge_distillation", {}).get(
                            "sacred_selection_mode", "full"
                        )
                        if selection_mode == "co_activation_only":
                            score = overlap
                        elif selection_mode == "top1_only":
                            score = agreement
                        elif selection_mode == "distribution_only":
                            score = bridge_corrected
                        else:  # "full" (default)
                            score = 0.5 * overlap + 0.3 * agreement + 0.2 * bridge_corrected
                        candidates.append((score, str(exp_key), candidate))
                    except RuntimeError as mem_err:
                        if "out of memory" in str(mem_err).lower():
                            logger.warning(f"OOM during candidate {exp_key} scoring, skipping")
                            torch.cuda.empty_cache()
                            continue
                        raise
                    finally:
                        del cand_out
                        if 'cand_probs' in locals():
                            del cand_probs
                        if 'cand_top1' in locals():
                            del cand_top1
                        torch.cuda.empty_cache()

                candidates.sort(key=lambda x: x[0], reverse=True)
                selection_threshold = float(
                    self.config.get("knowledge_distillation", {}).get(
                        "sacred_selection_threshold", 0.0
                    )
                )
                eligible_candidates = [
                    candidate for candidate in candidates if float(candidate[0]) >= selection_threshold
                ]
                selected = [mod for _, _, mod in eligible_candidates[:max_references]]
                if candidates:
                    top_meta = [(round(s, 4), k) for s, k, _ in eligible_candidates[:max_references]]
                    logger.debug(f"Selected refs (score, key): {top_meta}")
                return selected
            except Exception as e:
                logger.warning(f"Batch-scored reference expert selection failed, falling back. Error: {e}")

        if all_autoencoders and current_expert_id_int in all_autoencoders:
            return self._select_by_autoencoder_similarity(
                current_expert_id_int,
                all_experts,
                all_autoencoders,
                images,
                max_references
            )

        else:
            return self._select_recent_experts(
                expert_id,
                all_experts,
                max_references
            )

    def _select_by_autoencoder_similarity(
        self,
        current_expert_id: int,
        all_experts: nn.ModuleDict,
        all_autoencoders: Dict[int, "AutoencoderGatingNetwork"],
        images: torch.Tensor,
        max_references: int
    ) -> List[nn.Module]:
        current_ae = all_autoencoders[current_expert_id]
        current_ae.eval()

        target_device = images.device
        orig_curr_device = next(current_ae.parameters()).device
        if orig_curr_device != target_device:
            current_ae.to(target_device)

        with torch.no_grad():
            if isinstance(current_ae, GroupedAutoencoder):
                current_errors = current_ae.get_raw_reconstruction_error(images)
            else:
                current_errors = current_ae.reconstruction_error(images)

        if orig_curr_device != target_device:
            current_ae.to(orig_curr_device)

        similarities = []
        for exp_id_int, ae in all_autoencoders.items():
            if exp_id_int == current_expert_id:
                continue

            ae.eval()
            orig_ae_device = next(ae.parameters()).device
            if orig_ae_device != target_device:
                ae.to(target_device)

            with torch.no_grad():
                if isinstance(ae, GroupedAutoencoder):
                    ref_errors = ae.get_raw_reconstruction_error(images)
                else:
                    ref_errors = ae.reconstruction_error(images)

            if orig_ae_device != target_device:
                ae.to(orig_ae_device)

            current_norm = (current_errors - current_errors.mean()) / (current_errors.std() + 1e-6)
            ref_norm = (ref_errors - ref_errors.mean()) / (ref_errors.std() + 1e-6)

            correlation = (current_norm * ref_norm).mean()

            similarity_score = correlation.item()

            exp_key = f"expert_{exp_id_int}" if f"expert_{exp_id_int}" in all_experts else str(exp_id_int)
            if exp_key in all_experts:
                similarities.append((similarity_score, exp_id_int, all_experts[exp_key]))

        similarities.sort(key=lambda x: x[0], reverse=True)
        reference_experts = [expert for _, _, expert in similarities[:max_references]]

        if similarities:
            top_similarities = [(score, exp_id) for score, exp_id, _ in similarities[:max_references]]
            logger.debug(f"Selected {len(reference_experts)} similar reference experts for expert_{current_expert_id}: {top_similarities}")

        return reference_experts

    def _select_recent_experts(
        self,
        expert_id: Union[str, int],
        all_experts: nn.ModuleDict,
        max_references: int
    ) -> List[nn.Module]:

        expert_ids = list(all_experts.keys())
        reference_experts = []

        id_pairs = []
        for exp_id in expert_ids:
            if str(exp_id) == str(expert_id):
                continue
            exp_id_int = int(exp_id.replace('expert_', '')) if isinstance(exp_id, str) and 'expert_' in exp_id else int(exp_id)
            id_pairs.append((exp_id_int, exp_id))

        id_pairs.sort(key=lambda x: x[0], reverse=True)

        for _, exp_id in id_pairs[:max_references]:
            reference_experts.append(all_experts[exp_id])

        logger.debug(f"Selected {len(reference_experts)} recent reference experts (fallback mode)")

        return reference_experts

    def train_expert_with_frozen_autoencoder(
        self,
        expert: "StudentModel",
        autoencoder: "AutoencoderGatingNetwork",
        train_loader: DataLoader, val_loader: DataLoader,
        class_names: List[str],
        expert_id: Union[str, int],
        dataset_name: Optional[str] = None,
        all_experts: Optional[nn.ModuleDict] = None,
        all_autoencoders: Optional[Dict[int, "AutoencoderGatingNetwork"]] = None,
        teacher_model: Optional[Any] = None,
        unfrozen_teacher_model: Optional[Any] = None,
        kd_manager: Optional[Any] = None,
        unfrozen_kd_manager: Optional[Any] = None,
        reference_image_loader: Optional[DataLoader] = None,
        reference_text_loader: Optional[DataLoader] = None,
        task_id_for_logging: Optional[int] = None,
        total_iterations: Optional[int] = 1000,
        log_every: Optional[int] = 50,
        eval_every: Optional[int] = 100,
        all_datasets: Optional[List[str]] = None,
        enable_future_task_eval: Optional[bool] = True
    ) -> Dict[str, Any]:

        logger.info("="*80)
        logger.info(f"ENTERING _train_expert_with_frozen_autoencoder for expert {expert_id}")
        logger.info("="*80)

        if teacher_model is not None:
            teacher_model.to(self.device)
        if unfrozen_teacher_model is not None:
            unfrozen_teacher_model.to(self.device)
        expert.to(self.device)
        autoencoder.to(self.device)
        logger.info(f"🔌 Ensured teacher, expert, and autoencoder are on {self.device}")

        text_prompts: Optional[List[str]] = None
        try:
            th = getattr(self.moe_model, "task_handler", None)
            if th is not None and hasattr(th, "format_dataset_prompts") and dataset_name is not None:
                text_prompts = list(th.format_dataset_prompts(str(dataset_name), list(class_names)))
        except Exception:
            text_prompts = None

        task_texts = text_prompts if text_prompts is not None else class_names
        task_use_template = (text_prompts is None)

        for param in autoencoder.parameters():
            param.requires_grad = False
        autoencoder.eval()
        logger.info("🔒 Froze autoencoder for expert training")

        expert.train()

        trainable_params = [p for p in expert.parameters() if p.requires_grad]

        param_info = []
        for name, param in expert.named_parameters():
            if param.requires_grad:
                param_info.append(f"{name}: {param.shape}")
        logger.debug(f"Trainable parameters ({len(trainable_params)}): {', '.join(param_info[:5])}...")

        expert_optimizer, expert_scheduler = self._create_optimizer_and_scheduler(
            trainable_params,
            dataset_name=dataset_name,
        )

        unfrozen_teacher_optimizer = None
        use_dual_teachers = unfrozen_teacher_model is not None and teacher_model is not None

        if use_dual_teachers:
            unfrozen_teacher_model.unfreeze_model_parameters()
            unfrozen_teacher_model.train()
            unfrozen_teacher_params = [p for p in unfrozen_teacher_model.parameters() if p.requires_grad]
            unfrozen_teacher_params_sum = sum(p.numel() for p in unfrozen_teacher_params)
            logger.info(f"🎭 Unfrozen teacher has {unfrozen_teacher_params_sum:,} trainable parameters")
            if unfrozen_teacher_params:
                unfrozen_teacher_optimizer = torch.optim.AdamW(
                    unfrozen_teacher_params,
                    lr=4e-4,
                )
                unfrozen_teacher_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    unfrozen_teacher_optimizer,
                    T_max=total_iterations,
                    eta_min=1e-6,
                )
                logger.info(f"🎭 Dual teacher setup: frozen teacher + unfrozen teacher")
            else:
                logger.warning("🎭 Unfrozen teacher has no trainable parameters")
                use_dual_teachers = False

        if all_experts:
            for exp_id, exp in all_experts.items():
                if str(exp_id) != str(expert_id):
                    for param in exp.parameters():
                        param.requires_grad = False
                    exp.eval()

        train_iter = iter(train_loader)
        best_val_acc = 0.0

        reference_image_iter = None
        reference_text_iter = None
        use_reference_data = (reference_image_loader is not None and
                             reference_text_loader is not None and
                             kd_manager is not None)

        if use_reference_data:
            reference_image_iter = iter(reference_image_loader)
            reference_text_iter = iter(reference_text_loader)
            logger.info("🔄 Reference data enabled for knowledge distillation")

        expert.train()

        if hasattr(expert, 'logit_scale'):
            logger.info(f"logit_scale requires_grad: {expert.logit_scale.requires_grad}, initial value: {expert.logit_scale.data.item():.4f}")

        use_mixed_precision = self.config['training']['use_mixed_precision']
        if use_mixed_precision:
            dtype_str = self.config['training']['mixed_precision_dtype']
            dtype = torch.float16 if dtype_str == 'float16' else torch.bfloat16
            scaler = torch.amp.GradScaler(enabled=True, device='cuda')
            logger.info(f"🔥 Mixed precision enabled with {dtype_str} for MoE training")
        else:
            dtype = torch.float32
            scaler = torch.amp.GradScaler(enabled=False, device='cuda')

        if kd_manager and hasattr(kd_manager, 'use_orthogonal_gradient_distillation'):
            if kd_manager.use_orthogonal_gradient_distillation and hasattr(kd_manager, 'ogd_loss_fn'):
                logger.info(f"🎯 Computing OGD basis for Task {task_id_for_logging or 0} (FROZEN teacher)")

                basis_data_loader = train_loader
                data_type = "training"

                logger.info(f"   Using {data_type} data (max {kd_manager.orthogonal_gradient_max_samples} samples)")
                logger.info(f"   Task classes: {len(class_names)}")
                if use_dual_teachers:
                    logger.info(f"   Dual teacher setup: using FROZEN teacher")

                try:
                    basis_stats = kd_manager.compute_ogd_basis_on_task_data(
                        teacher_model=teacher_model,
                        data_loader=basis_data_loader,
                        class_names=task_texts,
                        use_template=bool(task_use_template),
                    )
                except Exception as e:
                    raise e

        # print("📊 PRE-TRAINING ZERO-SHOT EVALUATION:")
        # expert.eval()
        # with torch.no_grad(), torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
        #     expert_acc = self._evaluate_expert(expert, val_loader, class_names)
        #     moe_acc = self._evaluate_moe_with_task(
        #         self.moe_model, val_loader, class_names, task_id_for_logging
        #     )

        #     unfrozen_teacher_acc = None
        #     if use_dual_teachers and unfrozen_teacher_model is not None:
        #         unfrozen_teacher_acc = self._evaluate_teacher(unfrozen_teacher_model, val_loader, class_names)
        expert.train()

        # print(f"🎯 Expert Accuracy: {expert_acc * 100:.2f}%")
        # if self.use_sparse_training:
        #     print(f"🤝 MoE Accuracy: {moe_acc * 100:.2f}% (Sparse)")
        # else:
        #     print(f"🤝 MoE Accuracy: {moe_acc * 100:.2f}% (Dense)")

        # if use_dual_teachers and unfrozen_teacher_acc is not None:
        #     print(f"🎓 Unfrozen Teacher Accuracy: {unfrozen_teacher_acc * 100:.2f}%")

        # print("")

        self._in_training_mode = True
        if isinstance(expert_id, str) and expert_id.startswith('expert_'):
            self._current_expert_id = int(expert_id.replace('expert_', ''))
        else:
            self._current_expert_id = int(expert_id)

        schedule_type_raw = self.config.get("training", {}).get("training_type", "iteration")
        schedule_type = str(schedule_type_raw).lower()
        steps_per_epoch: Optional[int] = None
        total_epochs: Optional[int] = None
        if schedule_type in {"epoch", "epochs"}:
            try:
                steps_per_epoch = len(train_loader)
            except TypeError:
                steps_per_epoch = None
            if steps_per_epoch is not None and steps_per_epoch > 0:
                total_epochs = int(math.ceil(float(total_iterations) / float(steps_per_epoch)))

        def _progress(iteration: int) -> str:
            if schedule_type in {"epoch", "epochs"} and steps_per_epoch and total_epochs:
                epoch = ((iteration - 1) // steps_per_epoch) + 1
                step_in_epoch = ((iteration - 1) % steps_per_epoch) + 1
                return (
                    f"Epoch {epoch}/{total_epochs} | "
                    f"Step {step_in_epoch}/{steps_per_epoch} | "
                    f"Global {iteration}/{total_iterations}"
                )
            return f"Iter {iteration}/{total_iterations}"

        _cached_sacred_refs = None  # Cache SACRED reference experts (selected once per task)

        completed_iterations = 0
        for iteration in range(1, total_iterations + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                try:
                    batch = next(train_iter)
                except StopIteration:
                    if completed_iterations == 0:
                        raise RuntimeError(
                            "Training DataLoader produced no batches for "
                            f"expert {expert_id} on {dataset_name or 'unknown dataset'}."
                        )
                    logger.warning(
                        "Training DataLoader exhausted twice at iteration %d/%d for expert %s "
                        "after %d completed iterations; ending this task training early.",
                        iteration,
                        total_iterations,
                        expert_id,
                        completed_iterations,
                    )
                    break

            completed_iterations = iteration

            if len(batch) == 3:
                images, targets, texts = batch
            else:
                images, targets = batch
            images, targets = images.to(self.device), targets.to(self.device)

            if all_experts:
                self.set_expert_training_modes(all_experts, expert_id)

            expert = expert.to(self.device)
            images.requires_grad_(True)

            need_attentions = bool(
                kd_manager is not None
                and teacher_model is not None
                and (
                    getattr(kd_manager, "loss_fn", None) is not None
                    and (
                        bool(getattr(kd_manager.loss_fn, "use_vision_attention_transfer", False))
                        or bool(getattr(kd_manager.loss_fn, "use_text_attention_transfer", False))
                        or bool(getattr(kd_manager.loss_fn, "use_last_layer_attention_matching", False))
                    )
                )
            )
            need_intermediate_features = bool(
                kd_manager is not None
                and getattr(kd_manager, "loss_fn", None) is not None
                and (
                    bool(getattr(kd_manager.loss_fn, "use_feature_distillation", False))
                    or bool(getattr(kd_manager.loss_fn, "use_relational_distillation", False))
                    or bool(getattr(kd_manager.loss_fn, "use_regularization_distillation", False))
                )
            )

            unfrozen_teacher_outputs = None
            unfrozen_teacher_loss = None

            if use_dual_teachers and unfrozen_teacher_optimizer is not None:
                unfrozen_teacher_model = unfrozen_teacher_model.to(self.device)
                unfrozen_teacher_model.unfreeze_model_parameters()
                unfrozen_teacher_model.train()

                with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                    unfrozen_teacher_outputs = unfrozen_teacher_model(
                        images,
                        texts=task_texts,
                        use_template=bool(task_use_template),
                        output_attentions=bool(need_attentions),
                        return_intermediate_features=bool(need_intermediate_features),
                    )

                    unfrozen_teacher_logits = unfrozen_teacher_outputs['logits_per_image']
                    if unfrozen_teacher_logits is not None:
                        unfrozen_teacher_loss = F.cross_entropy(unfrozen_teacher_logits, targets)

                unfrozen_teacher_optimizer.zero_grad()
                scaler.scale(unfrozen_teacher_loss).backward()
                scaler.unscale_(unfrozen_teacher_optimizer)
                if self.config['training']['grad_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(unfrozen_teacher_model.parameters(), self.config['training']['grad_clip'])
                scaler.step(unfrozen_teacher_optimizer)
                scaler.update()
                unfrozen_teacher_scheduler.step()
                unfrozen_teacher_model.freeze_model_parameters()
                unfrozen_teacher_model.eval()

            with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                expert_outputs = expert(
                    images,
                    targets=targets,
                    class_names=task_texts,
                    use_template=bool(task_use_template),
                    output_attentions=bool(need_attentions),
                    return_intermediate_features=bool(need_intermediate_features),
                )
                if self.moe_model.is_task_incremental:
                    if task_id_for_logging is None:
                        raise ValueError("task_id must be provided for task-incremental learning training")

                classification_logits = expert_outputs["logits_per_image"]
                classification_logits = classification_logits.to(self.device)

                moe_combined = self.moe_model(
                    images,
                    task_id=task_id_for_logging if 'task_id_for_logging' in locals() else None,
                    class_names=class_names,
                    text_prompts=text_prompts,
                    training=True,
                )
                moe_logits = moe_combined.get("logits_per_image")
                moe_logits = moe_logits.to(self.device) if moe_logits is not None else None
                targets = targets.to(self.device)

                if all_autoencoders:
                    expert_weights = self._compute_expert_weights(
                        images,
                        all_autoencoders,
                        conversion_method="llr",
                        log_details=False,
                    )
                    self.update_gating_statistics(expert_weights, images.shape[0])

                ogd_hook = None
                label_smoothing = float(self.config['training']['label_smoothing'])
                expert_classification_loss = F.cross_entropy(classification_logits, targets, label_smoothing=label_smoothing)
                if moe_logits is not None:
                    moe_loss = F.cross_entropy(moe_logits, targets, label_smoothing=label_smoothing)
                else:
                    raise ValueError("moe_logits is None")

                total_loss = 0.1 * moe_loss + 0.9 * expert_classification_loss

            distillation_loss = None
            sacred_step = SacredStepState()

            if kd_manager is not None and teacher_model is not None:
                frozen_distill_source = self.config['knowledge_distillation']['frozen_distillation']
                unfrozen_distill_source = self.config['knowledge_distillation']['unfrozen_distillation']
                ogd_hook_source = self.config['knowledge_distillation']['ogd_hook']

                with torch.no_grad(), torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                    teacher_model = teacher_model.to(self.device)
                    frozen_teacher_outputs = teacher_model(
                        images,
                        texts=task_texts,
                        use_template=bool(task_use_template),
                        output_attentions=need_attentions,
                        return_intermediate_features=bool(need_intermediate_features),
                    )
                    if use_dual_teachers:
                        unfrozen_teacher_model = unfrozen_teacher_model.to(self.device)
                        unfrozen_teacher_outputs = unfrozen_teacher_model(
                            images,
                            texts=task_texts,
                            use_template=bool(task_use_template),
                            output_attentions=need_attentions,
                            return_intermediate_features=bool(need_intermediate_features),
                        )
                    else:
                        unfrozen_teacher_outputs = None

                if kd_manager:
                    kd_manager.set_iteration(iteration)
                    if unfrozen_kd_manager:
                        unfrozen_kd_manager.set_iteration(iteration)
                    unfrozen_distillation_losses = None

                    reference_images = None
                    reference_texts = None
                    ref_expert_outputs = None
                    ref_frozen_teacher_outputs = None
                    ref_unfrozen_teacher_outputs = None

                    with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                        need_reference_data = (
                            use_reference_data and (
                                frozen_distill_source == 'reference' or
                                unfrozen_distill_source == 'reference' or
                                ogd_hook_source == 'reference'
                            )
                        )

                        if need_reference_data:
                            try:
                                reference_images = next(reference_image_iter).to(self.device)
                            except StopIteration:
                                reference_image_iter = iter(reference_image_loader)
                                reference_images = next(reference_image_iter).to(self.device)

                            try:
                                reference_texts = next(reference_text_iter)
                            except StopIteration:
                                reference_text_iter = iter(reference_text_loader)
                                reference_texts = next(reference_text_iter)

                            ref_expert_outputs = expert.zero_shot_classify(
                                images=reference_images,
                                texts=reference_texts,
                                output_attentions=bool(need_attentions),
                                return_intermediate_features=bool(need_intermediate_features),
                            )

                            with torch.no_grad():
                                ref_frozen_teacher_outputs = teacher_model.zero_shot_classify(
                                    images=reference_images,
                                    texts=reference_texts,
                                    output_attentions=bool(need_attentions),
                                    return_intermediate_features=bool(need_intermediate_features),
                                )

                                if use_dual_teachers:
                                    ref_unfrozen_teacher_outputs = unfrozen_teacher_model.zero_shot_classify(
                                        images=reference_images,
                                        texts=reference_texts,
                                        output_attentions=bool(need_attentions),
                                        return_intermediate_features=bool(need_intermediate_features),
                                    )
                        if kd_manager and kd_manager.use_orthogonal_gradient_distillation and hasattr(kd_manager, 'ogd_loss_fn'):
                            if ogd_hook_source == 'reference' and ref_expert_outputs is not None:
                                if 'logits_per_image' in ref_expert_outputs and ref_expert_outputs['logits_per_image'] is not None:
                                    ogd_hook = kd_manager.register_ogd_hook(ref_expert_outputs['logits_per_image'])
                                    logger.debug(f"🎯 OGD hook registered on ref_expert logits [reference] (iter {iteration})")
                            elif ogd_hook_source == 'task':
                                if 'logits_per_image' in expert_outputs and expert_outputs['logits_per_image'] is not None:
                                    ogd_hook = kd_manager.register_ogd_hook(expert_outputs['logits_per_image'])
                                    logger.debug(f"🎯 OGD hook registered on expert logits [task] (iter {iteration})")

                        if frozen_distill_source == 'reference' and ref_expert_outputs is not None:
                            distillation_losses = kd_manager.compute_loss(
                                student_outputs=ref_expert_outputs,
                                teacher_outputs=ref_frozen_teacher_outputs,
                                dual_teacher_outputs=None,
                            )
                        else:
                            distillation_losses = kd_manager.compute_loss(
                                student_outputs=expert_outputs,
                                teacher_outputs=frozen_teacher_outputs,
                                dual_teacher_outputs=None,
                            )
                        distillation_loss = distillation_losses['total_distillation_loss']

                        if use_dual_teachers and unfrozen_kd_manager:
                            if unfrozen_distill_source == 'reference' and ref_expert_outputs is not None:
                                unfrozen_distillation_losses = unfrozen_kd_manager.compute_loss(
                                    student_outputs=ref_expert_outputs,
                                    teacher_outputs=ref_unfrozen_teacher_outputs,
                                )
                            else:
                                unfrozen_distillation_losses = unfrozen_kd_manager.compute_loss(
                                    student_outputs=expert_outputs,
                                    teacher_outputs=unfrozen_teacher_outputs,
                                )
                            distillation_loss = distillation_loss + unfrozen_distillation_losses['total_distillation_loss']

                    total_loss = total_loss + distillation_loss
                    non_sacred_loss = total_loss

                    if (
                        hasattr(kd_manager, 'use_sacred_distillation')
                        and kd_manager.use_sacred_distillation
                        and should_apply_sacred_for_task(
                            task_id_for_logging,
                            getattr(kd_manager, 'sacred_start_task', 0),
                        )
                    ):
                        # Use cached reference experts (selected once before training loop)
                        # unless periodic refresh is requested for evolving student compatibility
                        refresh_interval = int(self.config.get('knowledge_distillation', {}).get('sacred_reference_refresh_interval', 0))
                        if should_refresh_cached_refs(_cached_sacred_refs, iteration, refresh_interval):
                            max_sacred_references = self.config.get('knowledge_distillation', {}).get('sacred_max_references', 2)
                            _cached_sacred_refs = self._select_similar_reference_experts(
                                expert_id=expert_id,
                                all_experts=all_experts,
                                all_autoencoders=all_autoencoders,
                                images=images,
                                max_references=max_sacred_references,
                                reference_images=reference_images,
                                reference_texts=reference_texts,
                                teacher_model=teacher_model
                            )
                        reference_experts = _cached_sacred_refs

                        if reference_experts and use_reference_data and reference_images is not None and reference_texts is not None:
                            try:
                                # The original algorithm computed top-k co-activation masks and (optionally)
                                # soft sample weights from the MoE gating network:
                                #
                                # coactivation_masks: Dict[str, torch.Tensor] = {}
                                # ref_weights: Dict[str, torch.Tensor] = {}
                                # try:
                                #     gating_weights = self.moe_model._compute_gating_weights(
                                #         reference_images, task_id=task_id_for_logging
                                #     )
                                #     all_expert_ids = list(self.moe_model.expert_manager.experts.keys())
                                #     key_to_index = {str(k): i for i, k in enumerate(all_expert_ids)}
                                #     cur_key = str(expert_id)
                                #     if cur_key not in key_to_index:
                                #         ek = f"expert_{int(expert_id) if not isinstance(expert_id, str) else int(expert_id.replace('expert_', ''))}"
                                #         cur_key = ek if ek in key_to_index else list(key_to_index.keys())[0]
                                #     cur_idx = key_to_index[cur_key]
                                #     _, topk_idx = torch.topk(
                                #         gating_weights,
                                #         k=min(2, gating_weights.shape[1]),
                                #         dim=1,
                                #     )
                                #     in_topk_cur = (topk_idx == cur_idx).any(dim=1)  # [B]
                                #
                                #     sep_scores = getattr(
                                #         self.dense_sparse_manager,
                                #         "_last_separation_scores",
                                #         None,
                                #     ) if hasattr(self, "dense_sparse_manager") else getattr(
                                #         self, "_last_separation_scores", None
                                #     )
                                #     if sep_scores is None:
                                #         sep_scores = getattr(self, "_last_separation_scores", None)
                                #
                                #     coactivation_weights: Dict[str, torch.Tensor] = {}
                                #     p_cur = gating_weights[:, cur_idx]  # [B]
                                #
                                #     for ref_ex in reference_experts:
                                #         ref_key_obj = str(id(ref_ex))
                                #         ref_gate_key = None
                                #         for k, v in self.moe_model.expert_manager.experts.items():
                                #             if v is ref_ex:
                                #                 ref_gate_key = str(k)
                                #                 break
                                #         if ref_gate_key is None or ref_gate_key not in key_to_index:
                                #             continue
                                #         ref_idx = key_to_index[ref_gate_key]
                                #         in_topk_ref = (topk_idx == ref_idx).any(dim=1)  # [B]
                                #         co_mask = in_topk_cur & in_topk_ref  # [B]
                                #         coactivation_masks[ref_key_obj] = co_mask
                                #
                                #         w_soft = torch.ones(gating_weights.shape[0], device=self.device)
                                #         coactivation_weights[ref_key_obj] = w_soft
                                #
                                #         ref_weights[ref_key_obj] = torch.tensor(
                                #             1.0, device=self.device, dtype=torch.float32
                                #         )
                                # except Exception as mask_err:
                                #     logger.debug(f"Failed to compute co-activation masks/weights: {mask_err}")
                                #     coactivation_masks = {}
                                #     coactivation_weights = {}
                                #     ref_weights = {}

                                coactivation_masks, coactivation_weights, ref_weights = self.moe_model._build_sacred_coactivation_payload(
                                    expert_id=expert_id,
                                    reference_experts=reference_experts,
                                    reference_images=reference_images,
                                )
                                with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                                    sacred_step.record_losses(
                                        kd_manager.compute_sacred_loss(
                                            student_expert=expert,
                                            reference_experts=reference_experts,
                                            base_model=teacher_model,
                                            new_task_images=images,
                                            new_task_texts=class_names,
                                            reference_images=reference_images,
                                            reference_texts=reference_texts,
                                            current_iteration=iteration,
                                            coactivation_masks=coactivation_masks,
                                            coactivation_weights=coactivation_weights,
                                            ref_weights=ref_weights,
                                        ),
                                        fallback_loss=torch.tensor(0.0, device=self.device),
                                    )

                                # --- diagnostic: isolated SACED grad-norm (default OFF) ---
                                if (
                                    getattr(kd_manager, 'log_sacred_grad_norm', False)
                                    and (iteration % max(1, getattr(kd_manager, 'sacred_grad_norm_log_interval', 200))) == 0
                                    and sacred_step.sacred_loss is not None
                                    and sacred_step.sacred_loss.requires_grad
                                    and sacred_step.attempted_loss is not None
                                    and sacred_step.attempted_loss > 0
                                ):
                                    try:
                                        _trainable = [p for p in expert.parameters() if p.requires_grad]
                                        # unweighted SACED loss (before sacred_weight scaling)
                                        _grads_weighted = torch.autograd.grad(
                                            sacred_step.sacred_loss, _trainable,
                                            retain_graph=True, allow_unused=True
                                        )
                                        _wt = [g.pow(2).sum() for g in _grads_weighted if g is not None]
                                        _norm_weighted = float(torch.sqrt(sum(_wt)).item()) if _wt else 0.0
                                        if (
                                            sacred_step.sacred_raw_loss is not None
                                            and sacred_step.sacred_raw_loss.requires_grad
                                        ):
                                            _grads_raw = torch.autograd.grad(
                                                sacred_step.sacred_raw_loss, _trainable,
                                                retain_graph=True, allow_unused=True
                                            )
                                            _rt = [g.pow(2).sum() for g in _grads_raw if g is not None]
                                            _norm_raw = float(torch.sqrt(sum(_rt)).item()) if _rt else 0.0
                                            logger.info(
                                                f"[SACrED grad-norm] iter={iteration} "
                                                f"sacred_loss(weighted)={sacred_step.attempted_loss:.6e} "
                                                f"grad_norm(weighted)={_norm_weighted:.6e} "
                                                f"sacred_loss(raw)={sacred_step.sacred_raw_loss.detach().item():.6e} "
                                                f"grad_norm(raw)={_norm_raw:.6e}"
                                            )
                                        else:
                                            logger.info(
                                                f"[SACrED grad-norm] iter={iteration} "
                                                f"sacred_loss(weighted)={sacred_step.attempted_loss:.6e} "
                                                f"grad_norm(weighted)={_norm_weighted:.6e}"
                                            )
                                    except Exception as _diag_err:
                                        logger.warning(f"SACrED grad-norm diagnostic failed: {_diag_err}")
                                # --- end diagnostic ---

                                if (
                                    sacred_step.sacred_loss is not None
                                    and sacred_step.attempted_loss is not None
                                    and sacred_step.attempted_loss > 0
                                ):
                                    apply_sacred_loss = True
                                    if getattr(
                                        kd_manager,
                                        'sacred_gradient_conflict_gate_enabled',
                                        False,
                                    ):
                                        apply_sacred_loss, sacred_step.gradient_cosine = (
                                            evaluate_sacred_gradient_conflict_gate(
                                                non_sacred_loss,
                                                sacred_step.sacred_loss,
                                                expert_optimizer,
                                                threshold=getattr(
                                                    kd_manager,
                                                    'sacred_gradient_conflict_gate_threshold',
                                                    0.0,
                                                ),
                                                loss_scale=(
                                                    scaler.get_scale()
                                                    if scaler.is_enabled()
                                                    else 1.0
                                                ),
                                            )
                                        )
                                        gate_log_interval = getattr(
                                            kd_manager,
                                            'sacred_gradient_conflict_gate_log_interval',
                                            50,
                                        )
                                        if iteration == 1 or iteration % gate_log_interval == 0:
                                            logger.info(
                                                "SACrED gradient-conflict gate %s loss at "
                                                "iteration %d (cosine=%s)",
                                                "accepted" if apply_sacred_loss else "rejected",
                                                iteration,
                                                (
                                                    "{:.6f}".format(sacred_step.gradient_cosine)
                                                    if sacred_step.gradient_cosine is not None
                                                    else "invalid/fail-open"
                                                ),
                                            )
                                    if apply_sacred_loss:
                                        total_loss = non_sacred_loss + sacred_step.sacred_loss
                                        sacred_step.mark_applied()
                                    else:
                                        sacred_step.mark_not_applied("rejected")
                                else:
                                    sacred_step.mark_not_applied("not_positive")
                            except Exception as e:
                                logger.warning(f"SACrED loss computation failed: {e}")
                                sacred_step.mark_not_applied("error")

            expert_optimizer.zero_grad()
            if not total_loss.requires_grad:
                logger.error(f"total_loss does not require gradients: {total_loss}")
                logger.error(f"expert_classification_loss requires_grad: {expert_classification_loss.requires_grad}")
                if distillation_loss is not None:
                    logger.error(f"distillation_loss requires_grad: {distillation_loss.requires_grad}")

            gradient_projection_stats = None
            scaler.scale(total_loss).backward()
            scaler.unscale_(expert_optimizer)

            if sacred_step.graph_cleanup_required:
                sacred_step.release_graph_references()

            if kd_manager and kd_manager.use_orthogonal_gradient_distillation and hasattr(kd_manager, 'ogd_loss_fn'):
                if kd_manager.ogd_loss_fn._teacher_gradient_basis is not None and iteration % log_every == 0:
                    gradient_projection_stats = {
                        'num_components': kd_manager.ogd_loss_fn._gradient_basis_metadata.get('num_components', 0),
                        'explained_variance': kd_manager.ogd_loss_fn._gradient_basis_metadata.get('explained_variance', 0.0),
                        'note': 'Logit-space projection via backward hook'
                    }

            if self.config['training']['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(expert.parameters(), self.config['training']['grad_clip'])
            scaler.step(expert_optimizer)
            scaler.update()
            expert_scheduler.step()

            if ogd_hook is not None:
                ogd_hook.remove()
                ogd_hook = None

            if iteration % log_every == 0:
                with torch.no_grad():
                    classification_acc = (F.softmax(classification_logits, dim=-1).argmax(dim=-1) == targets).float().mean().item()
                    moe_acc = (F.softmax(moe_logits, dim=-1).argmax(dim=-1) == targets).float().mean().item() if moe_logits is not None else classification_acc

                training_mode = "DISJOINT" if self.config['moe']['gating']['autoencoder']['use_disjoint_training'] else "PHASE (expert training with joint autoencoder)"
                print(f"🔥 {training_mode.upper()} TRAINING - {_progress(iteration)} (Expert {expert_id} / Task {task_id_for_logging or 0}):")

                print(f"   📚 Expert Loss: {expert_classification_loss.item():.4f}")
                print(f"   🎯 MoE Loss: {moe_loss.item():.4f}")

                if distillation_loss is not None and kd_manager is not None:
                    teacher_type = "Dual Teacher" if use_dual_teachers else "Single Teacher"
                    print(f"   🧠 {teacher_type} Distillation: {distillation_loss.item():.4f}")
                    print(f"      └─ Data sources: frozen={frozen_distill_source}, unfrozen={unfrozen_distill_source}, ogd={ogd_hook_source}")
                    if use_dual_teachers and unfrozen_distillation_losses is not None:
                        frozen_total = distillation_losses['total_distillation_loss'].item()
                        unfrozen_total = unfrozen_distillation_losses['total_distillation_loss'].item()
                        print(f"      └─ Frozen Teacher [{frozen_distill_source}]: {frozen_total:.4f} | Unfrozen Teacher [{unfrozen_distill_source}]: {unfrozen_total:.4f}")

                        if unfrozen_kd_manager is not None:
                            print(f"      └─ Using separate KD configs for each teacher")

                    if sacred_step.attempted_loss is not None:
                        print(
                            "   🔮 SACrED Relational Distillation (Reference Data): "
                            f"attempted={sacred_step.attempted_loss:.5f} | "
                            f"applied={sacred_step.applied_loss:.5f} "
                            f"({sacred_step.status})"
                        )

                    if 'distillation_losses' in locals() and distillation_losses and kd_manager:
                        try:
                            if hasattr(kd_manager, 'get_detailed_summary'):
                                summary = kd_manager.get_detailed_summary(distillation_losses)
                                print(f"      └─ Components: {summary}")
                        except Exception as e:
                            print(f"      └─ Component breakdown failed: {e}")

                    if gradient_projection_stats is not None:
                        num_comp = gradient_projection_stats['num_components']
                        explained_var = gradient_projection_stats['explained_variance']
                        print(f"   🎯 OGD: Active (k={num_comp}, var={explained_var:.1%})")
                        note = gradient_projection_stats['note']
                        if note:
                            print(f"      └─ {note}")

                print(f"   🚀 Final MoE Loss: {total_loss.item():.4f}")
                print(f"   💡 Training Type: {training_mode.upper()}")

                if expert_optimizer:
                    lr = expert_optimizer.param_groups[0]['lr']
                    print(f"   📈 Learning Rate: {lr:.2e}")

                classification_acc_percent = classification_acc * 100
                moe_acc_percent = moe_acc * 100
                print(f"   🎯 Train Accuracy Expert: {classification_acc_percent:.1f}% | MoE: {moe_acc_percent:.1f}%")

                training_mode_str = "Dense" if not self.use_sparse_training else "Sparse"
                inference_mode_str = "Dense" if not self.use_sparse_inference else "Sparse"
                print(f"   🎯 Training Mode: {training_mode_str} | Inference Mode: {inference_mode_str}")

                if all_experts:
                    total_experts = len(all_experts)
                    trainable_expert = expert_id
                    print(f"   👥 Available Experts: {total_experts} (only {trainable_expert} trainable)")
                else:
                    print(f"   👥 Available Experts: 1 (only expert_{expert_id} trainable)")

                loss_components = {
                    "expert_loss": expert_classification_loss.item(),
                    "total_loss": total_loss.item()
                }
                if distillation_loss is not None:
                    loss_components["distillation_loss"] = distillation_loss.item()
                if sacred_step.attempted_loss is not None:
                    loss_components["sacred_loss"] = sacred_step.applied_loss
                    loss_components["sacred_loss_attempted"] = sacred_step.attempted_loss
                    loss_components["sacred_loss_applied"] = sacred_step.applied_loss
                    loss_components["sacred_loss_status"] = sacred_step.status

            if iteration % eval_every == 0:
                expert.eval()
                with torch.no_grad():
                    expert_acc = self._evaluate_expert(
                        expert,
                        val_loader,
                        class_names,
                        text_prompts=text_prompts,
                        use_template=bool(task_use_template),
                    )
                    moe_acc = self._evaluate_moe_with_task(
                        self.moe_model,
                        val_loader,
                        class_names,
                        task_id_for_logging,
                        text_prompts=text_prompts,
                    )

                    unfrozen_teacher_acc = None
                    if use_dual_teachers and unfrozen_teacher_model is not None:
                        unfrozen_teacher_acc = self._evaluate_teacher(
                            unfrozen_teacher_model,
                            val_loader,
                            class_names,
                            text_prompts=text_prompts,
                            use_template=bool(task_use_template),
                        )

                    if moe_acc > best_val_acc:
                        best_val_acc = moe_acc
                expert.train()

                print(f"📊 DISJOINT EVALUATION - {_progress(iteration)} (Expert {expert_id} / Task {task_id_for_logging or 0}):")
                print(f"🎯 Expert Accuracy: {expert_acc * 100:.2f}%")
                if self.use_sparse_training:
                    print(f"🤝 MoE Accuracy: {moe_acc * 100:.2f}% (Sparse)")
                else:
                    print(f"🤝 MoE Accuracy: {moe_acc * 100:.2f}% (Dense)")
                if use_dual_teachers and unfrozen_teacher_acc is not None:
                    print(f"🎓 Unfrozen Teacher Accuracy: {unfrozen_teacher_acc * 100:.2f}%")

                if self.tb_writer:
                    self.tb_writer.add_scalar(
                        f"evaluation/task_{task_id_for_logging}/current_task_accuracy",
                        moe_acc * 100.0,
                        iteration
                    )

                future_task_results = {}
                future_eval_cycle = self.config['training']['future_task_eval_cycle']
                try:
                    ci_mode = bool(self.config.get("evaluation", {}).get("ci_mode", False))
                except Exception:
                    ci_mode = False

                if (enable_future_task_eval and (not ci_mode) and all_datasets is not None and
                    task_id_for_logging is not None and task_id_for_logging < len(all_datasets) - 1 and
                    iteration % future_eval_cycle == 0):

                    print(f"🔮 PAST TASK FORGETTING EVALUATION:")

                    past_task_results = self._evaluate_past_task_forgetting_accuracy(
                        current_task_id=task_id_for_logging,
                        all_datasets=all_datasets,
                        expert=expert,
                        all_experts=all_experts,
                        all_autoencoders=all_autoencoders
                    )

                    if past_task_results:
                        for dataset_name, results in past_task_results.items():
                            past_task_id = all_datasets.index(dataset_name)
                            if isinstance(results, dict):
                                parts = []
                                if 'single_expert' in results:
                                    parts.append(f"Single: {results['single_expert'] * 100:.2f}%")
                                if 'moe' in results:
                                    parts.append(f"MoE: {results['moe'] * 100:.2f}%")
                                accuracy_str = " | ".join(parts) if parts else f"{results.get('accuracy', 0) * 100:.2f}%"
                                print(f"   📈 Task {past_task_id} ({dataset_name}): {accuracy_str}")
                            else:
                                print(f"   📈 Task {past_task_id} ({dataset_name}): {results * 100:.2f}%")
                        accuracy_values = []
                        for results in past_task_results.values():
                            if isinstance(results, dict):
                                if 'moe' in results:
                                    accuracy_values.append(results['moe'])
                                elif 'accuracy' in results:
                                    accuracy_values.append(results['accuracy'])
                                elif 'single_expert' in results:
                                    accuracy_values.append(results['single_expert'])
                            else:
                                accuracy_values.append(float(results))
                        if accuracy_values:
                            average_past_accuracy = sum(accuracy_values) / len(accuracy_values)
                            print(f"   📈 Average past task accuracy: {average_past_accuracy * 100:.2f}%")
                            if self.tb_writer:
                                self.tb_writer.add_scalar(
                                    f"evaluation/task_{task_id_for_logging}/past_task_average_accuracy",
                                    average_past_accuracy * 100.0,
                                    iteration
                                )

                    print(f"🔮 FUTURE TASK TRANSFER EVALUATION:")

                    future_task_results = self._evaluate_future_task_transfer_accuracy(
                        current_task_id=task_id_for_logging,
                        all_datasets=all_datasets,
                        expert=expert,
                        all_experts=all_experts,
                        all_autoencoders=all_autoencoders
                    )

                    if future_task_results:
                        for dataset_name, results in future_task_results.items():
                            future_task_id = all_datasets.index(dataset_name)
                            if isinstance(results, dict):
                                parts = []
                                if 'single_expert' in results:
                                    parts.append(f"Single: {results['single_expert'] * 100:.2f}%")
                                if 'moe' in results:
                                    parts.append(f"MoE: {results['moe'] * 100:.2f}%")
                                accuracy_str = " | ".join(parts) if parts else f"{results.get('accuracy', 0) * 100:.2f}%"
                                print(f"   📈 Task {future_task_id} ({dataset_name}): {accuracy_str}")
                            else:
                                print(f"   📈 Task {future_task_id} ({dataset_name}): {results * 100:.2f}%")
                        accuracy_values = []
                        for results in future_task_results.values():
                            if isinstance(results, dict):
                                if 'moe' in results:
                                    accuracy_values.append(results['moe'])
                                elif 'accuracy' in results:
                                    accuracy_values.append(results['accuracy'])
                                elif 'single_expert' in results:
                                    accuracy_values.append(results['single_expert'])
                            else:
                                accuracy_values.append(float(results))

                        if accuracy_values:
                            average_future_accuracy = sum(accuracy_values) / len(accuracy_values)
                            print(f"   📈 Average future task accuracy: {average_future_accuracy * 100:.2f}%")

                            if self.tb_writer:
                                self.tb_writer.add_scalar(
                                    f"evaluation/task_{task_id_for_logging}/future_task_average_accuracy",
                                    average_future_accuracy * 100.0,
                                    iteration
                                )
                    else:
                        print(f"   💭 No future tasks to evaluate")

                self._offload_inactive_experts_after_eval(
                    active_expert_id=expert_id,
                    all_experts=all_experts,
                    all_autoencoders=all_autoencoders,
                )

            if use_dual_teachers:
                unfrozen_teacher_model.unfreeze_model_parameters()

        self._in_training_mode = False
        self._current_expert_id = None

        return {
            "best_val_accuracy": best_val_acc,
            "training_mode": "disjoint_frozen_autoencoder",
            "actual_iterations": completed_iterations,
        }

    def _create_optimizer_and_scheduler(
        self,
        model_parameters,
        *,
        dataset_name: Optional[str] = None,
    ):
        optimizer_type = self.config['training']['optimizer'].lower()
        base_lr = float(self.config['training']['learning_rate'])
        learning_rate = base_lr

        try:
            lr_map = (self.config.get("training", {}) or {}).get("learning_rate_by_dataset", {}) or {}
        except Exception:
            lr_map = {}

        if dataset_name and isinstance(lr_map, dict) and len(lr_map) > 0:
            ds_key = str(dataset_name).strip()
            ds_key_l = ds_key.lower()
            override = None

            if ds_key in lr_map:
                override = lr_map.get(ds_key)
            else:
                for k, v in lr_map.items():
                    try:
                        if str(k).strip().lower() == ds_key_l:
                            override = v
                            break
                    except Exception:
                        continue

            if override is not None:
                try:
                    learning_rate = float(override)
                except (TypeError, ValueError):
                    learning_rate = base_lr

        if dataset_name and learning_rate != base_lr:
            logger.info(
                "📌 Dataset-specific LR override: dataset=%s lr=%.6g (base=%.6g)",
                str(dataset_name),
                float(learning_rate),
                float(base_lr),
            )
        weight_decay = float(self.config['training']['weight_decay'])

        if optimizer_type == "adamw":
            optimizer = optim.AdamW(
                model_parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        else:
            optimizer = optim.SGD(
                model_parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=0.9,
            )

        scheduler_cfg = self.config['training']['scheduler']
        T_max = scheduler_cfg['T_max']
        eta_min = float(scheduler_cfg['eta_min'])
        eta_min_map = scheduler_cfg.get("eta_min_by_dataset", {}) or {}
        if dataset_name and isinstance(eta_min_map, dict):
            dataset_key = str(dataset_name).strip().lower()
            for key, value in eta_min_map.items():
                if str(key).strip().lower() == dataset_key:
                    eta_min = float(value)
                    break
        use_warmup = scheduler_cfg['use_warmup']
        warmup_iterations = scheduler_cfg['warmup_iterations'] if use_warmup else 0
        warmup_start_factor = scheduler_cfg['warmup_start_factor'] if use_warmup else 0.1

        if use_warmup:
            warmup_scheduler = LinearLR(optimizer, start_factor=warmup_start_factor, total_iters=warmup_iterations)
            cosine_T_max = max(1, T_max - warmup_iterations)
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cosine_T_max,
                eta_min=eta_min
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[warmup_iterations]
            )
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=T_max,
                eta_min=eta_min
            )

        return optimizer, scheduler

    def _offload_inactive_experts_after_eval(
        self,
        active_expert_id: Union[str, int],
        all_experts: Optional[nn.ModuleDict] = None,
        all_autoencoders: Optional[Dict[int, "AutoencoderGatingNetwork"]] = None,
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

        if all_experts is not None:
            for exp_id, expert in all_experts.items():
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

        if all_autoencoders is not None:
            for ae_id, autoencoder in all_autoencoders.items():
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
                    f"🧹 Post-eval cleanup: Offloaded {offloaded_experts} inactive expert(s) "
                    f"and {offloaded_autoencoders} autoencoder(s) to CPU after evaluation"
                )

        if all_experts is not None:
            if active_str in all_experts:
                all_experts[active_str].to(self.device)
            else:
                active_key = f"expert_{active_int}" if active_int is not None else None
                if active_key and active_key in all_experts:
                    all_experts[active_key].to(self.device)

        if all_autoencoders is not None:
            for ae_id, autoencoder in all_autoencoders.items():
                is_active = str(ae_id) == active_str
                if not is_active and active_int is not None:
                    try:
                        ae_id_int = (
                            int(ae_id.replace("expert_", ""))
                            if isinstance(ae_id, str) and ae_id.startswith("expert_")
                            else int(ae_id)
                        )
                        is_active = ae_id_int == active_int
                    except (TypeError, ValueError):
                        pass
                if is_active:
                    autoencoder.to(self.device)
                    break

    def _compute_adaptive_ood_severity(
        self,
        error_ratio: float,
        llr_fraction: float,
        expert_separations: Optional[torch.Tensor] = None,
    ) -> float:

        use_adaptive = self.config['moe']['gating']['use_adaptive_severity']

        if not use_adaptive:
            return min(1.0, max(0.0, (error_ratio - 1.0) / 2.0))

        method = self.config['moe']['gating']['adaptive_severity_method']

        if method == 'sigmoid':
            llr_severity = llr_fraction

            if expert_separations is not None and expert_separations.numel() > 0:
                mean_sep = expert_separations.mean().item()
                sep_severity = max(0.0, 1.0 - (mean_sep / 3.0))
            else:
                sep_severity = 0.0
            combined_severity = 0.6 * llr_severity + 0.4 * sep_severity

        else:
            combined_severity = (error_ratio - 1.0) / 2.0

        return np.clip(combined_severity, 0.0, 1.0)

    def _apply_multistage_ood_routing(
        self,
        logits: torch.Tensor,
        is_ood: bool,
        ood_severity: float,
        expert_separations: Optional[torch.Tensor],
        base_temp: float,
        num_experts: int,
        is_grouped: Optional[torch.Tensor] = None,
        log_details: bool = False,
    ) -> Tuple[torch.Tensor, bool]:

        if not is_ood:
            return logits, False

        use_multistage = self.config['moe']['gating']['use_multistage_routing']

        if not use_multistage:
            return logits, False

        tier2_threshold = self.config['moe']['gating']['ood_tier2_threshold']
        tier3_threshold = self.config['moe']['gating']['ood_tier3_threshold']
        uniform_blend_start = self.config['moe']['gating']['ood_uniform_blend_start']

        if ood_severity < tier2_threshold:
            if log_details:
                print(f"   🔹 Tier 1 Routing: Low OOD (severity={ood_severity:.4f} < {tier2_threshold})")
            return logits, False

        elif ood_severity < tier3_threshold:
            if log_details:
                print(f"   🔸 Tier 2 Routing: Moderate OOD (severity={ood_severity:.4f} in [{tier2_threshold}, {tier3_threshold}))")

            ood_sep_bonus_enabled = bool(self.config['moe']['gating']['ood_separation_bonus_enabled'])
            if ood_sep_bonus_enabled and expert_separations is not None and expert_separations.numel() > 0:
                ood_bonus_strength = self.config['moe']['gating']['ood_separation_bonus']
                if expert_separations.dim() == 0:
                    expert_separations = expert_separations.unsqueeze(0)

                max_sep = expert_separations.max()
                min_sep = expert_separations.min()
                if max_sep > min_sep:
                    normalized_sep = (expert_separations - min_sep) / (max_sep - min_sep)
                    inv_sep = (1.0 - normalized_sep).clamp(0.0, 1.0)
                    sep_power = float(self.config['moe']['gating']['ood_separation_power'])
                    separation_factor = inv_sep.pow(sep_power)
                else:
                    separation_factor = torch.ones_like(expert_separations)

                generalization_bonus = separation_factor * ood_bonus_strength * ood_severity

                if log_details:
                    print(f"      🎯 OOD Separation Handling (Inverted, pow={self.config['moe']['gating']['ood_separation_power']}):")
                    try:
                        print(f"         Expert separations: {expert_separations.tolist()}")
                    except Exception:
                        pass
                    print(f"         OOD bonus strength: {ood_bonus_strength}")
                    print(f"         OOD severity: {ood_severity:.4f}")
                    try:
                        print(f"         Generalization bonuses: {generalization_bonus.tolist()}")
                    except Exception:
                        pass

                if is_grouped is not None and is_grouped.numel() > 0:
                    num_single_experts = (~is_grouped).sum().item()
                    if generalization_bonus.numel() == num_single_experts and num_single_experts > 0:
                        bonus_expanded = generalization_bonus.unsqueeze(0).expand(logits.size(0), -1)
                        logits[:, ~is_grouped] = logits[:, ~is_grouped] + bonus_expanded

                        group_bonus_factor = self.config['moe']['gating']['ood_group_bonus_factor']
                        if group_bonus_factor > 0 and is_grouped.any():
                            grouped_cols = is_grouped.sum().item()
                            grouped_bonus = bonus_expanded.mean(dim=1, keepdim=True) * group_bonus_factor
                            logits[:, is_grouped] = logits[:, is_grouped] + grouped_bonus.expand(logits.size(0), grouped_cols)
                    else:
                        if log_details:
                            print(f"      ⚠️  Skipping separation bonus (size mismatch: bonus={generalization_bonus.numel()}, single_experts={num_single_experts})")
                else:
                    bonus_expanded = generalization_bonus.unsqueeze(0).expand(logits.size(0), -1)
                    logits = logits + bonus_expanded

                if log_details:
                    print(f"         Applied separation bonus to logits (added before temperature scaling)")

            ood_temperature_multiplier = self.config['moe']['gating']['ood_temperature_multiplier']
            tier2_progress = (ood_severity - tier2_threshold) / (tier3_threshold - tier2_threshold)
            effective_multiplier = ood_temperature_multiplier * (0.5 + 0.5 * tier2_progress)
            ood_temperature = base_temp * (1.0 + effective_multiplier)

            logits = logits * (base_temp / ood_temperature)

            if log_details:
                print(f"      Temperature: {base_temp:.2f} → {ood_temperature:.2f} (multiplier={effective_multiplier:.2f})")

            return logits, False

        else:
            if log_details:
                print(f"   🔺 Tier 3 Routing: High OOD (severity={ood_severity:.4f} >= {tier3_threshold})")

            extreme_temp = base_temp * 20.0
            soft_probs = F.softmax(logits / extreme_temp, dim=1)  # (B, E)

            H = -(soft_probs * soft_probs.clamp(min=1e-12).log()).sum(dim=1, keepdim=True)  # (B,1)
            denom = max(np.log(float(num_experts)), 1e-12)
            H_norm = (H / denom).clamp(0.0, 1.0)  # (B,1)

            start = float(uniform_blend_start)
            if start >= 1.0:
                uniform_blend_ps = torch.zeros_like(H_norm)
            else:
                uniform_blend_ps = ((H_norm - start) / (1.0 - start)).clamp(0.0, 1.0)  # (B,1)

            if bool(uniform_blend_ps.ge(0.99).all().item()):
                if log_details:
                    mean_blend = uniform_blend_ps.mean().item()
                    print(f"      Using uniform weighting for all samples (mean blend={mean_blend:.2f})")
                return (torch.log((torch.ones_like(soft_probs) / num_experts).clamp(min=1e-12)), True)

            uniform_probs = torch.ones_like(soft_probs) / num_experts
            blended_probs = (1.0 - uniform_blend_ps) * soft_probs + uniform_blend_ps * uniform_probs
            logits = torch.log(blended_probs.clamp(min=1e-12))

            if log_details:
                mean_blend = uniform_blend_ps.mean().item()
                min_blend = uniform_blend_ps.min().item()
                max_blend = uniform_blend_ps.max().item()
                print(f"      Per-sample blending: mean={mean_blend:.2f}, range=[{min_blend:.2f}, {max_blend:.2f}]")
                print(f"      Extreme temperature: {extreme_temp:.2f}")

            return logits, False

    def _compute_expert_weights(
        self,
        images: torch.Tensor,
        autoencoders: Dict[int, "AutoencoderGatingNetwork"],
        conversion_method: str = "llr",
        log_details: bool = False,
        filter_zero_weights: bool = True,
        apply_confidence_threshold: bool = True,
        use_ood_detection: bool = False,
        task_id_for_gating: Optional[int] = None,
        prior_k_override: Optional[float] = None,
    ) -> Dict[int, Union[float, torch.Tensor]]:

        if not autoencoders:
            raise ValueError("Autoencoders cannot be empty")

        batch_size = images.shape[0]
        autoencoder_ids = sorted(autoencoders.keys())
        num_experts = len(autoencoders)

        if num_experts == 0:
            raise ValueError("No autoencoders provided")

        gating_cfg = self.config.get("moe", {}).get("gating", {}) if isinstance(self.config, dict) else {}
        diag_cfg = gating_cfg.get("diagnostics_config", {}) if isinstance(gating_cfg, dict) else {}
        llr_cal_cfg = gating_cfg.get("llr_calibration", {}) if isinstance(gating_cfg, dict) else {}
        diag_enabled = bool(gating_cfg.get("diagnostics", False))
        force_first_n = int(diag_cfg.get("force_log_first_n_calls", 0)) if isinstance(diag_cfg, dict) else 0

        log_in_train = bool(diag_cfg.get("log_in_train", False)) if isinstance(diag_cfg, dict) else False
        in_train_ctx = (
            bool(getattr(self, "_in_training_mode", False))
            or bool(getattr(self, "_in_forward_training", False))
            or bool(torch.is_grad_enabled())
        )
        allow_prints = (not in_train_ctx) or log_in_train

        forced_log = False
        if (not allow_prints) and log_details:
            log_details = False

        if (
            allow_prints
            and (not log_details)
            and diag_enabled
            and force_first_n > 0
            and self._diagnostics_calls < force_first_n
        ):
            log_details = True
            forced_log = True

        if log_details and allow_prints:
            self._diagnostics_calls += 1
            print(f"\n🔍 GATING WEIGHTS ANALYSIS (batch_size={batch_size}, num_experts={num_experts})")
            print(f"   Expert IDs: {autoencoder_ids}")
            print(f"   Conversion method: {conversion_method}")
            if forced_log:
                print(f"   Diagnostics: forced log_details=True (call {self._diagnostics_calls}/{force_first_n})")

            if bool(diag_cfg.get("log_alignment", True)) and hasattr(self, "moe_model") and self.moe_model is not None:
                try:
                    expert_ids = list(getattr(self.moe_model, "expert_manager", None).experts.keys())
                except Exception:
                    expert_ids = []
                expert_ints = []
                for eid in expert_ids:
                    try:
                        expert_ints.append(int(str(eid).replace("expert_", "")))
                    except Exception:
                        expert_ints.append(None)

                ae_set = {int(x) for x in autoencoder_ids}
                ex_set = {int(x) for x in expert_ints if isinstance(x, int)}
                missing_ae_for_ex = sorted(ex_set - ae_set)
                missing_ex_for_ae = sorted(ae_set - ex_set)
                print("   🔧 Alignment diagnostics:")
                print(f"      expert_manager.experts (ordered): {expert_ids}")
                print(f"      expert ints: {expert_ints}")
                if missing_ae_for_ex:
                    print(f"      ⚠️  experts missing autoencoders: {missing_ae_for_ex}")
                if missing_ex_for_ae:
                    print(f"      ⚠️  autoencoders with no expert module: {missing_ex_for_ae}")
                if not missing_ae_for_ex and not missing_ex_for_ae:
                    print("      ✅ experts <-> autoencoders appear aligned")

        errors_tensor = torch.zeros(batch_size, num_experts, device=self.device)
        logits_tensor = torch.zeros(batch_size, num_experts, device=self.device)
        raw_errors_tensor = torch.zeros(batch_size, num_experts, device=self.device)
        is_grouped = torch.zeros(num_experts, dtype=torch.bool, device=self.device)
        expert_separations: Optional[torch.Tensor] = None
        separation_scores: Optional[torch.Tensor] = None

        # grouped_ae_llr_mode: "legacy" (default) scores a merged expert's GroupedAutoencoder with
        # its own internal LLR (no log-variance ratio, no contextual background blend) which is NOT
        # on the same scale as the single-AE LLRs it competes with; "member_max" scores every
        # member with the identical single-AE formula and takes the max (router union), so a
        # merged expert keeps the routing of both parents.
        grouped_llr_mode = str(gating_cfg.get("grouped_ae_llr_mode", "legacy")).strip().lower() if isinstance(gating_cfg, dict) else "legacy"
        member_max_mode = (conversion_method == "llr") and (grouped_llr_mode == "member_max")
        grouped_member_errors: Dict[int, List[torch.Tensor]] = {}

        for col, expert_id in enumerate(autoencoder_ids):
            autoencoder = autoencoders[expert_id]
            autoencoder.eval()
            autoencoder = autoencoder.to(self.device)

            if isinstance(autoencoder, GroupedAutoencoder) and member_max_mode:
                member_errs = [
                    torch.clamp(autoencoder._reconstruction_error_single(m, images), min=1e-12)
                    for m in autoencoder.autoencoders
                ]
                grouped_member_errors[col] = member_errs
                raw_errors_tensor[:, col] = torch.stack(member_errs, dim=1).min(dim=1)[0]
                is_grouped[col] = True
                if log_details:
                    print(f"   Expert {expert_id}: grouped ({len(member_errs)} members) scored via member_max single-AE LLR")
            elif isinstance(autoencoder, GroupedAutoencoder):
                try:
                    autoencoder.aggregation = self.grouped_ae_aggregation
                    group_temp = self.grouped_ae_softmax_temperature
                    if getattr(self, "_last_is_ood", False):
                        sev = float(getattr(self, "_last_ood_severity", 0.0))
                        factor = self.grouped_ae_softmax_ood_factor
                        group_temp = float(group_temp * (1.0 + factor * max(0.0, min(1.0, sev))))
                    autoencoder.softmax_temperature = float(group_temp)
                except Exception:
                    pass
                if hasattr(autoencoder, 'use_prototype_energy') and autoencoder.use_prototype_energy:
                    calibrated_logits = autoencoder.prototype_energy(images)
                    error_type = "prototype_energy (pre-calibrated)"
                else:
                    calibrated_logits = autoencoder.reconstruction_error(images)
                    error_type = "reconstruction_error (pre-calibrated)"

                logits_tensor[:, col] = calibrated_logits
                is_grouped[col] = True

                raw_error = autoencoder.get_raw_reconstruction_error(images)
                raw_errors_tensor[:, col] = raw_error

                if log_details:
                    print(f"   Expert {expert_id}: {error_type} logits = {calibrated_logits.mean().item():.6f} (min={calibrated_logits.min().item():.6f}, max={calibrated_logits.max().item():.6f})")
            else:
                if hasattr(autoencoder, 'use_prototype_energy') and autoencoder.use_prototype_energy:
                    error = autoencoder.prototype_energy(images)
                    error_type = "prototype_energy"
                else:
                    error = autoencoder.reconstruction_error(images)
                    error_type = "reconstruction_error"

                errors_tensor[:, col] = error
                raw_errors_tensor[:, col] = error
                is_grouped[col] = False

                if log_details:
                    print(f"   Expert {expert_id}: {error_type} = {error.mean().item():.6f} (min={error.min().item():.6f}, max={error.max().item():.6f})")

        if log_details:
            print(f"   📊 Step 1: Converting reconstruction errors to calibrated logits...")
            if is_grouped.any():
                print(f"   Found {is_grouped.sum().item()} pre-calibrated GroupedAutoencoders")

        if conversion_method == "llr":
            logits = torch.zeros(batch_size, num_experts, device=self.device)

            logits[:, is_grouped] = logits_tensor[:, is_grouped]

            member_cols: List[Tuple[int, int]] = []
            n_single_cols = int((~is_grouped).sum().item())
            if (~is_grouped).any() or grouped_member_errors:
                single_errors = errors_tensor[:, ~is_grouped]
                if grouped_member_errors:
                    extra_cols = []
                    for g_col in sorted(grouped_member_errors.keys()):
                        errs = grouped_member_errors[g_col]
                        member_cols.append((int(g_col), len(errs)))
                        extra_cols.append(torch.stack(errs, dim=1))
                    single_errors = torch.cat([single_errors] + extra_cols, dim=1)
                log_errors = torch.log(torch.clamp(single_errors, min=1e-12))

                expert_means = []
                expert_stds = []
                background_means = []
                background_stds = []
                sep_weight_single: Optional[torch.Tensor] = None
                stat_sources: List[Tuple[Any, Any]] = [
                    (expert_id, autoencoders[expert_id])
                    for col, expert_id in enumerate(autoencoder_ids) if not is_grouped[col]
                ]
                for g_col, _k in member_cols:
                    for m_idx, m in enumerate(autoencoders[autoencoder_ids[g_col]].autoencoders):
                        stat_sources.append((f"{autoencoder_ids[g_col]}.m{m_idx}", m))
                for expert_id, autoencoder in stat_sources:
                    fg_mean = autoencoder.error_mean.item()
                    fg_std = autoencoder.error_std.item()

                    if abs(fg_mean) < 1e-9 and abs(fg_std - 1.0) < 1e-9:
                        fg_mean = -2.0
                        fg_std = 1.5
                        logger.warning(
                            f"Autoencoder {expert_id} has uninitialized foreground stats. "
                            f"Using safe defaults: mean={fg_mean:.2f}, std={fg_std:.2f}. "
                            f"Please run compute_background_statistics() to properly initialize."
                        )

                    expert_means.append(fg_mean)
                    expert_stds.append(fg_std)

                    if hasattr(autoencoder, 'background_error_mean') and hasattr(autoencoder, 'background_error_std'):
                        bg_mean = autoencoder.background_error_mean.item()
                        bg_std = autoencoder.background_error_std.item()

                        if (bg_mean == 0.0 and bg_std == 1.0) and (self.background_error_mean is not None) and (self.background_error_std is not None):
                            bg_mean = float(self.background_error_mean)
                            bg_std = float(max(self.background_error_std, 1e-6))
                        elif bg_mean == 0.0 and bg_std == 1.0:
                            bg_mean = fg_mean + 0.5
                            bg_std = fg_std * 1.2
                            logger.warning(
                                f"Autoencoder {expert_id} has uninitialized background stats. "
                                f"Using adjusted foreground values: mean={bg_mean:.2f}, std={bg_std:.2f}"
                            )

                        background_means.append(bg_mean)
                        background_stds.append(bg_std)
                    else:
                        if (self.background_error_mean is not None) and (self.background_error_std is not None):
                            background_means.append(float(self.background_error_mean))
                            background_stds.append(float(max(self.background_error_std, 1e-6)))
                        else:
                            background_means.append(fg_mean)
                            background_stds.append(fg_std)
                            if log_details:
                                logger.warning(f"Autoencoder {expert_id} missing background stats, using foreground as fallback")

                if expert_means:
                    mu = torch.tensor(expert_means, device=self.device).unsqueeze(0)
                    sigma = torch.tensor(expert_stds, device=self.device).unsqueeze(0)

                    try:
                        sigma_min_raw = llr_cal_cfg.get("foreground_sigma_min", 1e-6)
                        sigma_min = float(sigma_min_raw) if sigma_min_raw is not None else 1e-6
                    except Exception:
                        sigma_min = 1e-6
                    sigma_min = max(1e-6, float(sigma_min))
                    sigma = sigma.clamp(min=sigma_min)

                    try:
                        shrink_raw = llr_cal_cfg.get("foreground_shrinkage_alpha", 0.0)
                        shrink = float(shrink_raw) if shrink_raw is not None else 0.0
                    except Exception:
                        shrink = 0.0
                    shrink = float(np.clip(shrink, 0.0, 1.0))
                    if shrink > 0.0 and mu.numel() > 0 and sigma.numel() > 0:
                        mu_global = mu.mean()
                        sigma_global = sigma.mean().clamp(min=sigma_min)
                        mu = (1.0 - shrink) * mu + shrink * mu_global
                        sigma = (1.0 - shrink) * sigma + shrink * sigma_global

                    z = (log_errors - mu) / sigma

                    mu_bg = torch.tensor(background_means, device=self.device).unsqueeze(0)
                    sigma_bg = torch.tensor(background_stds, device=self.device).unsqueeze(0)
                    sigma_bg = sigma_bg.clamp(min=1e-6)

                    try:
                        bg_mode_raw = llr_cal_cfg.get("background_mode", "per_expert")
                        bg_mode = str(bg_mode_raw).lower()
                    except Exception:
                        bg_mode = "per_expert"
                    if bg_mode in {"global", "shared"} and (self.background_error_mean is not None) and (self.background_error_std is not None):
                        mu_bg = torch.full_like(mu_bg, float(self.background_error_mean))
                        sigma_bg = torch.full_like(sigma_bg, float(max(self.background_error_std, 1e-6)))

                    has_background = any(bg_mean != 0.0 or bg_std != 1.0 for bg_mean, bg_std in zip(background_means, background_stds))

                    if has_background:
                        context_cfg = self.config['moe']['gating'].get('context_background', {})
                        use_context_bg = bool(context_cfg.get('enabled', False))

                        mu_bg_eff = mu_bg
                        sigma_bg_eff = sigma_bg

                        if use_context_bg:
                            alpha_raw = context_cfg.get("alpha", 0.2)
                            try:
                                context_alpha = float(alpha_raw) if alpha_raw is not None else 0.2
                            except Exception:
                                context_alpha = 0.2
                            context_alpha = float(np.clip(context_alpha, 0.0, 1.0))
                            if context_alpha > 0.0:
                                context_mu = log_errors.mean(dim=0, keepdim=True)
                                context_sigma = log_errors.std(dim=0, keepdim=True).clamp(min=1e-6)

                                mu_bg_eff = (1.0 - context_alpha) * mu_bg + context_alpha * context_mu

                                sigma_min_raw = context_cfg.get("sigma_min", 1e-6)
                                try:
                                    sigma_min = float(sigma_min_raw) if sigma_min_raw is not None else 1e-6
                                except Exception:
                                    sigma_min = 1e-6
                                sigma_bg_eff = (1.0 - context_alpha) * sigma_bg + context_alpha * context_sigma
                                sigma_bg_eff = sigma_bg_eff.clamp(min=sigma_min)

                                if log_details:
                                    print(
                                        "      Contextual background applied: "
                                        f"alpha={context_alpha:.2f}, sigma_min={sigma_min:.1e}"
                                    )
                        else:
                            sigma_min = 1e-6

                        z_bg = (log_errors - mu_bg_eff) / sigma_bg_eff

                        log_var_ratio = torch.log(sigma_bg_eff / sigma.clamp(min=1e-6))
                        llr = -0.5 * z**2 + 0.5 * z_bg**2 + log_var_ratio

                        sep_raw = torch.abs(z_bg - z)
                        sep_norm = sep_raw / sep_raw.mean(dim=1, keepdim=True).clamp(min=1e-6)

                        clamp_min_cfg = context_cfg.get('separation_clamp_min', 0.5)
                        clamp_max_cfg = context_cfg.get('separation_clamp_max', 2.0)
                        clamp_min_val = 0.5 if clamp_min_cfg is None else float(clamp_min_cfg)
                        if clamp_max_cfg is None:
                            sep_weight = sep_norm.clamp(min=clamp_min_val)
                        else:
                            sep_weight = sep_norm.clamp(
                                min=clamp_min_val,
                                max=float(clamp_max_cfg)
                            )

                        sep_weight_single = sep_weight
                        apply_in_id = bool(self.config['moe']['gating']['separation_in_llr']['apply_in_id'])
                        if bool(self.config['moe']['gating']['separation_in_llr']['enabled']) and apply_in_id and not use_ood_detection:
                            eta = float(self.config['moe']['gating']['separation_in_llr']['eta'])
                            llr = llr * (1.0 + eta * (sep_weight - 1.0))
                            if log_details:
                                print(f"   Applied separation weighting for ID (eta={eta})")

                        expert_separations = sep_weight[:, :n_single_cols].mean(dim=0)

                        sep_values = expert_separations.reshape(-1).to(logits.dtype)
                        expected_singles = (~is_grouped).sum().item()
                        if sep_values.numel() == expected_singles and expected_singles > 0:
                            separation_scores = torch.ones(num_experts, dtype=logits.dtype, device=self.device)
                            separation_scores[~is_grouped] = sep_values
                        else:
                            separation_scores = torch.ones(num_experts, dtype=logits.dtype, device=self.device)
                        try:
                            self._last_expert_separations = expert_separations.detach().clone()
                            self._last_separation_scores = separation_scores.detach().clone()
                        except Exception:
                            self._last_expert_separations = None
                            self._last_separation_scores = None

                        if log_details and bool(self.config['moe']['gating']['separation_in_llr']['enabled']) and apply_in_id:
                            print(f"   Separation-aware weighting (per-sample):")
                            print(f"      Expert separation weights (per-expert mean): {expert_separations.tolist()}")
                            print(f"      Weighted LLR range: [{llr.min().item():.4f}, {llr.max().item():.4f}]")
                    else:
                        llr = -0.5 * z**2
                        expert_separations = None
                        if log_details:
                            print(f"   ⚠️  Background stats not available, using simplified LLR")

                    single_logits = llr[:, :n_single_cols]

                    logits[:, ~is_grouped] = single_logits
                    offset = n_single_cols
                    for g_col, k in member_cols:
                        logits[:, g_col] = llr[:, offset:offset + k].max(dim=1)[0]
                        offset += k

                    if log_details:
                        print(f"   LLR conversion for single AEs (temperature will be applied in softmax)")

                        single_idx = 0
                        for col, expert_id in enumerate(autoencoder_ids):
                            if not is_grouped[col]:
                                error_mean = single_errors[:, single_idx].mean().item()
                                logit_mean = single_logits[:, single_idx].mean().item()
                                logit_min = single_logits[:, single_idx].min().item()
                                logit_max = single_logits[:, single_idx].max().item()
                                print(f"      Expert {expert_id}: error={error_mean:.6f} → logit={logit_mean:.6f} (min={logit_min:.6f}, max={logit_max:.6f})")
                                single_idx += 1

                        print(f"   Single AE stats (mean±std): {list(zip(expert_means, expert_stds))}")
                        if has_background:
                            print(f"   Background stats (mean±std): {list(zip(background_means, background_stds))}")
                        print(f"   LLR statistics: mean={llr.mean().item():.4f}, min={llr.min().item():.4f}, max={llr.max().item():.4f}")
                        print(f"   z (foreground) statistics: mean={z.mean().item():.4f}, min={z.min().item():.4f}, max={z.max().item():.4f}")
                        if has_background:
                            print(f"   z_bg (background) statistics: mean={z_bg.mean().item():.4f}, min={z_bg.min().item():.4f}, max={z_bg.max().item():.4f}")
                            print(f"   log_var_ratio statistics: mean={log_var_ratio.mean().item():.4f}, min={log_var_ratio.min().item():.4f}, max={log_var_ratio.max().item():.4f}")

        elif conversion_method == "linear":
            max_err, _ = torch.max(errors_tensor, dim=1, keepdim=True)
            confidences = (max_err - errors_tensor + 1e-6).clamp_min(1e-12)
            logits = torch.log(confidences)
            expert_separations = None
            if log_details:
                print(f"   Linear conversion: log(max_err - errors + epsilon)")

        elif conversion_method == "exponential":
            logits = -errors_tensor / self.gating_temperature
            expert_separations = None
            if log_details:
                print(f"   Exponential conversion: temperature={self.gating_temperature}, gamma={self.gating_sharpness_gamma}")
            if self.gating_sharpness_gamma != 1.0:
                logits = self.gating_sharpness_gamma * logits
        else:
            raise ValueError(f"Invalid conversion method: {conversion_method}")

        if conversion_method == "llr" and is_grouped.any() and (~is_grouped).any() and log_details:
            grouped_logits = logits[:, is_grouped]
            single_logits = logits[:, ~is_grouped]

            grouped_mean = grouped_logits.mean()
            grouped_std = grouped_logits.std().clamp(min=1e-6)
            single_mean = single_logits.mean()
            single_std = single_logits.std().clamp(min=1e-6)

            print(f"   📊 Mixed Mode Logit Statistics (no normalization applied):")
            print(f"      Grouped AE: mean={grouped_mean.item():.4f}, std={grouped_std.item():.4f}")
            print(f"      Single AE:  mean={single_mean.item():.4f}, std={single_std.item():.4f}")
            print(f"      Note: GroupedAutoencoders already calibrated internally")

        is_ood = False
        ood_severity = 0.0

        error_ratio: Optional[float] = None
        avg_min_error: Optional[float] = None
        avg_fg_error_exp: Optional[float] = None
        mean_max_llr: Optional[float] = None
        ood_fraction_llr: Optional[float] = None
        is_ood_by_llr: Optional[bool] = None
        llr_threshold: Optional[float] = None
        llr_negative_threshold: Optional[float] = None
        llr_positive_threshold: Optional[float] = None
        uniform_threshold: Optional[float] = None
        uniform_low_confidence: bool = False

        if use_ood_detection:
            foreground_errors_log = []

            for expert_id in autoencoder_ids:
                ae = autoencoders[expert_id]

                if hasattr(ae, 'error_mean') and ae.error_mean is not None:
                    fg_err_log = ae.error_mean.item() if torch.is_tensor(ae.error_mean) else ae.error_mean
                    if fg_err_log is not None and abs(fg_err_log) > 1e-9:
                        foreground_errors_log.append(fg_err_log)

            foreground_errors_exp = [np.exp(err_log) for err_log in foreground_errors_log]
            avg_fg_error_exp = sum(foreground_errors_exp) / len(foreground_errors_exp) if foreground_errors_exp else 1.0

            valid_mask = raw_errors_tensor > 1e-12

            if valid_mask.any():
                safe_raw_errors = raw_errors_tensor.clone()
                safe_raw_errors[~valid_mask] = avg_fg_error_exp * 10.0

                min_errors_per_sample = safe_raw_errors.min(dim=1)[0]
                avg_min_error = min_errors_per_sample.mean().item()

                if avg_fg_error_exp > 0:
                    error_ratio = avg_min_error / avg_fg_error_exp
                else:
                    error_ratio = 1.0

                has_grouped_ae = is_grouped.any().item() if is_grouped is not None else False

                llr_threshold = float(self.config['moe']['gating']['ood_llr_threshold'])
                max_llr_per_sample = logits.max(dim=1)[0]
                mean_max_llr = max_llr_per_sample.mean().item()
                samples_with_no_good_expert = (max_llr_per_sample < llr_threshold).float()
                ood_fraction_llr = samples_with_no_good_expert.mean().item()
                is_ood_by_llr = ood_fraction_llr > 0.5

                use_llr_primary = self.config['moe']['gating']['use_llr_primary_detection']
                llr_negative_threshold = float(self.config['moe']['gating']['llr_negative_threshold'])
                llr_positive_threshold = float(self.config['moe']['gating']['llr_positive_threshold'])

                is_ood = is_ood_by_llr

                if use_llr_primary:
                    if mean_max_llr < llr_negative_threshold:
                        is_ood = True
                    elif has_grouped_ae and mean_max_llr > llr_positive_threshold:
                        is_ood = False

                if is_ood:
                    llr_uniform_margin = float(self.config['moe']['gating']['uniform_fallback_margin'])
                    uniform_threshold = float(llr_negative_threshold - llr_uniform_margin)
                    if mean_max_llr < uniform_threshold:
                        uniform_low_confidence = True

                ood_severity = self._compute_adaptive_ood_severity(
                    error_ratio=error_ratio,
                    llr_fraction=ood_fraction_llr,
                    expert_separations=expert_separations
                )

                if log_details:
                    invalid_count = (~valid_mask).sum().item()
                    if invalid_count > 0:
                        logger.warning(f"   ⚠️  Found {invalid_count} invalid raw error values (zeros/negatives), replaced with {avg_fg_error_exp * 10.0:.6f}")

                    comparison_llr = ">" if is_ood_by_llr else "<="

                    ae_type = "grouped" if has_grouped_ae else "single"
                    print(f"   🔍 OOD Detection (LLR-only, AE type={ae_type}):")
                    print(f"      [LLR Criterion] ood_fraction={ood_fraction_llr:.2f} {comparison_llr} 0.5, mean_max_llr={mean_max_llr:.4f} → {is_ood_by_llr}")

                    if use_llr_primary:
                        override_applied = ""
                        if mean_max_llr < llr_negative_threshold:
                            override_applied = f" (overridden to True: mean_max_llr < {llr_negative_threshold})"
                        elif has_grouped_ae and mean_max_llr > llr_positive_threshold:
                            override_applied = f" (overridden to False: mean_max_llr > {llr_positive_threshold})"
                        if override_applied:
                            print(f"      🎯 LLR Override{override_applied}")

                    print(f"      Final is_ood: {is_ood} (llr={is_ood_by_llr})")
                    print(f"      OOD severity (adaptive): {ood_severity:.4f}")

                    if uniform_low_confidence:
                        print("      🟰 Low-confidence fallback: using uniform weighting")
            else:
                if log_details:
                    logger.warning("   ⚠️  All raw errors invalid - OOD detection disabled for this batch")
                is_ood = False
                ood_severity = 0.0

        try:
            sep_cfg = self.config['moe']['gating'].get('separation_in_llr', {})
            sep_enabled = bool(sep_cfg.get('enabled', False))
            apply_in_ood = bool(sep_cfg.get('apply_in_ood', False))
            eta = float(sep_cfg.get('eta', 0.0))
        except Exception:
            sep_enabled = False
            apply_in_ood = False
            eta = 0.0

        if (
            sep_enabled
            and apply_in_ood
            and bool(is_ood)
            and (eta != 0.0)
            and ('sep_weight_single' in locals())
            and (sep_weight_single is not None)
            and isinstance(is_grouped, torch.Tensor)
            and (~is_grouped).any()
        ):
            try:
                mult = (1.0 + eta * (sep_weight_single - 1.0)).clamp(min=0.0)
                logits[:, ~is_grouped] = logits[:, ~is_grouped] * mult
            except Exception:
                pass

        base_temp = self.gating_temperature if self.gating_temperature > 0 else 1.0

        self._last_is_ood = bool(is_ood)
        self._last_ood_severity = float(ood_severity)

        if is_ood and 'uniform_low_confidence' in locals() and uniform_low_confidence:
            uniform_weight = 1.0 / num_experts
            expert_weights = {
                expert_id: torch.full((batch_size,), uniform_weight, device=self.device)
                for expert_id in autoencoder_ids
            }

            if log_details:
                print(f"   ✅ Uniform weights: {uniform_weight:.6f} per expert (low-confidence fallback)")
                print(f"   🏁 Gating weights computation complete (returned {len(expert_weights)} experts)\n")

            return expert_weights

        if is_ood and ood_severity > 0.0:
            logits, should_return_uniform = self._apply_multistage_ood_routing(
                logits=logits,
                is_ood=is_ood,
                ood_severity=ood_severity,
                expert_separations=expert_separations,
                base_temp=base_temp,
                num_experts=num_experts,
                is_grouped=is_grouped,
                log_details=log_details
            )

            if should_return_uniform:
                uniform_weight = 1.0 / num_experts
                expert_weights: Dict[int, torch.Tensor] = {}
                for expert_id in autoencoder_ids:
                    expert_weights[expert_id] = torch.full((batch_size,), uniform_weight, device=self.device)

                if log_details:
                    print(f"   ✅ Uniform weights: {uniform_weight:.6f} per expert")
                    print(f"   🏁 Gating weights computation complete (OOD mode, {len(expert_weights)} experts)\n")

                return expert_weights
        else:
            use_sharp_id = self.config['moe']['gating']['use_sharp_id_routing']

            if use_sharp_id and use_ood_detection and (task_id_for_gating is None):
                sharp_id_threshold = self.config['moe']['gating']['sharp_id_threshold']

                if 'error_ratio' in locals():
                    if error_ratio < sharp_id_threshold:
                        sharp_temp_divisor = self.config['moe']['gating']['sharp_id_temperature_divisor']
                        sharp_temp = base_temp / sharp_temp_divisor

                        if log_details:
                            print(f"   🎯 Sharp ID Routing: error_ratio={error_ratio:.4f} < {sharp_id_threshold}")
                            print(f"      Sharpening temperature: {base_temp:.2f} → {sharp_temp:.2f}")

                        logits = logits * (base_temp / sharp_temp)

            if self.moe_model.task_handler and task_id_for_gating is not None:
                home_expert_id_str = self.moe_model.expert_manager.task_to_expert.get(task_id_for_gating)

                if home_expert_id_str:
                    home_expert_id_int = self.moe_model._expert_id_to_int(home_expert_id_str)

                    if home_expert_id_int in autoencoder_ids:
                        col_idx = autoencoder_ids.index(home_expert_id_int)

                        T_gate = float(self.gating_temperature if self.gating_temperature > 0 else 1.0)
                        if self._in_training_mode:
                            k = float(self.config['moe']['gating']['task_id_prior_k_train'])
                            enable_prior = k > 1.0
                            prior_mode = "train"
                        else:
                            k = float(prior_k_override) if prior_k_override is not None else float(self.config['moe']['gating']['task_id_prior_k_eval'])
                            enable_prior = k > 1.0
                            prior_mode = "eval"

                        if enable_prior and k > 1.0:
                            delta = T_gate * math.log(k)
                            if log_details:
                                print(f"   💡 Applying task_id prior ({prior_mode}): expert {home_expert_id_int} col={col_idx}, k={k:.2f}, T={T_gate:.2f}, Δlogit=T*logk={delta:.3f}")
                            logits[:, col_idx] = logits[:, col_idx] + delta
                        else:
                            if log_details:
                                print(f"   💡 Task_id prior disabled ({prior_mode}) or k<=1.0")

        base_probs = F.softmax(logits / self.gating_temperature, dim=1)

        if isinstance(diag_cfg, dict) and bool(diag_cfg.get("save_to_file", False)):
            try:
                expert_ids = []
                expert_ints = []
                missing_ae_for_ex: List[int] = []
                missing_ex_for_ae: List[int] = []
                try:
                    expert_ids = list(getattr(self.moe_model, "expert_manager", None).experts.keys())
                except Exception:
                    expert_ids = []
                for eid in expert_ids:
                    try:
                        expert_ints.append(int(str(eid).replace("expert_", "")))
                    except Exception:
                        expert_ints.append(None)
                try:
                    ae_set = {int(x) for x in autoencoder_ids}
                    ex_set = {int(x) for x in expert_ints if isinstance(x, int)}
                    missing_ae_for_ex = sorted(ex_set - ae_set)
                    missing_ex_for_ae = sorted(ae_set - ex_set)
                except Exception:
                    missing_ae_for_ex = []
                    missing_ex_for_ae = []

                top1_summary: List[Dict[str, Any]] = []
                margin_stats: Optional[Dict[str, float]] = None
                entropy_stats: Optional[Dict[str, float]] = None
                try:
                    top1 = base_probs.argmax(dim=1)  # (B,)
                    counts = torch.bincount(top1, minlength=num_experts).float()
                    frac_vec = counts / max(1, batch_size)
                    topk = int(diag_cfg.get("root_cause_top_k", 5))
                    topk = max(1, min(int(topk), int(num_experts)))
                    vals, idxs = torch.topk(frac_vec, k=topk, dim=0)
                    for v, col_idx in zip(vals.tolist(), idxs.tolist()):
                        col_i = int(col_idx)
                        eid = autoencoder_ids[col_i] if col_i < len(autoencoder_ids) else None
                        top1_summary.append(
                            {
                                "col": col_i,
                                "expert_id": int(eid) if eid is not None else None,
                                "frac": float(v),
                                "mean_p": float(base_probs[:, col_i].mean().item()) if col_i < base_probs.size(1) else 0.0,
                            }
                        )

                    k2 = min(2, num_experts)
                    top2 = torch.topk(base_probs, k=k2, dim=1).values
                    if top2.size(1) == 2:
                        margin = top2[:, 0] - top2[:, 1]
                    else:
                        margin = torch.ones(batch_size, device=base_probs.device, dtype=base_probs.dtype)
                    eps = 1e-12
                    p_safe = base_probs.clamp_min(eps)
                    entropy = -(p_safe * p_safe.log()).sum(dim=1)
                    margin_stats = {
                        "mean": float(margin.mean().item()),
                        "min": float(margin.min().item()),
                        "max": float(margin.max().item()),
                    }
                    entropy_stats = {
                        "mean": float(entropy.mean().item()),
                        "min": float(entropy.min().item()),
                        "max": float(entropy.max().item()),
                    }
                except Exception:
                    top1_summary = []
                    margin_stats = None
                    entropy_stats = None

                ood_payload: Optional[Dict[str, Any]] = None
                if use_ood_detection:
                    ood_payload = {
                        "is_ood": bool(is_ood),
                        "severity": float(ood_severity),
                        "llr_threshold": float(llr_threshold) if "llr_threshold" in locals() else None,
                        "llr_negative_threshold": float(llr_negative_threshold) if "llr_negative_threshold" in locals() else None,
                        "llr_positive_threshold": float(llr_positive_threshold) if "llr_positive_threshold" in locals() else None,
                        "uniform_threshold": float(uniform_threshold) if ("uniform_threshold" in locals() and uniform_threshold is not None) else None,
                        "uniform_low_confidence": bool(uniform_low_confidence) if "uniform_low_confidence" in locals() else False,
                        "mean_max_llr": float(mean_max_llr) if "mean_max_llr" in locals() else None,
                        "ood_fraction_llr": float(ood_fraction_llr) if "ood_fraction_llr" in locals() else None,
                        "is_ood_by_llr": bool(is_ood_by_llr) if "is_ood_by_llr" in locals() else None,
                        "error_ratio": float(error_ratio) if "error_ratio" in locals() else None,
                        "avg_min_error": float(avg_min_error) if "avg_min_error" in locals() else None,
                        "avg_fg_error_exp": float(avg_fg_error_exp) if "avg_fg_error_exp" in locals() else None,
                    }

                self._maybe_log_routing_record(
                    {
                        "event": "gating_root_cause",
                        "batch_size": int(batch_size),
                        "num_experts": int(num_experts),
                        "conversion_method": str(conversion_method),
                        "task_id_for_gating": int(task_id_for_gating) if task_id_for_gating is not None else None,
                        "prior_k_override": float(prior_k_override) if prior_k_override is not None else None,
                        "gating_temperature": float(self.gating_temperature),
                        "autoencoder_ids": [int(x) for x in autoencoder_ids],
                        "expert_ids": [str(x) for x in expert_ids],
                        "alignment": {
                            "expert_ints": expert_ints,
                            "missing_ae_for_experts": missing_ae_for_ex,
                            "missing_experts_for_ae": missing_ex_for_ae,
                        },
                        "ood": ood_payload,
                        "router": {
                            "top1_summary": top1_summary,
                            "margin": margin_stats,
                            "entropy": entropy_stats,
                        },
                    }
                )
            except Exception as e:
                self._log_routing_diagnostics_error_once("gating_root_cause", e)

        if log_details and bool(diag_cfg.get("log_root_cause", True)):
            try:
                top1 = base_probs.argmax(dim=1)  # (B,)
                counts = torch.bincount(top1, minlength=num_experts).float()
                frac = counts / max(1, batch_size)
                topk = int(diag_cfg.get("root_cause_top_k", 5))
                topk = max(1, min(int(topk), int(num_experts)))
                vals, idxs = torch.topk(frac, k=topk, dim=0)
                print("   🧠 Router top-1 distribution (pre-topk):")
                for v, col_idx in zip(vals.tolist(), idxs.tolist()):
                    eid = autoencoder_ids[int(col_idx)] if int(col_idx) < len(autoencoder_ids) else None
                    mean_p = float(base_probs[:, int(col_idx)].mean().item())
                    print(f"      col={int(col_idx)} expert_id={eid} frac={float(v):.3f} mean_p={mean_p:.3f}")

                k2 = min(2, num_experts)
                top2 = torch.topk(base_probs, k=k2, dim=1).values
                if top2.size(1) == 2:
                    margin = top2[:, 0] - top2[:, 1]
                else:
                    margin = torch.ones(batch_size, device=base_probs.device, dtype=base_probs.dtype)
                eps = 1e-12
                p_safe = base_probs.clamp_min(eps)
                entropy = -(p_safe * p_safe.log()).sum(dim=1)  # (B,)
                print(
                    "   📏 Router sharpness (pre-topk): "
                    f"margin(mean={float(margin.mean().item()):.3f}, min={float(margin.min().item()):.3f}, max={float(margin.max().item()):.3f}) | "
                    f"entropy(mean={float(entropy.mean().item()):.3f}, min={float(entropy.min().item()):.3f}, max={float(entropy.max().item()):.3f})"
                )
            except Exception as e:
                print(f"   ⚠️  Root-cause routing summary failed: {type(e).__name__}: {e}")

            if use_ood_detection:
                try:
                    print("   🧪 OOD diagnostics (batch-level):")
                    print(f"      is_ood={bool(is_ood)} severity={float(ood_severity):.3f}")
                    print(
                        f"      thresholds: llr_threshold={llr_threshold} "
                        f"neg={llr_negative_threshold} pos={llr_positive_threshold} uniform_thr={uniform_threshold}"
                    )
                    print(
                        f"      stats: mean_max_llr={mean_max_llr} ood_fraction_llr={ood_fraction_llr} "
                        f"is_ood_by_llr={is_ood_by_llr} uniform_low_confidence={uniform_low_confidence}"
                    )
                    print(
                        f"      error_ratio={error_ratio} avg_min_error={avg_min_error} avg_fg_error_exp={avg_fg_error_exp}"
                    )
                except Exception as e:
                    print(f"   ⚠️  Root-cause OOD summary failed: {type(e).__name__}: {e}")

        batch_router_cfg = gating_cfg.get("batch_router", {}) if isinstance(gating_cfg, dict) else {}
        if bool(batch_router_cfg.get("enabled", False)) and batch_size > 0 and num_experts > 0:
            min_bs = int(batch_router_cfg.get("min_batch_size", 1))
            apply_when_ood = bool(batch_router_cfg.get("apply_when_ood", True))
            mode = str(batch_router_cfg.get("mode", "majority_vote")).lower()
            consensus_raw = batch_router_cfg.get("consensus_threshold", 0.8)
            try:
                consensus_thr = float(consensus_raw) if consensus_raw is not None else 0.8
            except Exception:
                consensus_thr = 0.8
            log_batch_router = (
                allow_prints
                and (bool(batch_router_cfg.get("log", False)) or bool(diag_cfg.get("log_batch_router", False)))
            )

            can_apply = batch_size >= max(1, min_bs) and (apply_when_ood or (not bool(is_ood)))
            if can_apply:
                winner: Optional[int] = None
                frac: Optional[float] = None

                if mode == "mean_logit":
                    try:
                        batch_scores = logits.mean(dim=0)  # (E,)
                        winner = int(batch_scores.argmax().item())
                        frac = 1.0
                    except Exception:
                        winner = None
                        frac = None
                else:
                    try:
                        top1 = base_probs.argmax(dim=1)  # (B,)
                        counts = torch.bincount(top1, minlength=num_experts).float()
                        frac = float(counts.max().item() / max(1, batch_size))
                        if frac >= consensus_thr:
                            winner = int(counts.argmax().item())
                    except Exception:
                        winner = None
                        frac = None

                if winner is not None:
                    base_probs = torch.zeros_like(base_probs)
                    base_probs[:, winner] = 1.0
                    if log_details or log_batch_router:
                        winner_eid = autoencoder_ids[winner] if 0 <= int(winner) < len(autoencoder_ids) else None
                        print(
                            f"   🧭 Batch-router applied: mode={mode}, winner_col={winner}, winner_expert_id={winner_eid}, "
                            f"consensus={frac if frac is not None else 'n/a'} (thr={consensus_thr}), "
                            f"is_ood={is_ood}, severity={ood_severity:.3f}"
                        )
                    try:
                        winner_eid = autoencoder_ids[winner] if 0 <= int(winner) < len(autoencoder_ids) else None
                        self._maybe_log_routing_record(
                            {
                                "event": "batch_router",
                                "applied": True,
                                "mode": str(mode),
                                "winner_col": int(winner),
                                "winner_expert_id": int(winner_eid) if winner_eid is not None else None,
                                "consensus": float(frac) if frac is not None else None,
                                "consensus_threshold": float(consensus_thr),
                                "batch_size": int(batch_size),
                                "num_experts": int(num_experts),
                                "task_id_for_gating": int(task_id_for_gating)
                                if task_id_for_gating is not None
                                else None,
                                "is_ood": bool(is_ood),
                                "ood_severity": float(ood_severity),
                            }
                        )
                    except Exception as e:
                        self._log_routing_diagnostics_error_once("batch_router", e)
                else:
                    if log_details and log_batch_router and frac is not None:
                        print(
                            f"   🧭 Batch-router skipped (low consensus): mode={mode}, "
                            f"consensus={frac:.3f} < thr={consensus_thr}, is_ood={is_ood}, severity={ood_severity:.3f}"
                        )
                    try:
                        self._maybe_log_routing_record(
                            {
                                "event": "batch_router",
                                "applied": False,
                                "mode": str(mode),
                                "winner_col": None,
                                "winner_expert_id": None,
                                "consensus": float(frac) if frac is not None else None,
                                "consensus_threshold": float(consensus_thr),
                                "batch_size": int(batch_size),
                                "num_experts": int(num_experts),
                                "task_id_for_gating": int(task_id_for_gating)
                                if task_id_for_gating is not None
                                else None,
                                "is_ood": bool(is_ood),
                                "ood_severity": float(ood_severity),
                            }
                        )
                    except Exception as e:
                        self._log_routing_diagnostics_error_once("batch_router", e)

        if log_details:
            print(f"   📊 Step 2: Base probabilities from softmax(logits):")
            for col, expert_id in enumerate(autoencoder_ids):
                prob_col = base_probs[:, col]
                print(f"   Expert {expert_id}: p_k = {prob_col.mean().item():.6f} (min={prob_col.min().item():.6f}, max={prob_col.max().item():.6f})")

        max_active = self.max_active_experts if self.max_active_experts is not None and self.max_active_experts > 0 else num_experts
        max_active = min(max_active, num_experts)

        if max_active < num_experts:
            if log_details:
                print(f"   🔝 Step 3: Selecting top-{max_active} experts by base probabilities...")

            _, topk_indices = torch.topk(base_probs, k=max_active, dim=1)

            selected_mask = torch.zeros_like(base_probs, dtype=torch.bool)
            selected_mask.scatter_(1, topk_indices, True)

            base_probs = base_probs * selected_mask.float()

            if log_details:
                print(f"   Selected top-{max_active} experts (before threshold)")
        else:
            if log_details:
                print(f"   🔝 Step 3: Using all {num_experts} experts (max_active_experts={max_active})")

        if apply_confidence_threshold:
            confidence_threshold = float(self.config['moe']['gating']['confidence_threshold_eval'])
        else:
            confidence_threshold = float(self.gating_confidence_threshold)

        if apply_confidence_threshold and confidence_threshold > 0.0:
            if log_details:
                print(f"   🎯 Step 4: Applying confidence threshold {confidence_threshold} on top-k base probabilities...")

            threshold_mask = base_probs >= confidence_threshold

            base_probs = base_probs * threshold_mask.float()

            if log_details:
                for col, expert_id in enumerate(autoencoder_ids):
                    prob_col = base_probs[:, col]
                    active_samples = (prob_col > 0).sum().item()
                    if active_samples > 0:
                        print(f"   Expert {expert_id}: survived threshold (active in {active_samples}/{batch_size} samples)")
        else:
            if log_details:
                if not apply_confidence_threshold:
                    print(f"   🎯 Step 4: Confidence threshold DISABLED (evaluation mode)")
                else:
                    print(f"   🎯 Step 4: No confidence threshold applied (threshold={confidence_threshold})")

        row_sums = base_probs.sum(dim=1, keepdim=True)
        zero_sum_mask = (row_sums < 1e-12).squeeze(-1)

        if zero_sum_mask.any():
            num_zero_samples = zero_sum_mask.sum().item()
            if log_details:
                print(f"   ⚠️  Step 5: Found {num_zero_samples} samples with no surviving experts")

            original_base_probs = F.softmax(logits / self.gating_temperature, dim=1)
            best_expert_indices = original_base_probs.argmax(dim=1)

            for sample_idx in zero_sum_mask.nonzero(as_tuple=True)[0]:
                best_expert_col = best_expert_indices[sample_idx].item()
                base_probs[sample_idx, best_expert_col] = 1.0

            if log_details:
                print(f"   Fallback: Assigned best expert (by argmax) to {num_zero_samples} samples")

            row_sums = base_probs.sum(dim=1, keepdim=True)

        if log_details:
            print(f"   🔄 Step 6: Renormalizing survivor weights...")

        normalized_probs = base_probs / row_sums.clamp_min(1e-12)

        expert_weights: Dict[int, torch.Tensor] = {}

        for col, expert_id in enumerate(autoencoder_ids):
            weight_vec = normalized_probs[:, col]

            if filter_zero_weights:
                if (weight_vec > 1e-9).any():
                    expert_weights[expert_id] = weight_vec
            else:
                expert_weights[expert_id] = weight_vec

        if not expert_weights:
            logger.warning("No active experts after filtering! Falling back to uniform distribution across all experts.")
            uniform_weight = 1.0 / num_experts
            expert_weights = {
                expert_id: torch.full((batch_size,), uniform_weight, device=self.device)
                for expert_id in autoencoder_ids
            }

        if log_details:
            print(f"   ✅ Step 7: Final gating weights:")
            for expert_id, weight_vec in expert_weights.items():
                active_count = (weight_vec > 1e-9).sum().item()
                print(f"   Expert {expert_id}: final_weight = {weight_vec.mean().item():.6f} (active: {active_count}/{batch_size} samples)")

            if len(expert_weights) > 0:
                weight_matrix = torch.stack([expert_weights[eid] for eid in sorted(expert_weights.keys())], dim=1)
                sample_sums = weight_matrix.sum(dim=1)
                all_normalized = torch.allclose(sample_sums, torch.ones_like(sample_sums), atol=1e-6)
                print(f"   ✓ All samples normalized: {all_normalized} (sum range: [{sample_sums.min().item():.6f}, {sample_sums.max().item():.6f}])")

            print(f"\n   🏁 Gating weights computation complete (returned {len(expert_weights)} experts)\n")

        return expert_weights

    def update_gating_statistics(
        self,
        expert_weights: Dict[int, torch.Tensor],
        batch_size: int
    ) -> None:
        from collections import deque

        for expert_id, weight_vec in expert_weights.items():
            if expert_id not in self.gating_statistics:
                self.gating_statistics[expert_id] = {
                    'active_samples': deque(maxlen=self.gating_stats_window_size),
                    'final_weights': deque(maxlen=self.gating_stats_window_size)
                }

            active_mask = (weight_vec > 1e-9).cpu().numpy()
            self.gating_statistics[expert_id]['active_samples'].append(active_mask)

            avg_weight = weight_vec.mean().item()
            self.gating_statistics[expert_id]['final_weights'].append(avg_weight)

    def compute_expert_overlap(self, expert_id_1: int, expert_id_2: int) -> float:
        if expert_id_1 not in self.gating_statistics or expert_id_2 not in self.gating_statistics:
            return 0.0

        stats1 = self.gating_statistics[expert_id_1]['active_samples']
        stats2 = self.gating_statistics[expert_id_2]['active_samples']

        if not stats1 or not stats2:
            return 0.0

        overlaps = []
        min_len = min(len(stats1), len(stats2))

        for i in range(min_len):
            mask1 = stats1[i]
            mask2 = stats2[i]

            intersection = np.logical_and(mask1, mask2).sum()
            union = np.logical_or(mask1, mask2).sum()

            if union > 0:
                overlaps.append(intersection / union)

        return np.mean(overlaps) if overlaps else 0.0

    def get_expert_usage_stats(self, expert_id: int) -> Dict[str, float]:
        if expert_id not in self.gating_statistics:
            return {'avg_weight': 0.0, 'usage_frequency': 0.0}

        weights = list(self.gating_statistics[expert_id]['final_weights'])
        active = list(self.gating_statistics[expert_id]['active_samples'])

        return {
            'avg_weight': np.mean(weights) if weights else 0.0,
            'usage_frequency': np.mean([mask.mean() for mask in active]) if active else 0.0
        }

    def _evaluate_expert(
        self,
        expert: "StudentModel",
        val_loader: DataLoader,
        class_names: List[str],
        *,
        text_prompts: Optional[List[str]] = None,
        use_template: bool = True,
    ) -> float:
        correct = 0
        total = 0
        for batch in val_loader:
            if len(batch) == 3:
                images, targets, texts = batch
            else:
                images, targets = batch
            images, targets = images.to(self.device), targets.to(self.device)
            texts_in = text_prompts if text_prompts is not None else class_names
            outputs = expert.zero_shot_classify(
                images,
                texts=texts_in,
                use_template=bool(use_template),
                output_attentions=False,
                return_intermediate_features=False,
            )
            probs = outputs.get("probs")
            if probs is None and outputs.get("logits_per_image") is not None:
                probs = F.softmax(outputs["logits_per_image"], dim=-1)
            if probs is None:
                raise ValueError("Expert evaluation: missing probs/logits_per_image in outputs")
            correct += (probs.argmax(dim=-1) == targets).sum().item()
            total += targets.size(0)
        return correct / total if total > 0 else 0.0

    def _evaluate_teacher(
        self,
        teacher_model: "TeacherModel",
        val_loader: DataLoader,
        class_names: List[str],
        *,
        text_prompts: Optional[List[str]] = None,
        use_template: bool = True,
    ) -> float:
        teacher_model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, targets, texts = batch
                else:
                    images, targets = batch
                images, targets = images.to(self.device), targets.to(self.device)
                texts_in = text_prompts if text_prompts is not None else class_names
                outputs = teacher_model.zero_shot_classify(
                    images,
                    texts=texts_in,
                    use_template=bool(use_template),
                    output_attentions=False,
                    return_intermediate_features=False,
                )
                probs = outputs.get("probs")
                if probs is None and outputs.get("logits") is not None:
                    probs = F.softmax(outputs["logits"], dim=-1)
                if probs is None:
                    raise ValueError("Teacher evaluation: missing probs/logits in outputs")
                correct += (probs.argmax(dim=-1) == targets).sum().item()
                total += targets.size(0)

        return correct / total if total > 0 else 0.0

    def _evaluate_moe_with_task(
        self,
        moe: "MixtureOfExpertsModel",
        val_loader: DataLoader,
        class_names: List[str],
        task_id: Optional[int],
        *,
        text_prompts: Optional[List[str]] = None,
    ) -> float:
        if moe.is_task_incremental and task_id is None:
            raise ValueError("task_id must be provided for task-incremental learning evaluation")
        correct = 0
        total = 0
        for batch in val_loader:
            if len(batch) == 3:
                images, targets, texts = batch
            else:
                images, targets = batch
            images, targets = images.to(self.device), targets.to(self.device)
            outputs = moe.forward(
                images=images,
                task_id=task_id,
                class_names=class_names,
                text_prompts=text_prompts,
                training=False,
            )
            probs = outputs.get("probs")
            if probs is None and outputs.get("logits_per_image") is not None:
                probs = F.softmax(outputs["logits_per_image"], dim=-1)
            if probs is None:
                raise ValueError("MoE evaluation: missing probs/logits_per_image in outputs")
            correct += (probs.argmax(dim=-1) == targets).sum().item()
            total += targets.size(0)
        return correct / total if total > 0 else 0.0

    def _evaluate_past_task_forgetting_accuracy(
        self,
        current_task_id: int,
        all_datasets: List[str],
        expert: "StudentModel",
        all_experts: nn.ModuleDict,
        all_autoencoders: Dict[int, "AutoencoderGatingNetwork"],
    ) -> Dict[str, Any]:
        if current_task_id <= 0:
            return {}

        if expert is not None:
            expert.eval()
        if all_experts is not None:
            for exp in all_experts.values():
                exp.eval()
        if all_autoencoders is not None:
            for autoencoder in all_autoencoders.values():
                autoencoder.eval()

        past_task_accuracies = {}

        for past_task_id in range(0, current_task_id):
            dataset_name = all_datasets[past_task_id]

            from src.data import VLMDataset, get_clip_transforms
            transforms = get_clip_transforms(self.config['dataset']['image_size'])
            dataset_sampling_cfg = {}
            try:
                sampling_root = self.config.get("dataset", {}).get("sampling", {})
                dataset_sampling_cfg = sampling_root.get(dataset_name, {}) or sampling_root.get(
                    str(dataset_name).lower(), {}
                )
            except Exception:
                dataset_sampling_cfg = {}

            test_dataset = VLMDataset(
                root_dir=self.config['dataset']['root_dir'],
                dataset_name=dataset_name,
                split='test',
                transform=transforms['test'],
                sampling_config=dataset_sampling_cfg,
            )
            test_loader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=self.config['evaluation']['batch_size'],
                shuffle=False,
                num_workers=self.config['evaluation']['num_workers'],
                pin_memory=True,
            )
            class_names = test_dataset.class_names

            single_expert_accuracy = None
            if expert is not None:
                single_expert_accuracy = self._evaluate_single_expert(
                    expert, test_loader, class_names
                )

            moe_accuracy = None
            if all_experts and len(all_experts) > 1 and all_autoencoders:
                logger.info(f"   📊 Computing gating weights for past task: {dataset_name} (OOD-aware mode)")
                moe_accuracy = self._evaluate_moe_inference(
                    all_experts, all_autoencoders, test_loader, class_names,
                    log_gating_weights=True,
                    use_ood_detection=True,
                    apply_confidence_threshold=self.config['moe']['gating']['apply_confidence_threshold_eval'],
                )

            task_results = {}
            if single_expert_accuracy is not None:
                task_results['single_expert'] = single_expert_accuracy
            if moe_accuracy is not None:
                task_results['moe'] = moe_accuracy

            if single_expert_accuracy is not None and moe_accuracy is None:
                task_results['accuracy'] = single_expert_accuracy
            elif moe_accuracy is not None and single_expert_accuracy is None:
                task_results['accuracy'] = moe_accuracy
            elif single_expert_accuracy is not None and moe_accuracy is not None:
                task_results['accuracy'] = moe_accuracy

            past_task_accuracies[dataset_name] = task_results

        if expert is not None:
            expert.train()
        if all_experts is not None:
            for exp in all_experts.values():
                exp.train()

        return past_task_accuracies

    def _evaluate_future_task_transfer_accuracy(
        self,
        current_task_id: int,
        all_datasets: List[str],
        expert: "StudentModel",
        all_experts: nn.ModuleDict,
        all_autoencoders: Dict[int, "AutoencoderGatingNetwork"],
    ) -> Dict[str, Any]:
        if current_task_id >= len(all_datasets) - 1:
            return {}

        if expert is not None:
            expert.eval()
        if all_experts is not None:
            for exp in all_experts.values():
                exp.eval()
        if all_autoencoders is not None:
            for autoencoder in all_autoencoders.values():
                autoencoder.eval()

        future_task_accuracies = {}

        for future_task_id in range(current_task_id + 1, len(all_datasets)):
            dataset_name = all_datasets[future_task_id]

            from src.data import VLMDataset, get_clip_transforms
            transforms = get_clip_transforms(self.config['dataset']['image_size'])
            dataset_sampling_cfg = {}
            try:
                sampling_root = self.config.get("dataset", {}).get("sampling", {})
                dataset_sampling_cfg = sampling_root.get(dataset_name, {}) or sampling_root.get(
                    str(dataset_name).lower(), {}
                )
            except Exception:
                dataset_sampling_cfg = {}

            test_dataset = VLMDataset(
                root_dir=self.config['dataset']['root_dir'],
                dataset_name=dataset_name,
                split='test',
                transform=transforms['test'],
                sampling_config=dataset_sampling_cfg,
            )
            test_loader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=self.config['evaluation']['batch_size'],
                shuffle=False,
                num_workers=self.config['evaluation']['num_workers'],
                pin_memory=True,
            )
            class_names = test_dataset.class_names

            single_expert_accuracy = None
            if expert is not None:
                single_expert_accuracy = self._evaluate_single_expert(
                    expert, test_loader, class_names
                )

            moe_accuracy = None
            if all_experts and len(all_experts) > 1 and all_autoencoders:
                logger.info(f"   📊 Computing gating weights for future task: {dataset_name} (OOD-aware mode)")
                moe_accuracy = self._evaluate_moe_inference(
                    all_experts, all_autoencoders, test_loader, class_names,
                    log_gating_weights=True,
                    use_ood_detection=True,
                    apply_confidence_threshold=self.config['moe']['gating']['apply_confidence_threshold_eval'],
                )

            task_results = {}
            if single_expert_accuracy is not None:
                task_results['single_expert'] = single_expert_accuracy
            if moe_accuracy is not None:
                task_results['moe'] = moe_accuracy

            if single_expert_accuracy is not None and moe_accuracy is None:
                task_results['accuracy'] = single_expert_accuracy
            elif moe_accuracy is not None and single_expert_accuracy is None:
                task_results['accuracy'] = moe_accuracy
            elif single_expert_accuracy is not None and moe_accuracy is not None:
                task_results['accuracy'] = moe_accuracy

            future_task_accuracies[dataset_name] = task_results

        if expert is not None:
            expert.train()
        if all_experts is not None:
            for exp in all_experts.values():
                exp.train()

        return future_task_accuracies

    def _evaluate_single_expert(
        self,
        expert: "StudentModel",
        val_loader: DataLoader,
        class_names: List[str]
    ) -> float:
        correct = 0
        total = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(self.device), targets.to(self.device)

                outputs = expert.zero_shot_classify(images, class_names, output_attentions=False)
                probs = outputs["probs"]
                predictions = probs.argmax(dim=-1)

                correct += (predictions == targets).sum().item()
                total += targets.size(0)

        return correct / total if total > 0 else 0.0

    def _evaluate_moe_inference(
        self,
        all_experts: nn.ModuleDict,
        all_autoencoders: Dict[int, "AutoencoderGatingNetwork"],
        val_loader: DataLoader,
        class_names: List[str],
        log_gating_weights: bool = False,
        use_ood_detection: bool = False,
        apply_confidence_threshold: bool = True,
        task_id: Optional[int] = None,
    ) -> float:
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(val_loader):
                images, targets = images.to(self.device), targets.to(self.device)

                outputs = self.moe_model(
                    images,
                    task_id=task_id,
                    class_names=class_names,
                    training=False,
                )
                final_probs = outputs.get("probs")
                if final_probs is None:
                    logits_combined = outputs.get("logits_per_image")
                    if logits_combined is None:
                        continue
                    final_probs = F.softmax(logits_combined, dim=-1)
                predictions = final_probs.argmax(dim=-1)

                correct += (predictions == targets).sum().item()
                total += targets.size(0)

        return correct / total if total > 0 else 0.0

    def _compute_dense_training_moe_logits(
        self, images: torch.Tensor, class_names: List[str],
        all_experts: nn.ModuleDict, all_autoencoders: Dict[int, "AutoencoderGatingNetwork"],
        iteration: Optional[int] = None,
        task_id: Optional[int] = None,
    ) -> torch.Tensor:
        current_expert_id_str = f"expert_{self._current_expert_id}" if self._current_expert_id is not None else None
        current_expert = all_experts[current_expert_id_str] if current_expert_id_str and current_expert_id_str in all_experts else None
        current_expert_was_training = current_expert.training if current_expert else False

        if current_expert and not current_expert.training:
            current_expert.train()

        for expert_id, expert in all_experts.items():
            if expert_id != current_expert_id_str:
                expert.eval()

        log_gating = iteration is not None and iteration % self.config['training']['log_every_n_iterations'] == 0
        expert_weights = self._compute_expert_weights(
            images,
            all_autoencoders,
            conversion_method="llr",
            log_details=log_gating,
            task_id_for_gating=task_id,
        )

        weighted_logits = None
        total_weight = None

        for expert_id, weight_vec in expert_weights.items():
            expert_id_str = f"expert_{expert_id}"
            if expert_id_str in all_experts:
                expert = all_experts[expert_id_str]

                if expert_id_str == current_expert_id_str:
                    if not expert.training:
                        expert.train()
                    expert = expert.to(self.device)

                    expert_outputs = expert(images, class_names=class_names, output_attentions=False)
                    expert_logits = expert_outputs["logits_per_image"]
                else:
                    expert.eval()
                    expert = expert.to(self.device)
                    with torch.no_grad():
                        expert_outputs = expert(images, class_names=class_names, output_attentions=False)
                        expert_logits = expert_outputs["logits_per_image"]

                if torch.is_tensor(weight_vec):
                    w = weight_vec.view(-1, 1).to(self.device)
                else:
                    w = torch.full((images.size(0), 1), float(weight_vec), device=self.device)

                if weighted_logits is None:
                    weighted_logits = w * expert_logits
                    total_weight = w.clone()
                else:
                    weighted_logits = weighted_logits + w * expert_logits
                    total_weight = total_weight + w

        if total_weight is not None:
            total_weight = total_weight.clamp_min(1e-12)
            weighted_logits = weighted_logits / total_weight

        if current_expert and current_expert_was_training:
            current_expert.train()

        if weighted_logits is None:
            batch_size = images.size(0)
            num_classes = len(class_names) if class_names else 0
            weighted_logits = torch.zeros(batch_size, num_classes, device=self.device)
            logger.warning(f"No expert weights computed, returning zero logits of shape {weighted_logits.shape}")

        return weighted_logits


class ExpertManager(nn.Module):
    def __init__(
        self,
        config: Dict[str, Any],
        device: torch.device,
    ):
        super().__init__()

        self.config = config
        self.device = device
        self.experts = nn.ModuleDict()
        self.expert_metadata = {}
        self.task_to_expert = {}
        self.expert_merge_counts: Dict[str, int] = {}
        self.class_to_task_id: Dict[str, int] = {}

    def add_expert(
        self,
        expert_id: str,
        task_id: int,
        num_classes: int,
        class_names: List[str],
        warm_start_from: Optional[str] = None,
    ) -> StudentModel:
        expert = StudentModel(
            config=self.config,
            model_name=self.config["student"]["model_name"],
            device=self.device,
        )

        # Warm-start allocation: initialize the new expert's encoder weights from the
        # best-suited existing expert (already adapted to a previous dataset) instead of
        # fresh from_pretrained. CLIP experts classify via text embeddings (no fixed head),
        # so copying the full state_dict warms the image+text encoders; adapt_to_task below
        # then re-sets this task's class prompts. Guarded so default (None) is a no-op.
        if warm_start_from is not None and warm_start_from in self.experts:
            try:
                src_state = self.experts[warm_start_from].state_dict()
                missing, unexpected = expert.load_state_dict(src_state, strict=False)
                logger.info(
                    f"🔥 Warm-started expert {expert_id} from {warm_start_from} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )
            except Exception as e:
                logger.warning(f"Warm-start from {warm_start_from} failed ({e}); using fresh init")

        expert.adapt_to_task(class_names)

        self.experts[expert_id] = expert
        if expert_id not in self.expert_metadata:
            self.expert_metadata[expert_id] = {
                "tasks": []
            }

        task_info = {
            "task_id": task_id,
            "num_classes": num_classes,
            "class_names": class_names,
        }

        existing_task_ids = [task["task_id"] for task in self.expert_metadata[expert_id]["tasks"]]
        if task_id not in existing_task_ids:
            self.expert_metadata[expert_id]["tasks"].append(task_info)
        else:
            for i, task in enumerate(self.expert_metadata[expert_id]["tasks"]):
                if task["task_id"] == task_id:
                    self.expert_metadata[expert_id]["tasks"][i] = task_info
                    break
        self.task_to_expert[task_id] = expert_id

        self.expert_merge_counts[expert_id] = self.expert_merge_counts.get(expert_id, 0)

        for cname in class_names:
            if cname not in self.class_to_task_id:
                self.class_to_task_id[cname] = task_id

        logger.info(f"Added expert {expert_id} for task {task_id} with {num_classes} classes")
        return expert

    def increment_merge_count(self, kept_expert_id: str, removed_expert_id: str) -> None:
        self.expert_merge_counts[kept_expert_id] = self.expert_merge_counts.get(kept_expert_id, 0) + 1
        if removed_expert_id in self.experts:
            del self.experts[removed_expert_id]
        if removed_expert_id in self.expert_metadata:
            del self.expert_metadata[removed_expert_id]

    def get_merge_count(self, expert_id: str) -> int:
        return self.expert_merge_counts.get(expert_id, 0)

    def get_expert(self, expert_id: str) -> Optional[StudentModel]:
        return self.experts[expert_id] if expert_id in self.experts else None

    def register_task_to_expert(
        self,
        expert_id: str,
        task_id: int,
        num_classes: int,
        class_names: List[str],
    ) -> None:

        if expert_id not in self.experts:
            raise ValueError(f"Expert {expert_id} not found for task registration")

        if expert_id not in self.expert_metadata:
            self.expert_metadata[expert_id] = {"tasks": []}

        task_info = {
            "task_id": task_id,
            "num_classes": num_classes,
            "class_names": class_names,
        }

        existing_task_ids = [t["task_id"] for t in self.expert_metadata[expert_id]["tasks"]]
        if task_id not in existing_task_ids:
            self.expert_metadata[expert_id]["tasks"].append(task_info)
        else:
            for i, t in enumerate(self.expert_metadata[expert_id]["tasks"]):
                if t["task_id"] == task_id:
                    self.expert_metadata[expert_id]["tasks"][i] = task_info
                    break

        self.task_to_expert[task_id] = expert_id

        expert = self.experts[expert_id]
        all_class_names = []
        for task in self.expert_metadata[expert_id]["tasks"]:
            all_class_names.extend(task["class_names"])
        unique_class_names = list(dict.fromkeys(all_class_names))
        expert.adapt_to_task(unique_class_names)

        for cname in class_names:
            if cname not in self.class_to_task_id:
                self.class_to_task_id[cname] = task_id

    def get_expert_by_task(self, task_id: int) -> Optional[StudentModel]:
        expert_id = self.task_to_expert.get(task_id)
        return self.experts[expert_id] if expert_id and expert_id in self.experts else None

    def get_all_experts(self) -> Dict[str, StudentModel]:
        return dict(self.experts)

    def get_task_class_names(self, task_id: int) -> Optional[List[str]]:
        expert_id = self.task_to_expert.get(task_id)
        if expert_id and expert_id in self.expert_metadata:
            for task_info in self.expert_metadata[expert_id]["tasks"]:
                if task_info["task_id"] == task_id:
                    return task_info["class_names"]
        return None

    def get_expert_class_names_for_task(self, expert_id: str, task_id: Optional[int]) -> Optional[List[str]]:
        if expert_id not in self.expert_metadata:
            return None

        if task_id is not None:
            for task_info in self.expert_metadata[expert_id]["tasks"]:
                if task_info["task_id"] == task_id:
                    return task_info["class_names"]
            return None
        else:
            all_class_names = []
            for task_info in self.expert_metadata[expert_id]["tasks"]:
                all_class_names.extend(task_info["class_names"])
            return list(dict.fromkeys(all_class_names))

    def get_expert_outputs(
        self,
        images: torch.Tensor,
        expert_ids: Optional[List[str]] = None,
        task_id: Optional[int] = None,
        override_class_names: Optional[List[str]] = None,
        *,
        use_template: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:

        if expert_ids is None:
            expert_ids = list(self.experts.keys())

        outputs = {}
        experts_moved_to_gpu = []

        for expert_id in expert_ids:
            if expert_id in self.experts:
                expert = self.experts[expert_id]

                class_names = override_class_names if override_class_names is not None else self.get_expert_class_names_for_task(expert_id, task_id)
                if class_names is None:
                    continue

                original_device = next(expert.parameters()).device
                should_detach = False
                if original_device.type == 'cpu' and self.device.type == 'cuda':
                    expert.to(self.device)
                    experts_moved_to_gpu.append((expert_id, expert, original_device))
                    should_detach = True

                expert_output = expert(
                    images,
                    class_names=class_names,
                    use_template=bool(use_template),
                )

                if should_detach:
                    if isinstance(expert_output, dict):
                        expert_output = {k: v.detach() if isinstance(v, torch.Tensor) else v
                                       for k, v in expert_output.items()}
                    elif isinstance(expert_output, torch.Tensor):
                        expert_output = expert_output.detach()

                outputs[expert_id] = expert_output

        for expert_id, expert, original_device in experts_moved_to_gpu:
            expert.to(original_device)

        return outputs

    @property
    def num_experts(self) -> int:
        return len(self.experts)


class MixtureOfExpertsModel(nn.Module):
    def __init__(
        self,
        config: Dict[str, Any],
        base_clip_model: TeacherModel,
        device: torch.device,
        task_handler: Optional[Any] = None,
        use_sparse_training: bool = False,
        use_sparse_inference: bool = False,
        top_k_training: int = 2,
        top_k_inference: int = 2,
        entropy_regularization_weight: float = 0.01,
        load_balancing_weight: float = 0.01,
        **kwargs
    ):
        """Initialize MoE model."""
        super().__init__()

        self.config = config
        self.device = device
        self.base_clip = base_clip_model
        self.task_handler = task_handler
        self.use_sparse_training = use_sparse_training
        self.use_sparse_inference = use_sparse_inference
        self.top_k_training = top_k_training
        self.top_k_inference = top_k_inference
        self.top_k_inference_id = self.config['moe']['top_k_inference_id']
        self.top_k_inference_ood = self.config['moe']['top_k_inference_ood']
        self.entropy_regularization_weight = entropy_regularization_weight
        self.load_balancing_weight = load_balancing_weight

        self._sacred_training_only_empty_mask_soft_fallback = (
            _sacred_training_only_empty_mask_soft_fallback_enabled(config)
        )

        self._last_is_ood: bool = False
        self._last_ood_severity: float = 0.0

        # Cache flag once so forward() doesn't walk config dict on every call.
        self._ood_zeroshot_fallback: bool = bool(
            config.get('moe', {}).get('gating', {}).get('ood_zeroshot_fallback', False)
        )
        self._ood_zeroshot_fallback_blend: float = clamp_ood_zeroshot_fallback_blend(
            config.get('moe', {}).get('gating', {}).get('ood_zeroshot_fallback_blend', 1.0)
        )
        # Lazily populated by _frozen_zeroshot_fallback(); None until first OOD batch.
        self._ood_zs_student: Optional["StudentModel"] = None
        self._ood_zeroshot_fallback_warned: bool = False
        self._ood_zeroshot_fallback_output_warned: bool = False

        self.is_task_incremental = task_handler is not None

        logger.info(f"MoE initialized: "
                   f"sparse_training={use_sparse_training}, sparse_inference={use_sparse_inference}, "
                   f"task_incremental={self.is_task_incremental}")

        if self.is_task_incremental:
            logger.info("🎯 Task-incremental mode: task_id and class_names will be REQUIRED for zero_shot_classify()")
        else:
            raise ValueError("🔄 Non-task-incremental mode NOT SUPPORTED")

        for param in self.base_clip.parameters():
            param.requires_grad = False

        self.expert_manager = ExpertManager(self.config, device)

        gating_type = self.config['moe']['gating']['type']
        if gating_type == "autoencoder":
            use_prototype_energy = self.config['moe']['gating']['autoencoder']['use_prototype_energy']
            prototype_energy_beta = self.config['moe']['gating']['autoencoder']['prototype_energy_beta']

            self.gating_network = AutoencoderGatingNetwork(
                config=self.config,
                input_dim=self.config['moe']['gating']['autoencoder']['feature_dim'],
                latent_dim=self.config['moe']['gating']['autoencoder']['latent_dim'],
                teacher_model=base_clip_model,
                use_prototype_energy=use_prototype_energy,
                prototype_energy_beta=prototype_energy_beta,
                device=device
            )

            if use_prototype_energy:
                logger.info(f"🔮 Prototype energy enabled with β={prototype_energy_beta}")
        else:
            raise ValueError(f"🔄 Invalid gating type: {gating_type}")

        self.expert_autoencoders = {} if gating_type == "autoencoder" else None
        self.to(device)

        self.current_task_id = 0

        self.dense_sparse_manager = DenseSparseManager(
            config=self.config,
            moe_model=self,
            device=device,
            tb_writer=getattr(self, 'tb_writer', None)
        )

    def forward(
        self,
        images: torch.Tensor,
        task_id: Optional[int] = None,
        return_expert_outputs: bool = False,
        training: bool = None,
        class_names: Optional[List[str]] = None,
        text_prompts: Optional[List[str]] = None,
        ood_fallback_prompts: Optional[List[str]] = None,
        prior_k_eval: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:

        images = images.to(self.device)
        is_training = bool(training)
        try:
            if hasattr(self, "dense_sparse_manager") and self.dense_sparse_manager is not None:
                self.dense_sparse_manager._in_forward_training = bool(is_training)
        except Exception:
            pass

        if self.task_handler and self.task_handler.use_task_identity and not is_training:
            if task_id is None:
                raise ValueError("task_id must be provided when use_task_identity is enabled")

            expert_id_for_task = self.expert_manager.task_to_expert.get(task_id)
            if expert_id_for_task:
                expert = self.expert_manager.get_expert(expert_id_for_task)
                if expert:
                    logger.debug(f"Using task identity: task {task_id} -> expert {expert_id_for_task}")
                    return expert.zero_shot_classify(images, class_names=class_names)

        if is_training and task_id is not None:
            self._apply_expert_freezing_constraints(task_id)

        gating_weights = self._compute_gating_weights(images, task_id=task_id, prior_k_eval=prior_k_eval)

        expert_texts = text_prompts if text_prompts is not None else class_names
        expert_use_template = (text_prompts is None)
        expert_outputs, selected_indices = self._get_expert_outputs_with_constraints(
            images,
            gating_weights,
            task_id,
            training,
            expert_texts,
            use_template=expert_use_template,
        )
        expert_ids = list(expert_outputs.keys())
        if not expert_outputs:
            raise ValueError("🔄 No experts selected for task {task_id}")

        if len(expert_ids) == 1:
            single_expert_id = expert_ids[0]
            combined_outputs = {
                "image_embeds": expert_outputs[single_expert_id].get("image_embeds"),
                "text_embeds": expert_outputs[single_expert_id].get("text_embeds"),
                "logits": expert_outputs[single_expert_id].get("logits_per_image"),
                "logits_per_image": expert_outputs[single_expert_id].get("logits_per_image"),
                "probs": expert_outputs[single_expert_id].get("probs"),
                "logit_scale": expert_outputs[single_expert_id].get("logit_scale"),
                "logit_scale_cross_modal": expert_outputs[single_expert_id].get("logit_scale_cross_modal"),
            }
        else:
            ensemble_method = self.config['moe']['ensemble_method']
            if ensemble_method == 'logit':
                combined_outputs = self._combine_expert_outputs_logit_ensemble(
                    expert_outputs, gating_weights, expert_ids,
                    normalize_logits=self.config['moe']['normalize_logits']
                )
            else:
                combined_outputs = self._combine_expert_outputs_prob_ensemble(
                    expert_outputs, gating_weights, expert_ids
                )

        # OOD zero-shot fallback: when the batch is flagged OOD, optionally replace
        # or blend the expert prediction with the frozen student backbone prediction.
        # NOTE: _last_is_ood is a per-batch majority signal (OOD fraction > 0.5), so
        # the whole batch — including any ID samples — is routed to the fallback when active.
        # Config-gated (default off); flag=False path is byte-identical to prior behavior.
        if (
            self._ood_zeroshot_fallback
            and (getattr(self, "_ood_zeroshot_fallback_blend", 1.0) > 0.0)
            and (not is_training)
            and bool(getattr(self, "_last_is_ood", False))
            and (class_names is not None)
        ):
            # Decoupled fallback prompts (D1): the frozen-ZS OOD path may use a
            # different (e.g. CLIP-canonical) template than the routed experts. When
            # provided, `ood_fallback_prompts` are pre-rendered strings aligned 1:1
            # with the combined label space (= expert_texts order); otherwise reuse
            # the expert prompts (byte-identical to prior behavior).
            if ood_fallback_prompts is not None:
                fb_texts, fb_use_template = ood_fallback_prompts, False
            else:
                fb_texts, fb_use_template = expert_texts, expert_use_template
            zs_outputs = self._frozen_zeroshot_fallback(
                images, fb_texts, use_template=fb_use_template
            )
            if zs_outputs is not None:
                zs_logits = zs_outputs.get("logits")
                expected_shape = (int(images.shape[0]), len(fb_texts))
                valid_zs_logits = (
                    isinstance(zs_logits, torch.Tensor)
                    and zs_logits.is_floating_point()
                    and tuple(zs_logits.shape) == expected_shape
                    and bool(torch.isfinite(zs_logits).all().item())
                )
                if valid_zs_logits:
                    fallback_blend = clamp_ood_zeroshot_fallback_blend(
                        getattr(self, "_ood_zeroshot_fallback_blend", 1.0)
                    )
                    if fallback_blend >= 1.0:
                        # Keep the historical hard replacement exactly unchanged.
                        combined_outputs["logits"] = zs_logits
                        combined_outputs["logits_per_image"] = zs_logits
                        combined_outputs["probs"] = F.softmax(zs_logits, dim=-1)
                        if zs_outputs.get("image_embeds") is not None:
                            combined_outputs["image_embeds"] = zs_outputs["image_embeds"]
                        if zs_outputs.get("text_embeds") is not None:
                            combined_outputs["text_embeds"] = zs_outputs["text_embeds"]
                    else:
                        expert_probs = combined_outputs.get("probs")
                        if not (
                            isinstance(expert_probs, torch.Tensor)
                            and tuple(expert_probs.shape) == expected_shape
                        ):
                            expert_logits = combined_outputs.get("logits_per_image")
                            if expert_logits is None:
                                expert_logits = combined_outputs.get("logits")
                            if (
                                isinstance(expert_logits, torch.Tensor)
                                and expert_logits.is_floating_point()
                                and tuple(expert_logits.shape) == expected_shape
                                and bool(torch.isfinite(expert_logits).all().item())
                            ):
                                expert_probs = F.softmax(expert_logits, dim=-1)

                        blended = blend_ood_zeroshot_probabilities(
                            expert_probs,
                            F.softmax(zs_logits, dim=-1),
                            fallback_blend,
                        )
                        if blended is not None:
                            blended_logits, blended_probs = blended
                            combined_outputs["logits"] = blended_logits
                            combined_outputs["logits_per_image"] = blended_logits
                            combined_outputs["probs"] = blended_probs
                        elif not getattr(self, "_ood_zeroshot_fallback_output_warned", False):
                            logger.warning(
                                "ood_zeroshot_fallback: invalid expert/fallback probability "
                                "shape or values; retaining expert output"
                            )
                            self._ood_zeroshot_fallback_output_warned = True
                elif not getattr(self, "_ood_zeroshot_fallback_output_warned", False):
                    logger.warning(
                        "ood_zeroshot_fallback: expected finite logits with shape %s, got %s; "
                        "retaining expert output",
                        expected_shape,
                        getattr(zs_logits, "shape", None),
                    )
                    self._ood_zeroshot_fallback_output_warned = True

        try:
            ci_mode = bool(self.config['evaluation']['ci_mode'])
            bias_enabled = bool(self.config['evaluation']['ci_group_bias']['enabled'])
        except Exception:
            ci_mode = False
            bias_enabled = False

        if (
            ci_mode
            and bias_enabled
            and (class_names is not None)
            and ("logits_per_image" in combined_outputs)
            and (combined_outputs["logits_per_image"] is not None)
        ):
            logits = combined_outputs["logits_per_image"]
            # Pre-bias snapshot for the fixed-label (own-class) metric: the CI group
            # bias is a combined-label-space prior; class-name collisions put some
            # own-class columns under the seen-group bias, which must not leak into
            # the MTIL-style own-class evaluation.
            pre_bias_probs = combined_outputs.get("probs")
            combined_outputs["probs_pre_bias"] = (
                pre_bias_probs if pre_bias_probs is not None else F.softmax(logits, dim=-1)
            )
            seen_mask, future_mask = self._build_group_masks(class_names)
            p_id, p_ood = self._compute_group_priors(gating_weights)
            eps = 1e-8
            beta_id = float(self.config['evaluation']['ci_group_bias']['beta_id'])
            beta_ood = float(self.config['evaluation']['ci_group_bias']['beta_ood'])
            b_seen = (beta_id * torch.log(p_id + eps)).unsqueeze(1) * seen_mask.unsqueeze(0)
            b_future = (beta_ood * torch.log(p_ood + eps)).unsqueeze(1) * future_mask.unsqueeze(0)
            logits = logits + b_seen + b_future
            combined_outputs["logits_per_image"] = logits
            combined_outputs["probs"] = F.softmax(logits, dim=-1)

            if (
                bool(self.config['evaluation']['ci_group_bias']['diagnostics'])
                and not is_training
                and not getattr(self, "_ci_group_bias_logged", False)
            ):
                try:
                    avg_seen = float(seen_mask.mean().item())
                    avg_future = float(future_mask.mean().item())
                    logger.info(
                        "CI group bias applied: avg_seen_mask=%.3f, avg_future_mask=%.3f, p_id=%.3f, p_ood=%.3f",
                        avg_seen,
                        avg_future,
                        float(p_id.mean().item()),
                        float(p_ood.mean().item()),
                    )
                except Exception:
                    pass
                finally:
                    self._ci_group_bias_logged = True

        combined_outputs.update({
            "gating_weights": gating_weights,
            "num_experts": len(expert_ids),
            "expert_ids": expert_ids,
            "selected_indices": selected_indices,
            "task_id": task_id,
            "is_task_incremental": self.is_task_incremental,
            "is_sparse": training and self.use_sparse_training or not training and self.use_sparse_inference,
            "ensemble_method": self.config['moe']['ensemble_method'],
        })

        if return_expert_outputs:
            combined_outputs["expert_outputs"] = expert_outputs

        if hasattr(self, '_last_sparse_weights'):
            self._last_sparse_weights = None
            self._last_selected_mask = None

        return combined_outputs

    def _frozen_zeroshot_fallback(
        self,
        images: torch.Tensor,
        texts: List[str],
        use_template: bool = True,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Frozen pretrained-student zero-shot prediction for OOD inputs (no expert adapter).

        Uses a lazily-built, cached, eval-mode StudentModel (the same backbone as
        the experts but without any distilled adapter weights) so OOD inputs are
        scored by the clean pretrained TinyCLIP rather than the teacher (CLIP
        ViT-B/16) or the uniform-averaged expert ensemble.

        Returns a dict with at least ``logits``, ``probs``, ``image_embeds``, and
        ``text_embeds``, or ``None`` (logging a warning once) if construction or
        inference fails so the caller degrades gracefully to the existing
        uniform-over-experts behavior.
        """
        # Lazy construction — only pay the cost once, on the first OOD batch.
        if self._ood_zs_student is None:
            try:
                from .student import StudentModel  # local import avoids circular dep
                student = StudentModel(
                    config=self.config,
                    model_name=self.config["student"]["model_name"],
                    device=self.device,
                )
                for param in student.parameters():
                    param.requires_grad = False
                student.eval()
                self._ood_zs_student = student
                logger.info(
                    "ood_zeroshot_fallback: built frozen TinyCLIP student (%s) for OOD ZS path",
                    self.config["student"]["model_name"],
                )
            except Exception as exc:
                if not self._ood_zeroshot_fallback_warned:
                    logger.warning(
                        "ood_zeroshot_fallback: failed to build frozen student (%s); "
                        "falling back to uniform-over-experts routing",
                        exc,
                    )
                    self._ood_zeroshot_fallback_warned = True
                return None

        try:
            with torch.no_grad():
                return self._ood_zs_student.zero_shot_classify(
                    images,
                    texts=texts,
                    use_template=use_template,
                    output_attentions=False,
                    return_intermediate_features=False,
                )
        except Exception as exc:
            if not self._ood_zeroshot_fallback_warned:
                logger.warning(
                    "ood_zeroshot_fallback: frozen student inference failed (%s); "
                    "falling back to uniform-over-experts routing",
                    exc,
                )
                self._ood_zeroshot_fallback_warned = True
            return None

    def _get_current_seen_task_id(self) -> int:
        if hasattr(self.expert_manager, "task_to_expert") and self.expert_manager.task_to_expert:
            try:
                return max(int(t) for t in self.expert_manager.task_to_expert.keys())
            except Exception:
                return 0
        return 0

    def _build_group_masks(self, class_names: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        C = len(class_names)
        seen_mask = torch.zeros(C, device=self.device, dtype=torch.float32)
        future_mask = torch.zeros(C, device=self.device, dtype=torch.float32)
        current_seen = self._get_current_seen_task_id()
        class_to_task = getattr(self.expert_manager, "class_to_task_id", {})
        for i, cname in enumerate(class_names):
            t_id = class_to_task.get(cname, None)
            if t_id is not None and t_id <= current_seen:
                seen_mask[i] = 1.0
            else:
                future_mask[i] = 1.0
        return seen_mask, future_mask

    def _compute_group_priors(self, gating_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = float(self.config['evaluation']['ci_group_bias']['alpha'])
        tau = float(self.config['evaluation']['ci_group_bias']['tau'])
        use_router_mix = bool(self.config['evaluation']['ci_group_bias']['use_router_mix'])
        lambda_router = float(self.config['evaluation']['ci_group_bias']['lambda_router'])

        s = float(getattr(self, "_last_ood_severity", 0.0))
        p_ood_scalar = torch.sigmoid(torch.tensor(alpha * (s - tau), device=self.device, dtype=torch.float32))
        p_id_scalar = 1.0 - p_ood_scalar
        B = gating_weights.size(0)
        p_id = p_id_scalar.repeat(B)
        p_ood = p_ood_scalar.repeat(B)

        if use_router_mix and gating_weights is not None and gating_weights.numel() > 0:
            all_expert_ids = list(self.expert_manager.experts.keys())
            current_seen = self._get_current_seen_task_id()
            seen_cols = []
            for col, eid in enumerate(all_expert_ids):
                meta = self.expert_manager.expert_metadata.get(eid, {})
                is_seen = any(int(ti.get("task_id", 1e9)) <= current_seen for ti in meta.get("tasks", []))
                if is_seen:
                    seen_cols.append(col)
            if seen_cols:
                seen_cols_tensor = torch.tensor(seen_cols, device=self.device, dtype=torch.long)
                gw_seen = gating_weights.index_select(dim=1, index=seen_cols_tensor).sum(dim=1).clamp(0.0, 1.0)
                p_id = (lambda_router * gw_seen) + ((1.0 - lambda_router) * p_id)
                p_ood = 1.0 - p_id

        return p_id, p_ood

    def _expert_id_to_int(self, expert_id: Union[str, int]) -> int:
        if isinstance(expert_id, str):
            return int(expert_id.replace('expert_', '')) if 'expert_' in expert_id else int(expert_id)
        return int(expert_id)

    def _int_to_expert_id(self, expert_int: int) -> str:
        return f"expert_{expert_int}"

    def _apply_expert_freezing_constraints(self, current_task_id: int) -> None:
        current_expert_id = self.expert_manager.task_to_expert.get(current_task_id)

        if current_expert_id is None:
            logger.warning(f"No expert assigned to task {current_task_id}")
            return

        for expert_id, expert in self.expert_manager.experts.items():
            if expert_id == current_expert_id:
                expert.train()
                for param in expert.parameters():
                    param.requires_grad = True
                logger.debug(f"Unfroze expert {expert_id} for task {current_task_id}")
            else:
                expert.eval()
                for param in expert.parameters():
                    param.requires_grad = False
                logger.debug(f"Froze expert {expert_id} during task {current_task_id} training")

    def _compute_gating_weights(self, images: torch.Tensor, task_id: Optional[int] = None, prior_k_eval: Optional[float] = None) -> torch.Tensor:
        if self.config['moe']['gating']['type'] == "autoencoder":
            if hasattr(self, 'expert_autoencoders') and self.expert_autoencoders and len(self.expert_autoencoders) > 0:
                expert_weights = self.dense_sparse_manager._compute_expert_weights(
                    images,
                    self.expert_autoencoders,
                    conversion_method="llr",
                    log_details=False,
                    apply_confidence_threshold=False,
                    use_ood_detection=True,
                    task_id_for_gating=task_id,
                    prior_k_override=prior_k_eval
                )
                self._last_is_ood = getattr(self.dense_sparse_manager, "_last_is_ood", False)
                self._last_ood_severity = getattr(self.dense_sparse_manager, "_last_ood_severity", 0.0)
                num_experts = self.expert_manager.num_experts
                if num_experts > 0:
                    gating_weights = torch.zeros(images.shape[0], num_experts, device=self.device)
                    all_expert_ids = list(self.expert_manager.experts.keys())
                    for i, expert_id in enumerate(all_expert_ids):
                        expert_id_int = self._expert_id_to_int(expert_id)
                        if expert_id_int in expert_weights:
                            gating_weights[:, i] = expert_weights[expert_id_int]

                    row_sums = gating_weights.sum(dim=1, keepdim=True)
                    row_sums = torch.where(row_sums > 0, row_sums, torch.ones_like(row_sums))
                    gating_weights = gating_weights / row_sums
            else:
                raise ValueError("🔄 No autoencoders found")
        else:
            raise ValueError(f"🔄 Invalid gating type: {self.config['moe']['gating']['type']}")
        return gating_weights

    def _build_sacred_coactivation_payload(
        self,
        *,
        expert_id: Union[str, int],
        reference_experts: List[nn.Module],
        reference_images: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if not bool(
            self.config.get("knowledge_distillation", {}).get(
                "sacred_coactivation_enabled", True
            )
        ):
            return {}, {}, {}

        training_only_empty_mask_soft_fallback = getattr(
            self, "_sacred_training_only_empty_mask_soft_fallback", None
        )
        if training_only_empty_mask_soft_fallback is None:
            training_only_empty_mask_soft_fallback = (
                _sacred_training_only_empty_mask_soft_fallback_enabled(self.config)
            )
        if not reference_experts:
            return {}, {}, {}

        all_expert_ids = list(self.expert_manager.experts.keys())
        key_to_index = {str(k): i for i, k in enumerate(all_expert_ids)}

        current_key = str(expert_id)
        if current_key not in key_to_index:
            current_key = self._int_to_expert_id(self._expert_id_to_int(expert_id))
        if current_key not in key_to_index:
            return {}, {}, {}

        saved_is_ood = bool(getattr(self, "_last_is_ood", False))
        saved_severity = float(getattr(self, "_last_ood_severity", 0.0))
        try:
            gating_weights = self._compute_gating_weights(reference_images, task_id=None, prior_k_eval=None)
            severity = float(getattr(self, "_last_ood_severity", saved_severity))
        finally:
            self._last_is_ood = saved_is_ood
            self._last_ood_severity = saved_severity

        severity_cfg = self.config.get("moe", {}).get("gating", {}).get("severity_topk_calibration", {})
        severity_threshold = (
            severity_cfg.get("coactivation_severity_threshold", self.config['moe']['gating']['ood_tier2_threshold'])
            if bool(severity_cfg.get("enabled", False))
            else None
        )
        num_experts = int(gating_weights.shape[1])
        coactivation_top_k_floor = min(2, max(1, num_experts))
        min_top_k = int(severity_cfg.get("min_top_k", 2)) if bool(severity_cfg.get("enabled", False)) else 2
        min_top_k = max(min_top_k, coactivation_top_k_floor)
        top_k = apply_severity_topk_floor(
            coactivation_top_k_floor,
            severity=severity,
            severity_threshold=severity_threshold,
            min_top_k=min_top_k,
            num_experts=num_experts,
        )

        ref_indices: Dict[str, int] = {}
        for ref_expert in reference_experts:
            ref_gate_key = next((str(k) for k, v in self.expert_manager.experts.items() if v is ref_expert), None)
            if ref_gate_key is None or ref_gate_key not in key_to_index:
                continue
            # Stamp a stable key so the SACrED consumer resolves the same dict key
            # via _ref_key() instead of relying on ephemeral object identity.
            setattr(ref_expert, "_sacred_ref_key", ref_gate_key)
            ref_indices[ref_gate_key] = key_to_index[ref_gate_key]

        if not ref_indices:
            return {}, {}, {}

        return build_sacred_coactivation_payload(
            gating_weights,
            current_idx=key_to_index[current_key],
            ref_indices=ref_indices,
            top_k=top_k,
            training_only_empty_mask_soft_fallback=(
                training_only_empty_mask_soft_fallback
            ),
        )

    def _get_expert_outputs_with_constraints(
        self,
        images: torch.Tensor,
        gating_weights: torch.Tensor,
        task_id: int,
        training: bool,
        class_names: Optional[List[str]] = None,
        *,
        use_template: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], List[int]]:

        def _maybe_increase_topk_for_uncertainty(
            top_k: int,
            *,
            is_ood: bool,
            num_experts: int,
            severity: float,
            training_mode: bool,
        ) -> int:
            base_top_k = top_k
            try:
                severity_cfg = self.config["moe"]["gating"].get("severity_topk_calibration", {})
            except Exception:
                severity_cfg = {}
            if bool(severity_cfg.get("enabled", False)) and num_experts > 1:
                severity_threshold_key = "train_severity_threshold" if training_mode else "eval_severity_threshold"
                top_k = apply_severity_topk_floor(
                    top_k,
                    severity=severity,
                    severity_threshold=severity_cfg.get(severity_threshold_key, None),
                    min_top_k=int(severity_cfg.get("min_top_k", top_k)),
                    num_experts=num_experts,
                )
                if top_k != base_top_k and bool(severity_cfg.get("log", False)):
                    logger.info(
                        "Severity-calibrated top-k floor: %d -> %d (training=%s, severity=%.3f, threshold=%s)",
                        base_top_k,
                        top_k,
                        training_mode,
                        severity,
                        severity_cfg.get(severity_threshold_key, None),
                    )

            try:
                cfg = self.config["moe"]["gating"].get("uncertainty_topk", {})
            except Exception:
                cfg = {}

            if not bool(cfg.get("enabled", False)):
                return top_k

            if is_ood and not bool(cfg.get("apply_when_ood", False)):
                return top_k

            if num_experts <= 1:
                return top_k

            gw = gating_weights
            if not isinstance(gw, torch.Tensor) or gw.ndimension() != 2 or gw.numel() == 0:
                return top_k

            eps_raw = cfg.get("eps", 1e-12)
            try:
                eps = float(eps_raw) if eps_raw is not None else 1e-12
            except Exception:
                eps = 1e-12
            gw_safe = gw.clamp_min(eps)
            entropy = -(gw_safe * gw_safe.log()).sum(dim=1)  # (B,)

            k2 = min(2, num_experts)
            top2 = torch.topk(gw, k=k2, dim=1).values  # (B, k2)
            if top2.size(1) == 2:
                margin = top2[:, 0] - top2[:, 1]
            else:
                margin = torch.full_like(entropy, 1.0)

            margin_raw = cfg.get("margin_threshold", 0.0)
            entropy_raw = cfg.get("entropy_threshold", float("inf"))
            frac_raw = cfg.get("uncertain_fraction_threshold", 0.5)
            try:
                margin_thr = float(margin_raw) if margin_raw is not None else 0.0
            except Exception:
                margin_thr = 0.0
            try:
                entropy_thr = float(entropy_raw) if entropy_raw is not None else float("inf")
            except Exception:
                entropy_thr = float("inf")
            try:
                frac_thr = float(frac_raw) if frac_raw is not None else 0.5
            except Exception:
                frac_thr = 0.5

            uncertain_mask = (margin < margin_thr) | (entropy > entropy_thr)
            frac_uncertain = float(uncertain_mask.float().mean().item()) if uncertain_mask.numel() > 0 else 0.0

            if frac_uncertain < frac_thr:
                return top_k

            increase_to = int(cfg.get("increase_to", top_k))
            max_top_k = int(cfg.get("max_top_k", num_experts))
            max_top_k = max(1, min(max_top_k, num_experts))

            new_top_k = max(top_k, increase_to)
            new_top_k = min(new_top_k, max_top_k)

            if new_top_k != top_k and bool(cfg.get("log", False)):
                logger.info(
                    "Uncertainty-adaptive top-k: %d -> %d (is_ood=%s, frac_uncertain=%.3f, margin_thr=%.3f, entropy_thr=%.3f, frac_thr=%.3f)",
                    top_k,
                    new_top_k,
                    is_ood,
                    frac_uncertain,
                    margin_thr,
                    entropy_thr,
                    frac_thr,
                )

            return new_top_k

        if training and self.use_sparse_training:
            severity = float(getattr(self, "_last_ood_severity", 0.0))
            tier2 = float(self.config['moe']['gating']['ood_tier2_threshold'])
            is_ood_flag = bool(getattr(self, "_last_is_ood", False))
            if is_ood_flag and severity >= tier2:
                top_k_train = max(2, int(self.top_k_training))
            else:
                top_k_train = max(1, int(self.top_k_training))
            top_k_train = _maybe_increase_topk_for_uncertainty(
                top_k_train,
                is_ood=is_ood_flag,
                num_experts=int(gating_weights.shape[1]),
                severity=severity,
                training_mode=True,
            )
            expert_outputs, selected_indices = self._get_sparse_expert_outputs(
                images,
                gating_weights,
                top_k_train,
                task_id=task_id,
                class_names=class_names,
                use_template=bool(use_template),
            )
        elif not training and self.use_sparse_inference:
            severity = float(getattr(self, "_last_ood_severity", 0.0))
            tier2 = float(self.config['moe']['gating']['ood_tier2_threshold'])
            tier3 = float(self.config['moe']['gating']['ood_tier3_threshold'])
            is_ood_flag = bool(getattr(self, "_last_is_ood", False))
            if is_ood_flag and severity >= tier2:
                top_k_eval = max(2, int(self.top_k_inference_ood))
            else:
                top_k_eval = max(1, int(self.top_k_inference_id))
            top_k_eval = _maybe_increase_topk_for_uncertainty(
                top_k_eval,
                is_ood=is_ood_flag,
                num_experts=int(gating_weights.shape[1]),
                severity=severity,
                training_mode=False,
            )
            expert_outputs, selected_indices = self._get_sparse_expert_outputs(
                images,
                gating_weights,
                top_k_eval,
                task_id=task_id,
                class_names=class_names,
                use_template=bool(use_template),
            )
        else:
            expert_outputs, selected_indices = self._get_dense_expert_outputs(
                images,
                gating_weights,
                task_id=task_id,
                class_names=class_names,
                use_template=bool(use_template),
            )

        return expert_outputs, selected_indices

    def _combine_expert_outputs_prob_ensemble(
        self,
        expert_outputs: Dict[str, Dict[str, torch.Tensor]],
        gating_weights: torch.Tensor,
        expert_ids: List[str],
    ) -> Dict[str, torch.Tensor]:
        combined = {}

        all_expert_ids = list(self.expert_manager.experts.keys())
        expert_to_col = {eid: i for i, eid in enumerate(all_expert_ids)}

        valid_outputs = []
        valid_cols = []
        valid_expert_ids = []

        for expert_id in expert_ids:
            if expert_id in expert_outputs and "probs" in expert_outputs[expert_id]:
                _val = expert_outputs[expert_id]["probs"]
                if _val is not None:
                    valid_outputs.append(_val)
                    valid_cols.append(expert_to_col[expert_id])
                    valid_expert_ids.append(expert_id)

        if valid_outputs:
            batch_size = valid_outputs[0].shape[0]

            valid_gating_weights = None
            if hasattr(self, '_last_sparse_weights') and self._last_sparse_weights is not None:
                try:
                    valid_gating_weights = torch.zeros(self._last_sparse_weights.shape[0], len(valid_cols), device=self._last_sparse_weights.device)
                    for i, col_idx in enumerate(valid_cols):
                        valid_gating_weights[:, i] = self._last_sparse_weights[:, col_idx]
                except Exception:
                    valid_gating_weights = None
            if valid_gating_weights is None:
                if isinstance(gating_weights, torch.Tensor) and gating_weights.ndimension() >= 2 and len(valid_cols) > 0:
                    valid_gating_weights = gating_weights[:, valid_cols]
                else:
                    num_valid = max(1, len(valid_cols))
                    valid_gating_weights = torch.full((batch_size, num_valid), 1.0 / num_valid, device=valid_outputs[0].device)

            if valid_gating_weights.shape[0] != batch_size:
                min_batch = min(valid_gating_weights.shape[0], batch_size)
                valid_gating_weights = valid_gating_weights[:min_batch]
                valid_outputs = [out[:min_batch] for out in valid_outputs]

            row_sums = valid_gating_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            valid_gating_weights = valid_gating_weights / row_sums

            expert_probs = torch.stack(valid_outputs, dim=1)
            weighted_probs = expert_probs * valid_gating_weights.unsqueeze(-1)
            combined_probs = weighted_probs.sum(dim=1)

            combined["probs"] = combined_probs

            if self.config['moe']['gating'].get('diagnostics', False):
                try:
                    diag_cfg = self.config.get("moe", {}).get("gating", {}).get("diagnostics_config", {}) or {}
                    log_in_train = bool(diag_cfg.get("log_in_train", False)) if isinstance(diag_cfg, dict) else False
                    in_train_ctx = bool(getattr(self.dense_sparse_manager, "_in_training_mode", False)) or bool(
                        getattr(self.dense_sparse_manager, "_in_forward_training", False)
                    )
                    if in_train_ctx and not log_in_train:
                        return combined
                except Exception:
                    pass
                print(f"\n=== Probability Ensemble Diagnostics ===")
                print(f"Valid experts: {valid_expert_ids}")
                print(f"Gating weights shape: {valid_gating_weights.shape}")
                if valid_gating_weights.shape[0] > 0:
                    print(f"Sample 0 weights: {valid_gating_weights[0].tolist()}")
                    print(f"Weights sum per sample: {valid_gating_weights.sum(dim=1)[:5].tolist()}")
                    print(f"Mean weights per expert: {valid_gating_weights.mean(dim=0).tolist()}")

        return combined

    def _combine_expert_outputs_logit_ensemble(
        self,
        expert_outputs: Dict[str, Dict[str, torch.Tensor]],
        gating_weights: torch.Tensor,
        expert_ids: List[str],
        normalize_logits: bool = True,
    ) -> Dict[str, torch.Tensor]:
        combined = {}

        all_expert_ids = list(self.expert_manager.experts.keys())
        expert_to_col = {eid: i for i, eid in enumerate(all_expert_ids)}

        valid_outputs = []
        valid_cols = []
        valid_expert_ids = []

        for expert_id in expert_ids:
            if expert_id in expert_outputs and "logits_per_image" in expert_outputs[expert_id]:
                _val = expert_outputs[expert_id]["logits_per_image"]
                if _val is not None:
                    valid_outputs.append(_val)
                    valid_cols.append(expert_to_col[expert_id])
                    valid_expert_ids.append(expert_id)

        if valid_outputs:
            batch_size = valid_outputs[0].shape[0]

            valid_gating_weights = None
            if hasattr(self, '_last_sparse_weights') and self._last_sparse_weights is not None:
                try:
                    valid_gating_weights = torch.zeros(self._last_sparse_weights.shape[0], len(valid_cols), device=self._last_sparse_weights.device)
                    for i, col_idx in enumerate(valid_cols):
                        valid_gating_weights[:, i] = self._last_sparse_weights[:, col_idx]
                except Exception:
                    valid_gating_weights = None
            if valid_gating_weights is None:
                if isinstance(gating_weights, torch.Tensor) and gating_weights.ndimension() >= 2 and len(valid_cols) > 0:
                    valid_gating_weights = gating_weights[:, valid_cols]
                else:
                    num_valid = max(1, len(valid_cols))
                    valid_gating_weights = torch.full((batch_size, num_valid), 1.0 / num_valid, device=valid_outputs[0].device)

            if valid_gating_weights.shape[0] != batch_size:
                min_batch = min(valid_gating_weights.shape[0], batch_size)
                valid_gating_weights = valid_gating_weights[:min_batch]
                valid_outputs = [out[:min_batch] for out in valid_outputs]

            row_sums = valid_gating_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            valid_gating_weights = valid_gating_weights / row_sums

            if normalize_logits:
                normalized_outputs = []
                for i, logits in enumerate(valid_outputs):
                    x = logits
                    expert_key = valid_expert_ids[i]
                    expert_scale = None
                    if expert_key in expert_outputs:
                        expert_scale = expert_outputs[expert_key].get("logit_scale", None)
                    if expert_scale is not None:
                        x = x / expert_scale
                    x = x - x.mean(dim=-1, keepdim=True)
                    std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
                    x = x / std
                    normalized_outputs.append(x)
                expert_logits = torch.stack(normalized_outputs, dim=1)
            else:
                expert_logits = torch.stack(valid_outputs, dim=1)

            weighted_logits = expert_logits * valid_gating_weights.unsqueeze(-1)
            combined_logits = weighted_logits.sum(dim=1)

            combined["logits_per_image"] = combined_logits
            combined["probs"] = F.softmax(combined_logits, dim=-1)

        return combined

    def _get_sparse_expert_outputs(
        self,
        images: torch.Tensor,
        gating_weights: torch.Tensor,
        top_k: int,
        task_id: Optional[int] = None,
        class_names: Optional[List[str]] = None,
        *,
        use_template: bool = True,
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[int]]:

        batch_size = gating_weights.shape[0]
        num_experts = gating_weights.shape[1]

        effective_top_k = int(min(int(top_k), int(num_experts)))
        topk_weights, topk_indices = torch.topk(gating_weights, k=effective_top_k, dim=1)
        selected_mask = torch.zeros_like(gating_weights, dtype=torch.bool)
        selected_mask.scatter_(1, topk_indices, True)

        sparse_weights = gating_weights * selected_mask
        unique_indices = selected_mask.any(dim=0).nonzero(as_tuple=True)[0].tolist()

        all_expert_ids = list(self.expert_manager.experts.keys())
        selected_expert_ids = [all_expert_ids[i] for i in unique_indices if i < len(all_expert_ids)]

        self._last_sparse_weights = sparse_weights
        self._last_selected_mask = selected_mask

        try:
            gating_cfg = self.config.get("moe", {}).get("gating", {}) if isinstance(self.config, dict) else {}
            diag_cfg = gating_cfg.get("diagnostics_config", {}) if isinstance(gating_cfg, dict) else {}
            if isinstance(diag_cfg, dict) and bool(diag_cfg.get("save_to_file", False)):
                is_ood_flag = bool(getattr(self, "_last_is_ood", False))
                severity = float(getattr(self, "_last_ood_severity", 0.0))
                flat = topk_indices.reshape(-1)
                counts = torch.bincount(flat, minlength=num_experts).float()
                denom = max(1.0, float(batch_size * max(1, effective_top_k)))
                frac = counts / denom
                topm = int(diag_cfg.get("root_cause_top_k", 5))
                topm = max(1, min(topm, num_experts))
                vals, idxs = torch.topk(frac, k=topm)
                self.dense_sparse_manager._maybe_log_routing_record(
                    {
                        "event": "sparse_topk_selection",
                        "batch_size": int(batch_size),
                        "num_experts": int(num_experts),
                        "top_k": int(effective_top_k),
                        "effective_top_k": int(effective_top_k),
                        "requested_top_k": int(top_k),
                        "task_id_for_gating": int(task_id) if task_id is not None else None,
                        "selected_expert_ids": [str(x) for x in selected_expert_ids],
                        "is_ood": bool(is_ood_flag),
                        "ood_severity": float(severity),
                        "topk_inclusion_top": [
                            {
                                "col": int(col),
                                "expert_id": str(all_expert_ids[int(col)])
                                if int(col) < len(all_expert_ids)
                                else f"<col_{col}>",
                                "frac_in_topk": float(v),
                                "mean_weight": float(gating_weights[:, int(col)].mean().item()),
                            }
                            for v, col in zip(vals.tolist(), idxs.tolist())
                        ],
                    }
                )
        except Exception as e:
            try:
                self.dense_sparse_manager._log_routing_diagnostics_error_once("sparse_topk_selection", e)
            except Exception:
                pass

        try:
            gating_cfg = self.config.get("moe", {}).get("gating", {}) if isinstance(self.config, dict) else {}
            diag_enabled = bool(gating_cfg.get("diagnostics", False))
            diag_cfg = gating_cfg.get("diagnostics_config", {}) if isinstance(gating_cfg, dict) else {}
            n = int(diag_cfg.get("force_log_first_n_calls", 0)) if isinstance(diag_cfg, dict) else 0
            log_in_train = bool(diag_cfg.get("log_in_train", False)) if isinstance(diag_cfg, dict) else False
            in_train_ctx = bool(getattr(self.dense_sparse_manager, "_in_training_mode", False)) or bool(
                getattr(self.dense_sparse_manager, "_in_forward_training", False)
            )
            allow_prints = (not in_train_ctx) or log_in_train
            if diag_enabled and n > 0 and allow_prints:
                calls = int(getattr(self, "_routing_diagnostics_calls", 0))
                if calls < n:
                    setattr(self, "_routing_diagnostics_calls", calls + 1)
                    is_ood_flag = bool(getattr(self, "_last_is_ood", False))
                    severity = float(getattr(self, "_last_ood_severity", 0.0))
                    print("\n=== Routing Selection Diagnostics (sparse top-k) ===")
                    print(
                        f"mode=sparse top_k={effective_top_k} (requested={top_k}) "
                        f"batch_size={batch_size} num_experts={num_experts} "
                        f"is_ood={is_ood_flag} severity={severity:.3f} task_id={task_id}"
                    )
                    print(f"selected expert ids (unique): {selected_expert_ids}")
                    flat = topk_indices.reshape(-1)
                    counts = torch.bincount(flat, minlength=num_experts).float()
                    frac = counts / max(1.0, float(batch_size * max(1, effective_top_k)))
                    topm = min(5, num_experts)
                    vals, idxs = torch.topk(frac, k=topm)
                    print("top-k inclusion frequency (top):")
                    for v, col in zip(vals.tolist(), idxs.tolist()):
                        eid = all_expert_ids[int(col)] if int(col) < len(all_expert_ids) else f"<col_{col}>"
                        mean_w = float(gating_weights[:, int(col)].mean().item())
                        print(f"  col={int(col)} expert={eid} frac_in_topk={float(v):.3f} mean_weight={mean_w:.3f}")
        except Exception:
            pass

        expert_outputs = self.expert_manager.get_expert_outputs(
            images,
            selected_expert_ids,
            task_id=task_id,
            override_class_names=class_names if class_names is not None else None,
            use_template=bool(use_template),
        )
        return expert_outputs, unique_indices

    def _get_dense_expert_outputs(
        self,
        images: torch.Tensor,
        gating_weights: torch.Tensor,
        task_id: Optional[int] = None,
        class_names: Optional[List[str]] = None,
        *,
        use_template: bool = True,
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[int]]:

        batch_size = gating_weights.shape[0]
        num_experts = gating_weights.shape[1]
        all_expert_ids = list(self.expert_manager.experts.keys())

        confidence_threshold = self.dense_sparse_manager.gating_confidence_threshold

        max_weights_per_expert = gating_weights.max(dim=0)[0]
        valid_indices = []
        valid_experts = []

        for i, (expert_id, max_weight) in enumerate(zip(all_expert_ids, max_weights_per_expert)):
            if max_weight.item() >= confidence_threshold:
                valid_experts.append(expert_id)
                valid_indices.append(i)

        if len(valid_experts) == 0:
            avg_weights = gating_weights.mean(dim=0)
            _, top_indices = torch.topk(avg_weights, k=min(1, num_experts))
            valid_indices = top_indices.tolist()
            valid_experts = [all_expert_ids[i] for i in valid_indices if i < len(all_expert_ids)]
            logger.warning(f"No experts pass confidence threshold {confidence_threshold}, using top expert(s)")

        max_active_experts = self.dense_sparse_manager.max_active_experts
        if max_active_experts and len(valid_experts) > max_active_experts:
            avg_weights = gating_weights.mean(dim=0)
            valid_avg_weights = [avg_weights[i].item() for i in valid_indices]
            sorted_pairs = sorted(zip(valid_avg_weights, valid_experts, valid_indices), reverse=True)
            valid_experts = [pair[1] for pair in sorted_pairs[:max_active_experts]]
            valid_indices = [pair[2] for pair in sorted_pairs[:max_active_experts]]

        expert_outputs = self.expert_manager.get_expert_outputs(
            images,
            valid_experts,
            task_id=task_id,
            override_class_names=class_names if class_names is not None else None,
            use_template=bool(use_template),
        )

        return expert_outputs, valid_indices

    def zero_shot_classify(
        self,
        images: torch.Tensor,
        task_id: int,
        texts: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if texts is not None and class_names is not None:
            raise ValueError("Cannot specify both 'texts' and 'class_names'. Use 'texts' for general usage.")

        if texts is None and class_names is None:
            raise ValueError("Must specify either 'texts' or 'class_names'")

        text_inputs = texts if texts is not None else class_names

        moe_outputs = self.forward(
            images,
            task_id=task_id,
            class_names=text_inputs,
            training=False,
        )

        return {
            'image_embeds': moe_outputs.get('image_embeds', None),
            'text_embeds': moe_outputs.get('text_embeds', None),
            'probs': moe_outputs.get('probs', None),
            'logits': moe_outputs.get('logits', None),
            'logit_scale': moe_outputs.get('logit_scale', None),
            'logit_scale_cross_modal': moe_outputs.get('logit_scale_cross_modal', None),
        }

    def compute_regularization_losses(
        self,
        gating_weights: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        total_reg_loss = torch.tensor(0.0, device=gating_weights.device, dtype=gating_weights.dtype)

        if self.load_balancing_weight > 0:
            expert_usage = gating_weights.mean(dim=0)
            target_usage = torch.ones_like(expert_usage) / expert_usage.size(0)
            load_balancing_loss = F.mse_loss(expert_usage, target_usage)
            losses["load_balancing_loss"] = self.load_balancing_weight * load_balancing_loss
            total_reg_loss += losses["load_balancing_loss"]

        if self.entropy_regularization_weight > 0:
            entropy = -(gating_weights * torch.log(gating_weights + 1e-8)).sum(dim=-1)
            entropy_loss = -entropy.mean()
            losses["entropy_loss"] = self.entropy_regularization_weight * entropy_loss
            total_reg_loss += losses["entropy_loss"]

        losses["total_regularization_loss"] = total_reg_loss
        return losses

    def add_expert(
        self,
        expert_id: str,
        task_id: int,
        num_classes: int,
        class_names: List[str],
        dataset_name: str = None,
        warm_start_from: Optional[str] = None,
    ) -> StudentModel:

        expert = self.expert_manager.add_expert(
            expert_id, task_id, num_classes, class_names, warm_start_from=warm_start_from
        )

        if self.task_handler is not None:
            self.task_handler.register_task(task_id, dataset_name, class_names)
        self.gating_network = self.gating_network.to(self.device)

        return expert

    def add_expert_autoencoder(self, expert_id: Union[str, int], autoencoder: 'AutoencoderGatingNetwork'):
        if self.expert_autoencoders is not None:
            expert_id_int = self._expert_id_to_int(expert_id)
            self.expert_autoencoders[expert_id_int] = autoencoder
            logger.info(f"Added autoencoder for expert {expert_id} (id: {expert_id_int})")

    def _flatten_autoencoder_recursive(
        self,
        ae: Union['AutoencoderGatingNetwork', 'GroupedAutoencoder'],
        base_weight: float = 1.0
    ) -> tuple[List['AutoencoderGatingNetwork'], List[float]]:

        if isinstance(ae, GroupedAutoencoder):
            flattened_aes = []
            flattened_weights = []

            for i, member_ae in enumerate(ae.autoencoders):
                member_weight = ae.weights[i].item() * base_weight

                sub_aes, sub_weights = self._flatten_autoencoder_recursive(member_ae, member_weight)
                flattened_aes.extend(sub_aes)
                flattened_weights.extend(sub_weights)

            return flattened_aes, flattened_weights
        else:
            return [ae], [base_weight]

    def merge_expert_autoencoders(
        self,
        source_expert_id: Union[str, int],
        target_expert_id: Union[str, int],
    ) -> None:
        if self.expert_autoencoders is None:
            return

        source_id_int = int(str(source_expert_id).replace('expert_', ''))
        target_id_int = int(str(target_expert_id).replace('expert_', ''))

        source_ae = self.expert_autoencoders.get(source_id_int)
        target_ae = self.expert_autoencoders.get(target_id_int)

        if source_ae is None or target_ae is None:
            logger.warning(f"Cannot merge autoencoders: source={source_ae is not None}, target={target_ae is not None}")
            return

        src_avg_w = 0.0
        tgt_avg_w = 0.0
        src_usage_freq = 0.0
        tgt_usage_freq = 0.0
        gating_overlap = None

        if hasattr(self, "dense_sparse_manager") and self.dense_sparse_manager is not None:
            dsm = self.dense_sparse_manager
            src_stats = dsm.get_expert_usage_stats(source_id_int)
            tgt_stats = dsm.get_expert_usage_stats(target_id_int)

            src_avg_w_raw = src_stats.get("avg_weight", 0.0)
            tgt_avg_w_raw = tgt_stats.get("avg_weight", 0.0)
            src_usage_freq_raw = src_stats.get("usage_frequency", 0.0)
            tgt_usage_freq_raw = tgt_stats.get("usage_frequency", 0.0)
            try:
                src_avg_w = float(src_avg_w_raw) if src_avg_w_raw is not None else 0.0
            except Exception:
                src_avg_w = 0.0
            try:
                tgt_avg_w = float(tgt_avg_w_raw) if tgt_avg_w_raw is not None else 0.0
            except Exception:
                tgt_avg_w = 0.0
            try:
                src_usage_freq = float(src_usage_freq_raw) if src_usage_freq_raw is not None else 0.0
            except Exception:
                src_usage_freq = 0.0
            try:
                tgt_usage_freq = float(tgt_usage_freq_raw) if tgt_usage_freq_raw is not None else 0.0
            except Exception:
                tgt_usage_freq = 0.0

            gating_overlap = dsm.compute_expert_overlap(source_id_int, target_id_int)

            logger.info(
                f"AE merge diagnostics: {source_expert_id} -> {target_expert_id}, "
                f"gating_overlap={gating_overlap:.3f}, "
                f"src_avg_w={src_avg_w:.4f}, src_usage_freq={src_usage_freq:.4f}, "
                f"tgt_avg_w={tgt_avg_w:.4f}, tgt_usage_freq={tgt_usage_freq:.4f}"
            )

            if gating_overlap is not None and gating_overlap < 0.1 and src_avg_w > 0.05 and tgt_avg_w > 0.05:
                logger.warning(
                    "Merging two heavily used but weakly overlapping experts; "
                    "this merge may induce forgetting or reduce specialization."
                )

        src_merge_count = float(self.expert_manager.get_merge_count(source_expert_id))
        tgt_merge_count = float(self.expert_manager.get_merge_count(target_expert_id))

        raw_source_importance = (1.0 + src_merge_count) * (1.0 + src_avg_w)
        raw_target_importance = (1.0 + tgt_merge_count) * (1.0 + tgt_avg_w)

        min_importance_ratio = 0.3
        source_importance = max(raw_source_importance, raw_target_importance * min_importance_ratio)
        target_importance = raw_target_importance

        max_importance_ratio = 3.0
        if target_importance > source_importance * max_importance_ratio:
            old_target_importance = target_importance
            target_importance = source_importance * max_importance_ratio
            logger.info(
                f"⚖️  Capped target importance to prevent source dilution: "
                f"{old_target_importance:.4f} -> {target_importance:.4f} (ratio capped at {max_importance_ratio:.1f}x)"
            )

        logger.info(
            f"AE merge importance: src={source_expert_id} "
            f"(merge_count={src_merge_count:.0f}, avg_w={src_avg_w:.4f}, raw={raw_source_importance:.4f}, final={source_importance:.4f}), "
            f"tgt={target_expert_id} "
            f"(merge_count={tgt_merge_count:.0f}, avg_w={tgt_avg_w:.4f}, raw={raw_target_importance:.4f}, final={target_importance:.4f})"
        )

        target_aes, target_weights = self._flatten_autoencoder_recursive(target_ae, float(target_importance))
        source_aes, source_weights = self._flatten_autoencoder_recursive(source_ae, float(source_importance))

        all_aes = target_aes + source_aes
        all_weights = target_weights + source_weights

        logger.debug(
            f"Flattened merge: target={len(target_aes)} members (importance={target_importance:.4f}), "
            f"source={len(source_aes)} members (importance={source_importance:.4f}), "
            f"total={len(all_aes)} base autoencoders"
        )

        uninitialized_count = 0
        for i, ae in enumerate(all_aes):
            if hasattr(ae, 'error_mean') and hasattr(ae, 'error_std'):
                is_uninitialized = (
                    torch.abs(ae.error_mean) < 1e-9 and
                    torch.abs(ae.error_std - 1.0) < 1e-9
                )
                if is_uninitialized:
                    uninitialized_count += 1
                    logger.warning(
                        f"   ⚠️  Member autoencoder {i} has uninitialized statistics "
                        f"(mean={ae.error_mean.item():.6f}, std={ae.error_std.item():.6f})"
                    )

        if uninitialized_count > 0:
            logger.warning(
                f"   🔴 {uninitialized_count}/{len(all_aes)} member autoencoders have uninitialized statistics!\n"
                f"   This may cause negative reconstruction errors. Consider retraining affected autoencoders."
            )

        aggregation_method = self.config['moe']['gating']['grouped_ae_aggregation']

        merged_ae = GroupedAutoencoder(all_aes, weights=all_weights, aggregation=aggregation_method)
        merged_ae = merged_ae.to(self.device)

        if hasattr(self, 'dense_sparse_manager') and self.dense_sparse_manager is not None:
            merged_ae.recalibrate_members(base_temperature=self.dense_sparse_manager.gating_temperature)
        else:
            merged_ae.recalibrate_members()

        logger.info(f"   📊 GroupedAutoencoder aggregation method: '{aggregation_method}'")

        self.expert_autoencoders[target_id_int] = merged_ae

        if source_id_int in self.expert_autoencoders:
            del self.expert_autoencoders[source_id_int]

        logger.info(
            f"🔀 Merged autoencoders: {source_expert_id} -> {target_expert_id} "
            f"({len(all_aes)} total autoencoders, weights: {all_weights})"
        )

    def get_expert_autoencoders(self) -> Optional[Dict[int, 'AutoencoderGatingNetwork']]:
        return self.expert_autoencoders


class EfficientNetFeatureExtractor(nn.Module):
    def __init__(self, device: Optional[torch.device] = None, output_dim: int = 1024, pretrained: bool = False):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dim = output_dim

        import torchvision.models as models
        from torchvision.models import EfficientNet_B0_Weights

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        eff = models.efficientnet_b0(weights=weights)
        self.features = eff.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        eff_feat_dim = 1280
        self.proj = nn.Linear(eff_feat_dim, output_dim) if eff_feat_dim != output_dim else nn.Identity()
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        if len(x.shape) != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected 4D input (batch, 3, height, width), got shape: {x.shape}")

        with torch.no_grad():
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)

        x = self.proj(x)
        return x

class AutoencoderGatingNetwork(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        input_dim: int = 768,
        latent_dim: int = 128,
        teacher_model: Optional[Any] = None,
        use_prototype_energy: bool = False,
        prototype_energy_beta: float = 1.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.use_prototype_energy = use_prototype_energy

        self.register_buffer('error_mean', torch.tensor(0.0))
        self.register_buffer('error_std', torch.tensor(1.0))

        self.register_buffer('background_error_mean', torch.tensor(0.0))
        self.register_buffer('background_error_std', torch.tensor(1.0))

        self.register_buffer('feature_mean', torch.zeros(input_dim))
        self.register_buffer('feature_cov_diag', torch.ones(input_dim))
        self.prototype_energy_beta = prototype_energy_beta

        if input_dim < 64:
            raise ValueError(
                f"❌ input_dim={input_dim} is unreasonably small. "
                f"This might indicate a configuration error (e.g., using image spatial size 224 instead of feature dimension). "
                f"Expected input_dim >= 64 (typically 512-1024 for vision models)."
            )

        if teacher_model is None:
            raise ValueError("teacher_model is required for AutoencoderGatingNetwork")

        self.teacher_model = teacher_model

        logger.info(
            f"🏗️  AutoencoderGatingNetwork initialized: "
            f"input_dim={input_dim}, latent_dim={latent_dim}, "
            f"using teacher model for feature extraction"
        )

        self.latent_head = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, self.latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, self.input_dim)
        )
        self.to(self.device)

    def encode_images(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            teacher_output = self.teacher_model.encode_image(images, return_features=True)
            z_img = teacher_output['features']
        h = self.latent_head(z_img)
        return h, z_img

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return self.latent_head(z)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.decoder(h)

    def _prepare_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() == 3:
            if inputs.size(0) == 3 or inputs.size(-1) == 3:
                inputs = inputs.unsqueeze(0)

        if inputs.dim() == 4 and inputs.shape[1] != 3 and inputs.shape[-1] == 3:
            inputs = inputs.permute(0, 3, 1, 2).contiguous()

        if inputs.dim() == 4:
            with torch.no_grad():
                teacher_output = self.teacher_model.encode_image(inputs, return_features=True)
                z = teacher_output['features']
            return z

        if inputs.dim() == 1:
            if inputs.numel() == self.input_dim:
                return inputs.unsqueeze(0)
            raise RuntimeError(
                f"AutoencoderGatingNetwork: got 1D tensor of length {inputs.numel()}, "
                f"expected {self.input_dim}."
            )

        if inputs.dim() == 2:
            if inputs.size(-1) == self.input_dim:
                return inputs
            raise RuntimeError(
                f"AutoencoderGatingNetwork: got 2D tensor with feature dim {inputs.size(-1)}, "
                f"expected {self.input_dim}."
            )

        raise RuntimeError(
            f"AutoencoderGatingNetwork: unsupported input shape {tuple(inputs.shape)}."
        )

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.encode_images(images)
        z_hat = self.decode(h)
        return z_hat, h

    def reconstruction_error(self, inputs: torch.Tensor) -> torch.Tensor:
        z = self._prepare_inputs(inputs)
        h = self.encode(z)
        z_hat = self.decode(h)
        error = F.mse_loss(z_hat, z, reduction='none').mean(dim=1) + 1e-12

        if torch.isnan(error).any() or torch.isinf(error).any():
            nan_count = torch.isnan(error).sum().item()
            inf_count = torch.isinf(error).sum().item()
            logger.warning(
                f"AutoencoderGatingNetwork.reconstruction_error produced NaN={nan_count} or Inf={inf_count} values. "
                f"z_hat range=[{z_hat.min().item():.6e}, {z_hat.max().item():.6e}], "
                f"z range=[{z.min().item():.6e}, {z.max().item():.6e}]"
            )
            error = torch.nan_to_num(error, nan=1.0, posinf=1.0, neginf=1.0)

        if (error < 0).any():
            neg_count = (error < 0).sum().item()
            logger.warning(
                f"AutoencoderGatingNetwork.reconstruction_error produced {neg_count} negative values (should be impossible for MSE). "
                f"This indicates a serious numerical issue."
            )
            error = torch.clamp(error, min=1e-12)

        return error

    @torch.no_grad()
    def mahalanobis_distance(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self._prepare_inputs(inputs)

        centered = features - self.feature_mean.unsqueeze(0)

        inv_cov_diag = 1.0 / self.feature_cov_diag.clamp(min=1e-6)
        mahalanobis_sq = (centered ** 2 * inv_cov_diag.unsqueeze(0)).sum(dim=1)

        return mahalanobis_sq

    def prototype_energy(self, inputs: torch.Tensor) -> torch.Tensor:

        rec_error = self.reconstruction_error(inputs)
        mahal_dist_sq = self.mahalanobis_distance(inputs)

        energy = rec_error + self.prototype_energy_beta * mahal_dist_sq

        return energy

    def train_autoencoder(
        self,
        train_loader: DataLoader,
        reference_loader: Optional[DataLoader] = None,
        num_iterations: int = 1000,
        learning_rate: float = 1e-2,
        use_mixed_precision: bool = False,
    ) -> Dict[str, Any]:
        for param in self.parameters():
            param.requires_grad = True
        self.train()

        try:
            lr = float(learning_rate)
        except Exception:
            lr = 1e-4
        if lr <= 0:
            lr = 1e-4

        optimizer = optim.AdamW(self.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=num_iterations, gamma=0.1)

        if use_mixed_precision:
            scaler = torch.amp.GradScaler(enabled=True, device='cuda')
            dtype = torch.bfloat16
        else:
            scaler = torch.amp.GradScaler(enabled=False, device='cuda')
            dtype = torch.float32

        train_iter = iter(train_loader)
        best_loss = float('inf')
        losses = []

        for iteration in range(1, num_iterations + 1):
            try:
                images = next(train_iter)[0]
            except StopIteration:
                train_iter = iter(train_loader)
                images = next(train_iter)[0]

            images = images.to(self.device)

            with torch.amp.autocast(enabled=use_mixed_precision, dtype=dtype, device_type='cuda'):
                per_sample_errors = self.reconstruction_error(images)
                total_loss = per_sample_errors.mean()

            optimizer.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            losses.append(total_loss.item())
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()

            if iteration % 100 == 0:
                logger.info(
                    f"🔧 Autoencoder iter {iteration}: total={total_loss.item():.4f}")

        self._compute_error_statistics(train_loader)

        if reference_loader is not None:
            self._compute_background_statistics(reference_loader)
            logger.info("✅ Both foreground and background statistics computed")
        else:
            logger.info("ℹ️  No reference data - background stats remain default (LLR fallback mode)")

        return {"best_loss": best_loss, "final_loss": losses[-1] if losses else best_loss}

    @torch.no_grad()
    def _compute_error_statistics(self, train_loader: DataLoader) -> None:
        self.eval()
        all_errors = []

        for batch in train_loader:
            data = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = data.to(self.device)

            try:
                errors = self.reconstruction_error(inputs)
                all_errors.append(errors)
            except Exception as e:
                logger.warning(f"Skipping batch in error stats due to shape issue ({tuple(inputs.shape)}): {e}")
                continue

        if all_errors:
            all_errors = torch.cat(all_errors, dim=0)
            log_errors = torch.log(torch.clamp(all_errors, min=1e-12))
            try:
                med = log_errors.median()
                mad = (log_errors - med).abs().median()
                sigma = (mad * 1.4826).clamp(min=1e-6)
                self.error_mean = med
                self.error_std = sigma
                logger.info(
                    "📊 Foreground error stats (robust) - mean: %.4f, std: %.4f",
                    float(self.error_mean.item()),
                    float(self.error_std.item()),
                )
            except Exception:
                self.error_mean = log_errors.mean()
                self.error_std = log_errors.std().clamp(min=1e-6)
                logger.info(
                    "📊 Foreground error stats (mean/std fallback) - mean: %.4f, std: %.4f",
                    float(self.error_mean.item()),
                    float(self.error_std.item()),
                )
        else:
            logger.warning(
                f"⚠️  FOREGROUND ERROR STATISTICS COMPUTATION FAILED!\n"
                f"   No valid reconstruction errors collected from training data.\n"
                f"   Possible causes:\n"
                f"   - All batches failed due to shape mismatches\n"
                f"   - Training loader is empty\n"
                f"   - Autoencoder forward pass is broken\n"
                f"   Using safe defaults: mean=-10.0, std=5.0\n"
                f"   ⚠️  This may affect gating quality. Please check autoencoder training."
            )
            self.error_mean = torch.tensor(-10.0, device=self.device)
            self.error_std = torch.tensor(5.0, device=self.device)

    @torch.no_grad()
    def _compute_background_statistics(self, reference_loader: DataLoader, max_batches: int = 100) -> None:
        self.eval()
        all_errors = []
        all_features = []
        batch_count = 0
        method = str(self.config['moe']['gating']['background_stats']['method']).lower()
        clip_top = float(self.config['moe']['gating']['background_stats']['clip_top_percent'])

        for batch in reference_loader:
            if batch_count >= max_batches:
                break

            data = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = data.to(self.device)
            try:
                z = self._prepare_inputs(inputs)
                all_features.append(z)

                errors = self.reconstruction_error(z)
                all_errors.append(errors)
                batch_count += 1
            except Exception as e:
                logger.warning(f"Skipping batch in background stats due to shape issue ({tuple(inputs.shape)}): {e}")
                continue

        if all_errors:
            all_errors = torch.cat(all_errors, dim=0)
            log_errors = torch.log(torch.clamp(all_errors, min=1e-12))

            if method == "robust":
                med = log_errors.median()
                mad = (log_errors - med).abs().median()
                self.background_error_mean = med
                self.background_error_std = (mad * 1.4826).clamp(min=1e-6)
            elif method == "clip":
                try:
                    cutoff = torch.quantile(log_errors, q=max(0.0, min(1.0, 1.0 - clip_top)))
                except Exception:
                    cutoff = log_errors.max()
                x_clip = log_errors[log_errors <= cutoff]
                if x_clip.numel() < max(10, int(0.5 * log_errors.numel())):
                    x_clip = log_errors
                self.background_error_mean = x_clip.mean()
                self.background_error_std = x_clip.std().clamp(min=1e-6)
            else:
                self.background_error_mean = log_errors.mean()
                self.background_error_std = log_errors.std().clamp(min=1e-6)

            logger.info(
                f"📊 Background error stats - "
                f"mean: {self.background_error_mean.item():.4f}, "
                f"std: {self.background_error_std.item():.4f} "
                f"(Δ from foreground: {(self.background_error_mean - self.error_mean).item():.4f}), "
                f"batches_used: {batch_count}"
            )
        else:
            logger.warning("⚠️  No reference data for background statistics")

        if all_features:
            all_features = torch.cat(all_features, dim=0)
            self.feature_mean = all_features.mean(dim=0)

            centered_features = all_features - self.feature_mean.unsqueeze(0)
            self.feature_cov_diag = (centered_features ** 2).mean(dim=0).clamp(min=1e-6)

            logger.info(
                f"📊 Background feature Gaussian - mean norm: {self.feature_mean.norm().item():.4f}, "
                f"cov_diag mean: {self.feature_cov_diag.mean().item():.4f}, samples: {all_features.size(0)}"
            )


class GroupedAutoencoder(nn.Module):
    def __init__(self, autoencoders: List[AutoencoderGatingNetwork], weights: Optional[List[float]] = None, aggregation: str = 'max'):
        super().__init__()
        self.autoencoders = nn.ModuleList(autoencoders)
        init_weights = torch.ones(len(autoencoders), dtype=torch.float32) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        if init_weights.numel() != len(autoencoders):
            raise ValueError("weights length must match number of autoencoders")
        self.register_buffer("weights", init_weights)
        self._normalize_weights_()
        self.aggregation = aggregation
        self.softmax_temperature = 1.5

        self.use_prototype_energy = all(
            hasattr(ae, 'use_prototype_energy') and ae.use_prototype_energy
            for ae in autoencoders
        ) if autoencoders else False

        self.register_buffer('error_mean', torch.tensor(0.0))
        self.register_buffer('error_std', torch.tensor(1.0))
        self._compute_aggregated_error_statistics()

        self.background_error_mean = None
        self.background_error_std = None
        self.gating_temperature = 0.01

    def set_calibration_params(self, background_mean: float, background_std: float, temperature: float = 0.01) -> None:
        self.background_error_mean = background_mean
        self.background_error_std = background_std
        self.gating_temperature = temperature
        logger.info(f"📊 GroupedAutoencoder calibration params set: bg_mean={background_mean:.4f}, bg_std={background_std:.4f}, temp={temperature:.4f}")

    @torch.no_grad()
    def get_raw_reconstruction_error(self, images: torch.Tensor) -> torch.Tensor:
        if len(self.autoencoders) == 0:
            raise ValueError("GroupedAutoencoder has no members")

        all_errors = []
        for idx, ae in enumerate(self.autoencoders):
            try:
                ae_errors = self._reconstruction_error_single(ae, images)

                if torch.isnan(ae_errors).any():
                    nan_count = torch.isnan(ae_errors).sum().item()
                    total_count = ae_errors.numel()
                    logger.warning(
                        f"⚠️  GroupedAutoencoder member {idx} produced {nan_count}/{total_count} NaN errors\n"
                        f"   Possible causes: Numerical instability, gradient explosion, or untrained weights\n"
                        f"   Action: Replacing NaN values with 1.0"
                    )
                    ae_errors = torch.nan_to_num(ae_errors, nan=1.0)

                if (ae_errors <= 0).any():
                    invalid_count = (ae_errors <= 0).sum().item()
                    min_val = ae_errors.min().item()
                    max_val = ae_errors.max().item()

                    is_uninitialized = False
                    stats_msg = ""
                    if hasattr(ae, 'error_mean') and hasattr(ae, 'error_std'):
                        if torch.abs(ae.error_mean) < 1e-9 and torch.abs(ae.error_std - 1.0) < 1e-9:
                            is_uninitialized = True
                            stats_msg = (
                                f"\n   🔴 ROOT CAUSE: Uninitialized error statistics detected!\n"
                                f"   error_mean={ae.error_mean.item():.6f}, error_std={ae.error_std.item():.6f}\n"
                                f"   These default values cause extreme negative z-scores in calibration"
                            )
                        else:
                            stats_msg = (
                                f"\n   📊 Statistics: error_mean={ae.error_mean.item():.4f}, "
                                f"error_std={ae.error_std.item():.4f}"
                            )

                    all_invalid = (invalid_count == ae_errors.numel())
                    severity = "🔴 CRITICAL" if all_invalid else "⚠️  WARNING"

                    logger.warning(
                        f"{severity}: GroupedAutoencoder member {idx} produced {invalid_count}/{ae_errors.numel()} invalid errors (<=0)\n"
                        f"   Error range: [{min_val:.6e}, {max_val:.6e}]{stats_msg}\n"
                        f"   Action: Clamping to 1e-12 to prevent downstream failures\n"
                        f"   {'Fix: Ensure autoencoder training completes with reference_loader' if is_uninitialized else 'Check autoencoder training quality'}"
                    )
                    ae_errors = torch.clamp(ae_errors, min=1e-12)

                all_errors.append(ae_errors)
            except Exception as e:
                logger.error(
                    f"🔴 CRITICAL: Failed to compute reconstruction error for member autoencoder {idx}\n"
                    f"   Exception: {type(e).__name__}: {str(e)}\n"
                    f"   Action: Using fallback error of 1.0 for all samples\n"
                    f"   Impact: This autoencoder will not contribute properly to gating"
                )
                fallback_error = torch.ones_like(images[:, 0, 0, 0]) * 1.0  # Shape: [batch_size]
                all_errors.append(fallback_error)

        errors_tensor = torch.stack(all_errors, dim=0)
        w = self.weights.view(-1, 1) / self.weights.sum().clamp_min(1e-12)
        weighted_errors = (w * errors_tensor).sum(dim=0)

        return weighted_errors

    def _normalize_weights_(self) -> None:
        with torch.no_grad():
            s = self.weights.sum()
            if float(s.item()) <= 0:
                self.weights.data = torch.ones_like(self.weights)
                s = self.weights.sum()
            self.weights.data = self.weights.data / s

    def recalibrate_members(self, base_temperature: Optional[float] = None, preserve_domain_calibration: bool = True) -> None:
        if len(self.autoencoders) == 0:
            return

        fg_means: List[Tuple[float, float]] = []
        fg_stds: List[Tuple[float, float]] = []
        bg_means: List[Tuple[float, float]] = []
        bg_stds: List[Tuple[float, float]] = []
        member_temps: List[float] = []

        for idx, ae in enumerate(self.autoencoders):
            if isinstance(ae, GroupedAutoencoder):
                ae.recalibrate_members(base_temperature=base_temperature, preserve_domain_calibration=preserve_domain_calibration)

            weight = float(self.weights[idx].item()) if idx < self.weights.numel() else 1.0

            if hasattr(ae, "error_mean") and ae.error_mean is not None:
                fg_means.append((weight, float(torch.as_tensor(ae.error_mean).item())))
            if hasattr(ae, "error_std") and ae.error_std is not None:
                fg_stds.append((weight, float(torch.as_tensor(ae.error_std).item())))

            if hasattr(ae, "background_error_mean") and getattr(ae, "background_error_mean") is not None:
                bg_means.append((weight, float(torch.as_tensor(ae.background_error_mean).item())))
            if hasattr(ae, "background_error_std") and getattr(ae, "background_error_std") is not None:
                bg_stds.append((weight, float(torch.as_tensor(ae.background_error_std).item())))

            temp = getattr(ae, "gating_temperature", None)
            if temp is not None:
                member_temps.append(float(torch.as_tensor(temp, dtype=torch.float32).item()))

        if preserve_domain_calibration and len(fg_means) > 1:
            mean_values = [v for _, v in fg_means]
            mean_cv = np.std(mean_values) / (np.mean(mean_values) + 1e-6) if mean_values else 0.0

            std_values = [v for _, v in fg_stds]
            std_cv = np.std(std_values) / (np.mean(std_values) + 1e-6) if std_values else 0.0

            heterogeneity_threshold = 0.3
            if mean_cv > heterogeneity_threshold or std_cv > heterogeneity_threshold:
                logger.info(
                    f"🌐 Preserving domain-specific calibration: "
                    f"mean_cv={mean_cv:.3f}, std_cv={std_cv:.3f} (threshold={heterogeneity_threshold})\n"
                    f"   Skipping error statistics aggregation to maintain per-domain separation."
                )
                if member_temps:
                    avg_temp = max(float(np.mean(member_temps)), 1e-4)
                    if base_temperature is not None:
                        base_temp = max(float(base_temperature), 1e-4)
                        self.gating_temperature = 0.5 * (avg_temp + base_temp)
                    else:
                        self.gating_temperature = avg_temp
                elif base_temperature is not None:
                    self.gating_temperature = max(float(base_temperature), 1e-4)
                return

        def _weighted_avg(values: List[Tuple[float, float]]) -> Optional[float]:
            if not values:
                return None
            total_weight = sum(w for w, _ in values)
            if total_weight <= 0:
                return None
            return sum(w * v for w, v in values) / total_weight

        fg_mean = _weighted_avg(fg_means)
        fg_std = _weighted_avg(fg_stds)
        bg_mean = _weighted_avg(bg_means)
        bg_std = _weighted_avg(bg_stds)

        device = self.weights.device

        if fg_mean is not None:
            self.error_mean = torch.as_tensor(fg_mean, device=device)
        if fg_std is not None:
            self.error_std = torch.as_tensor(max(fg_std, 1e-6), device=device)

        if bg_mean is not None:
            self.background_error_mean = torch.as_tensor(bg_mean, device=device)
        if bg_std is not None:
            self.background_error_std = torch.as_tensor(max(bg_std, 1e-6), device=device)

        if member_temps:
            avg_temp = max(float(np.mean(member_temps)), 1e-4)
            if base_temperature is not None:
                base_temp = max(float(base_temperature), 1e-4)
                self.gating_temperature = 0.5 * (avg_temp + base_temp)
            else:
                self.gating_temperature = avg_temp
        elif base_temperature is not None:
            self.gating_temperature = max(float(base_temperature), 1e-4)

    @torch.no_grad()
    def _compute_aggregated_error_statistics(self) -> None:
        if len(self.autoencoders) == 0:
            self.error_mean = torch.tensor(0.0, device=self.weights.device)
            self.error_std = torch.tensor(1.0, device=self.weights.device)
            return

        valid_means = []
        valid_stds = []
        valid_weights = []

        for i, ae in enumerate(self.autoencoders):
            if hasattr(ae, 'error_mean') and hasattr(ae, 'error_std'):
                is_initialized = not (
                    torch.abs(ae.error_mean) < 1e-9 and
                    torch.abs(ae.error_std - 1.0) < 1e-9
                )

                if is_initialized:
                    valid_means.append(ae.error_mean.item())
                    valid_stds.append(ae.error_std.item())
                    valid_weights.append(self.weights[i].item() if i < len(self.weights) else 1.0)
                else:
                    logger.debug(
                        f"   Excluding member {i} from aggregation: uninitialized statistics "
                        f"(mean={ae.error_mean.item():.6f}, std={ae.error_std.item():.6f})"
                    )

        if valid_means:
            total_weight = sum(valid_weights)
            if total_weight > 0:
                weighted_mean = sum(m * w for m, w in zip(valid_means, valid_weights)) / total_weight
                weighted_std = sum(s * w for s, w in zip(valid_stds, valid_weights)) / total_weight

                self.error_mean = torch.tensor(weighted_mean, device=self.weights.device)
                self.error_std = torch.tensor(max(weighted_std, 1e-6), device=self.weights.device)

                logger.info(f"📊 GroupedAutoencoder error stats - mean: {self.error_mean.item():.4f}, std: {self.error_std.item():.4f}")
            else:
                self.error_mean = torch.tensor(0.0, device=self.weights.device)
                self.error_std = torch.tensor(1.0, device=self.weights.device)
        else:
            logger.warning(
                f"⚠️  GroupedAutoencoder: No valid error statistics from {len(self.autoencoders)} member autoencoder(s)\n"
                f"   All members appear uninitialized. Using safe defaults to prevent negative errors."
            )
            self.error_mean = torch.tensor(-10.0, device=self.weights.device)
            self.error_std = torch.tensor(5.0, device=self.weights.device)

    def add_autoencoder(self, ae: 'AutoencoderGatingNetwork', weight: Optional[float] = None) -> None:
        self.autoencoders.append(ae)
        w = 1.0 if weight is None else float(weight)
        device = self.weights.device if hasattr(self, 'weights') else torch.device('cpu')
        new_weights = torch.cat([self.weights, torch.tensor([w], dtype=torch.float32, device=device)]) if hasattr(self, 'weights') else torch.tensor([w], dtype=torch.float32)
        self.register_buffer("weights", new_weights)
        self._normalize_weights_()
        self._compute_aggregated_error_statistics()

    def remove_autoencoder_by_index(self, index: int) -> None:
        if index < 0 or index >= len(self.autoencoders):
            raise IndexError("autoencoder index out of range")
        del self.autoencoders[index]
        if self.weights.numel() > 1:
            mask = torch.ones_like(self.weights, dtype=torch.bool)
            mask[index] = False
            new_weights = self.weights[mask]
            self.register_buffer("weights", new_weights)
            self._normalize_weights_()
        else:
            self.register_buffer("weights", torch.ones(0, dtype=torch.float32, device=self.weights.device))
        self._compute_aggregated_error_statistics()

    def remove_autoencoder(self, ae: 'AutoencoderGatingNetwork') -> None:
        for idx, member in enumerate(self.autoencoders):
            if member is ae:
                self.remove_autoencoder_by_index(idx)
                return
        raise ValueError("autoencoder to remove not found in group")

    def set_weights(self, weights: List[float]) -> None:
        if len(weights) != len(self.autoencoders):
            raise ValueError("weights length must match number of autoencoders")
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.weights.device)
        self.register_buffer("weights", w)
        self._normalize_weights_()
        self._compute_aggregated_error_statistics()

    def get_num_members(self) -> int:
        return len(self.autoencoders)

    def to(self, device):
        super().to(device)
        for ae in self.autoencoders:
            ae.to(device)
        self.weights = self.weights.to(device)
        return self

    def eval(self):
        super().eval()
        for ae in self.autoencoders:
            ae.eval()
        return self

    @torch.no_grad()
    def _reconstruction_error_single(self, ae: 'AutoencoderGatingNetwork', images: torch.Tensor) -> torch.Tensor:
        try:
            raw_error = ae.reconstruction_error(images)

            if hasattr(ae, 'error_mean') and hasattr(ae, 'error_std'):
                is_uninitialized = (
                    torch.abs(ae.error_mean) < 1e-9 and
                    torch.abs(ae.error_std - 1.0) < 1e-9
                )

                if is_uninitialized and raw_error.numel() > 0:
                    log_errors = torch.log(torch.clamp(raw_error, min=1e-12))
                    ae.error_mean = log_errors.mean().detach()
                    ae.error_std = log_errors.std().clamp(min=1e-6).detach()
                    logger.warning(
                        f"⚠️  ERROR STATISTICS UNINITIALIZED DETECTED!\n"
                        f"   This autoencoder was likely:\n"
                        f"   - Loaded from checkpoint without proper statistics\n"
                        f"   - Merged before training completed\n"
                        f"   - Never trained with reference_loader\n"
                        f"   Initializing on-the-fly: mean={ae.error_mean.item():.4f}, std={ae.error_std.item():.4f}\n"
                        f"   Recommendation: Retrain autoencoder with reference_loader to get proper statistics"
                    )

            return torch.as_tensor(raw_error, device=images.device, dtype=images.dtype)
        except Exception:
            if hasattr(ae, 'image_feature_extractor'):
                z = ae.image_feature_extractor(images)
                return torch.as_tensor(ae.reconstruction_error(z), device=images.device, dtype=images.dtype)
            raise

    @torch.no_grad()
    def reconstruction_error(self, images: torch.Tensor) -> torch.Tensor:
        if len(self.autoencoders) == 0:
            raise ValueError("GroupedAutoencoder has no members")

        all_calibrated_logits = []

        for ae in self.autoencoders:
            raw_error = self._reconstruction_error_single(ae, images)
            log_error = torch.log(torch.clamp(raw_error, min=1e-12))
            z = (log_error - ae.error_mean) / ae.error_std

            if hasattr(ae, 'background_error_mean') and ae.background_error_mean is not None:
                bg_mean = ae.background_error_mean if torch.is_tensor(ae.background_error_mean) else torch.tensor(ae.background_error_mean, device=log_error.device, dtype=log_error.dtype)
                bg_std = ae.background_error_std if torch.is_tensor(ae.background_error_std) else torch.tensor(ae.background_error_std, device=log_error.device, dtype=log_error.dtype)

                z_bg = (log_error - bg_mean) / bg_std
                llr = -0.5 * z**2 + 0.5 * z_bg**2
            elif self.background_error_mean is not None and self.background_error_std is not None:
                z_bg = (log_error - self.background_error_mean) / self.background_error_std
                llr = -0.5 * z**2 + 0.5 * z_bg**2
            else:
                llr = -0.5 * z**2

            calibrated_logits = llr

            all_calibrated_logits.append(calibrated_logits)

        logits_tensor = torch.stack(all_calibrated_logits, dim=0)

        if self.aggregation == 'max':
            aggregated_logits = logits_tensor.max(dim=0)[0]

        elif self.aggregation == 'softmax':
            temp = getattr(self, 'softmax_temperature', 1.0)
            softmax_weights = F.softmax(logits_tensor / temp, dim=0)
            aggregated_logits = (softmax_weights * logits_tensor).sum(dim=0)

        elif self.aggregation == 'average':
            w = self.weights.view(-1, 1) / self.weights.sum().clamp_min(1e-12)
            aggregated_logits = (w * logits_tensor).sum(dim=0)

        else:
            w = self.weights.view(-1, 1) / self.weights.sum().clamp_min(1e-12)
            aggregated_logits = (w * logits_tensor).sum(dim=0)

        return aggregated_logits

    @torch.no_grad()
    def prototype_energy(self, images: torch.Tensor) -> torch.Tensor:
        if len(self.autoencoders) == 0:
            raise ValueError("GroupedAutoencoder has no members")

        all_calibrated_logits = []

        for ae in self.autoencoders:
            if hasattr(ae, 'use_prototype_energy') and ae.use_prototype_energy:
                raw_energy = ae.prototype_energy(images)
            else:
                raw_energy = ae.reconstruction_error(images)

            log_energy = torch.log(torch.clamp(raw_energy, min=1e-12))
            z = (log_energy - ae.error_mean) / ae.error_std

            if hasattr(ae, 'background_error_mean') and ae.background_error_mean is not None:
                bg_mean = ae.background_error_mean if torch.is_tensor(ae.background_error_mean) else torch.tensor(ae.background_error_mean, device=log_energy.device, dtype=log_energy.dtype)
                bg_std = ae.background_error_std if torch.is_tensor(ae.background_error_std) else torch.tensor(ae.background_error_std, device=log_energy.device, dtype=log_energy.dtype)

                z_bg = (log_energy - bg_mean) / bg_std
                llr = -0.5 * z**2 + 0.5 * z_bg**2
            elif self.background_error_mean is not None and self.background_error_std is not None:
                z_bg = (log_energy - self.background_error_mean) / self.background_error_std
                llr = -0.5 * z**2 + 0.5 * z_bg**2
            else:
                llr = -0.5 * z**2

            calibrated_logits = llr

            all_calibrated_logits.append(calibrated_logits)

        logits_tensor = torch.stack(all_calibrated_logits, dim=0)

        if self.aggregation == 'max':
            aggregated_logits = logits_tensor.max(dim=0)[0]
        elif self.aggregation == 'softmax':
            temp = getattr(self, 'softmax_temperature', 1.0)
            softmax_weights = F.softmax(logits_tensor / temp, dim=0)
            aggregated_logits = (softmax_weights * logits_tensor).sum(dim=0)
        else:
            w = self.weights.view(-1, 1) / self.weights.sum().clamp_min(1e-12)
            aggregated_logits = (w * logits_tensor).sum(dim=0)

        return aggregated_logits

__all__ = [
    "DenseSparseManager",
    "AutoencoderGatingNetwork",
    "GroupedAutoencoder",
    "ExpertManager",
    "MixtureOfExpertsModel",
    "EfficientNetFeatureExtractor",
]
