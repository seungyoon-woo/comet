from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Optional, Any, Union, TYPE_CHECKING
from collections import defaultdict
from pathlib import Path
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

if TYPE_CHECKING:
    from ..core.moe import MixtureOfExpertsModel
    from ..core.student import StudentModel

logger = logging.getLogger(__name__)


class CometEvaluator:
    def compute_matrix_three_number_summary(
        self,
        task_names: Optional[List[str]] = None,
        *,
        matrix: Optional[Dict[int, Dict[int, float]]] = None,
        macro: bool = False,
    ) -> Dict[str, Any]:
        """Three-number (transfer/avg/final) summary of a performance matrix.

        Existing behavior is preserved when called without keyword args: summarizes
        ``self.task_performance_matrix`` using MICRO (pooled-cell) averages. Pass
        ``matrix`` to summarize a different matrix (e.g. the fixed-label matrix) and
        ``macro=True`` to make the reported averages per-task means (macro).
        """
        perf_matrix = matrix if matrix is not None else self.task_performance_matrix

        if not perf_matrix:
            return {
                "n_tasks": 0,
                "per_task": [],
                "averages": {"transfer": None, "avg": None, "final": None},
            }

        if task_names is not None:
            n_tasks = int(len(task_names))
            names = [str(x) for x in task_names]
        else:
            max_task = max(
                max(perf_matrix.keys()),
                max(max(v.keys()) for v in perf_matrix.values()),
            )
            n_tasks = int(max_task) + 1
            names = [f"task_{i}" for i in range(n_tasks)]

        def _get_acc(eval_after: int, task_id: int) -> Optional[float]:
            row = perf_matrix.get(int(eval_after), None)
            if not row:
                return None
            val = row.get(int(task_id), None)
            if val is None:
                return None
            try:
                return float(val)
            except Exception:
                return None

        try:
            eval_points = sorted({int(k) for k in perf_matrix.keys()})
        except Exception:
            eval_points = list(range(n_tasks))
        eval_points = [r for r in eval_points if 0 <= r < n_tasks]
        if not eval_points:
            eval_points = list(range(n_tasks))

        last_eval = int(max(eval_points))

        per_task: List[Dict[str, Any]] = []
        final_vals: List[float] = []

        future_eval_vals: List[float] = []
        all_eval_vals: List[float] = []

        # Per-task (macro) accumulators: one value per task, averaged across tasks.
        transfer_task_means: List[float] = []
        avg_task_means: List[float] = []

        for t in range(n_tasks):
            future_vals_t: List[float] = []
            for r in eval_points:
                if r >= t:
                    continue
                v = _get_acc(r, t)
                if v is None:
                    continue
                v = float(v)
                future_vals_t.append(v)
                future_eval_vals.append(v)
            transfer_t = float(np.mean(future_vals_t)) if future_vals_t else None

            all_vals_t: List[float] = []
            for r in eval_points:
                v = _get_acc(r, t)
                if v is None:
                    continue
                v = float(v)
                all_vals_t.append(v)
                all_eval_vals.append(v)
            avg_t = float(np.mean(all_vals_t)) if all_vals_t else None

            final_t = _get_acc(last_eval, t)
            if final_t is not None:
                final_vals.append(float(final_t))

            if transfer_t is not None:
                transfer_task_means.append(transfer_t)
            if avg_t is not None:
                avg_task_means.append(avg_t)

            per_task.append(
                {
                    "task_id": int(t),
                    "dataset_name": names[t] if t < len(names) else f"task_{t}",
                    "transfer": float(transfer_t) if transfer_t is not None else None,
                    "avg": float(avg_t) if avg_t is not None else None,
                    "final": float(final_t) if final_t is not None else None,
                }
            )

        def _mean_or_none(xs: List[float]) -> Optional[float]:
            return float(np.mean(xs)) if xs else None

        if macro:
            averages = {
                "transfer": _mean_or_none(transfer_task_means),
                "avg": _mean_or_none(avg_task_means),
                "final": _mean_or_none(final_vals),
                "averaging": "macro",
            }
        else:
            averages = {
                "transfer": _mean_or_none(future_eval_vals),
                "avg": _mean_or_none(all_eval_vals),
                "final": _mean_or_none(final_vals),
            }

        return {
            "n_tasks": int(n_tasks),
            "per_task": per_task,
            "averages": averages,
        }

    def _get_transfer_zs_student(self) -> Optional["StudentModel"]:
        """Lazily build & cache a frozen-backbone student (no expert adapter).

        Used only for the opt-in Δ-over-ZS forward-transfer baseline. Returns a
        pristine pretrained StudentModel (matching the experts' backbone) in eval
        mode, or None if construction fails (caller degrades gracefully).
        """
        if self._transfer_zs_student is not None:
            return self._transfer_zs_student
        try:
            from ..core.student import StudentModel

            student = StudentModel(
                config=self.config,
                model_name=self.config["student"]["model_name"],
                device=self.device,
            )
            student.eval()
            for p in student.parameters():
                p.requires_grad_(False)
            self._transfer_zs_student = student
            logger.info("🧊 Built frozen-backbone ZS student for forward-transfer baseline")
        except Exception as e:
            logger.warning(f"transfer_zs_baseline: failed to build ZS student ({e}); skipping ZS baseline")
            self._transfer_zs_student = None
        return self._transfer_zs_student

    def _moe_eval_forward(
        self,
        images: torch.Tensor,
        class_names: List[str],
        task_id: Optional[int],
        prior_k: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.moe_model(
            images,
            task_id=task_id,
            class_names=class_names,
            training=False,
            prior_k_eval=prior_k,
        )
        probs = outputs.get("probs")
        if probs is None and "logits_per_image" in outputs and outputs["logits_per_image"] is not None:
            probs = F.softmax(outputs["logits_per_image"], dim=-1)
        preds = probs.argmax(dim=-1) if probs is not None else None
        gate = outputs.get("gating_weights")
        top1_expert = gate.argmax(dim=-1) if gate is not None else None
        return {"probs": probs, "predictions": preds, "gating_weights": gate, "top1_expert": top1_expert}

    def _get_eval_prior_k(self) -> float:
        try:
            gating_cfg = self.config.get("moe", {}).get("gating", {})
            use_prior = bool(gating_cfg.get("task_id_prior_enable_eval", False))
            if not use_prior:
                return 1.0
            return float(gating_cfg.get("task_id_prior_k_eval", 1.0))
        except Exception:
            return 1.0

    def __init__(
        self,
        moe_model: "MixtureOfExpertsModel",
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
        experiment_name: Optional[str] = None,
    ):
        self.moe_model = moe_model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.experiment_name = experiment_name or "comet_eval"

        eval_config = config['evaluation']
        self.batch_size = eval_config['batch_size']
        self.num_workers = eval_config['num_workers']
        self.verbose = eval_config['verbose']

        cl_config = config['continual_learning']
        self.eval_after_each_task = cl_config['eval_after_each_task']
        self.eval_on_all_tasks = cl_config['eval_on_all_tasks']
        self.enable_future_task_eval = cl_config['enable_future_task_eval']

        self.evaluation_history: List[Dict[str, Any]] = []
        self.task_performance_matrix: Dict[int, Dict[int, float]] = defaultdict(dict)
        # De-confounded forward-transfer matrix: fixed (own-class) label-space accuracy.
        # Mirrors task_performance_matrix but cells hold fixed-label-space accuracy for
        # future tasks (no cross-task distractors). Additive; never replaces the above.
        self.task_performance_matrix_fixed: Dict[int, Dict[int, float]] = defaultdict(dict)
        # Frozen-backbone student zero-shot floor (own-class) per future cell, used to
        # recover the Δ-over-ZS forward-transfer lift. Populated only when
        # evaluation.transfer_zs_baseline is enabled; mirrors the fixed matrix.
        self.task_performance_matrix_zs: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.expert_performance: Dict[Union[str, int], Dict[str, Any]] = defaultdict(dict)
        self.future_task_baselines: Dict[str, float] = {}
        # Lazily constructed frozen-backbone student (no expert adapter) used only when
        # evaluation.transfer_zs_baseline is enabled. Cached to avoid per-call reloads.
        self._transfer_zs_student: Optional["StudentModel"] = None

        logger.info(f"📊 CometEvaluator initialized for {experiment_name}")

    def evaluate_current_task(
        self,
        task_id: int,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
        expert_id: Optional[Union[str, int]] = None,
    ) -> Dict[str, Any]:
        print(f"📈 Evaluating current task {task_id}: {dataset_name}")

        self.moe_model.eval()
        if hasattr(self.moe_model, "_ci_group_bias_logged"):
            self.moe_model._ci_group_bias_logged = False

        start_time = time.time()

        log_gating_weights = bool(self.config["moe"]["gating"].get("diagnostics", False))

        all_expert_predictions, all_expert_labels, all_expert_confidences = [], [], []
        all_moe_predictions, all_moe_labels, all_moe_confidences = [], [], []
        expert_usage_count = defaultdict(int)

        with torch.no_grad():
            for batch_idx, (images, labels, texts) in enumerate(val_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                if log_gating_weights and batch_idx == 0:
                    try:
                        dsm = getattr(self.moe_model, "dense_sparse_manager", None)
                        autoencoders = getattr(self.moe_model, "expert_autoencoders", None)

                        if dsm is not None and autoencoders:
                            try:
                                apply_conf = bool(self.config["moe"]["gating"]["apply_confidence_threshold_eval"])
                            except Exception:
                                apply_conf = True

                            prior_k_eval = self._get_eval_prior_k()

                            logger.info(
                                f"   📊 Computing gating weights for current task: {dataset_name} (OOD-aware mode)"
                            )

                            dsm._compute_expert_weights(
                                images=images,
                                autoencoders=autoencoders,
                                conversion_method="llr",
                                log_details=True,
                                filter_zero_weights=True,
                                apply_confidence_threshold=apply_conf,
                                use_ood_detection=True,
                                task_id_for_gating=task_id,
                                prior_k_override=prior_k_eval,
                            )
                    except Exception as e:
                        logger.warning(
                            f"Failed to log gating weights for current task {dataset_name}: {e}"
                        )

                expert_outputs = self._evaluate_single_expert(
                    expert_id=expert_id,
                    images=images,
                    class_names=class_names,
                )

                moe_outputs = self._moe_eval_forward(
                    images=images,
                    class_names=class_names,
                    task_id=task_id,
                    prior_k=self._get_eval_prior_k(),
                )

                if "probs" in expert_outputs and expert_outputs["probs"] is not None:
                    expert_probs = expert_outputs["probs"]
                elif "logits_per_image" in expert_outputs and expert_outputs["logits_per_image"] is not None:
                    expert_probs = F.softmax(expert_outputs["logits_per_image"], dim=-1)
                else:
                    expert_image_embeds = F.normalize(expert_outputs["image_embeds"], p=2, dim=-1)
                    expert_text_embeds = F.normalize(expert_outputs["text_embeds"], p=2, dim=-1)
                    similarities = expert_image_embeds @ expert_text_embeds.t()
                    expert_probs = F.softmax(similarities, dim=-1)
                expert_predictions = expert_probs.argmax(dim=-1)
                expert_confidences = expert_probs

                moe_probs = moe_outputs.get("probs")
                if moe_probs is None:
                    raise ValueError("MoE outputs missing 'probs'")
                moe_predictions = moe_outputs["predictions"]
                moe_confidences = moe_probs

                all_expert_predictions.extend(expert_predictions.cpu().numpy())
                all_expert_labels.extend(labels.cpu().numpy())
                all_expert_confidences.extend(expert_confidences.max(dim=-1)[0].cpu().numpy())

                all_moe_predictions.extend(moe_predictions.cpu().numpy())
                all_moe_labels.extend(labels.cpu().numpy())
                all_moe_confidences.extend(moe_confidences.max(dim=-1)[0].cpu().numpy())

                top1 = moe_outputs.get("top1_expert")
                gate = moe_outputs.get("gating_weights")
                if top1 is not None:
                    for idx in top1.cpu().tolist():
                        expert_usage_count[idx] += 1
                if gate is not None and gate.numel() > 0:
                    k = min(2, gate.size(1))
                    topk_vals, _ = torch.topk(gate, k=k, dim=1)
                    topk_norm = topk_vals / topk_vals.sum(dim=1, keepdim=True).clamp_min(1e-12)
                    ent = -(topk_norm * topk_norm.clamp_min(1e-12).log()).sum(dim=1).mean().item()
                    if batch_idx == 0:
                        print(f"   Gate analytics: mean entropy (top-{k})={ent:.3f}")
                if "expert_weights" in expert_outputs:
                    expert_weights = expert_outputs["expert_weights"]
                    selected_experts = expert_weights.argmax(dim=-1)
                    for expert_idx in selected_experts:
                        expert_usage_count[expert_idx.item()] += 1

                try:
                    report_both = bool(self.config['moe']['gating']['report_prior_eval_both'])
                except Exception:
                    report_both = False
                if report_both and task_id is not None:
                    alt_outputs = self._moe_eval_forward(
                        images=images,
                        class_names=class_names,
                        task_id=task_id,
                        prior_k=float(self.config['moe']['gating']['task_id_prior_k_eval']),
                    )
                    alt_probs = alt_outputs.get("probs")
                    if alt_probs is not None:
                        alt_preds = alt_outputs["predictions"]
                        alt_acc = (alt_preds == labels).float().mean().item()
                        base_acc = (moe_predictions == labels).float().mean().item()
                        print(f"   Prior report (batch {batch_idx}): prior=ON acc={base_acc:.3f} | prior=OFF acc={alt_acc:.3f}")

        all_expert_predictions = np.array(all_expert_predictions)
        all_expert_labels = np.array(all_expert_labels)
        all_expert_confidences = np.array(all_expert_confidences)
        all_moe_predictions = np.array(all_moe_predictions)
        all_moe_labels = np.array(all_moe_labels)
        all_moe_confidences = np.array(all_moe_confidences)

        expert_accuracy = (all_expert_predictions == all_expert_labels).mean()
        moe_accuracy = (all_moe_predictions == all_moe_labels).mean()

        results = {
            "task_id": task_id,
            "dataset_name": dataset_name,
            "expert_accuracy": float(expert_accuracy),
            "moe_accuracy": float(moe_accuracy),
            "mean_expert_confidence": float(all_expert_confidences.mean()),
            "mean_moe_confidence": float(all_moe_confidences.mean()),
            "num_samples": len(all_expert_labels),
            "evaluation_time": time.time() - start_time,
            "expert_usage": dict(expert_usage_count),
        }

        if self.verbose:
            print(
                f"Task {task_id} ({dataset_name}): "
                f"[Expert Accuracy] {expert_accuracy:.2%} | "
                f"[MoE Accuracy] {moe_accuracy:.2%} | "
                f"[Expert Confidence] {all_expert_confidences.mean():.3f} | "
                f"[MoE Confidence] {all_moe_confidences.mean():.3f}"
            )

        self.task_performance_matrix[task_id][task_id] = moe_accuracy

        return results

    def evaluate_all_tasks(
        self,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
    ) -> Dict[str, Any]:
        results = {
            "current_task_id": current_task_id,
            "per_task_results": {},
            "average_accuracy": 0.0,
            "forgetting_metrics": {},
            "plasticity_metrics": {},
            "stability_metrics": {},
        }

        accuracies_seen: List[float] = []
        accuracies_all: List[float] = []
        task_summaries = []

        if self.eval_on_all_tasks:
            eval_task_ids = sorted(task_data.keys())
        else:
            eval_task_ids = [tid for tid in range(current_task_id + 1) if tid in task_data]

        for task_id in eval_task_ids:
            if task_id not in task_data:
                logger.warning(f"Task {task_id} data not found, skipping")
                continue

            val_loader, class_names, dataset_name = task_data[task_id]

            moe_accuracy = self.evaluate_moe_only(
                task_id=task_id,
                val_loader=val_loader,
                class_names=class_names,
                dataset_name=dataset_name,
            )

            task_results = {
                "task_id": task_id,
                "dataset_name": dataset_name,
                "moe_accuracy": moe_accuracy,
                "num_classes": len(class_names),
            }

            results["per_task_results"][task_id] = task_results
            accuracies_all.append(moe_accuracy)
            if task_id <= current_task_id:
                accuracies_seen.append(moe_accuracy)
                task_summaries.append(f"{dataset_name}: {moe_accuracy:.2%}")

            self.task_performance_matrix[current_task_id][task_id] = moe_accuracy

        if accuracies_seen:
            results["average_accuracy"] = float(np.mean(accuracies_seen))
        elif accuracies_all:
            results["average_accuracy"] = float(np.mean(accuracies_all))

        if accuracies_all:
            results["average_accuracy_all_tasks"] = float(np.mean(accuracies_all))
        else:
            results["average_accuracy_all_tasks"] = 0.0

        results["forgetting_metrics"] = self._compute_forgetting_metrics(current_task_id)

        if current_task_id in results["per_task_results"]:
            results["plasticity_metrics"]["current_task_accuracy"] = \
                results["per_task_results"][current_task_id]["moe_accuracy"]

        if current_task_id > 0:
            prev_accuracies = [
                results["per_task_results"][tid]["moe_accuracy"]
                for tid in range(current_task_id)
                if tid in results["per_task_results"]
            ]
            if prev_accuracies:
                results["stability_metrics"]["average_previous_accuracy"] = \
                    float(np.mean(prev_accuracies))

        print(f"📊 MoE Evaluation Summary (after Task {current_task_id}):")
        for summary in task_summaries:
            print(f"   {summary}")
        print(f"   Average (seen): {results['average_accuracy']:.2%}")
        if self.eval_on_all_tasks and (len(accuracies_all) > len(accuracies_seen)) and accuracies_all:
            print(f"   Average (all tasks): {results['average_accuracy_all_tasks']:.2%}")

        if results["forgetting_metrics"]:
            avg_forgetting = np.mean(list(results["forgetting_metrics"].values()))
            print(f"Average forgetting: {avg_forgetting:.2%}")

        self.evaluation_history.append({
            "timestamp": time.time(),
            "results": results,
        })

        return results

    def format_task_performance_matrix(
        self,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        *,
        as_percent: bool = True,
        precision: int = 2,
        max_name_len: int = 14,
    ) -> str:
        if not task_data:
            return "<empty task_data>"

        task_ids = sorted(task_data.keys())
        names = [str(task_data[tid][2]) for tid in task_ids]
        n = len(task_ids)

        def _short(name: str) -> str:
            name = name.replace(" ", "")
            return name if len(name) <= max_name_len else name[: max(0, max_name_len - 1)] + "…"

        col_labels = [f"{tid}:{_short(nm)}" for tid, nm in zip(task_ids, names)]
        row_labels = [f"{tid}:{_short(nm)}" for tid, nm in zip(task_ids, names)]

        row_w = max(len("after\\eval"), max(len(x) for x in row_labels)) + 2
        cell_w = max(7, max(len(x) for x in col_labels) + 1)

        header = "after\\eval".ljust(row_w) + "".join(lbl.rjust(cell_w) for lbl in col_labels)
        lines = [header]

        for r in range(n):
            row_map = self.task_performance_matrix.get(r, {})
            vals = []
            for c in task_ids:
                v = row_map.get(c, None)
                if v is None:
                    vals.append("-".rjust(cell_w))
                else:
                    if as_percent:
                        vals.append(f"{100.0 * float(v):.{precision}f}".rjust(cell_w))
                    else:
                        vals.append(f"{float(v):.{precision}f}".rjust(cell_w))
            lines.append(row_labels[r].ljust(row_w) + "".join(vals))

        return "\n".join(lines)

    def evaluate_moe_only(
        self,
        task_id: int,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
    ) -> float:
        print(f"📈 Evaluating MoE on task {task_id}: {dataset_name}")

        self.moe_model.eval()
        if hasattr(self.moe_model, "_ci_group_bias_logged"):
            self.moe_model._ci_group_bias_logged = False

        correct = 0
        total = 0

        prior_k_eval = self._get_eval_prior_k()

        with torch.no_grad():
            for images, labels, texts in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                moe_outputs = self.moe_model(
                    images,
                    task_id=task_id,
                    class_names=class_names,
                    training=False,
                    prior_k_eval=prior_k_eval,
                )

                moe_probs = moe_outputs.get("probs")
                if moe_probs is not None:
                    moe_predictions = moe_probs.argmax(dim=-1)
                    correct += (moe_predictions == labels).sum().item()
                    total += labels.size(0)

        accuracy = correct / total if total > 0 else 0.0
        print(f"MoE accuracy on {dataset_name}: {accuracy:.2%}")

        return accuracy

    def _ood_fallback_templates(self) -> Dict[str, str]:
        """Per-dataset templates for the decoupled OOD->ZS fallback (D1).

        Empty dict => no decoupling (the frozen-ZS fallback reuses the same
        per-dataset templates as the routed experts; byte-identical to prior
        behavior). When populated (config ``task_handler.ood_fallback_templates``),
        the frozen-ZS path renders these instead, so the zero-shot fallback can use
        CLIP-canonical prompts while experts keep their training prompts.
        """
        try:
            th_cfg = self.config.get("task_handler", {}) if isinstance(self.config, dict) else {}
            fb = th_cfg.get("ood_fallback_templates", {}) if isinstance(th_cfg, dict) else {}
            return fb if isinstance(fb, dict) else {}
        except Exception:
            return {}

    def _build_ci_label_space(
        self,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
        deduplicate: bool = True,
    ) -> Tuple[List[str], Dict[int, Dict[int, int]], List[str], Optional[List[str]]]:

        global_class_names: List[str] = []
        global_prompts: List[str] = []
        # Parallel list rendered with the decoupled OOD-fallback template (D1).
        # None when no fallback templates are configured -> callers pass nothing and
        # MoE.forward reuses the expert prompts for the fallback (no behavior change).
        fb_templates = self._ood_fallback_templates()
        use_fallback = bool(fb_templates)
        global_fallback_prompts: List[str] = []
        name_to_idx: Dict[str, int] = {}
        local_to_global_maps: Dict[int, Dict[int, int]] = {}

        def _get_template(dataset_name: str) -> str:
            try:
                th = getattr(self.moe_model, "task_handler", None)
                if th is not None and hasattr(th, "get_dataset_template"):
                    return str(th.get_dataset_template(str(dataset_name)))
            except Exception:
                pass

            try:
                th_cfg = self.config.get("task_handler", {}) if isinstance(self.config, dict) else {}
                default_tmpl = str(th_cfg.get("prompt_template", "a photo of a {}."))
                templates = th_cfg.get("dataset_templates", {}) if isinstance(th_cfg, dict) else {}
                if isinstance(templates, dict):
                    return str(templates.get(str(dataset_name), default_tmpl))
                return default_tmpl
            except Exception:
                return "a photo of a {}."

        def _get_fallback_template(dataset_name: str, expert_tmpl: str) -> str:
            # Decoupled frozen-ZS template; default to the expert template when this
            # dataset is not overridden, so unlisted datasets are a no-op.
            if isinstance(fb_templates, dict) and str(dataset_name) in fb_templates:
                return str(fb_templates[str(dataset_name)])
            return expert_tmpl

        def _format_prompt(tmpl: str, class_name: str) -> str:
            clean = str(class_name).replace("_", " ")
            try:
                return str(tmpl).format(clean)
            except Exception:
                return f"{tmpl} {clean}".strip()

        for tid in range(current_task_id + 1):
            if tid not in task_data:
                continue
            _, class_names, dataset_name = task_data[tid]
            tmpl = _get_template(str(dataset_name))
            fb_tmpl = _get_fallback_template(str(dataset_name), tmpl) if use_fallback else tmpl
            local_map: Dict[int, int] = {}

            for local_idx, cname in enumerate(class_names):
                key = cname.strip() if deduplicate else cname
                if deduplicate:
                    if key not in name_to_idx:
                        name_to_idx[key] = len(global_class_names)
                        global_class_names.append(cname)
                        global_prompts.append(_format_prompt(tmpl, cname))
                        if use_fallback:
                            global_fallback_prompts.append(_format_prompt(fb_tmpl, cname))
                    global_idx = name_to_idx[key]
                else:
                    global_idx = len(global_class_names)
                    global_class_names.append(cname)
                    global_prompts.append(_format_prompt(tmpl, cname))
                    if use_fallback:
                        global_fallback_prompts.append(_format_prompt(fb_tmpl, cname))
                local_map[local_idx] = global_idx

            local_to_global_maps[tid] = local_map

        return (
            global_class_names,
            local_to_global_maps,
            global_prompts,
            global_fallback_prompts if use_fallback else None,
        )

    def evaluate_class_incremental(
        self,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:

        global_class_names, l2g_maps, global_prompts, global_fallback_prompts = self._build_ci_label_space(
            task_data=task_data,
            current_task_id=current_task_id,
            deduplicate=deduplicate,
        )

        overall_correct = 0
        overall_total = 0
        per_task_results: Dict[int, Dict[str, Any]] = {}

        self.moe_model.eval()
        if hasattr(self.moe_model, "_ci_group_bias_logged"):
            self.moe_model._ci_group_bias_logged = False

        with torch.no_grad():
            for tid in range(current_task_id + 1):
                if tid not in task_data:
                    continue

                val_loader, class_names, dataset_name = task_data[tid]
                local_to_global = l2g_maps[tid]

                remap_vec = torch.tensor(
                    [local_to_global[i] for i in range(len(class_names))],
                    device=self.device,
                    dtype=torch.long,
                )

                task_correct = 0
                task_total = 0

                for batch in val_loader:
                    if len(batch) == 3:
                        images, labels, _ = batch
                    else:
                        images, labels = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.moe_model(
                        images=images,
                        task_id=None,
                        class_names=global_class_names,
                        text_prompts=global_prompts,
                        ood_fallback_prompts=None,  # seen/Last rows keep expert templates (D1 = transfer-cells only)
                        training=False,
                    )

                    probs = outputs.get("probs")
                    if probs is None:
                        logits = outputs.get("logits_per_image")
                        if logits is None:
                            continue
                        probs = F.softmax(logits, dim=-1)

                    preds = probs.argmax(dim=-1)
                    labels_global = remap_vec[labels]

                    correct = (preds == labels_global).sum().item()
                    total = labels.size(0)

                    task_correct += correct
                    task_total += total
                    overall_correct += correct
                    overall_total += total

                per_task_results[tid] = {
                    "task_id": tid,
                    "dataset_name": dataset_name,
                    "num_local_classes": len(class_names),
                    "accuracy": (task_correct / task_total) if task_total > 0 else 0.0,
                    "num_samples": task_total,
                }

        overall_accuracy = (overall_correct / overall_total) if overall_total > 0 else 0.0

        try:
            row = self.task_performance_matrix[int(current_task_id)]
            for tid, payload in (per_task_results or {}).items():
                try:
                    row[int(tid)] = float(payload.get("accuracy", 0.0))
                except Exception:
                    continue
        except Exception:
            pass

        return {
            "mode": "class_incremental",
            "current_task_id": current_task_id,
            "overall_accuracy": overall_accuracy,
            "num_global_classes": len(global_class_names),
            "global_class_names": global_class_names,
            "per_task_results": per_task_results,
            "num_samples": overall_total,
        }

    def evaluate_current_task_class_incremental(
        self,
        *,
        task_id: int,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        deduplicate: bool = True,
        expert_id: Optional[Union[str, int]] = None,
    ) -> Dict[str, Any]:
        global_class_names, l2g_maps, global_prompts, global_fallback_prompts = self._build_ci_label_space(
            task_data=task_data,
            current_task_id=int(task_id),
            deduplicate=deduplicate,
        )

        if int(task_id) not in l2g_maps:
            raise ValueError(f"Task {task_id} missing from CI label-space mapping")

        local_to_global = l2g_maps[int(task_id)]
        remap_vec = torch.tensor(
            [local_to_global[i] for i in range(len(class_names))],
            device=self.device,
            dtype=torch.long,
        )

        self.moe_model.eval()
        if hasattr(self.moe_model, "_ci_group_bias_logged"):
            self.moe_model._ci_group_bias_logged = False

        experts_dict = getattr(self.moe_model, "experts", None)
        if experts_dict is None and hasattr(self.moe_model, "expert_manager"):
            experts_dict = self.moe_model.expert_manager.experts

        expert_model = None
        if expert_id is not None and experts_dict is not None and expert_id in experts_dict:
            expert_model = experts_dict[expert_id]
            expert_model.eval()

        moe_correct = 0
        moe_total = 0
        expert_correct = 0
        expert_total = 0
        moe_conf: List[float] = []
        expert_conf: List[float] = []

        start_time = time.time()
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, labels, _ = batch
                else:
                    images, labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.moe_model(
                    images=images,
                    task_id=None,
                    class_names=global_class_names,
                    text_prompts=global_prompts,
                    ood_fallback_prompts=None,  # seen/Last rows keep expert templates (D1 = transfer-cells only)
                    training=False,
                )

                probs = outputs.get("probs")
                if probs is None:
                    logits = outputs.get("logits_per_image")
                    if logits is None:
                        continue
                    probs = F.softmax(logits, dim=-1)

                preds = probs.argmax(dim=-1)
                labels_global = remap_vec[labels]

                moe_correct += (preds == labels_global).sum().item()
                moe_total += int(labels_global.numel())
                moe_conf.extend(probs.max(dim=-1)[0].detach().cpu().tolist())

                if expert_model is not None:
                    exp_out = expert_model.zero_shot_classify(
                        images,
                        texts=global_prompts,
                        use_template=False,
                        output_attentions=False,
                        return_intermediate_features=False,
                    )
                    exp_probs = exp_out.get("probs")
                    if exp_probs is None:
                        exp_logits = exp_out.get("logits_per_image")
                        if exp_logits is None:
                            continue
                        exp_probs = F.softmax(exp_logits, dim=-1)
                    exp_preds = exp_probs.argmax(dim=-1)
                    expert_correct += (exp_preds == labels_global).sum().item()
                    expert_total += int(labels_global.numel())
                    expert_conf.extend(exp_probs.max(dim=-1)[0].detach().cpu().tolist())

        moe_acc = (moe_correct / moe_total) if moe_total > 0 else 0.0
        expert_acc = (expert_correct / expert_total) if expert_total > 0 else 0.0

        results: Dict[str, Any] = {
            "mode": "class_incremental_single_task",
            "task_id": int(task_id),
            "dataset_name": str(dataset_name),
            "label_space_size": int(len(global_class_names)),
            "moe_accuracy": float(moe_acc),
            "mean_moe_confidence": float(np.mean(moe_conf)) if moe_conf else 0.0,
            "num_samples": int(moe_total),
            "evaluation_time": float(time.time() - start_time),
        }

        if expert_id is not None:
            results["expert_id"] = expert_id
            results["expert_accuracy"] = float(expert_acc)
            results["mean_expert_confidence"] = float(np.mean(expert_conf)) if expert_conf else 0.0

        return results

    def evaluate_future_tasks_class_incremental(
        self,
        seen_task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        future_task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
        deduplicate: bool = True,
        include_future_labels: bool = True,
    ) -> Dict[str, Any]:

        seen_union, _, seen_prompts, seen_fallback_prompts = self._build_ci_label_space(
            task_data=seen_task_data,
            current_task_id=current_task_id,
            deduplicate=deduplicate,
        )
        fb_templates = self._ood_fallback_templates()
        use_fallback = bool(fb_templates)

        results: Dict[str, Any] = {
            "mode": "class_incremental_future",
            "current_task_id": current_task_id,
            "future_task_results": {},
            "average_future_accuracy": 0.0,
            "num_global_seen_classes": len(seen_union),
        }
        accs: List[float] = []

        self.moe_model.eval()
        if hasattr(self.moe_model, "_ci_group_bias_logged"):
            self.moe_model._ci_group_bias_logged = False

        with torch.no_grad():
            for ftid, tpl in future_task_data.items():
                try:
                    if int(ftid) <= int(current_task_id):
                        continue
                except Exception:
                    pass

                if len(tpl) == 3:
                    val_loader, future_classes, dataset_name = tpl
                else:
                    val_loader, future_classes = tpl
                    dataset_name = f"future_task_{ftid}"

                # future_class_prompts[i] is the rendered prompt for future_classes[i]
                # using the same per-dataset template as the MoE path. Built here so it
                # is available for both ZS baseline and (if needed) fixed_g_idx guard.
                future_class_prompts: List[str] = []

                if include_future_labels:
                    combined = list(seen_union)
                    name_to_idx = {n: i for i, n in enumerate(combined)}
                    combined_prompts = list(seen_prompts)
                    # Parallel canonical fallback prompts (D1), in lockstep with
                    # combined_prompts; None when decoupling is off.
                    combined_fallback_prompts = (
                        list(seen_fallback_prompts)
                        if (use_fallback and seen_fallback_prompts is not None)
                        else None
                    )
                    local_to_global: Dict[int, int] = {}
                    # Resolve template once for this dataset.
                    try:
                        th = getattr(self.moe_model, "task_handler", None)
                        if th is not None and hasattr(th, "get_dataset_template"):
                            _tmpl = str(th.get_dataset_template(str(dataset_name)))
                        else:
                            raise AttributeError("task_handler.get_dataset_template missing")
                    except Exception:
                        _tmpl = str(
                            self.config.get("task_handler", {}).get("prompt_template", "a photo of a {}.")
                        )
                    # Decoupled frozen-ZS template for this future dataset (defaults to
                    # the expert template when not overridden -> no-op).
                    _fb_tmpl = str(fb_templates.get(str(dataset_name), _tmpl)) if use_fallback else _tmpl
                    for i, cname in enumerate(future_classes):
                        key = cname.strip() if deduplicate else cname
                        clean = str(cname).replace("_", " ")
                        try:
                            rendered = str(_tmpl).format(clean)
                        except Exception:
                            rendered = f"{_tmpl} {clean}".strip()
                        try:
                            rendered_fb = str(_fb_tmpl).format(clean)
                        except Exception:
                            rendered_fb = f"{_fb_tmpl} {clean}".strip()
                        future_class_prompts.append(rendered)
                        if key not in name_to_idx:
                            name_to_idx[key] = len(combined)
                            combined.append(cname)
                            combined_prompts.append(rendered)
                            if combined_fallback_prompts is not None:
                                combined_fallback_prompts.append(rendered_fb)
                        local_to_global[i] = name_to_idx[key]
                else:
                    combined = seen_union
                    name_to_idx = {n: i for i, n in enumerate(combined)}
                    combined_prompts = seen_prompts
                    combined_fallback_prompts = (
                        seen_fallback_prompts
                        if (use_fallback and seen_fallback_prompts is not None)
                        else None
                    )
                    local_to_global = {
                        i: name_to_idx.get((cname.strip() if deduplicate else cname), -1)
                        for i, cname in enumerate(future_classes)
                    }
                    # In this branch every global idx for an absent class is -1; build
                    # future_class_prompts with the same fallback template.
                    try:
                        th = getattr(self.moe_model, "task_handler", None)
                        if th is not None and hasattr(th, "get_dataset_template"):
                            _tmpl = str(th.get_dataset_template(str(dataset_name)))
                        else:
                            raise AttributeError("task_handler.get_dataset_template missing")
                    except Exception:
                        _tmpl = str(
                            self.config.get("task_handler", {}).get("prompt_template", "a photo of a {}.")
                        )
                    for cname in future_classes:
                        clean = str(cname).replace("_", " ")
                        try:
                            future_class_prompts.append(str(_tmpl).format(clean))
                        except Exception:
                            future_class_prompts.append(f"{_tmpl} {clean}".strip())

                remap_vec = torch.tensor(
                    [local_to_global[i] for i in range(len(future_classes))],
                    device=self.device,
                    dtype=torch.long,
                )

                # De-confounded forward transfer: the future task's OWN classes occupy
                # these global columns within `combined`. Slicing probs[:, fixed_g_idx]
                # yields a [B, n_future] sub-tensor whose sub-column j == local class j,
                # so its argmax is directly comparable to the raw (local) labels.
                # Guard: if any class mapped to -1 (absent from combined), the index is
                # invalid; skip fixed-label accumulation entirely for this future task.
                has_valid_fixed: bool = all(
                    local_to_global.get(i, -1) >= 0 for i in range(len(future_classes))
                )
                fixed_g_idx: Optional[torch.Tensor] = (
                    torch.tensor(
                        [local_to_global[i] for i in range(len(future_classes))],
                        device=self.device,
                        dtype=torch.long,
                    )
                    if has_valid_fixed
                    else None
                )
                zs_enabled = bool(
                    self.config.get("evaluation", {}).get("transfer_zs_baseline", False)
                )
                zs_student = self._get_transfer_zs_student() if zs_enabled else None

                correct = 0
                total = 0
                fixed_correct = 0
                fixed_total = 0
                zs_correct = 0
                zs_total = 0

                for batch in val_loader:
                    if len(batch) == 3:
                        images, labels, _ = batch
                    else:
                        images, labels = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.moe_model(
                        images=images,
                        task_id=None,
                        class_names=combined,
                        text_prompts=combined_prompts,
                        ood_fallback_prompts=combined_fallback_prompts,
                        training=False,
                    )

                    probs = outputs.get("probs")
                    if probs is None:
                        logits = outputs.get("logits_per_image")
                        if logits is None:
                            continue
                        probs = F.softmax(logits, dim=-1)

                    preds = probs.argmax(dim=-1)
                    labels_global = remap_vec[labels]

                    if include_future_labels:
                        mask = torch.ones_like(labels_global, dtype=torch.bool)
                    else:
                        mask = labels_global.ge(0)

                    if mask.any():
                        correct += (preds[mask] == labels_global[mask]).sum().item()
                        total += int(mask.sum().item())

                    # (1) Fixed-label-space accuracy — own classes only, no extra forward.
                    # Skipped entirely when has_valid_fixed=False (fixed_g_idx is None)
                    # to avoid fabricating a 0.0 from a silenced -1-index error.
                    if fixed_g_idx is not None:
                        try:
                            # Own-class accuracy uses pre-bias probs when available:
                            # the CI group bias is a combined-space prior and must not
                            # distort the MTIL-style own-class metric.
                            probs_own = outputs.get("probs_pre_bias")
                            if probs_own is None:
                                probs_own = probs
                            fixed_probs = probs_own.index_select(1, fixed_g_idx)
                            fixed_preds = fixed_probs.argmax(dim=1)
                            fixed_correct += (fixed_preds == labels).sum().item()
                            fixed_total += int(labels.numel())
                        except Exception as e:
                            logger.warning(
                                f"transfer fixed-label accuracy failed for {dataset_name} "
                                f"(batch skipped): {e}"
                            )

                    # (2) Δ-over-ZS — frozen-backbone zero-shot over own classes (opt-in).
                    # Uses the same pre-rendered per-dataset prompts as the MoE path
                    # (future_class_prompts) with use_template=False to avoid double-
                    # templating and eliminate the template-gap confound.
                    if zs_student is not None:
                        try:
                            zs_out = zs_student.zero_shot_classify(
                                images,
                                texts=future_class_prompts,
                                use_template=False,
                                output_attentions=False,
                                return_intermediate_features=False,
                            )
                            zs_probs = zs_out.get("probs")
                            if zs_probs is None:
                                zs_logits = zs_out.get("logits")
                                if zs_logits is not None:
                                    zs_probs = F.softmax(zs_logits, dim=-1)
                            if zs_probs is not None:
                                zs_preds = zs_probs.argmax(dim=-1)
                                zs_correct += (zs_preds == labels).sum().item()
                                zs_total += int(labels.numel())
                        except Exception as e:
                            logger.warning(
                                f"transfer_zs_baseline ZS forward failed for "
                                f"{dataset_name} (batch skipped): {e}"
                            )

                acc = (correct / total) if total > 0 else 0.0
                ftr: Dict[str, Any] = {
                    "moe_accuracy": acc,
                    "num_samples": total,
                    "label_space_size": len(combined),
                }
                # Only record fixed-label accuracy when accumulation was valid.
                fixed_acc: Optional[float] = (
                    (fixed_correct / fixed_total) if fixed_total > 0 else None
                )
                if fixed_acc is not None:
                    ftr["fixed_label_accuracy"] = float(fixed_acc)
                if zs_student is not None and zs_total > 0 and fixed_acc is not None:
                    zs_acc = zs_correct / zs_total
                    ftr["zs_baseline_accuracy"] = float(zs_acc)
                    ftr["transfer_delta_over_zs"] = float(fixed_acc - zs_acc)
                results["future_task_results"][dataset_name] = ftr
                accs.append(acc)

                try:
                    ftid_int = int(ftid)
                except Exception:
                    ftid_int = None
                if ftid_int is not None:
                    self.task_performance_matrix[current_task_id][ftid_int] = float(acc)
                    # Only write to fixed matrix when accumulation ran (has_valid_fixed).
                    if fixed_acc is not None:
                        self.task_performance_matrix_fixed[current_task_id][ftid_int] = float(fixed_acc)
                    # Persist the ZS baseline (own-class frozen-student zero-shot) so the
                    # Δ-over-ZS transfer lift is recoverable from saved results (it was
                    # previously computed onto ftr but never persisted).
                    zs_val = ftr.get("zs_baseline_accuracy")
                    if zs_val is not None:
                        self.task_performance_matrix_zs[current_task_id][ftid_int] = float(zs_val)

        if accs:
            results["average_future_accuracy"] = float(np.mean(accs))

        return results

    def evaluate_future_tasks(
        self,
        future_task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
    ) -> Dict[str, Any]:
        if not self.enable_future_task_eval:
            logger.info("Future task evaluation disabled")
            return {}

        print(f"🔮 Evaluating zero-shot performance on future tasks")

        results = {
            "current_task_id": current_task_id,
            "future_task_results": {},
            "average_future_accuracy": 0.0,
        }

        future_accuracies = []

        for task_id, (val_loader, class_names, dataset_name) in future_task_data.items():
            try:
                if int(task_id) <= int(current_task_id):
                    continue
            except Exception:
                pass

            print(f"Evaluating future task: {dataset_name}")
            log_gating = bool(self.config["moe"]["gating"].get("diagnostics", False))

            task_results = self._evaluate_zero_shot(
                val_loader=val_loader,
                class_names=class_names,
                dataset_name=dataset_name,
                task_id=task_id,
                log_gating_weights=log_gating,
            )

            results["future_task_results"][dataset_name] = task_results
            accuracy_value = task_results.get("accuracy", task_results.get("moe_accuracy", 0.0))
            future_accuracies.append(accuracy_value)

            try:
                self.task_performance_matrix[current_task_id][int(task_id)] = float(accuracy_value)
            except Exception:
                pass

            if dataset_name not in self.future_task_baselines:
                self.future_task_baselines[dataset_name] = accuracy_value

            baseline = self.future_task_baselines[dataset_name]
            degradation = baseline - accuracy_value
            task_results["degradation_from_baseline"] = float(degradation)

            print(
                f"Future task {dataset_name}: "
                f"Accuracy={accuracy_value:.2%}, "
                f"Degradation={degradation:.2%}"
            )

        if future_accuracies:
            results["average_future_accuracy"] = float(np.mean(future_accuracies))
            print(
                f"Average zero-shot accuracy on future tasks: "
                f"{results['average_future_accuracy']:.2%}"
            )

        return results

    def evaluate_expert_specialization(
        self,
        expert_id: Union[str, int],
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
    ) -> Dict[str, Any]:
        print(f"🔍 Evaluating specialization of expert {expert_id}")

        results = {
            "expert_id": expert_id,
            "task_performance": {},
            "specialization_score": 0.0,
            "best_task": None,
            "worst_task": None,
        }

        performances = []

        for task_id, (val_loader, class_names, dataset_name) in task_data.items():
            task_results = self.evaluate_current_task(
                task_id=task_id,
                val_loader=val_loader,
                class_names=class_names,
                dataset_name=dataset_name,
                expert_id=expert_id,
            )

            accuracy = task_results["expert_accuracy"]
            results["task_performance"][task_id] = {
                "dataset_name": dataset_name,
                "accuracy": accuracy,
            }
            performances.append(accuracy)

        if performances:
            results["specialization_score"] = float(np.std(performances))

            best_idx = np.argmax(performances)
            worst_idx = np.argmin(performances)

            task_ids = list(results["task_performance"].keys())
            results["best_task"] = {
                "task_id": task_ids[best_idx],
                "accuracy": performances[best_idx],
            }
            results["worst_task"] = {
                "task_id": task_ids[worst_idx],
                "accuracy": performances[worst_idx],
            }

        self.expert_performance[expert_id]["specialization"] = results

        return results

    def compute_continual_learning_metrics(
        self,
        task_data: Dict[int, Tuple[DataLoader, List[str], str]],
        current_task_id: int,
    ) -> Dict[str, Any]:
        print("📊 Computing continual learning metrics")

        metrics = {
            "backward_transfer": {},
            "forward_transfer": {},
            "average_accuracy": 0.0,
            "average_forgetting": 0.0,
            "learning_curve": {},
        }

        for task_id in range(current_task_id):
            if task_id in self.task_performance_matrix[task_id]:
                initial_perf = self.task_performance_matrix[task_id][task_id]
                current_perf = self.task_performance_matrix[current_task_id].get(task_id, 0)
                backward_transfer = current_perf - initial_perf
                metrics["backward_transfer"][task_id] = float(backward_transfer)

        if metrics["backward_transfer"]:
            forgetting_values = [
                -bt for bt in metrics["backward_transfer"].values() if bt < 0
            ]
            if forgetting_values:
                metrics["average_forgetting"] = float(np.mean(forgetting_values))

        for eval_point in range(current_task_id + 1):
            if eval_point in self.task_performance_matrix:
                accuracies = []
                for task_id in range(eval_point + 1):
                    if task_id in self.task_performance_matrix[eval_point]:
                        accuracies.append(
                            self.task_performance_matrix[eval_point][task_id]
                        )
                if accuracies:
                    metrics["learning_curve"][eval_point] = float(np.mean(accuracies))

        if current_task_id in self.task_performance_matrix:
            current_row = self.task_performance_matrix[current_task_id]
            current_accuracies: List[float] = []
            for task_id in range(current_task_id + 1):
                if task_id in current_row:
                    current_accuracies.append(float(current_row[task_id]))
            if current_accuracies:
                metrics["average_accuracy"] = float(np.mean(current_accuracies))

        print(
            f"CL Metrics: Avg Accuracy={metrics['average_accuracy']:.2%}, "
            f"Avg Forgetting={metrics['average_forgetting']:.2%}"
        )

        return metrics

    def format_task_performance_matrix(
        self,
        task_names: Optional[List[str]] = None,
        *,
        as_percentage: bool = True,
        precision: int = 2,
        missing: str = "nan",
    ) -> str:
        if not self.task_performance_matrix:
            return "No task performance data available."

        if task_names is not None:
            n = len(task_names)
            names = [str(nm) for nm in task_names]
        else:
            max_task = max(
                max(self.task_performance_matrix.keys()),
                max(max(v.keys()) for v in self.task_performance_matrix.values()),
            )
            n = int(max_task) + 1
            names = [f"task_{i}" for i in range(n)]

        def _fmt(value: Optional[float]) -> str:
            if value is None:
                return missing
            try:
                v = float(value)
            except Exception:
                return missing
            if as_percentage:
                v *= 100.0
            return f"{v:.{precision}f}"

        row_labels = [f"after_{i}:{names[i]}" for i in range(n)]
        row_label_width = max(len("after_task"), max(len(r) for r in row_labels))

        col_label_width = max(max(len(c) for c in names), len(missing), 8)
        val_width = len(missing)
        for eval_after in range(n):
            row = self.task_performance_matrix.get(eval_after, {})
            for task_id in range(n):
                if task_id in row:
                    val_width = max(val_width, len(_fmt(row.get(task_id))))
        cell_width = max(col_label_width, val_width)

        header = " " * (row_label_width + 2) + " ".join(c.ljust(cell_width) for c in names)
        lines = [
            f"MoE accuracy matrix ({'%' if as_percentage else 'fraction'}; rows=after training, cols=eval task):",
            header,
        ]

        for eval_after in range(n):
            row = self.task_performance_matrix.get(eval_after, {})
            vals = [_fmt(row.get(task_id)).rjust(cell_width) for task_id in range(n)]
            lines.append(f"{row_labels[eval_after].ljust(row_label_width)}  " + " ".join(vals))

        return "\n".join(lines)

    def format_task_performance_matrix_parens(
        self,
        task_names: Optional[List[str]] = None,
        *,
        as_percentage: bool = True,
        precision: int = 2,
        missing: str = "",
    ) -> str:
        if not self.task_performance_matrix:
            return ""

        if task_names is not None:
            n = len(task_names)
        else:
            max_task = max(
                max(self.task_performance_matrix.keys()),
                max(max(v.keys()) for v in self.task_performance_matrix.values()),
            )
            n = int(max_task) + 1

        def _cell(value: Optional[float]) -> str:
            if value is None:
                return f"({missing})"
            try:
                v = float(value)
            except Exception:
                return f"({missing})"
            if as_percentage:
                v *= 100.0
            return f"({v:.{precision}f})"

        lines: List[str] = []
        for eval_after in range(n):
            row = self.task_performance_matrix.get(eval_after, {})
            cells = [_cell(row.get(task_id)) for task_id in range(n)]
            lines.append(" ".join(cells))

        return "\n".join(lines)

    def visualize_performance_matrix(
        self,
        save_path: Optional[Path] = None,
    ) -> None:
        if not self.task_performance_matrix:
            logger.warning("No performance data to visualize")
            return

        max_task = max(max(self.task_performance_matrix.keys()),
                      max(max(v.keys()) for v in self.task_performance_matrix.values()))

        matrix = np.zeros((max_task + 1, max_task + 1))
        matrix[:] = np.nan

        for eval_after, task_perfs in self.task_performance_matrix.items():
            for task_id, accuracy in task_perfs.items():
                matrix[eval_after, task_id] = accuracy

        plt.figure(figsize=(10, 8))
        mask = np.isnan(matrix)

        sns.heatmap(
            matrix,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            cbar_kws={'label': 'Accuracy'},
            vmin=0,
            vmax=1,
        )

        plt.xlabel('Task ID')
        plt.ylabel('Evaluated After Task')
        plt.title('Task Performance Matrix')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance matrix saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def save_evaluation_results(
        self,
        save_path: Path,
        *,
        dedicated_expert_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            task_names = list(self.config.get("continual_learning", {}).get("datasets", []))
        except Exception:
            task_names = None

        matrix_three = self.compute_matrix_three_number_summary(task_names=task_names or None)
        results = {
            "experiment_name": self.experiment_name,
            "evaluation_history": self.evaluation_history,
            "task_performance_matrix": self.task_performance_matrix,
            "expert_performance": dict(self.expert_performance),
            "future_task_baselines": self.future_task_baselines,
            "matrix_three_number_summary": matrix_three,
        }

        # MTIL/ZSCL-convention macro aggregation of the same raw matrix (per-task
        # mean over upper-tri cells, then mean over tasks). Additive alongside the
        # legacy micro summary so prior cross-run comparisons stay readable.
        try:
            results["matrix_three_number_summary_macro"] = (
                self.compute_matrix_three_number_summary(
                    task_names=task_names or None, macro=True
                )
            )
        except Exception as e:
            logger.warning(f"macro raw-matrix summary failed (omitting): {e}")

        # De-confounded forward-transfer summary (fixed own-class label space), macro
        # averaged. Additive: never replaces the confounded summary above.
        try:
            if self.task_performance_matrix_fixed:
                results["task_performance_matrix_fixed"] = self.task_performance_matrix_fixed
                results["matrix_three_number_summary_fixed"] = (
                    self.compute_matrix_three_number_summary(
                        task_names=task_names or None,
                        matrix=self.task_performance_matrix_fixed,
                        macro=True,
                    )
                )
        except Exception as e:
            logger.warning(f"fixed-label transfer summary failed (omitting): {e}")

        # Δ-over-ZS forward transfer: fixed-label accuracy minus a frozen-backbone
        # student zero-shot floor (own-class). Persist the raw ZS matrix plus a macro
        # summary of the (fixed - zs) lift so transfer-over-ZS is recoverable. Additive.
        try:
            if self.task_performance_matrix_zs:
                results["task_performance_matrix_zs"] = self.task_performance_matrix_zs
                delta_matrix: Dict[int, Dict[int, float]] = defaultdict(dict)
                for r, row in self.task_performance_matrix_fixed.items():
                    zs_row = self.task_performance_matrix_zs.get(r, {})
                    for c, fixed_v in row.items():
                        if c in zs_row:
                            delta_matrix[r][c] = float(fixed_v) - float(zs_row[c])
                if delta_matrix:
                    results["matrix_three_number_summary_delta_over_zs"] = (
                        self.compute_matrix_three_number_summary(
                            task_names=task_names or None,
                            matrix=delta_matrix,
                            macro=True,
                        )
                    )
        except Exception as e:
            logger.warning(f"ZS-baseline transfer summary failed (omitting): {e}")

        if dedicated_expert_summary is not None:
            results["dedicated_expert_summary"] = dedicated_expert_summary

        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"💾 Evaluation results saved to {save_path}")

    def _evaluate_single_expert(
        self,
        expert_id: Union[str, int],
        images: torch.Tensor,
        class_names: List[str],
    ) -> Dict[str, torch.Tensor]:
        experts_dict = getattr(self.moe_model, 'experts', None)
        if experts_dict is None and hasattr(self.moe_model, 'expert_manager'):
            experts_dict = self.moe_model.expert_manager.experts
        if experts_dict is None or expert_id not in experts_dict:
            raise ValueError(f"Expert {expert_id} not found in MoE model")

        expert = experts_dict[expert_id]
        expert.eval()

        with torch.no_grad():
            outputs = expert.zero_shot_classify(images, class_names=class_names, output_attentions=False, return_intermediate_features=False)

        return outputs

    def _evaluate_zero_shot(
        self,
        val_loader: DataLoader,
        class_names: List[str],
        dataset_name: str,
        task_id: Optional[int] = None,
        log_gating_weights: bool = False,
    ) -> Dict[str, Any]:
        all_predictions = []
        all_labels = []
        all_confidences = []

        self.moe_model.eval()

        prior_k_eval = self._get_eval_prior_k()

        with torch.no_grad():
            for batch_idx, (images, labels, texts) in enumerate(val_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                if log_gating_weights and batch_idx == 0:
                    try:
                        dsm = getattr(self.moe_model, "dense_sparse_manager", None)
                        autoencoders = getattr(self.moe_model, "expert_autoencoders", None)

                        if dsm is not None and autoencoders:
                            try:
                                apply_conf = bool(self.config["moe"]["gating"]["apply_confidence_threshold_eval"])
                            except Exception:
                                apply_conf = True

                            logger.info(
                                f"   📊 Computing gating weights for future task: {dataset_name} (OOD-aware mode)"
                            )

                            dsm._compute_expert_weights(
                                images=images,
                                autoencoders=autoencoders,
                                conversion_method="llr",
                                log_details=True,
                                filter_zero_weights=True,
                                apply_confidence_threshold=apply_conf,
                                use_ood_detection=True,
                                task_id_for_gating=task_id,
                                prior_k_override=prior_k_eval,
                            )
                    except Exception as e:
                        logger.warning(
                            f"Failed to log gating weights for dataset {dataset_name}: {e}"
                        )

                outputs = self.moe_model(
                    images,
                    class_names=class_names,
                    task_id=task_id,
                    training=False,
                    prior_k_eval=prior_k_eval,
                )

                if "probs" in outputs and outputs["probs"] is not None:
                    moe_probs = outputs["probs"]
                    predictions = moe_probs.argmax(dim=-1)
                    confidences = moe_probs
                else:
                    image_embeds = F.normalize(outputs["image_embeds"], p=2, dim=-1)
                    text_embeds = F.normalize(outputs["text_embeds"], p=2, dim=-1)
                    similarities = image_embeds @ text_embeds.t()
                    predictions = similarities.argmax(dim=-1)
                    confidences = F.softmax(similarities * outputs.get("logit_scale", torch.tensor(100.0)), dim=-1)

                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_confidences.extend(confidences.max(dim=-1)[0].cpu().numpy())

        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        accuracy = (all_predictions == all_labels).mean()

        return {
            "dataset_name": dataset_name,
            "accuracy": float(accuracy),
            "moe_accuracy": float(accuracy),
            "mean_confidence": float(np.mean(all_confidences)),
            "num_samples": len(all_labels),
        }

    def _compute_forgetting_metrics(
        self,
        current_task_id: int,
    ) -> Dict[int, float]:
        forgetting = {}

        for task_id in range(current_task_id):
            if task_id in self.task_performance_matrix[task_id]:
                initial_accuracy = self.task_performance_matrix[task_id][task_id]

                if task_id in self.task_performance_matrix[current_task_id]:
                    current_accuracy = self.task_performance_matrix[current_task_id][task_id]

                    forgetting[task_id] = float(initial_accuracy - current_accuracy)

        return forgetting
