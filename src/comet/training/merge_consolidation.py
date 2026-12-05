"""Pure helpers for the online merge-then-consolidate operator.

Kept free of trainer/model state so the decision logic can be unit-tested on CPU.
The trainer (``CometTrainer._apply_merge_consolidation`` and friends) owns the
data loaders, the frozen parents and the optimisation loop.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

CONSOLIDATION_INIT_MODES = ("auto", "average", "target", "source")


def average_state_dicts(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Arithmetic mean of matching floating tensors (= task arithmetic λ=0.5 under a shared init).

    Non-floating tensors, keys missing in ``state_b`` and shape mismatches keep ``state_a``'s value.
    Returns new tensors; neither input is mutated.
    """
    merged: Dict[str, torch.Tensor] = {}
    for key, value_a in state_a.items():
        value_b = state_b.get(key)
        if (
            value_b is not None
            and torch.is_floating_point(value_a)
            and torch.is_floating_point(value_b)
            and tuple(value_b.shape) == tuple(value_a.shape)
        ):
            merged[key] = 0.5 * (value_a + value_b.to(device=value_a.device, dtype=value_a.dtype))
        else:
            merged[key] = value_a.clone()
    return merged


def candidate_group_is_full(num_tasks_in_target: int, max_tasks_per_expert: int) -> bool:
    """``True`` when absorbing one more task would exceed ``max_tasks_per_expert`` (0 = unlimited)."""
    if int(max_tasks_per_expert) <= 0:
        return False
    return int(num_tasks_in_target) + 1 > int(max_tasks_per_expert)


def resolve_consolidation_init(mode: str, gap_pp: Optional[float], gap_threshold_pp: float) -> str:
    """Pick the merged-expert initialisation.

    ``average``/``target``/``source`` are returned verbatim. ``auto`` uses the target's routing gap
    (expert-only − routed accuracy, in pp): a positive gap means the router is already losing the
    older task's images to competitors, and the post-hoc campaign showed the parent average recovers
    them (Caltech+Cars), whereas an intact older expert is best kept as the init (Food+Pets, DTD+MNIST).
    An unknown gap falls back to ``target``.
    """
    mode_l = str(mode).strip().lower()
    if mode_l not in CONSOLIDATION_INIT_MODES:
        raise ValueError(f"consolidation.init must be one of {CONSOLIDATION_INIT_MODES}, got {mode!r}")
    if mode_l != "auto":
        return mode_l
    if gap_pp is None:
        return "target"
    return "average" if float(gap_pp) >= float(gap_threshold_pp) else "target"


MEAN_SCOPES = ("members", "all_seen")


def evaluate_routed_merge_drops(
    *,
    baselines: Mapping[int, float],
    post: Mapping[int, float],
    source_task_id: int,
    target_task_ids: Sequence[int],
    protect_source: bool,
    protect_target: bool,
    max_source_drop_pp: float,
    max_target_drop_pp: float,
    max_mean_drop_pp: float = 0.0,
    dataset_names: Optional[Mapping[int, str]] = None,
    other_task_ids: Sequence[int] = (),
    max_other_drop_pp: float = 0.0,
    mean_scope: str = "members",
    enforce_mean_limit: bool = False,
) -> Dict[str, Any]:
    """Turn pre/post routed accuracies into the safety-record fields.

    Per-task limits mirror the historical expert-only safety path (drops are clamped at 0, a limit of 0
    disables the check). ``max_mean_drop_pp`` adds a signed criterion over the scored member tasks
    (source + target tasks): gains on one task may offset a loss on the other, so a merge that recovers
    misrouted images counts in its own favour. By default the mean criterion is active only for a
    positive limit (legacy); ``enforce_mean_limit=True`` makes any value binding, so ``0.0`` means
    "no net loss" and a negative limit demands a net gain.

    ``other_task_ids`` are seen tasks that belong to neither expert (screen-all-seen mode). Each gets
    the per-task limit ``max_other_drop_pp`` (0 disables) so a merge that damages the *routing* of a
    task outside the pair is blocked too; with ``mean_scope="all_seen"`` they also enter the signed
    mean. Accuracies are fractions in [0, 1]; the record is in pp.
    """
    names = dataset_names or {}
    scope = str(mean_scope or "members").strip().lower()
    if scope not in MEAN_SCOPES:
        raise ValueError(f"mean_scope must be one of {MEAN_SCOPES}, got {mean_scope!r}")

    def _measured(ids: Sequence[int], exclude: Sequence[int] = ()) -> List[int]:
        out: List[int] = []
        for t in ids:
            t = int(t)
            if t in baselines and t in post and t not in exclude and t not in out:
                out.append(t)
        return out

    members = _measured([int(source_task_id), *[int(x) for x in target_task_ids]])
    others = _measured([int(x) for x in other_task_ids], exclude=members)
    screened = [*members, *others]
    per_task_delta_pp = {str(t): 100.0 * (float(post[t]) - float(baselines[t])) for t in screened}

    record: Dict[str, Any] = {
        "source_drop_pp": None,
        "source_ok": True,
        "target_worst_drop_pp": None,
        "target_worst_task_id": None,
        "target_worst_dataset": None,
        "target_ok": True,
        "other_worst_drop_pp": None,
        "other_worst_task_id": None,
        "other_worst_dataset": None,
        "other_ok": True,
        "other_limit_pp": float(max_other_drop_pp),
        "mean_drop_pp": None,
        "mean_limit_pp": float(max_mean_drop_pp),
        "mean_scope": scope,
        "mean_ok": True,
        "per_task_delta_pp": per_task_delta_pp,
        "screened_task_ids": list(screened),
        "would_block": False,
    }

    src = int(source_task_id)
    if protect_source and float(max_source_drop_pp) > 0.0 and src in baselines and src in post:
        drop = max(0.0, (float(baselines[src]) - float(post[src])) * 100.0)
        record["source_drop_pp"] = float(drop)
        record["source_ok"] = float(drop) <= float(max_source_drop_pp)

    def _worst(ids: Sequence[int]) -> Tuple[Optional[float], Optional[int]]:
        worst: Optional[float] = None
        worst_tid: Optional[int] = None
        for t in ids:
            d = max(0.0, (float(baselines[t]) - float(post[t])) * 100.0)
            if worst is None or d > worst:
                worst, worst_tid = float(d), int(t)
        return worst, worst_tid

    if protect_target and float(max_target_drop_pp) > 0.0:
        worst, worst_tid = _worst([int(x) for x in target_task_ids if int(x) in members])
        if worst is not None:
            record["target_worst_drop_pp"] = float(worst)
            record["target_worst_task_id"] = worst_tid
            record["target_worst_dataset"] = str(names.get(int(worst_tid), "")) if worst_tid is not None else None
            record["target_ok"] = float(worst) <= float(max_target_drop_pp)

    if others and float(max_other_drop_pp) > 0.0:
        worst, worst_tid = _worst(others)
        if worst is not None:
            record["other_worst_drop_pp"] = float(worst)
            record["other_worst_task_id"] = worst_tid
            record["other_worst_dataset"] = str(names.get(int(worst_tid), "")) if worst_tid is not None else None
            record["other_ok"] = float(worst) <= float(max_other_drop_pp)

    mean_ids = screened if scope == "all_seen" else members
    if mean_ids:
        mean_drop = -sum(per_task_delta_pp[str(t)] for t in mean_ids) / float(len(mean_ids))
        record["mean_drop_pp"] = float(mean_drop)
        if enforce_mean_limit or float(max_mean_drop_pp) > 0.0:
            record["mean_ok"] = float(mean_drop) <= float(max_mean_drop_pp)

    record["would_block"] = bool(
        (not record["source_ok"]) or (not record["target_ok"]) or (not record["other_ok"]) or (not record["mean_ok"])
    )
    return record


def cos_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean (1 − cosine) between row-aligned embeddings."""
    return (1.0 - F.cosine_similarity(a.float(), b.float(), dim=-1)).mean()


def kl_soft(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature-scaled KL(teacher ‖ student) soft-label distillation."""
    t = float(temperature)
    p_t = F.softmax(teacher_logits.float() / t, dim=-1)
    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)
