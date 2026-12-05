import logging
from typing import Any, Dict, List

import numpy as np
from dataclasses import dataclass, field
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine


@dataclass
class SimulatedExpert:
    id: int
    accuracy: float
    confidence: float
    entropy: float
    feature_centroid: np.ndarray
    gating_weights_sample: np.ndarray = field(default_factory=lambda: np.array([]))

    def performance_on_other_task(self, other_expert: 'SimulatedExpert') -> float:
        similarity = 1.0 - cosine(self.feature_centroid, other_expert.feature_centroid)
        return self.accuracy * (similarity ** 2)

def generate_source_expert_context(expert: SimulatedExpert) -> np.ndarray:
    return np.array([
        expert.accuracy,
        expert.confidence,
        expert.entropy
    ])

def generate_interaction_context(source: SimulatedExpert, candidate: SimulatedExpert) -> np.ndarray:
    perf_source_on_candidate = source.performance_on_other_task(candidate)
    perf_candidate_on_source = candidate.performance_on_other_task(source)
    cross_performance = (perf_source_on_candidate + perf_candidate_on_source) / 2

    centroid_similarity = 1.0 - cosine(source.feature_centroid, candidate.feature_centroid)
    cka_similarity = np.clip(centroid_similarity + np.random.normal(0, 0.05), 0, 1)

    if len(source.gating_weights_sample) > 1 and len(candidate.gating_weights_sample) > 1:
        gating_correlation, _ = pearsonr(source.gating_weights_sample, candidate.gating_weights_sample)
    else:
        gating_correlation = 0.0

    return np.array([
        cross_performance,
        centroid_similarity,
        cka_similarity,
        gating_correlation
    ])

def calculate_reward(source: SimulatedExpert, candidate: SimulatedExpert, action: str) -> float:
    if action == "keep":
        return 0.0

    similarity = 1.0 - cosine(source.feature_centroid, candidate.feature_centroid)

    perf_m_on_source_task = max(source.accuracy, source.performance_on_other_task(candidate))
    perf_m_on_candidate_task = max(candidate.accuracy, candidate.performance_on_other_task(source))

    forgetting_source = max(0, source.accuracy - perf_m_on_source_task)
    forgetting_candidate = max(0, candidate.accuracy - perf_m_on_candidate_task)
    total_forgetting_score = (forgetting_source + forgetting_candidate) / 2

    efficiency_gain = 1.0

    delta_acc = ((perf_m_on_source_task - source.accuracy) + (perf_m_on_candidate_task - candidate.accuracy)) / 2.0
    alpha = 0.5
    beta = 0.5

    reward = delta_acc - alpha * total_forgetting_score + beta * efficiency_gain
    return reward


class ExpertMergingBandit:
    def __init__(
        self,
        reward_weights: Dict[str, float],
        exploration_bonus: float = 0.0,
        merge_threshold: float = 0.20,
        freeze_updates: bool = False,
    ):
        self.logger = logging.getLogger(self.__class__.__name__)

        self.weights: Dict[str, float] = {
            "accuracy": max(0.0, float(reward_weights.get("accuracy", 1.0))),
            "forgetting": max(0.0, float(reward_weights.get("forgetting", 0.5))),
            "expert_similarity": max(0.0, float(reward_weights.get("expert_similarity", 1.0))),
            "complexity_penalty": max(0.0, float(reward_weights.get("complexity_penalty", 0.2))),
            "task_count_penalty": max(0.0, float(reward_weights.get("task_count_penalty", 0.0))),
        }
        self.exploration_bonus: float = float(exploration_bonus)
        self.merge_threshold: float = float(merge_threshold)
        self.freeze_updates: bool = bool(freeze_updates)
        self._threshold_lr: float = 0.02
        self._threshold_min: float = 0.3
        self._threshold_max: float = 0.9

        self._step: int = 0
        self._reward_history: List[float] = []
        self._ema: float = 0.1
        self._w_max: float = 10.0

        self.logger.info(
            "🤝 ExpertMergingBandit initialized with weights: %s | "
            "exploration_bonus=%.3f | merge_threshold=%.3f | freeze_updates=%s",
            self.weights,
            self.exploration_bonus,
            self.merge_threshold,
            self.freeze_updates,
        )

    def _score(self, source_context: np.ndarray, interaction_context: np.ndarray) -> float:
        """
        """
        def c01(x):
            try:
                return float(max(0.0, min(1.0, float(x))))
            except Exception:
                return 0.0

        accuracy = c01(source_context[0] if len(source_context) > 0 else 0.0)
        similarity = c01(interaction_context[0] if len(interaction_context) > 0 else 0.0)
        overlap = c01(interaction_context[1] if len(interaction_context) > 1 else 0.0)
        angle_score = c01(interaction_context[2] if len(interaction_context) > 2 else 0.0)
        mixed_drop = c01(interaction_context[3] if len(interaction_context) > 3 else 0.0)
        complexity_term = c01(interaction_context[4] if len(interaction_context) > 4 else 1.0)
        task_count_term = c01(interaction_context[5] if len(interaction_context) > 5 else 0.0)

        merge_signal = 0.4 * similarity + 0.3 * overlap + 0.3 * angle_score

        score = (
            self.weights["accuracy"] * accuracy
            + self.weights["expert_similarity"] * merge_signal
            - self.weights["forgetting"] * mixed_drop
            - self.weights["complexity_penalty"] * complexity_term
            - self.weights["task_count_penalty"] * task_count_term
        )
        score += self.exploration_bonus / (1.0 + self._step)
        return float(score)

    def score(self, source_context: np.ndarray, interaction_context: np.ndarray) -> float:
        return self._score(source_context, interaction_context)

    def get_state(self) -> Dict[str, Any]:
        return {
            "step": int(self._step),
            "weights": {str(k): float(v) for k, v in self.weights.items()},
            "exploration_bonus": float(self.exploration_bonus),
            "merge_threshold": float(self.merge_threshold),
            "ema": float(self._ema),
            "w_max": float(self._w_max),
            "reward_history": [float(r) for r in self._reward_history],
            "threshold_lr": float(self._threshold_lr),
            "threshold_min": float(self._threshold_min),
            "threshold_max": float(self._threshold_max),
            "freeze_updates": bool(self.freeze_updates),
        }

    def explain_score(
        self,
        source_context: np.ndarray,
        interaction_context: np.ndarray,
    ) -> Dict[str, Any]:
        def c01(x: Any) -> float:
            try:
                return float(max(0.0, min(1.0, float(x))))
            except Exception:
                return 0.0

        accuracy = c01(source_context[0] if len(source_context) > 0 else 0.0)
        similarity = c01(interaction_context[0] if len(interaction_context) > 0 else 0.0)
        overlap = c01(interaction_context[1] if len(interaction_context) > 1 else 0.0)
        angle_score = c01(interaction_context[2] if len(interaction_context) > 2 else 0.0)
        mixed_drop = c01(interaction_context[3] if len(interaction_context) > 3 else 0.0)
        complexity_term = c01(interaction_context[4] if len(interaction_context) > 4 else 1.0)
        task_count_term = c01(interaction_context[5] if len(interaction_context) > 5 else 0.0)

        merge_signal = 0.4 * similarity + 0.3 * overlap + 0.3 * angle_score
        exploration_term = float(self.exploration_bonus) / (1.0 + float(self._step))

        terms: Dict[str, float] = {
            "accuracy_term": float(self.weights["accuracy"]) * accuracy,
            "similarity_term": float(self.weights["expert_similarity"]) * float(merge_signal),
            "forgetting_term": -float(self.weights["forgetting"]) * mixed_drop,
            "complexity_term": -float(self.weights["complexity_penalty"]) * complexity_term,
            "task_count_term": -float(self.weights["task_count_penalty"]) * task_count_term,
            "exploration_term": float(exploration_term),
        }
        score = float(sum(terms.values()))
        action = "merge" if score > self.merge_threshold else "keep"
        margin = abs(score - self.merge_threshold)

        dominant_pro = max(
            ("accuracy", terms["accuracy_term"]),
            ("similarity", terms["similarity_term"]),
            key=lambda t: t[1],
        )
        dominant_con = min(
            ("forgetting", terms["forgetting_term"]),
            ("complexity", terms["complexity_term"]),
            ("task_count", terms["task_count_term"]),
            key=lambda t: t[1],
        )

        verdict_parts: List[str] = [f"{action.upper()} (score={score:.3f}, margin={margin:.3f})"]
        verdict_parts.append(f"top pro: {dominant_pro[0]}={dominant_pro[1]:+.3f}")
        if dominant_con[1] < -0.01:
            verdict_parts.append(f"top con: {dominant_con[0]}={dominant_con[1]:+.3f}")
        verdict = " | ".join(verdict_parts)

        return {
            "features": {
                "accuracy": float(accuracy),
                "similarity": float(similarity),
                "overlap": float(overlap),
                "angle_score": float(angle_score),
                "mixed_drop": float(mixed_drop),
                "complexity_term": float(complexity_term),
                "task_count_term": float(task_count_term),
                "merge_signal": float(merge_signal),
            },
            "terms": terms,
            "score": float(score),
            "merge_threshold": float(self.merge_threshold),
            "action": str(action),
            "margin": float(margin),
            "verdict": str(verdict),
        }

    def recommend_action(self, source_context: np.ndarray, interaction_context: np.ndarray) -> str:
        score = self._score(source_context, interaction_context)
        action = "merge" if score > self.merge_threshold else "keep"
        margin = abs(score - self.merge_threshold)
        self.logger.info(
            "Bandit decision: %s (score=%.3f %s %.3f threshold, margin=%.3f, step=%d)",
            action.upper(), score, ">" if action == "merge" else "≤",
            self.merge_threshold, margin, self._step,
        )
        return action

    def update(self, source_context: np.ndarray, interaction_context: np.ndarray, action: str, reward: float) -> None:
        self._step += 1
        self._reward_history.append(float(reward))

        if self.freeze_updates:
            self.logger.info(
                "Bandit update frozen (step %d): action=%s, reward=%.4f | "
                "weights and threshold unchanged",
                self._step,
                action,
                reward,
            )
            return

        lr = 0.05
        acc = float(source_context[0]) if len(source_context) > 0 else 0.0
        sim = float(interaction_context[0]) if len(interaction_context) > 0 else 0.0
        w_acc_new = max(0.0, min(self._w_max, self.weights["accuracy"] + lr * reward * acc))
        w_sim_new = max(0.0, min(self._w_max, self.weights["expert_similarity"] + lr * reward * sim))
        w_forget_new = max(0.0, min(self._w_max, self.weights["forgetting"] + lr * (-reward)))
        w_complex_new = max(0.0, min(self._w_max, self.weights["complexity_penalty"] + lr * (-reward)))
        ema = self._ema
        self.weights["accuracy"] = (1 - ema) * self.weights["accuracy"] + ema * w_acc_new
        self.weights["expert_similarity"] = (1 - ema) * self.weights["expert_similarity"] + ema * w_sim_new
        self.weights["forgetting"] = (1 - ema) * self.weights["forgetting"] + ema * w_forget_new
        self.weights["complexity_penalty"] = (1 - ema) * self.weights["complexity_penalty"] + ema * w_complex_new

        self.exploration_bonus = max(0.0, self.exploration_bonus * 0.995)

        # Adaptive threshold: adjust merge_threshold based on action outcome
        old_threshold = self.merge_threshold
        if action == "merge" and reward > 0:
            # Successful merge → lower threshold (encourage future merges)
            self.merge_threshold -= self._threshold_lr * reward
        elif action == "merge" and reward < 0:
            # Failed merge → raise threshold (discourage future merges)
            self.merge_threshold += self._threshold_lr * abs(reward)
        elif action == "keep" and reward > 0:
            # Successful keep → raise threshold slightly
            self.merge_threshold += self._threshold_lr * reward * 0.5
        elif action == "keep" and reward < 0:
            # Keep was suboptimal → lower threshold slightly
            self.merge_threshold -= self._threshold_lr * abs(reward) * 0.5
        self.merge_threshold = max(self._threshold_min, min(self._threshold_max, self.merge_threshold))

        self.logger.info(
            "Bandit update (step %d): action=%s, reward=%.4f | "
            "w_acc=%.3f, w_sim=%.3f, w_forget=%.3f, w_complex=%.3f | "
            "threshold=%.3f (was %.3f)",
            self._step, action, reward,
            self.weights["accuracy"],
            self.weights["expert_similarity"],
            self.weights["forgetting"],
            self.weights["complexity_penalty"],
            self.merge_threshold, old_threshold,
        )


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)


    SOURCE_EXPERT_DIM = 3
    INTERACTION_DIM = 4
    FEATURE_DIM = 64

    experts_db = {
        0: SimulatedExpert(id=0, accuracy=0.95, confidence=0.98, entropy=0.1,
                           feature_centroid=np.random.rand(FEATURE_DIM),
                           gating_weights_sample=np.random.rand(50)),
        1: SimulatedExpert(id=1, accuracy=0.88, confidence=0.90, entropy=0.3,
                           feature_centroid=None, # Will be set below
                           gating_weights_sample=None),
        2: SimulatedExpert(id=2, accuracy=0.89, confidence=0.91, entropy=0.28,
                           feature_centroid=None,
                           gating_weights_sample=None),
        3: SimulatedExpert(id=3, accuracy=0.92, confidence=0.94, entropy=0.2,
                           feature_centroid=np.random.rand(FEATURE_DIM),
                           gating_weights_sample=np.random.rand(50)),
    }
    base_centroid_1 = np.random.rand(FEATURE_DIM)
    experts_db[1].feature_centroid = base_centroid_1 + np.random.normal(0, 0.05, FEATURE_DIM)
    experts_db[2].feature_centroid = base_centroid_1 + np.random.normal(0, 0.05, FEATURE_DIM)
    base_gating_1 = np.random.rand(50)
    experts_db[1].gating_weights_sample = base_gating_1 + np.random.normal(0, 0.1, 50)
    experts_db[2].gating_weights_sample = base_gating_1 + np.random.normal(0, 0.1, 50)

    merging_bandit = ExpertMergingBandit(
        reward_weights={
            "accuracy": 1.0,
            "forgetting": 0.0,
            "expert_similarity": 1.0,
            "complexity_penalty": 0.1,
        },
        exploration_bonus=2.0,
    )

    num_decisions_to_simulate = 20
    all_expert_ids = list(experts_db.keys())

    for i in range(num_decisions_to_simulate):
        print(f"\n{'='*20} Decision Cycle {i+1}/{num_decisions_to_simulate} {'='*20}")

        source_expert_id = np.random.choice(all_expert_ids)
        source_expert = experts_db[source_expert_id]
        candidate_expert_ids = [eid for eid in all_expert_ids if eid != source_expert_id]

        logger.info(f"Considering what to do with Expert {source_expert_id}. Candidates for merging are {candidate_expert_ids}.")

        source_context = generate_source_expert_context(source_expert)
        candidate_contexts = { "leave": np.zeros(INTERACTION_DIM) }
        for cid in candidate_expert_ids:
            candidate_expert = experts_db[cid]
            action_name = f"merge_with_expert_{cid}"
            candidate_contexts[action_name] = generate_interaction_context(source_expert, candidate_expert)

        selected_action = merging_bandit.recommend_action(source_context, candidate_contexts[f"merge_with_expert_{candidate_expert_ids[0]}"])
        scores = {"merge": 0.0, "leave": 0.0}
        scores_str = ", ".join([f"'{k}': {v:.3f}" for k, v in scores.items()])
        logger.info(f"Bandit scores: {{ {scores_str} }}")

        if selected_action == "keep":
            reward = calculate_reward(None, None, "leave")
            interaction_context_for_update = candidate_contexts["leave"]
        else:
            candidate_id = int(list(candidate_contexts.keys())[1].split('_')[-1])
            candidate_expert = experts_db[candidate_id]
            reward = calculate_reward(source_expert, candidate_expert, "merge")
            interaction_context_for_update = candidate_contexts[f"merge_with_expert_{candidate_id}"]

        logger.info(f"Action '{selected_action}' was chosen, resulting in a calculated reward of {reward:.3f}")

        merging_bandit.update(source_context, interaction_context_for_update, "keep" if selected_action == "keep" else "merge", reward)

    print(f"\n{'='*25} FINAL BANDIT STATISTICS {'='*25}")
    stats = merging_bandit.get_action_statistics()
    print(f"Total Decisions Made: {stats['total_decisions']}")
    print(f"Overall Average Reward: {stats['avg_reward']:.4f}")
    print("\n--- Performance by Action ---")
    sorted_actions = sorted(stats['actions'].items(), key=lambda item: item[1]['selections'], reverse=True)
    for action_id, action_data in sorted_actions:
        print(
            f"  Action: {action_id:<25} | "
            f"Selections: {action_data['selections']:>3} ({action_data['selection_rate'] * 100:>5.1f}%) | "
            f"Avg Reward: {action_data['avg_reward']:>6.3f}"
        )

if __name__ == "__main__":
    main()
