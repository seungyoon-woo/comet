
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from dataclasses import dataclass
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TaskInfo:
    """Information about a specific task."""
    task_id: int
    dataset_name: str
    class_names: List[str]
    num_classes: int

    def __post_init__(self):
        if self.num_classes != len(self.class_names):
            self.num_classes = len(self.class_names)


class TaskHandler:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        prompt_template: Optional[str] = None,
        auto_register_tasks: Optional[bool] = None,
        use_task_identity: Optional[bool] = None,
    ):
        task_config = config.get("task_handler", {}) if config else {}
        self.enabled = task_config.get("enabled", True)
        self.temperature = temperature if temperature is not None else task_config.get("temperature", 100.0)
        self.prompt_template = prompt_template if prompt_template is not None else task_config.get("prompt_template", "a photo of a {}.")
        self.auto_register_tasks = auto_register_tasks if auto_register_tasks is not None else task_config.get("auto_register_tasks", True)
        self.use_task_identity = use_task_identity if use_task_identity is not None else task_config.get("use_task_identity", True)
        self.dataset_templates: Dict[str, str] = task_config.get("dataset_templates", {})
        self.tasks: Dict[int, TaskInfo] = {}
        self.task_name_to_id: Dict[str, int] = {}
        self.current_task_id: Optional[int] = None

        self.task_performance: Dict[int, Dict[str, float]] = defaultdict(dict)
        if self.auto_register_tasks and config:
            self._auto_register_from_config(config)

        logger.info(f"🔧 TaskHandler initialized: enabled={self.enabled}, template='{self.prompt_template}', temp={self.temperature}")

    def _auto_register_from_config(self, config: Dict[str, Any]):
        cl_config = config.get("continual_learning", {})
        datasets = cl_config.get("datasets", [])

        if not datasets:
            logger.warning("No datasets found in continual_learning.datasets for auto-registration")
            return

        for task_id, dataset_name in enumerate(datasets):
            placeholder_classes = [f"{dataset_name.lower()}_class_{i}" for i in range(10)]
            self.register_task(
                task_id=task_id,
                dataset_name=dataset_name,
                class_names=placeholder_classes,
                is_placeholder=True
            )

        logger.info(f"📝 Auto-registered {len(datasets)} tasks from config: {datasets}")

    def register_task(
        self,
        task_id: int,
        dataset_name: str,
        class_names: List[str],
        is_placeholder: bool = False,
    ) -> TaskInfo:
        if not class_names:
            raise ValueError("class_names cannot be empty")

        normalized_class_names = [name.replace("_", " ") for name in class_names]

        task_info = TaskInfo(
            task_id=task_id,
            dataset_name=dataset_name,
            class_names=normalized_class_names,
            num_classes=len(normalized_class_names),
        )

        self.tasks[task_id] = task_info
        self.task_name_to_id[dataset_name] = task_id

        log_msg = f"📝 {'Placeholder-' if is_placeholder else ''}Registered Task {task_id} ({dataset_name}): {len(class_names)} classes"
        logger.info(log_msg)

        return task_info

    def update_task_classes(self, task_id: int, class_names: List[str]) -> TaskInfo:
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not registered")

        normalized_class_names = [name.replace("_", " ") for name in class_names]

        task_info = self.tasks[task_id]
        task_info.class_names = normalized_class_names
        task_info.num_classes = len(normalized_class_names)

        logger.info(f"🔄 Updated Task {task_id} ({task_info.dataset_name}): {len(class_names)} classes")
        return task_info

    def create_task_prompts(
        self,
        task_id: int,
    ) -> List[str]:
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not registered")

        task_info = self.tasks[task_id]
        return self.format_dataset_prompts(task_info.dataset_name, task_info.class_names)

    def get_dataset_template(self, dataset_name: str) -> str:
        try:
            if dataset_name in self.dataset_templates:
                return str(self.dataset_templates[dataset_name])
        except Exception:
            pass

        ds = str(dataset_name)
        try:
            for k, v in (self.dataset_templates or {}).items():
                if str(k).lower() == ds.lower():
                    return str(v)
        except Exception:
            pass

        return str(self.prompt_template)

    def format_class_prompt(self, dataset_name: str, class_name: str) -> str:
        tmpl = self.get_dataset_template(str(dataset_name))
        clean = str(class_name).replace("_", " ").strip()
        try:
            return str(tmpl).format(clean)
        except Exception:
            return f"{tmpl} {clean}".strip()

    def format_dataset_prompts(self, dataset_name: str, class_names: List[str]) -> List[str]:
        return [self.format_class_prompt(str(dataset_name), str(c)) for c in (class_names or [])]

    def classify_with_task_id(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        task_id: int,
        temperature_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        if not self.enabled:
            raise RuntimeError("TaskHandler is disabled in configuration")

        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not registered")

        task_info = self.tasks[task_id]
        effective_temperature = temperature_override if temperature_override is not None else self.temperature

        if hasattr(model, 'zero_shot_classify_with_task_adaptation'):
            results = model.zero_shot_classify_with_task_adaptation(
                images=images,
                class_names=task_info.class_names,
                temperature=effective_temperature,
            )
            probs = results["probs"]
        elif hasattr(model, 'zero_shot_classify'):
            if hasattr(model, 'is_task_incremental') and model.is_task_incremental:
                probs = model.zero_shot_classify(
                    images=images,
                    class_names=task_info.class_names,
                    temperature=effective_temperature,
                    task_id=task_id,
                    use_probability_ensemble=True,
                )
            else:
                probs = model.zero_shot_classify(
                    images=images,
                    class_names=task_info.class_names,
                    temperature=effective_temperature,
                )
        else:
            raise ValueError("Model does not support zero-shot classification")

        predictions = probs.argmax(dim=-1)
        confidences = probs.max(dim=-1)[0]

        return {
            "probs": probs,
            "predictions": predictions,
            "confidences": confidences,
            "task_id": task_id,
            "num_classes": task_info.num_classes,
            "class_names": task_info.class_names,
            "temperature": effective_temperature,
        }

    def zero_shot_classify_task(self, model, images, task_id):
        return self.classify_with_task_id(model, images, task_id)

    def evaluate_continual_sequence(
        self,
        model: torch.nn.Module,
        task_data: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        current_task_id: int,
    ) -> Dict[str, Any]:
        results = {}
        all_accuracies = []
        task_details = []

        logger.info(f"🔍 Evaluating continual sequence up to task {current_task_id}")

        for task_id in range(current_task_id + 1):
            if task_id not in self.tasks or task_id not in task_data:
                continue

            task_info = self.tasks[task_id]
            images, targets = task_data[task_id]

            results_dict = self.classify_with_task_id(
                model=model,
                images=images,
                task_id=task_id,
            )

            correct = (results_dict["predictions"] == targets).sum().item()
            total = targets.size(0)
            accuracy = correct / total * 100 if total > 0 else 0.0

            task_result = {
                "task_id": task_id,
                "dataset_name": task_info.dataset_name,
                "num_classes": task_info.num_classes,
                "accuracy": accuracy,
                "num_samples": total,
                "avg_confidence": results_dict["confidences"].mean().item(),
            }

            results[f"task_{task_id}"] = task_result
            all_accuracies.append(accuracy)
            task_details.append(task_result)

            self.task_performance[task_id]["accuracy"] = accuracy
            self.task_performance[task_id]["confidence"] = task_result["avg_confidence"]

            logger.info(f"     Task {task_id} ({task_info.dataset_name}): {accuracy:.2f}% (conf: {task_result['avg_confidence']:.3f})")

        if all_accuracies:
            results["summary"] = {
                "average_accuracy": np.mean(all_accuracies),
                "std_accuracy": np.std(all_accuracies),
                "min_accuracy": np.min(all_accuracies),
                "max_accuracy": np.max(all_accuracies),
                "num_tasks_evaluated": len(all_accuracies),
                "total_classes": sum(task["num_classes"] for task in task_details),
                "class_distribution": [task["num_classes"] for task in task_details],
            }

            logger.info(f"📊 Summary: Avg={results['summary']['average_accuracy']:.2f}% "
                       f"across {len(all_accuracies)} tasks with {results['summary']['total_classes']} total classes")

        return results

    def demonstrate_dynamic_class_handling(
        self,
        model: torch.nn.Module,
        sample_images: torch.Tensor,
    ) -> Dict[str, Any]:
        if not self.tasks:
            raise ValueError("No tasks registered")

        logger.info(f"🎯 Demonstrating dynamic class handling with {len(self.tasks)} tasks")

        results = {}

        for task_id, task_info in self.tasks.items():
            classification_results = self.classify_with_task_id(
                model=model,
                images=sample_images,
                task_id=task_id,
            )

            top_probs, top_indices = torch.topk(
                classification_results["probs"],
                k=min(3, task_info.num_classes),
                dim=-1
            )

            task_results = {
                "num_classes": task_info.num_classes,
                "class_names": task_info.class_names,
                "top_predictions": [],
            }

            for img_idx in range(sample_images.size(0)):
                img_predictions = []
                for k in range(top_probs.size(1)):
                    class_idx = top_indices[img_idx, k].item()
                    prob = top_probs[img_idx, k].item()
                    class_name = task_info.class_names[class_idx]
                    img_predictions.append({
                        "class_name": class_name,
                        "probability": prob,
                        "class_index": class_idx,
                    })
                task_results["top_predictions"].append(img_predictions)

            results[f"task_{task_id}_{task_info.dataset_name}"] = task_results

        class_counts = [task_info.num_classes for task_info in self.tasks.values()]
        results["summary"] = {
            "num_tasks": len(self.tasks),
            "class_counts": class_counts,
            "min_classes": min(class_counts),
            "max_classes": max(class_counts),
            "total_classes": sum(class_counts),
            "avg_classes": np.mean(class_counts),
            "demonstration": "Same model successfully handled all tasks with different class numbers",
            "prompt_template": self.prompt_template,
        }

        logger.info(f"✅ Dynamic handling demo: {len(self.tasks)} tasks, "
                   f"classes: {min(class_counts)}-{max(class_counts)} per task")

        return results

    def get_task_info(self, task_id: int) -> Optional[TaskInfo]:
        return self.tasks.get(task_id)

    def get_task_by_name(self, dataset_name: str) -> Optional[TaskInfo]:
        task_id = self.task_name_to_id.get(dataset_name)
        return self.tasks.get(task_id) if task_id is not None else None

    def list_tasks(self) -> List[TaskInfo]:
        return list(self.tasks.values())

    def get_performance_summary(self) -> Dict[str, Any]:
        if not self.task_performance:
            return {"message": "No performance data available"}

        accuracies = [perf.get("accuracy", 0) for perf in self.task_performance.values()]
        confidences = [perf.get("confidence", 0) for perf in self.task_performance.values()]

        return {
            "num_tasks": len(self.task_performance),
            "average_accuracy": np.mean(accuracies) if accuracies else 0,
            "std_accuracy": np.std(accuracies) if accuracies else 0,
            "average_confidence": np.mean(confidences) if confidences else 0,
            "task_details": dict(self.task_performance),
            "prompt_template": self.prompt_template,
        }

    def get_configuration_summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "temperature": self.temperature,
            "prompt_template": self.prompt_template,
            "auto_register_tasks": self.auto_register_tasks,
            "use_task_identity": self.use_task_identity,
            "num_registered_tasks": len(self.tasks),
            "registered_datasets": [task.dataset_name for task in self.tasks.values()],
        }

    def __repr__(self) -> str:
        return (
            f"TaskHandler(enabled={self.enabled}, tasks={len(self.tasks)}, "
            f"temperature={self.temperature}, template='{self.prompt_template}')"
        )
