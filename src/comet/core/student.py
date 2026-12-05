"""Student model implementation for continual learning."""

from typing import Dict, Any, Optional, List, Union
import logging
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import CLIPModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from src.data.simple_tokenizer import get_simple_tokenizer


logger = logging.getLogger(__name__)

class StudentModel(nn.Module):
    def __init__(self, config: Dict[str, Any], model_name: str, device:Optional[torch.device]):
        super().__init__()

        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library not found. Please install: pip install transformers")

        self.config = config
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.prompt_template = "a photo of a {}."
        self.model = CLIPModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        logger.info(f"Student model '{self.model_name}' loaded successfully on {self.device}.")
        num_parameters = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Number of parameters: {num_parameters:,}")

        self.embed_dim = self.model.config.projection_dim
        self.tokenizer = get_simple_tokenizer(context_length=77)
        self.context_length = self.tokenizer.context_length
        self.vocab_size = len(self.tokenizer.encoder)
        logger.info("Using simple tokenizer for consistent text encoding")

        self.vision_layer_indices = self.config['knowledge_distillation']['vision_layer_indices']
        self.text_layer_indices = self.config['knowledge_distillation']['text_layer_indices']

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1/0.07))
        self.logit_scale_cross_modal = nn.Parameter(torch.ones([]) * np.log(1/0.07))

        # Text embedding cache for CI-mode evaluation (avoids re-encoding same prompts per batch)
        self._text_cache_key: Optional[int] = None
        self._text_cache: Optional[Dict[str, Any]] = None

        self.to(self.device)

        from src.data import get_clip_transforms
        clip_transforms = get_clip_transforms()
        self.preprocess = clip_transforms["val"]

        if self.config['student']['freeze_backbone']:
            self.freeze_backbone_parameters()
        else:
            self.unfreeze_all_parameters()

    def train(self, mode: bool = True) -> 'StudentModel':
        if mode:
            self._text_cache_key = None
            self._text_cache = None
        return super().train(mode)

    def freeze_backbone_parameters(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        if hasattr(self, 'logit_scale'):
            self.logit_scale.requires_grad = True
        if hasattr(self, 'logit_scale_cross_modal'):
            self.logit_scale_cross_modal.requires_grad = True
        logger.info("Frozen backbone parameters (keeping logit_scale trainable)")

    def unfreeze_backbone_parameters(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = True
        logger.info("Unfrozen backbone parameters")

    def freeze_all_parameters(self) -> None:
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        logger.info("Frozen all parameters")

    def unfreeze_all_parameters(self) -> None:
        for param in self.parameters():
            param.requires_grad = True
        self.train()
        logger.info("Unfrozen all parameters")

    def get_preprocessing_transforms(self):
        return self.preprocess

    def encode_image(
        self,
        images: torch.Tensor,
        return_features: bool = False,
        return_intermediate_features: bool = False,
        output_attentions: bool = False,
    ) -> Dict[str, Any]:
        images = images.to(self.device)

        try:
            if next(self.model.parameters()).device != images.device:
                self.model.to(images.device)
        except StopIteration:
            pass

        layer_indices = self.vision_layer_indices
        should_output_attentions = bool(output_attentions)
        should_output_hidden_states = return_intermediate_features

        vision_outputs = self.model.vision_model(
            pixel_values=images,
            output_attentions=should_output_attentions,
            output_hidden_states=should_output_hidden_states,
            return_dict=True
        )
        outputs: Dict[str, Any] = {}

        image_embeds = self.model.visual_projection(vision_outputs.pooler_output)
        outputs['embedding'] = F.normalize(image_embeds, p=2, dim=-1)

        if return_features:
            outputs['features'] = image_embeds

        if return_intermediate_features and hasattr(vision_outputs, 'hidden_states') and vision_outputs.hidden_states is not None:
            hidden_states = vision_outputs.hidden_states
            num_layers = len(hidden_states)

            if num_layers > 0:
                intermediate_features = {}
                first_idx = 1 if num_layers > 1 else 0
                middle_idx = num_layers // 2
                last_idx = -1

                for name, idx in [('first', first_idx), ('middle', middle_idx), ('last', last_idx)]:
                    layer_output = hidden_states[idx]
                    if layer_output.dim() == 3:
                        pooled = layer_output[:, 0, :]
                    else:
                        pooled = layer_output
                    intermediate_features[name] = pooled

                outputs['intermediate_features'] = intermediate_features

        if should_output_attentions:
            if hasattr(vision_outputs, 'vision_attentions') or hasattr(vision_outputs, 'attentions'):
                attn = vision_outputs.vision_attentions if hasattr(vision_outputs, 'vision_attentions') else vision_outputs.attentions
                attention_maps = {}
                for layer_idx in layer_indices:
                    if 0 <= layer_idx < len(attn):
                        attention_maps[f'layer_{layer_idx}'] = attn[layer_idx]
                outputs['vision_attentions'] = attention_maps
            else:
                logger.debug("Vision model does not return attention outputs")
                outputs['vision_attentions'] = {}
        else:
            outputs['vision_attentions'] = {}

        return outputs

    def encode_text(
        self,
        texts: List[str],
        use_template: bool = True,
        return_features: bool = False,
        return_intermediate_features: bool = False,
        output_attentions: bool = False,
    ) -> Dict[str, Any]:
        if use_template:
            prompts = [self.prompt_template.format(name.replace("_", " ")) for name in texts]
        else:
            prompts = texts

        layer_indices = self.text_layer_indices

        tokens = self.tokenizer.tokenize(prompts).to(self.device)
        attention_mask = (tokens != 0).long().to(self.device)
        try:
            if next(self.model.parameters()).device != tokens.device:
                self.model.to(tokens.device)
        except StopIteration:
            pass

        should_output_attentions = bool(output_attentions)
        should_output_hidden_states = return_intermediate_features

        text_outputs = self.model.text_model(
            input_ids=tokens,
            attention_mask=attention_mask,
            output_attentions=should_output_attentions,
            output_hidden_states=should_output_hidden_states,
            return_dict=True,
        )

        outputs: Dict[str, Any] = {}

        pooled_output = text_outputs.pooler_output
        text_embeds = self.model.text_projection(pooled_output)
        outputs['embedding'] = F.normalize(text_embeds, p=2, dim=-1)

        if return_features:
            outputs['features'] = text_embeds

        if return_intermediate_features and hasattr(text_outputs, 'hidden_states') and text_outputs.hidden_states is not None:
            hidden_states = text_outputs.hidden_states
            num_layers = len(hidden_states)

            if num_layers > 0:
                intermediate_features = {}
                first_idx = 1 if num_layers > 1 else 0
                middle_idx = num_layers // 2
                last_idx = -1

                for name, idx in [('first', first_idx), ('middle', middle_idx), ('last', last_idx)]:
                    layer_output = hidden_states[idx]
                    if layer_output.dim() == 3:
                        seq_lengths = attention_mask.sum(dim=1) - 1
                        batch_indices = torch.arange(layer_output.size(0), device=layer_output.device)
                        pooled = layer_output[batch_indices, seq_lengths]
                    else:
                        pooled = layer_output
                    intermediate_features[name] = pooled

                outputs['intermediate_features'] = intermediate_features

        if should_output_attentions:
            if hasattr(text_outputs, 'text_attentions') or hasattr(text_outputs, 'attentions'):
                attn = text_outputs.text_attentions if hasattr(text_outputs, 'text_attentions') else text_outputs.attentions
                attention_maps = {}
                for layer_idx in layer_indices:
                    if 0 <= layer_idx < len(attn):
                        attention_maps[f'layer_{layer_idx}'] = attn[layer_idx]
                outputs['text_attentions'] = attention_maps
            else:
                logger.debug("Text model does not return attention outputs")
                outputs['text_attentions'] = {}
        else:
            outputs['text_attentions'] = {}

        return outputs

    def forward(
        self,
        images: torch.Tensor,
        class_names: Optional[List[str]] = None,
        targets: Optional[torch.Tensor] = None,
        use_template: bool = True,
        output_attentions: bool = False,
        return_intermediate_features: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        image_outputs = self.encode_image(
            images,
            return_features=True,
            return_intermediate_features=return_intermediate_features,
            output_attentions=output_attentions,
        )
        outputs = {
            "image_features": image_outputs['features'],
            "image_embeds": image_outputs['embedding'],
        }
        if output_attentions:
            outputs["vision_attentions"] = image_outputs.get('vision_attentions', {})

        if 'intermediate_features' in image_outputs:
            outputs['image_intermediate_features'] = image_outputs['intermediate_features']

        if class_names is not None:
            # Cache text embeddings in eval mode (same class_names across batches)
            cache_key = hash((tuple(class_names), use_template, return_intermediate_features, output_attentions))
            if not self.training and self._text_cache_key == cache_key and self._text_cache is not None:
                text_outputs = self._text_cache
            else:
                text_outputs = self.encode_text(
                    class_names,
                    use_template=use_template,
                    return_features=True,
                    return_intermediate_features=return_intermediate_features,
                    output_attentions=output_attentions,
                )
                if not self.training:
                    self._text_cache_key = cache_key
                    self._text_cache = {}
                    for k, v in text_outputs.items():
                        if isinstance(v, torch.Tensor):
                            self._text_cache[k] = v.detach()
                        elif isinstance(v, dict):
                            self._text_cache[k] = {dk: dv.detach() if isinstance(dv, torch.Tensor) else dv for dk, dv in v.items()}
                        else:
                            self._text_cache[k] = v
            outputs.update({
                "text_features": text_outputs['features'],
                "text_embeds": text_outputs['embedding'],
            })
            if 'text_attentions' in text_outputs:
                if output_attentions:
                    outputs["text_attentions"] = text_outputs.get('text_attentions', {})

            if 'intermediate_features' in text_outputs:
                outputs['text_intermediate_features'] = text_outputs['intermediate_features']

            logit_scale = self.logit_scale.exp().clamp(0, 100)
            image_embeds = outputs["image_embeds"]
            text_embeds = outputs["text_embeds"]
            logits_per_image = logit_scale * image_embeds @ text_embeds.t()
            logits_per_text = logits_per_image.t()
            student_probs = F.softmax(logits_per_image, dim=-1)

            outputs.update({
                "logits_per_image": logits_per_image,
                "logits_per_text": logits_per_text,
                "student_probs": student_probs,
                "probs": student_probs,
                "logit_scale": logit_scale,
                "logit_scale_cross_modal": self.logit_scale_cross_modal.exp().clamp(0, 100),
            })

            if targets is not None:
                loss = F.cross_entropy(logits_per_image, targets)
                outputs["loss"] = loss

        return outputs

    def zero_shot_classify(
        self,
        images: torch.Tensor,
        texts: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        use_template: bool = True,
        output_attentions: bool = False,
        return_intermediate_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        if texts is not None and class_names is not None:
            raise ValueError("Cannot specify both 'texts' and 'class_names'. Use 'texts' for general usage.")

        if texts is None and class_names is None:
            raise ValueError("Must specify either 'texts' or 'class_names'")

        text_inputs = texts if texts is not None else class_names

        if not text_inputs:
            raise ValueError("Text inputs cannot be empty")

        images = images.to(self.device)
        image_outputs = self.encode_image(
            images,
            return_intermediate_features=return_intermediate_features,
            output_attentions=output_attentions,
        )
        image_embeds = image_outputs['embedding']

        # Global-label replay reuses the same large text universe for every image
        # batch. Match ``forward``'s eval-only cache so zero-shot classification
        # does not re-encode identical prompts thousands of times. Each expert owns
        # its cache, and training mode remains completely unchanged.
        cache_key = hash(
            (
                "zero_shot_classify",
                tuple(text_inputs),
                use_template,
                return_intermediate_features,
                output_attentions,
            )
        )
        if (
            not self.training
            and self._text_cache_key == cache_key
            and self._text_cache is not None
        ):
            text_outputs = self._text_cache
        else:
            text_outputs = self.encode_text(
                text_inputs,
                use_template=use_template,
                return_intermediate_features=return_intermediate_features,
                output_attentions=output_attentions,
            )
            if not self.training:
                self._text_cache_key = cache_key
                self._text_cache = {}
                for key, value in text_outputs.items():
                    if isinstance(value, torch.Tensor):
                        self._text_cache[key] = value.detach()
                    elif isinstance(value, dict):
                        self._text_cache[key] = {
                            nested_key: (
                                nested_value.detach()
                                if isinstance(nested_value, torch.Tensor)
                                else nested_value
                            )
                            for nested_key, nested_value in value.items()
                        }
                    else:
                        self._text_cache[key] = value
        text_embeds = text_outputs['embedding']

        similarity_scores = image_embeds @ text_embeds.t()

        if temperature is not None:
            scaling_factor = temperature
        else:
            scaling_factor = self.logit_scale.exp().clamp(0, 100)

        scaled_logits = scaling_factor * similarity_scores
        probs = F.softmax(scaled_logits, dim=-1)

        outputs: Dict[str, torch.Tensor] = {
            'image_embeds': image_embeds,
            'text_embeds': text_embeds,
            'probs': probs,
            'logits': scaled_logits,
            'logit_scale': scaling_factor,
            'logit_scale_cross_modal': self.logit_scale_cross_modal.exp().clamp(0, 100),
        }

        if 'intermediate_features' in image_outputs:
            outputs['image_intermediate_features'] = image_outputs['intermediate_features']
        if 'intermediate_features' in text_outputs:
            outputs['text_intermediate_features'] = text_outputs['intermediate_features']

        if output_attentions:
            try:
                outputs['vision_attentions'] = image_outputs.get('vision_attentions', {})
            except Exception as e:
                logger.debug(f"StudentModel.zero_shot_classify: vision attention extraction failed: {e}")

            try:
                outputs['text_attentions'] = text_outputs.get('text_attentions', {})
            except Exception as e:
                logger.debug(f"StudentModel.zero_shot_classify: text attention extraction failed: {e}")

        return outputs

    def adapt_to_task(
        self,
        class_names: List[str],
    ) -> None:

        if not class_names:
            raise ValueError("class_names must be a non-empty list to adapt to a task.")

        num_classes = len(class_names)
        logger.info("🔄 Adapting model to a new task...")
        logger.info(f"   - Number of classes: {num_classes}")
        logger.info(f"   - Class examples: {class_names[:3]}{'...' if num_classes > 3 else ''}")

        self.current_task_classes = class_names
        logger.info("✅ Model adapted successfully.")

    def extract_vision_attention(
        self,
        images: torch.Tensor,
        layer_indices: Optional[List[int]] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        images = images.to(self.device)
        try:
            if next(self.model.parameters()).device != images.device:
                self.model.to(images.device)
        except StopIteration:
            pass

        vision_outputs = self.model.vision_model(
            pixel_values=images,
            output_attentions=True,
            output_hidden_states=False,
            return_dict=True
        )

        if hasattr(vision_outputs, 'attentions') and vision_outputs.attentions is not None:
            attentions = vision_outputs.attentions
        else:
            raise ValueError("Vision model did not return attention outputs")

        num_layers = len(attentions)

        if layer_indices is None:
            last_attn = attentions[-1]
            del attentions
            del vision_outputs
            return last_attn

        attention_maps = {}
        for layer_idx in layer_indices:
            if 0 <= layer_idx < num_layers:
                attention_maps[f'layer_{layer_idx}'] = attentions[layer_idx]
            elif layer_idx == -1:
                attention_maps[f'layer_{num_layers - 1}'] = attentions[-1]

        del attentions
        del vision_outputs

        return attention_maps

    def extract_text_attention(
        self,
        texts: List[str],
        layer_indices: Optional[List[int]] = None,
        use_template: bool = True
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        if use_template:
            prompts = [self.prompt_template.format(name.replace("_", " ")) for name in texts]
        else:
            prompts = texts

        tokens = self.tokenizer.tokenize(prompts).to(self.device)
        attention_mask = (tokens != 0).long().to(self.device)

        try:
            if next(self.model.parameters()).device != tokens.device:
                self.model.to(tokens.device)
        except StopIteration:
            pass

        text_outputs = self.model.text_model(
            input_ids=tokens,
            attention_mask=attention_mask,
            output_attentions=True,
            output_hidden_states=False,
            return_dict=True
        )

        if hasattr(text_outputs, 'attentions') and text_outputs.attentions is not None:
            attentions = text_outputs.attentions
        else:
            raise ValueError("Text model did not return attention outputs")

        num_layers = len(attentions)

        if layer_indices is None:
            last_attn = attentions[-1]
            del attentions
            del text_outputs
            return last_attn

        attention_maps = {}
        for layer_idx in layer_indices:
            if 0 <= layer_idx < num_layers:
                attention_maps[f'layer_{layer_idx}'] = attentions[layer_idx]
            elif layer_idx == -1:
                attention_maps[f'layer_{num_layers - 1}'] = attentions[-1]

        del attentions
        del text_outputs

        return attention_maps

    @property
    def num_parameters(self) -> int:
        """Get the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        """Get the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        current_task = getattr(self, 'current_task_classes', None)
        task_info = f"{len(current_task)} classes" if current_task else "no task assigned"

        return (
            f"StudentModel(model_name={self.model_name}, "
            f"current_task={task_info}, "
            f"parameters={self.num_parameters:,}, "
            f"trainable={self.num_trainable_parameters:,}, "
            f"template='{self.prompt_template}')"
        )
