"""Teacher model implementation for continual learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from typing import Dict, Any, Optional, List, Tuple, Union
import logging

from src.data.simple_tokenizer import get_simple_tokenizer
from src.comet.utils.gpu_memory import allocate_gpu_memory_safely, clear_gpu_memory, GPUMemoryManager, handle_oom_error


logger = logging.getLogger(__name__)


class TeacherModel(nn.Module):
    def __init__(self, config: Dict[str, Any], model_name: str, device: Optional[torch.device] = None, freeze_parameters: bool = True):
        super().__init__()
        self.config = config
        self.model_name = model_name

        self._init_config()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.freeze_parameters = freeze_parameters

        self._load_model_and_processor()
        self._init_tokenizer()

        if self.freeze_parameters:
            self.freeze_model_parameters()
        else:
            self.unfreeze_model_parameters()

    def _init_config(self) -> None:
        teacher_config = self.config['teacher']
        self.pretrained = teacher_config['pretrained']
        self.cache_dir = teacher_config['cache_dir']
        self.prompt_template = "a photo of a {}."
        logger.info("Teacher model configuration loaded.")

    def _load_model_and_processor(self) -> None:
        model_name_for_loading = self.model_name
        model_name_for_loading += '-quickgelu'

        with GPUMemoryManager(clear_on_enter=True, max_memory_fraction=0.9):
            try:
                model, _, val_preprocess = open_clip.create_model_and_transforms(
                    model_name_for_loading,
                    pretrained=self.pretrained,
                    cache_dir=self.cache_dir,
                    device='cpu',
                )
                self.model = allocate_gpu_memory_safely(model, self.device, max_retries=3)
                logger.info(f"Successfully allocated {model_name_for_loading} to {self.device}")
            except torch.cuda.OutOfMemoryError as e:
                logger.error(f"Failed to load model on GPU after retries: {e}")
                logger.info("Falling back to CPU...")
                model, _, val_preprocess = open_clip.create_model_and_transforms(
                    model_name_for_loading,
                    pretrained=self.pretrained,
                    cache_dir=self.cache_dir,
                    device='cpu',
                )
                self.model = model
                self.device = torch.device('cpu')

        from src.data import get_clip_transforms
        clip_transforms = get_clip_transforms()
        self.preprocess = clip_transforms["val"]

        try:
            self.embed_dim = self.model.text.embed_dim
        except AttributeError:
            logger.warning("Could not determine embed_dim from model, defaulting to 512.")
            self.embed_dim = 512

        logger.info(f"Teacher model '{model_name_for_loading}' loaded successfully on {self.device}.")
        logger.info(f"Embedding dimension dynamically set to {self.embed_dim}.")

    def _init_tokenizer(self) -> None:
        self.tokenizer = get_simple_tokenizer(context_length=77)
        self.context_length = self.tokenizer.context_length
        self.vocab_size = len(self.tokenizer.encoder)
        logger.info("Using SimpleTokenizer for consistent text encoding.")

    def freeze_model_parameters(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def unfreeze_model_parameters(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = True
        self.model.train()

    def get_preprocessing_transforms(self):
        return self.preprocess

    @handle_oom_error
    def encode_image(
        self,
        images: torch.Tensor,
        layer_indices: Optional[List[int]] = None,
        return_features: bool = False,
        return_intermediate_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        images = images.to(self.device)

        outputs = {}
        context = torch.no_grad() if self.freeze_parameters else torch.enable_grad()

        with context:
            if layer_indices is not None:
                try:
                    attention_result = self.extract_vision_attention(images, layer_indices)
                    if isinstance(attention_result, dict):
                        outputs['vision_attentions'] = attention_result
                    else:
                        outputs['vision_attentions'] = {f'layer_{layer_indices[0]}': attention_result}
                except Exception as e:
                    logger.error(f"TeacherModel: Failed to extract vision attention: {e}")

            if return_intermediate_features:
                intermediate_features = self._extract_vision_intermediate_features(images)
                if intermediate_features:
                    outputs['intermediate_features'] = intermediate_features

            image_features = self.model.encode_image(images, normalize=False)
            image_embeds = F.normalize(image_features, dim=-1)
            outputs['embedding'] = image_embeds

            if return_features:
                outputs['features'] = image_features

        return outputs

    def encode_text(
        self,
        texts: List[str],
        use_template: bool = True,
        layer_indices: Optional[List[int]] = None,
        return_features: bool = False,
        return_intermediate_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        if use_template:
            prompts = [self.prompt_template.format(name.replace("_", " ")) for name in texts]
        else:
            prompts = texts

        tokens = self.tokenizer.tokenize(prompts).to(self.device)

        outputs = {}
        context = torch.no_grad() if self.freeze_parameters else torch.enable_grad()

        with context:
            if layer_indices is None:
                text_features = self.model.encode_text(tokens, normalize=False)
            else:
                try:
                    attention_result = self.extract_text_attention(texts, layer_indices)
                    if isinstance(attention_result, dict):
                        outputs['text_attentions'] = attention_result
                    else:
                        attention_maps = {}
                        for layer_idx in layer_indices:
                            attention_maps[f'layer_{layer_idx}'] = attention_result
                        outputs['text_attentions'] = attention_maps

                except Exception as e:
                    logger.error(f"TeacherModel: Failed to extract text attention: {e}")
                    outputs['text_attentions'] = {}

                text_features = self.model.encode_text(tokens, normalize=False)

            if return_intermediate_features:
                intermediate_features = self._extract_text_intermediate_features(texts)
                if intermediate_features:
                    outputs['intermediate_features'] = intermediate_features

            text_embeds = F.normalize(text_features, dim=-1)
            outputs['embedding'] = text_embeds

            if return_features:
                outputs['features'] = text_features

        return outputs

    def forward(
        self,
        images: torch.Tensor,
        texts: Optional[List[str]] = None,
        use_template: bool = True,
        output_attentions: bool = False,
        vision_layer_indices: Optional[List[int]] = None,
        text_layer_indices: Optional[List[int]] = None,
        return_intermediate_features: bool = True,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:

        if output_attentions and vision_layer_indices is None:
            vision_layer_indices = list(range(len(self.model.visual.transformer.resblocks)))

        image_outputs = self.encode_image(
            images,
            return_features=True,
            layer_indices=vision_layer_indices if output_attentions else None,
            return_intermediate_features=return_intermediate_features
        )

        outputs = {
            "image_features": image_outputs['features'],
            "image_embeds": image_outputs['embedding'],
        }
        if 'vision_attentions' in image_outputs:
            outputs["vision_attentions"] = image_outputs['vision_attentions']

        if 'intermediate_features' in image_outputs:
            outputs['image_intermediate_features'] = image_outputs['intermediate_features']

        if texts is not None:
            if output_attentions and text_layer_indices is None:
                text_layer_indices = list(range(len(self.model.transformer.resblocks)))

            text_outputs = self.encode_text(
                texts,
                use_template=use_template,
                return_features=True,
                layer_indices=text_layer_indices if output_attentions else None,
                return_intermediate_features=return_intermediate_features
            )

            text_embeds = text_outputs['embedding']
            outputs.update({
                "text_features": text_outputs['features'],
                "text_embeds": text_embeds,
            })
            if 'text_attentions' in text_outputs:
                outputs["text_attentions"] = text_outputs['text_attentions']

            if 'intermediate_features' in text_outputs:
                outputs['text_intermediate_features'] = text_outputs['intermediate_features']

            image_embeds = outputs["image_embeds"]
            logit_scale = self.model.logit_scale.exp().clamp(0, 100)

            logits_per_image = logit_scale * image_embeds @ text_embeds.t()
            logits_per_text = logits_per_image.t()
            teacher_probs = F.softmax(logits_per_image, dim=-1)

            outputs.update({
                "logits_per_image": logits_per_image,
                "logits_per_text": logits_per_text,
                "teacher_probs": teacher_probs,
                "logit_scale": logit_scale,
            })

        return outputs

    def zero_shot_classify(
        self,
        images: torch.Tensor,
        texts: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        use_template: bool = True,
        output_attentions: bool = True,
        vision_layer_indices: Optional[List[int]] = None,
        text_layer_indices: Optional[List[int]] = None,
        return_intermediate_features: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if texts is not None and class_names is not None:
            raise ValueError("Cannot specify both 'texts' and 'class_names'. Use 'texts' for general usage.")

        if texts is None and class_names is None:
            raise ValueError("Must specify either 'texts' or 'class_names'")

        text_inputs = texts if texts is not None else class_names

        if not text_inputs:
            raise ValueError("Text inputs cannot be empty")

        context = torch.no_grad() if self.freeze_parameters else torch.enable_grad()

        with context:
            image_outputs = self.encode_image(
                images,
                return_intermediate_features=return_intermediate_features
            )
            image_embeds = image_outputs['embedding']

            text_outputs = self.encode_text(
                text_inputs,
                use_template=use_template,
                return_intermediate_features=return_intermediate_features
            )
            text_embeds = text_outputs['embedding']

            similarity_scores = image_embeds @ text_embeds.t()  # Shape: [B, N]

            if temperature is not None:
                scaling_factor = temperature
            else:
                scaling_factor = self.model.logit_scale.exp().clamp(0, 100)

            logits = scaling_factor * similarity_scores
            probs = F.softmax(logits, dim=-1)

        outputs: Dict[str, torch.Tensor] = {
            'image_embeds': image_embeds,
            'text_embeds': text_embeds,
            'probs': probs,
            'logits': logits,
            'logit_scale': scaling_factor,
            'logit_scale_cross_modal': scaling_factor,
        }

        if 'intermediate_features' in image_outputs:
            outputs['image_intermediate_features'] = image_outputs['intermediate_features']
        if 'intermediate_features' in text_outputs:
            outputs['text_intermediate_features'] = text_outputs['intermediate_features']

        if output_attentions:
            try:
                vision_attn = self.extract_vision_attention(images, layer_indices=vision_layer_indices)
                outputs['vision_attentions'] = {'layer_last': vision_attn} if not isinstance(vision_attn, dict) else vision_attn
            except Exception as e:
                logger.debug(f"TeacherModel.zero_shot_classify: vision attention extraction failed: {e}")

            try:
                use_texts = texts if texts is not None else class_names
                if use_texts is not None:
                    text_attn = self.extract_text_attention(use_texts, layer_indices=text_layer_indices)
                    outputs['text_attentions'] = {'layer_last': text_attn} if not isinstance(text_attn, dict) else text_attn
            except Exception as e:
                logger.debug(f"TeacherModel.zero_shot_classify: text attention extraction failed: {e}")

        return outputs

    def compute_loss(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        class_names: List[str],
        use_template: bool = True,
    ) -> Dict[str, torch.Tensor]:

        if not class_names:
            raise ValueError("class_names cannot be empty for loss computation.")

        image_outputs = self.encode_image(images, return_features=True)
        text_outputs = self.encode_text(
            class_names, use_template=use_template, return_features=True
        )

        image_embeds = image_outputs['embedding']
        text_embeds = text_outputs['embedding']

        logit_scale = self.model.logit_scale.exp().clamp(0, 100)
        logits_per_image = logit_scale * image_embeds @ text_embeds.t()

        task_loss = F.cross_entropy(logits_per_image, targets)

        return {
            "loss": task_loss,
            "logits_per_image": logits_per_image,
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "image_features": image_outputs.get('features'),
            "text_features": text_outputs.get('features'),
        }

    def adapt_to_task(
        self,
        class_names: List[str],
    ) -> None:

        if not class_names:
            raise ValueError("class_names must be a non-empty list to adapt to a task.")

        num_classes = len(class_names)
        logger.info(f"🔄 Adapting model to a new task...")
        logger.info(f"   - Number of classes: {num_classes}")
        logger.info(f"   - Class examples: {class_names[:3]}{'...' if num_classes > 3 else ''}")

        self.current_task_classes = class_names
        logger.info(f"✅ Model adapted successfully.")

    def extract_vision_attention(
        self,
        images: torch.Tensor,
        layer_indices: Optional[List[int]] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        try:
            if not hasattr(self.model, 'visual'):
                raise ValueError(f"TeacherModel only supports OpenCLIP models with visual attribute")

            return self._extract_openclip_vision_attention(self.model.visual, images, layer_indices)
        except Exception as e:
            logger.error(f"Failed to extract vision attention: {e}")
            raise ValueError(f"OpenCLIP vision attention extraction failed: {e}")

    def extract_text_attention(
        self,
        texts: List[str],
        layer_indices: Optional[List[int]] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        try:
            if not hasattr(self.model, 'transformer'):
                raise ValueError(f"TeacherModel only supports OpenCLIP models with transformer attribute")

            return self._extract_openclip_text_attention(texts, layer_indices)
        except Exception as e:
            logger.error(f"Failed to extract text attention: {e}")
            raise ValueError(f"OpenCLIP text attention extraction failed: {e}")

    def _extract_openclip_vision_attention(
        self,
        visual_model: nn.Module,
        images: torch.Tensor,
        layer_indices: Optional[List[int]] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        with torch.no_grad():
            x = visual_model.conv1(images)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = x.permute(0, 2, 1)

            class_embedding = visual_model.class_embedding.to(x.dtype)
            if class_embedding.dim() == 1:
                class_embedding = class_embedding.unsqueeze(0).unsqueeze(0)
            class_embedding = class_embedding.expand(x.shape[0], -1, -1)
            x = torch.cat([class_embedding, x], dim=1)

            x = x + visual_model.positional_embedding.to(x.dtype)
            x = visual_model.ln_pre(x)

            num_layers = len(visual_model.transformer.resblocks)

            if layer_indices is None:
                for i, layer in enumerate(visual_model.transformer.resblocks[:-1]):
                    x = layer(x)
                    if i % 4 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                last_layer = visual_model.transformer.resblocks[-1]
                attn_weights = self._extract_layer_attention_openclip(last_layer, x)

                del x
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return attn_weights

            attention_maps = {}

            for i, layer in enumerate(visual_model.transformer.resblocks):
                if i in layer_indices:
                    attn_weights = self._extract_layer_attention_openclip(layer, x)
                    attention_maps[f'layer_{i}'] = attn_weights

                x = layer(x)
                if i % 4 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del x
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return attention_maps

    def _extract_openclip_text_attention(
        self,
        texts: List[str],
        layer_indices: Optional[List[int]] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.no_grad():
            if hasattr(self, 'prompt_template'):
                prompts = [self.prompt_template.format(name) for name in texts]
            else:
                prompts = texts

            tokens = self.tokenizer.tokenize(prompts).to(self.device)

            x = self.model.token_embedding(tokens)
            x = x + self.model.positional_embedding
            x = x.permute(1, 0, 2)

            num_layers = len(self.model.transformer.resblocks)

            if layer_indices is None:
                for i, layer in enumerate(self.model.transformer.resblocks[:-1]):
                    x = layer(x)
                    if i % 4 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                x = x.permute(1, 0, 2)
                last_layer = self.model.transformer.resblocks[-1]
                attn_weights = self._extract_layer_attention_openclip(last_layer, x)

                token_mask = (tokens != 0).bool()
                key_mask = token_mask.unsqueeze(1).unsqueeze(1)
                attn_weights = attn_weights.masked_fill(~key_mask, 0.0)
                query_mask = token_mask.unsqueeze(1).unsqueeze(-1)
                attn_weights = attn_weights * query_mask

                denom = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                attn_weights = attn_weights / denom

                del x
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return attn_weights

            attention_maps = {}

            for i, layer in enumerate(self.model.transformer.resblocks):
                if i in layer_indices:
                    x_for_attn = x.permute(1, 0, 2)
                    attn_weights = self._extract_layer_attention_openclip(layer, x_for_attn)

                    token_mask = (tokens != 0).bool()
                    key_mask = token_mask.unsqueeze(1).unsqueeze(1)
                    attn_weights = attn_weights.masked_fill(~key_mask, 0.0)
                    query_mask = token_mask.unsqueeze(1).unsqueeze(-1)
                    attn_weights = attn_weights * query_mask

                    denom = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    attn_weights = attn_weights / denom

                    attention_maps[f'layer_{i}'] = attn_weights

                x = layer(x)
                if i % 4 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del x
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return attention_maps

    def _extract_layer_attention_openclip(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        with torch.no_grad():
            if hasattr(layer, 'attn'):
                attn_module = layer.attn

                if hasattr(attn_module, 'in_proj_weight') and hasattr(attn_module, 'num_heads'):
                    num_heads = attn_module.num_heads
                    head_dim = C // num_heads

                    x_norm = layer.ln_1(x) if hasattr(layer, 'ln_1') else x

                    qkv = F.linear(x_norm, attn_module.in_proj_weight, attn_module.in_proj_bias)
                    qkv = qkv.reshape(B, T, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv[0], qkv[1], qkv[2]

                    del qkv, x_norm

                    scale = head_dim ** -0.5
                    attn_weights = (q @ k.transpose(-2, -1)) * scale
                    attn_weights = F.softmax(attn_weights, dim=-1)

                    del q, k, v
                    return attn_weights

            raise ValueError(f"Cannot extract attention from layer type: {type(layer)}")

    def _extract_vision_intermediate_features(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            visual_model = self.model.visual
            x = visual_model.conv1(images)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = x.permute(0, 2, 1)

            class_embedding = visual_model.class_embedding.to(x.dtype)
            if class_embedding.dim() == 1:
                class_embedding = class_embedding.unsqueeze(0).unsqueeze(0)
            class_embedding = class_embedding.expand(x.shape[0], -1, -1)
            x = torch.cat([class_embedding, x], dim=1)

            x = x + visual_model.positional_embedding.to(x.dtype)
            x = visual_model.ln_pre(x)

            num_layers = len(visual_model.transformer.resblocks)
            first_idx = 0
            middle_idx = num_layers // 2
            last_idx = num_layers - 1

            intermediate_features = {}

            for i, layer in enumerate(visual_model.transformer.resblocks):
                x = layer(x)

                if i == first_idx:
                    intermediate_features['first'] = x[:, 0, :].clone()
                elif i == middle_idx:
                    intermediate_features['middle'] = x[:, 0, :].clone()
                elif i == last_idx:
                    intermediate_features['last'] = x[:, 0, :].clone()

            return intermediate_features

    def _extract_text_intermediate_features(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            if hasattr(self, 'prompt_template'):
                prompts = [self.prompt_template.format(name) for name in texts]
            else:
                prompts = texts

            tokens = self.tokenizer.tokenize(prompts).to(self.device)

            x = self.model.token_embedding(tokens)
            x = x + self.model.positional_embedding
            x = x.permute(1, 0, 2)

            num_layers = len(self.model.transformer.resblocks)
            first_idx = 0
            middle_idx = num_layers // 2
            last_idx = num_layers - 1

            intermediate_features = {}

            for i, layer in enumerate(self.model.transformer.resblocks):
                x = layer(x)

                if i == first_idx:
                    x_permuted = x.permute(1, 0, 2)
                    eot_indices = tokens.argmax(dim=-1)
                    batch_indices = torch.arange(x_permuted.size(0), device=x_permuted.device)
                    intermediate_features['first'] = x_permuted[batch_indices, eot_indices].clone()
                elif i == middle_idx:
                    x_permuted = x.permute(1, 0, 2)
                    eot_indices = tokens.argmax(dim=-1)
                    batch_indices = torch.arange(x_permuted.size(0), device=x_permuted.device)
                    intermediate_features['middle'] = x_permuted[batch_indices, eot_indices].clone()
                elif i == last_idx:
                    x_permuted = x.permute(1, 0, 2)
                    eot_indices = tokens.argmax(dim=-1)
                    batch_indices = torch.arange(x_permuted.size(0), device=x_permuted.device)
                    intermediate_features['last'] = x_permuted[batch_indices, eot_indices].clone()

            return intermediate_features

    def __repr__(self) -> str:
        current_task = getattr(self, 'current_task_classes', None)
        task_info = f"{len(current_task)} classes" if current_task else "no task assigned"

        return (
            f"TeacherModel(model_name={self.model_name}, "
            f"current_task={task_info}, "
            f"parameters={self.num_parameters:,}, "
            f"trainable={self.num_trainable_parameters:,}, "
            f"template='{self.prompt_template}')"
        )

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def vision_embed_dim(self) -> int:
        try:
            if hasattr(self.model, 'visual') and hasattr(self.model.visual, 'output_dim'):
                return int(self.model.visual.output_dim)
        except Exception:
            pass
        return int(getattr(self, 'embed_dim', 512))

    @property
    def text_embed_dim(self) -> int:
        try:
            if hasattr(self.model, 'text') and hasattr(self.model.text, 'embed_dim'):
                return int(self.model.text.embed_dim)
        except Exception:
            pass
        return int(getattr(self, 'embed_dim', 512))


class TrainableTeacherModel(TeacherModel):
    """
    A Teacher Model that allows for selectively training either the image or text encoder.

    This model extends the base TeacherModel to support flexible training strategies,
    such as adapting the vision encoder to a new domain while keeping the text
    encoder frozen, or vice-versa.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        model_name: str,
        device: Optional[torch.device] = None,
        teacher_id: Optional[str] = None,
        trainable_modality: str = 'image',
    ) -> None:

        super().__init__(config, model_name, device, freeze_parameters=False)

        self.teacher_id = teacher_id or "trainable_teacher"
        self.trainable_modality: str = "none"

        self.set_trainable_mode(trainable_modality)

    def set_trainable_mode(self, modality: str) -> None:
        if modality not in ['image', 'text']:
            raise ValueError("trainable_modality must be either 'image' or 'text'")

        for param in self.model.parameters():
            param.requires_grad = False

        if modality == 'image':
            for param in self.model.visual.parameters():
                param.requires_grad = True
            logger.info(f"🔓 Unfroze Image Encoder for '{self.teacher_id}'. Text Encoder is FROZEN.")

        elif modality == 'text':
            for param in self.model.text.parameters():
                param.requires_grad = True
            logger.info(f"🔓 Unfroze Text Encoder for '{self.teacher_id}'. Image Encoder is FROZEN.")

        self.model.logit_scale.requires_grad = False

        self.trainable_modality = modality
        self.model.train()

    def forward(
        self,
        images: torch.Tensor,
        texts: Optional[List[str]] = None,
        targets: Optional[torch.Tensor] = None,
        use_template: bool = True,
        output_attentions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        image_outputs = self.encode_image(
            images, return_features=True,
            layer_indices=list(range(len(self.model.visual.transformer.resblocks))) if output_attentions else None
        )
        outputs = {
            "image_features": image_outputs['features'],
            "image_embeds": image_outputs['embedding'],
        }
        if 'attentions' in image_outputs:
            outputs["vision_attention"] = image_outputs['attentions']

        if texts is not None:
            text_outputs = self.encode_text(
                texts, use_template=use_template, return_features=True,
                layer_indices=list(range(len(self.model.transformer.resblocks))) if output_attentions else None
            )
            outputs.update({
                "text_features": text_outputs['features'],
                "text_embeds": text_outputs['embedding'],
            })
            if 'attentions' in text_outputs:
                outputs["text_attention_weights"] = text_outputs['attentions']

            image_embeds = outputs["image_embeds"]
            text_embeds = text_outputs['embedding']
            logit_scale = self.model.logit_scale.exp().clamp(0, 100)
            logits_per_image = logit_scale * image_embeds @ text_embeds.t()
            outputs.update({
                "logits_per_image": logits_per_image,
                "logits_per_text": logits_per_image.t(),
                "logit_scale": logit_scale,
            })

            if targets is not None:
                outputs["loss"] = F.cross_entropy(logits_per_image, targets)

        return outputs

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    @property
    def num_vision_parameters(self) -> int:
        return sum(p.numel() for p in self.model.visual.parameters())

    @property
    def num_text_parameters(self) -> int:
        return sum(p.numel() for p in self.model.text.parameters())

    def __repr__(self) -> str:
        return (
            f"TrainableTeacherModel(id={self.teacher_id}, "
            f"model_name={self.model_name}, "
            f"trainable_modality='{self.trainable_modality}', "
            f"trainable_params={self.num_trainable_parameters:,}, "
            f"total_vision_params={self.num_vision_parameters:,}, "
            f"total_text_params={self.num_text_parameters:,})"
        )
