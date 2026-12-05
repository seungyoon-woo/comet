import math
from numbers import Integral, Real

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, Any, Optional, List, Tuple, Union
import logging

logger = logging.getLogger(__name__)


def validate_sacred_start_task(value: Any) -> int:
    """Return a normalized non-negative task index for SACED training."""
    error_message = (
        "knowledge_distillation.sacred_start_task must be a finite integer >= 0"
    )
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(error_message)
    if isinstance(value, Integral):
        normalized = int(value)
    else:
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or not numeric_value.is_integer():
            raise ValueError(error_message)
        normalized = int(numeric_value)
    if normalized < 0:
        raise ValueError(error_message)
    return normalized


class BaseDistillationLoss(nn.Module):
    def __init__(self, temperature: float = 2.0, device: torch.device = torch.device('cuda')):
        super().__init__()
        self.temperature = temperature
        self.device = device

        self._head_projection_cache = {}
        self._pca_statistics = {
            'image': {'mean': None, 'components': None, 'n_samples': 0},
            'text': {'mean': None, 'components': None, 'n_samples': 0}
        }
        self._precomputed_pca = {
            'image': {'mean': None, 'components': None, 'eigenvalues': None},
            'text': {'mean': None, 'components': None, 'eigenvalues': None},
            'cross_modal': {'U': None, 'V': None, 'S': None, 'img_mean': None, 'txt_mean': None}
        }

    def forward(
        self,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _prepare_and_validate_inputs(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:

        s_img_embeds = student_outputs["image_embeds"]
        s_txt_embeds = student_outputs["text_embeds"]

        t_img_embeds = teacher_outputs["image_embeds"].to(s_img_embeds.device).detach()
        t_txt_embeds = teacher_outputs["text_embeds"].to(s_txt_embeds.device).detach()

        if s_img_embeds.shape != t_img_embeds.shape:
            raise ValueError(f"Image embedding shape mismatch: student {s_img_embeds.shape} vs teacher {t_img_embeds.shape}")
        if s_txt_embeds.shape != t_txt_embeds.shape:
            raise ValueError(f"Text embedding shape mismatch: student {s_txt_embeds.shape} vs teacher {t_txt_embeds.shape}")

        s_img_embeds = F.normalize(s_img_embeds, dim=-1, p=2)
        s_txt_embeds = F.normalize(s_txt_embeds, dim=-1, p=2)
        t_img_embeds = F.normalize(t_img_embeds, dim=-1, p=2)
        t_txt_embeds = F.normalize(t_txt_embeds, dim=-1, p=2)

        return s_img_embeds, s_txt_embeds, t_img_embeds, t_txt_embeds

    def _compute_distillation_loss(
        self,
        s_img_embeds: torch.Tensor, s_txt_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor, t_txt_embeds: torch.Tensor,
        s_logit_scale: torch.Tensor, t_logit_scale: torch.Tensor,
        use_kl_div: bool = True,
    ) -> torch.Tensor:

        student_logits_i2t = s_logit_scale * s_img_embeds @ s_txt_embeds.t()
        student_logits_t2i = s_logit_scale * s_txt_embeds @ s_img_embeds.t()

        with torch.no_grad():
            teacher_logits_i2t = t_logit_scale * t_img_embeds @ t_txt_embeds.t()
            teacher_logits_t2i = t_logit_scale * t_txt_embeds @ t_img_embeds.t()

        if use_kl_div:
            loss_i2t = F.kl_div(
                F.log_softmax(student_logits_i2t / self.temperature, dim=-1),
                F.softmax(teacher_logits_i2t / self.temperature, dim=-1),
                reduction='batchmean'
            ) * (self.temperature ** 2)
            loss_t2i = F.kl_div(
                F.log_softmax(student_logits_t2i / self.temperature, dim=-1),
                F.softmax(teacher_logits_t2i / self.temperature, dim=-1),
                reduction='batchmean'
            ) * (self.temperature ** 2)
        else:
            loss_i2t = F.cross_entropy(
                student_logits_i2t / self.temperature,
                F.softmax(teacher_logits_i2t / self.temperature, dim=-1),
                reduction='mean'
            ) * (self.temperature ** 2)
            loss_t2i = F.cross_entropy(
                student_logits_t2i / self.temperature,
                F.softmax(teacher_logits_t2i / self.temperature, dim=-1),
                reduction='mean'
            ) * (self.temperature ** 2)

        return loss_i2t, loss_t2i

    def _compute_image_affinity_loss(
        self,
        s_img_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor,
        affinity_temperature: float = 0.1,
    ) -> torch.Tensor:

        student_img_affinity = (s_img_embeds @ s_img_embeds.t()) / affinity_temperature
        with torch.no_grad():
            teacher_img_affinity = (t_img_embeds @ t_img_embeds.t()) / affinity_temperature

        return F.mse_loss(student_img_affinity, teacher_img_affinity)

    def _compute_text_affinity_loss(
        self,
        s_txt_embeds: torch.Tensor,
        t_txt_embeds: torch.Tensor,
        affinity_temperature: float = 0.1,
    ) -> torch.Tensor:

        student_txt_affinity = (s_txt_embeds @ s_txt_embeds.t()) / affinity_temperature
        with torch.no_grad():
            teacher_txt_affinity = (t_txt_embeds @ t_txt_embeds.t()) / affinity_temperature

        return F.mse_loss(student_txt_affinity, teacher_txt_affinity)

    def _compute_cross_modal_affitnity_loss(
        self,
        s_img_embeds: torch.Tensor, s_txt_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor, t_txt_embeds: torch.Tensor,
        student_logit_scale: torch.Tensor, teacher_logit_scale: torch.Tensor,
        cross_affinity_temperature: float = 0.5,
        logit_scale_mode: str = "symmetric",
    ) -> torch.Tensor:

        mode = str(logit_scale_mode).strip().lower()
        if mode == "pre_fix_direction_shared":
            # Submission-era behavior: one shared scale per direction. This is
            # retained only as an explicit experiment control.
            student_to_student_img = student_logit_scale * (s_img_embeds @ s_txt_embeds.t())
            teacher_to_teacher_img = student_logit_scale * (
                t_img_embeds.detach() @ t_txt_embeds.t().detach()
            )
            student_to_student_txt = teacher_logit_scale * (s_txt_embeds @ s_img_embeds.t())
            teacher_to_teacher_txt = teacher_logit_scale * (
                t_txt_embeds.detach() @ t_img_embeds.t().detach()
            )
        elif mode == "symmetric":
            student_to_student_img = student_logit_scale * (s_img_embeds @ s_txt_embeds.t())
            teacher_to_teacher_img = teacher_logit_scale * (
                t_img_embeds.detach() @ t_txt_embeds.t().detach()
            )
            student_to_student_txt = student_logit_scale * (s_txt_embeds @ s_img_embeds.t())
            teacher_to_teacher_txt = teacher_logit_scale * (
                t_txt_embeds.detach() @ t_img_embeds.t().detach()
            )
        else:
            raise ValueError(
                "affinity_distillation.cross_modal.logit_scale_mode must be "
                "'symmetric' or 'pre_fix_direction_shared'"
            )

        loss_img = F.kl_div(
            F.log_softmax(student_to_student_img / cross_affinity_temperature, dim=-1),
            F.softmax(teacher_to_teacher_img / cross_affinity_temperature, dim=-1),
            reduction='batchmean'
        )

        loss_txt = F.kl_div(
            F.log_softmax(student_to_student_txt / cross_affinity_temperature, dim=-1),
            F.softmax(teacher_to_teacher_txt / cross_affinity_temperature, dim=-1),
            reduction='batchmean'
        )

        loss = (loss_img + loss_txt) / 2
        return loss * (cross_affinity_temperature ** 2)

    def _compute_relational_distillation_loss(
        self,
        s_img_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor,
    ) -> torch.Tensor:

        student_img_relational = s_img_embeds @ s_img_embeds.t()
        with torch.no_grad():
            teacher_img_relational = t_img_embeds @ t_img_embeds.t()

        return F.l1_loss(student_img_relational, teacher_img_relational)

    def _compute_whitening_regularization_loss(
        self,
        features: torch.Tensor,
        eps: float = 1e-5,
        center_features: bool = True,
    ) -> torch.Tensor:

        batch_size, feature_dim = features.shape

        if batch_size <= 1:
            return torch.tensor(0.0, device=features.device, dtype=features.dtype)

        original_dtype = features.dtype
        if features.dtype in [torch.bfloat16, torch.float16]:
            features = features.float()

        if center_features:
            features = features - features.mean(dim=0, keepdim=True)

        covariance = (features.t() @ features) / (batch_size - 1)

        identity = torch.eye(feature_dim, device=features.device, dtype=features.dtype)

        whitening_loss = torch.norm(covariance - identity, p='fro') ** 2

        if original_dtype in [torch.bfloat16, torch.float16]:
            whitening_loss = whitening_loss.to(original_dtype)

        return whitening_loss

    def _compute_regularization_distillation_loss(
        self,
        s_img_embeds: torch.Tensor,
        s_txt_embeds: torch.Tensor,
        apply_to_image: bool = True,
        apply_to_text: bool = True,
        eps: float = 1e-5,
        center_features: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        loss_dict = {}
        total_loss = torch.tensor(0.0, device=s_img_embeds.device, dtype=s_img_embeds.dtype)
        count = 0

        if apply_to_image:
            img_whitening_loss = self._compute_whitening_regularization_loss(
                s_img_embeds, eps, center_features
            )
            loss_dict['image_whitening_loss'] = img_whitening_loss
            total_loss += img_whitening_loss
            count += 1

        if apply_to_text:
            txt_whitening_loss = self._compute_whitening_regularization_loss(
                s_txt_embeds, eps, center_features
            )
            loss_dict['text_whitening_loss'] = txt_whitening_loss
            total_loss += txt_whitening_loss
            count += 1

        if count > 0:
            total_loss = total_loss / count

        loss_dict['regularization_loss'] = total_loss

        return total_loss, loss_dict

    def _apply_feature_normalization(
        self,
        embeddings: torch.Tensor,
        normalization_type: str = "l2",
    ) -> torch.Tensor:

        if normalization_type == "l2":
            return F.normalize(embeddings, dim=-1, p=2)
        elif normalization_type == "instance":
            mean = embeddings.mean(dim=-1, keepdim=True)
            std = embeddings.std(dim=-1, keepdim=True)
            return (embeddings - mean) / (std + 1e-6)
        elif normalization_type == "none":
            return embeddings
        else:
            raise ValueError(f"Unsupported normalization type: {normalization_type}. "
                           f"Choose from 'l2', 'instance', or 'none'")

    def _compute_feature_distillation_loss(
        self,
        s_img_embeds: torch.Tensor,
        s_txt_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor,
        t_txt_embeds: torch.Tensor,
        student_outputs: Optional[Dict[str, Any]] = None,
        teacher_outputs: Optional[Dict[str, Any]] = None,
        feature_normalization: str = "l2",
    ) -> torch.Tensor:

        s_img_norm = self._apply_feature_normalization(s_img_embeds, feature_normalization)
        s_txt_norm = self._apply_feature_normalization(s_txt_embeds, feature_normalization)
        t_img_norm = self._apply_feature_normalization(t_img_embeds.detach(), feature_normalization)
        t_txt_norm = self._apply_feature_normalization(t_txt_embeds.detach(), feature_normalization)

        image_feature_loss = F.mse_loss(s_img_norm, t_img_norm)
        text_feature_loss = F.mse_loss(s_txt_norm, t_txt_norm)
        total_loss = (image_feature_loss + text_feature_loss) / 2

        has_intermediate = (student_outputs is not None and teacher_outputs is not None and
                           ('image_intermediate_features' in student_outputs or
                            'text_intermediate_features' in student_outputs))
        has_intermediate = False

        if has_intermediate:
            s_img_inter = student_outputs.get('image_intermediate_features', {})
            t_img_inter = teacher_outputs.get('image_intermediate_features', {})
            s_txt_inter = student_outputs.get('text_intermediate_features', {})
            t_txt_inter = teacher_outputs.get('text_intermediate_features', {})

            intermediate_losses = []

            for layer_name in ['first', 'middle', 'last']:
                if layer_name in s_img_inter and layer_name in t_img_inter:
                    s_feat = s_img_inter[layer_name]
                    t_feat = t_img_inter[layer_name].detach()

                    if s_feat.shape != t_feat.shape:
                        if s_feat.shape[-1] != t_feat.shape[-1]:
                            proj_key = f'vision_{layer_name}'
                            if proj_key not in self._head_projection_cache:
                                self._head_projection_cache[proj_key] = nn.Linear(
                                    s_feat.shape[-1], t_feat.shape[-1], bias=False
                                ).to(s_feat.device)
                            s_feat = self._head_projection_cache[proj_key](s_feat)

                    intermediate_losses.append(F.mse_loss(s_feat, t_feat))

            for layer_name in ['first', 'middle', 'last']:
                if layer_name in s_txt_inter and layer_name in t_txt_inter:
                    s_feat = s_txt_inter[layer_name]
                    t_feat = t_txt_inter[layer_name].detach()

                    if s_feat.shape != t_feat.shape:
                        if s_feat.shape[-1] != t_feat.shape[-1]:
                            proj_key = f'text_{layer_name}'
                            if proj_key not in self._head_projection_cache:
                                self._head_projection_cache[proj_key] = nn.Linear(
                                    s_feat.shape[-1], t_feat.shape[-1], bias=False
                                ).to(s_feat.device)
                            s_feat = self._head_projection_cache[proj_key](s_feat)

                    intermediate_losses.append(F.mse_loss(s_feat, t_feat))

            if intermediate_losses:
                intermediate_loss = sum(intermediate_losses)
                num_layers = len(intermediate_losses)
                total_loss = total_loss + intermediate_loss / num_layers

        return total_loss

    def _compute_orthogonal_projection_distillation_loss(
        self,
        s_img_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor,
        s_txt_embeds: torch.Tensor,
        t_txt_embeds: torch.Tensor,
        k: int = 64,
        regularization_weight: float = 0.1,
        modality_weight: float = 0.5,
        modality: str = 'both',
        use_moving_average: bool = True,
        enforce_orthogonality: bool = True,
        use_precomputed_pca: bool = True,
        use_eigenvalue_weighting: bool = True,
        projection_loss_type: str = 'mse',
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:

        info = {
            "k": k,
            "modality": modality,
        }

        total_loss = torch.tensor(0.0, device=s_img_embeds.device)

        def _project_and_regularize(
            s_embeds: torch.Tensor,
            t_embeds: torch.Tensor,
            principal_components: torch.Tensor,
            mean: torch.Tensor,
            regularization_weight: float,
            eigenvalues: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B_local, _ = t_embeds.shape
            k_local = principal_components.shape[1]

            t_centered_local = t_embeds - mean
            s_centered_local = s_embeds - mean.detach()

            t_proj_local = t_centered_local @ principal_components
            s_proj_local = s_centered_local @ principal_components.detach()

            weights = None
            if use_eigenvalue_weighting and eigenvalues is not None:
                if eigenvalues.shape[0] >= k_local:
                    valid_eigenvalues = eigenvalues[:k_local]
                    if valid_eigenvalues.sum() > 0:
                        weights = valid_eigenvalues / valid_eigenvalues.sum() * k_local
                        weights = weights.view(1, -1) # [1, k]

            if projection_loss_type == 'cosine':
                s_norm = F.normalize(s_proj_local, dim=-1, eps=1e-6)
                t_norm = F.normalize(t_proj_local.detach(), dim=-1, eps=1e-6)

                diff = s_norm - t_norm
                squared_diff = diff.pow(2)

                if weights is not None:
                    squared_diff = squared_diff * weights

                proj_loss_local = squared_diff.mean()
            else:
                diff = s_proj_local - t_proj_local.detach()
                squared_diff = diff.pow(2)

                if weights is not None:
                    squared_diff = squared_diff * weights

                proj_loss_local = squared_diff.mean()

            ortho_loss_local = torch.tensor(0.0, device=s_embeds.device)
            if regularization_weight > 0 and k_local > 0 and B_local > k_local:
                s_cov_local = (s_centered_local.t() @ s_centered_local) / (B_local - 1)
                s_cov_proj_local = principal_components.t() @ s_cov_local @ principal_components
                off_diag_mask_local = ~torch.eye(
                    k_local, dtype=torch.bool, device=s_cov_proj_local.device
                )
                ortho_loss_local = (s_cov_proj_local[off_diag_mask_local] ** 2).mean()

            return proj_loss_local, ortho_loss_local, t_proj_local, s_proj_local

        if modality in ['image', 'both']:
            B, D = t_img_embeds.shape
            k_img = min(k, B, D)
            img_eigenvalues = None

            if use_precomputed_pca and self._precomputed_pca['image']['mean'] is not None:
                t_img_mean = self._precomputed_pca['image']['mean'].to(t_img_embeds.device)
                all_components = self._precomputed_pca['image']['components'].to(t_img_embeds.device)
                img_principal_components = all_components[:, :k_img]

                eigenvalues = self._precomputed_pca['image']['eigenvalues'].to(t_img_embeds.device)
                img_total_variance = eigenvalues.sum()
                img_explained_variance_precomputed = eigenvalues[:k_img].sum() / img_total_variance
                img_eigenvalues = eigenvalues
            elif use_moving_average:
                t_img_mean, all_components = self._update_pca_statistics(t_img_embeds, 'image')
                img_principal_components = all_components[:, :k_img]
                if 'eigenvalues' in self._pca_statistics['image'] and self._pca_statistics['image']['eigenvalues'] is not None:
                     img_eigenvalues = self._pca_statistics['image']['eigenvalues'].to(t_img_embeds.device)
            else:
                original_dtype = t_img_embeds.dtype

                if t_img_embeds.dtype in [torch.bfloat16, torch.float16]:
                    t_img_embeds = t_img_embeds.float()

                t_img_mean = t_img_embeds.mean(dim=0, keepdim=True)
                t_img_centered = t_img_embeds - t_img_mean

                U_img, S_img, _ = torch.svd(t_img_centered.t())
                img_principal_components = U_img[:, :k_img]
                img_principal_components = torch.linalg.qr(img_principal_components)[0]
                img_eigenvalues = S_img.pow(2)

                if original_dtype in [torch.bfloat16, torch.float16]:
                    t_img_mean = t_img_mean.to(original_dtype)
                    img_principal_components = img_principal_components.to(original_dtype)
                    S_img = S_img.to(original_dtype)
                    if img_eigenvalues is not None:
                        img_eigenvalues = img_eigenvalues.to(original_dtype)

            if enforce_orthogonality and k_img < D:
                img_principal_components = img_principal_components.t()  # [k, D]
                img_principal_components = self._enforce_row_orthogonality(img_principal_components)
                img_principal_components = img_principal_components.t()  # [D, k]

            img_projection_loss, img_orthogonality_loss, _, _ = _project_and_regularize(
                s_img_embeds,
                t_img_embeds,
                principal_components=img_principal_components,
                mean=t_img_mean,
                regularization_weight=regularization_weight,
                eigenvalues=img_eigenvalues
            )

            img_total_loss = img_projection_loss + regularization_weight * img_orthogonality_loss

            if use_precomputed_pca and self._precomputed_pca['image']['mean'] is not None:
                img_explained_variance = img_explained_variance_precomputed
            elif use_moving_average:
                img_explained_variance = torch.tensor(0.9, device=s_img_embeds.device)
            else:
                img_total_variance = S_img[:min(len(S_img), D)].pow(2).sum()
                img_explained_variance = S_img[:k_img].pow(2).sum() / img_total_variance

            info.update({
                "image_projection_loss": img_projection_loss.item(),
                "image_orthogonality_loss": img_orthogonality_loss.item(),
                "image_explained_variance_ratio": img_explained_variance.item(),
                "original_dim": D,
            })
        else:
            img_total_loss = torch.tensor(0.0, device=s_img_embeds.device)
            img_projection_loss = torch.tensor(0.0, device=s_img_embeds.device)
            img_orthogonality_loss = torch.tensor(0.0, device=s_img_embeds.device)
            img_explained_variance = torch.tensor(0.0, device=s_img_embeds.device)

        if modality in ['text', 'both']:
            B_txt, D_txt = t_txt_embeds.shape
            k_txt = min(k, B_txt, D_txt)
            txt_eigenvalues = None

            if use_precomputed_pca and self._precomputed_pca['text']['mean'] is not None:
                t_txt_mean = self._precomputed_pca['text']['mean'].to(t_txt_embeds.device)
                all_txt_components = self._precomputed_pca['text']['components'].to(
                    t_txt_embeds.device
                )
                txt_principal_components = all_txt_components[:, :k_txt]

                txt_eigenvalues = self._precomputed_pca['text']['eigenvalues'].to(t_txt_embeds.device)
                txt_total_variance = txt_eigenvalues.sum()
                txt_explained_variance_precomputed = txt_eigenvalues[:k_txt].sum() / txt_total_variance
            elif use_moving_average:
                t_txt_mean, all_txt_components = self._update_pca_statistics(t_txt_embeds, 'text')
                txt_principal_components = all_txt_components[:, :k_txt]
                if 'eigenvalues' in self._pca_statistics['text'] and self._pca_statistics['text']['eigenvalues'] is not None:
                     txt_eigenvalues = self._pca_statistics['text']['eigenvalues'].to(t_txt_embeds.device)
            else:
                original_txt_dtype = t_txt_embeds.dtype

                if t_txt_embeds.dtype in [torch.bfloat16, torch.float16]:
                    t_txt_embeds = t_txt_embeds.float()

                t_txt_mean = t_txt_embeds.mean(dim=0, keepdim=True)
                t_txt_centered = t_txt_embeds - t_txt_mean

                U_txt, S_txt, _ = torch.svd(t_txt_centered.t())
                txt_principal_components = U_txt[:, :k_txt]
                txt_principal_components = torch.linalg.qr(txt_principal_components)[0]
                txt_eigenvalues = S_txt.pow(2)

                if original_txt_dtype in [torch.bfloat16, torch.float16]:
                    t_txt_mean = t_txt_mean.to(original_txt_dtype)
                    txt_principal_components = txt_principal_components.to(original_txt_dtype)
                    S_txt = S_txt.to(original_txt_dtype)
                    if txt_eigenvalues is not None:
                        txt_eigenvalues = txt_eigenvalues.to(original_txt_dtype)

            if enforce_orthogonality and k_txt < D_txt:
                txt_principal_components = txt_principal_components.t()  # [k, D]
                txt_principal_components = self._enforce_row_orthogonality(txt_principal_components)
                txt_principal_components = txt_principal_components.t()  # [D, k]

            txt_projection_loss, txt_orthogonality_loss, _, _ = _project_and_regularize(
                s_txt_embeds,
                t_txt_embeds,
                principal_components=txt_principal_components,
                mean=t_txt_mean,
                regularization_weight=regularization_weight,
                eigenvalues=txt_eigenvalues
            )

            txt_total_loss = txt_projection_loss + regularization_weight * txt_orthogonality_loss

            if use_precomputed_pca and self._precomputed_pca['text']['mean'] is not None:
                txt_explained_variance = txt_explained_variance_precomputed
            elif use_moving_average:
                txt_explained_variance = torch.tensor(0.9, device=s_txt_embeds.device)
            else:
                txt_total_variance = S_txt[:min(len(S_txt), D_txt)].pow(2).sum()
                txt_explained_variance = S_txt[:k_txt].pow(2).sum() / txt_total_variance

            info.update({
                "text_projection_loss": txt_projection_loss.item(),
                "text_orthogonality_loss": txt_orthogonality_loss.item(),
                "text_explained_variance_ratio": txt_explained_variance.item(),
            })
        else:
            txt_total_loss = torch.tensor(0.0, device=s_img_embeds.device)
            txt_projection_loss = torch.tensor(0.0, device=s_img_embeds.device)
            txt_orthogonality_loss = torch.tensor(0.0, device=s_img_embeds.device)
            txt_explained_variance = torch.tensor(0.0, device=s_img_embeds.device)

        if modality == 'image':
            total_loss = img_total_loss
            info.update({
                "projection_loss": img_projection_loss.item(),
                "orthogonality_loss": img_orthogonality_loss.item(),
                "explained_variance_ratio": img_explained_variance.item(),
            })
        elif modality == 'text':
            total_loss = txt_total_loss
            info.update({
                "projection_loss": txt_projection_loss.item(),
                "orthogonality_loss": txt_orthogonality_loss.item(),
                "explained_variance_ratio": txt_explained_variance.item(),
            })
        else:
            total_loss = modality_weight * img_total_loss + (1 - modality_weight) * txt_total_loss
            info.update({
                "projection_loss": modality_weight * img_projection_loss.item() + (1 - modality_weight) * txt_projection_loss.item(),
                "orthogonality_loss": modality_weight * img_orthogonality_loss.item() + (1 - modality_weight) * txt_orthogonality_loss.item(),
                "explained_variance_ratio": modality_weight * img_explained_variance.item() + (1 - modality_weight) * txt_explained_variance.item(),
                "modality_weight": modality_weight,
            })

        return total_loss, info

    def _compute_cross_modal_orthogonal_projection_loss(
        self,
        s_img_embeds: torch.Tensor,
        t_img_embeds: torch.Tensor,
        s_txt_embeds: torch.Tensor,
        t_txt_embeds: torch.Tensor,
        k: int = 64,
        regularization_weight: float = 0.1,
        alignment_ratio: float = 0.5,
        use_precomputed: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:

        B_img = t_img_embeds.shape[0]
        B_txt = t_txt_embeds.shape[0]

        if B_img != B_txt:
            t_img_norm = F.normalize(t_img_embeds, p=2, dim=-1)  # [B_img, D]
            t_txt_norm = F.normalize(t_txt_embeds, p=2, dim=-1)  # [B_txt, D]
            s_txt_norm = F.normalize(s_txt_embeds, p=2, dim=-1)  # [B_txt, D]

            similarity = t_img_norm @ t_txt_norm.t()  # [B_img, B_txt]
            best_text_indices = similarity.argmax(dim=1)  # [B_img]

            t_txt_embeds = t_txt_embeds[best_text_indices]  # [B_img, D_txt]
            s_txt_embeds = s_txt_embeds[best_text_indices]  # [B_img, D_txt]

        B = t_img_embeds.shape[0]

        if use_precomputed and self._precomputed_pca['cross_modal']['U'] is not None:
            U_k = self._precomputed_pca['cross_modal']['U'].to(t_img_embeds.device)
            V_k = self._precomputed_pca['cross_modal']['V'].to(t_txt_embeds.device)
            S_k = self._precomputed_pca['cross_modal']['S'].to(t_img_embeds.device)
            t_img_mean = self._precomputed_pca['cross_modal']['img_mean'].to(t_img_embeds.device)
            t_txt_mean = self._precomputed_pca['cross_modal']['txt_mean'].to(t_txt_embeds.device)

            current_k = min(k, U_k.shape[1], V_k.shape[1])
            U_k = U_k[:, :current_k]
            V_k = V_k[:, :current_k]
            S_k = S_k[:current_k]
            k = current_k

            total_variance = S_k.sum()
        else:
            original_dtype = t_img_embeds.dtype

            t_img_for_svd = t_img_embeds.float()
            t_txt_for_svd = t_txt_embeds.float()

            t_img_mean = t_img_for_svd.mean(dim=0, keepdim=True)
            t_txt_mean = t_txt_for_svd.mean(dim=0, keepdim=True)
            t_img_centered = t_img_for_svd - t_img_mean
            t_txt_centered = t_txt_for_svd - t_txt_mean

            cross_cov = (t_img_centered.t() @ t_txt_centered) / (B - 1)
            cross_cov = cross_cov.float()

            U, S, Vh = torch.linalg.svd(cross_cov, full_matrices=False)
            V = Vh.t()

            k = min(k, U.shape[1], V.shape[1])
            U_k = U[:, :k]
            V_k = V[:, :k]
            S_k = S[:k]
            total_variance = S.sum()

            if original_dtype in [torch.bfloat16, torch.float16]:
                U_k = U_k.to(original_dtype)
                V_k = V_k.to(original_dtype)
                S_k = S_k.to(original_dtype)
                t_img_mean = t_img_mean.to(original_dtype)
                t_txt_mean = t_txt_mean.to(original_dtype)

        def _project_and_regularize(
            s_embeds: torch.Tensor,
            t_embeds: torch.Tensor,
            principal_components: torch.Tensor,
            mean: torch.Tensor,
            regularization_weight: float,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B_local, _ = t_embeds.shape
            k_local = principal_components.shape[1]

            t_centered_local = t_embeds - mean
            s_centered_local = s_embeds - mean.detach()

            t_proj_local = t_centered_local @ principal_components
            s_proj_local = s_centered_local @ principal_components.detach()

            proj_loss_local = F.mse_loss(s_proj_local, t_proj_local.detach())

            ortho_loss_local = torch.tensor(0.0, device=s_embeds.device)
            if regularization_weight > 0 and k_local > 0 and B_local > 1:
                s_cov_local = (s_centered_local.t() @ s_centered_local) / (B_local - 1)
                s_cov_proj_local = principal_components.t() @ s_cov_local @ principal_components
                off_diag_mask_local = ~torch.eye(
                    k_local, dtype=torch.bool, device=s_cov_proj_local.device
                )
                ortho_loss_local = (s_cov_proj_local[off_diag_mask_local] ** 2).mean()

            return proj_loss_local, ortho_loss_local, t_proj_local, s_proj_local

        img_proj_loss, img_ortho_loss, t_img_proj, s_img_proj = _project_and_regularize(
            s_img_embeds,
            t_img_embeds,
            principal_components=U_k,
            mean=t_img_mean,
            regularization_weight=regularization_weight,
        )

        txt_proj_loss, txt_ortho_loss, t_txt_proj, s_txt_proj = _project_and_regularize(
            s_txt_embeds,
            t_txt_embeds,
            principal_components=V_k,
            mean=t_txt_mean,
            regularization_weight=regularization_weight,
        )

        projection_loss = (img_proj_loss + txt_proj_loss) / 2

        t_correlation = (t_img_proj * t_txt_proj).sum(dim=1).mean()
        s_correlation = (s_img_proj * s_txt_proj).sum(dim=1).mean()
        alignment_loss = F.mse_loss(s_correlation, t_correlation.detach())

        orthogonality_loss = (img_ortho_loss + txt_ortho_loss) / 2

        total_loss = projection_loss + alignment_ratio * alignment_loss + regularization_weight * orthogonality_loss
        explained_variance = S_k.sum() / total_variance

        info = {
            "k": k,
            "projection_loss": projection_loss.item(),
            "alignment_loss": alignment_loss.item(),
            "orthogonality_loss": orthogonality_loss.item(),
            "explained_variance_ratio": explained_variance.item(),
            "teacher_correlation": t_correlation.item(),
            "student_correlation": s_correlation.item(),
        }

        return total_loss, info

    def _compute_contrastive_teacher_consensus_loss(
        self,
        s_img_embeds: torch.Tensor,
        t_img_embeds_frozen: torch.Tensor,
        t_img_embeds_unfrozen: torch.Tensor,
        ctc_lambda: float = 0.1,
        ctc_temperature: float = 0.07,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:

        z_consensus = (t_img_embeds_frozen.detach() + t_img_embeds_unfrozen.detach()) / 2.0

        consensus_loss = F.mse_loss(s_img_embeds, z_consensus)

        s_normalized = F.normalize(s_img_embeds, dim=-1, p=2)
        t_frozen_normalized = F.normalize(t_img_embeds_frozen.detach(), dim=-1, p=2)
        t_unfrozen_normalized = F.normalize(t_img_embeds_unfrozen.detach(), dim=-1, p=2)

        sim_frozen = (s_normalized * t_frozen_normalized).sum(dim=-1)  # [B]
        sim_unfrozen = (s_normalized * t_unfrozen_normalized).sum(dim=-1)  # [B]

        exp_sims = torch.stack([
            torch.exp(sim_frozen / ctc_temperature),
            torch.exp(sim_unfrozen / ctc_temperature)
        ], dim=1)  # [B, 2]

        contrastive_term = -torch.log(exp_sims.sum(dim=1) + 1e-8).mean()

        total_loss = consensus_loss - ctc_lambda * contrastive_term

        info = {
            "consensus_loss": consensus_loss.item(),
            "contrastive_term": contrastive_term.item(),
            "ctc_lambda": ctc_lambda,
            "ctc_temperature": ctc_temperature,
        }

        return total_loss, info

    def _update_pca_statistics(
        self,
        embeddings: torch.Tensor,
        modality: str,
        momentum: float = 0.9,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, D = embeddings.shape

        original_dtype = embeddings.dtype
        if embeddings.dtype in [torch.bfloat16, torch.float16]:
            embeddings = embeddings.float()

        batch_mean = embeddings.mean(dim=0, keepdim=True)
        centered = embeddings - batch_mean

        cov = (centered.t() @ centered) / (B - 1)
        cov = cov.float()
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)

        idx = eigenvalues.argsort(descending=True)
        eigenvectors = eigenvectors[:, idx]

        stats = self._pca_statistics[modality]
        if stats['mean'] is None:
            stats['mean'] = batch_mean
            stats['components'] = eigenvectors
            stats['n_samples'] = B
        else:
            stats['mean'] = momentum * stats['mean'] + (1 - momentum) * batch_mean
            stats['components'] = momentum * stats['components'] + (1 - momentum) * eigenvectors
            stats['n_samples'] += B

            stats['components'], _ = torch.linalg.qr(stats['components'])

        if original_dtype in [torch.bfloat16, torch.float16]:
            stats['mean'] = stats['mean'].to(original_dtype)
            stats['components'] = stats['components'].to(original_dtype)

        return stats['mean'], stats['components']

    def _enforce_row_orthogonality(
        self,
        matrix: torch.Tensor,
        iterations: int = 5,
    ) -> torch.Tensor:
        rows, cols = matrix.shape

        for _ in range(iterations):
            matrix = F.normalize(matrix, p=2, dim=1)

            gram = matrix @ matrix.t()

            eye = torch.eye(rows, device=matrix.device)
            off_diagonal = gram - eye

            matrix = matrix - 0.5 * off_diagonal @ matrix

        matrix = F.normalize(matrix, p=2, dim=1)

        return matrix

    def precompute_pca_statistics(
        self,
        data_loader: Any,
        teacher_model: Any,
        modality: str = 'both',
        max_samples: int = 10000,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        if device is None:
            device = self.device

        teacher_model.eval()

        image_embeddings = []

        with torch.no_grad():
            sample_count = 0
            for batch in data_loader:
                if sample_count >= max_samples:
                    break

                if len(batch) == 3:
                    images, labels, _ = batch
                elif len(batch) == 2:
                    images, labels = batch
                else:
                    raise ValueError(f"Unexpected batch format with {len(batch)} elements")

                images = images.to(device)
                teacher_outputs = teacher_model(images, texts=None)

                if modality in ['image', 'both'] and 'image_embeds' in teacher_outputs:
                    image_embeddings.append(teacher_outputs['image_embeds'].cpu())

                sample_count += images.size(0)

        results = {}

        if image_embeddings and modality in ['image', 'both']:
            all_image_embeds = torch.cat(image_embeddings, dim=0).to(device)

            if all_image_embeds.dtype in [torch.bfloat16, torch.float16]:
                all_image_embeds = all_image_embeds.float()

            img_mean = all_image_embeds.mean(dim=0, keepdim=True)
            img_centered = all_image_embeds - img_mean

            img_cov = (img_centered.t() @ img_centered) / (all_image_embeds.size(0) - 1)
            img_cov = img_cov.float()
            eigenvalues, eigenvectors = torch.linalg.eigh(img_cov)

            idx = eigenvalues.argsort(descending=True)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]

            results['image'] = {
                'mean': img_mean.cpu(),
                'components': eigenvectors.cpu(),
                'eigenvalues': eigenvalues.cpu(),
                'n_samples': all_image_embeds.size(0)
            }

            self._precomputed_pca['image'] = results['image'].copy()

            logger.info(f"Computed PCA for image embeddings: {all_image_embeds.shape}")

        if modality in ['text', 'both']:
            dataset = getattr(data_loader, "dataset", None)
            if dataset is None or not hasattr(dataset, "class_names"):
                raise ValueError(
                    "Cannot compute text PCA statistics: "
                    "the provided data_loader.dataset has no 'class_names' attribute."
                )

            class_names = list(dataset.class_names)
            if len(class_names) == 0:
                raise ValueError(
                    "Cannot compute text PCA statistics: dataset.class_names is empty."
                )

            with torch.no_grad():
                text_outputs = teacher_model.encode_text(class_names, use_template=True)
                all_text_embeds = text_outputs['embedding'].detach().to(device)

            if all_text_embeds.dtype in [torch.bfloat16, torch.float16]:
                all_text_embeds = all_text_embeds.float()

            txt_mean = all_text_embeds.mean(dim=0, keepdim=True)
            txt_centered = all_text_embeds - txt_mean

            txt_cov = (txt_centered.t() @ txt_centered) / (all_text_embeds.size(0) - 1)
            txt_cov = txt_cov.float()
            eigenvalues, eigenvectors = torch.linalg.eigh(txt_cov)

            idx = eigenvalues.argsort(descending=True)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]

            results['text'] = {
                'mean': txt_mean.cpu(),
                'components': eigenvectors.cpu(),
                'eigenvalues': eigenvalues.cpu(),
                'n_samples': all_text_embeds.size(0)
            }

            self._precomputed_pca['text'] = results['text'].copy()

            logger.info(
                f"Computed PCA for text embeddings from {len(class_names)} unique class names: "
                f"{all_text_embeds.shape}"
            )

        return results

    def precompute_cross_modal_pca_statistics(
        self,
        data_loader: Any,
        teacher_model: Any,
        max_samples: int = 10000,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:

        if device is None:
            device = self.device

        teacher_model.eval()

        image_embeddings = []
        text_embedding = None
        image_labels = []

        with torch.no_grad():
            sample_count = 0
            for batch in data_loader:
                if sample_count >= max_samples:
                    break

                if len(batch) == 3:
                    images, labels, texts = batch
                elif len(batch) == 2:
                    images, labels = batch
                    if hasattr(data_loader.dataset, 'class_names'):
                        texts = data_loader.dataset.class_names
                    else:
                        raise ValueError(f"Dataset {data_loader.dataset} has no class_names attribute")
                else:
                    raise ValueError(f"Unexpected batch format with {len(batch)} elements")

                images = images.to(device)

                outputs = teacher_model(images, texts)
                image_embeddings.append(outputs['image_embeds'].cpu())
                image_labels.append(labels.cpu())

                if text_embedding is None:
                    text_embedding = outputs['text_embeds'].cpu()

                sample_count += images.size(0)

        all_img_embeds = torch.cat(image_embeddings, dim=0).to(device)
        all_labels = torch.cat(image_labels, dim=0)
        text_embedding = text_embedding.to(device)

        all_labels = all_labels.long().to(device)
        all_txt_embeds = text_embedding[all_labels]

        if all_img_embeds.dtype in [torch.bfloat16, torch.float16]:
            all_img_embeds = all_img_embeds.float()
        if all_txt_embeds.dtype in [torch.bfloat16, torch.float16]:
            all_txt_embeds = all_txt_embeds.float()

        img_mean = all_img_embeds.mean(dim=0, keepdim=True)
        txt_mean = all_txt_embeds.mean(dim=0, keepdim=True)
        img_centered = all_img_embeds - img_mean
        txt_centered = all_txt_embeds - txt_mean

        cross_cov = (img_centered.t() @ txt_centered) / (all_img_embeds.size(0) - 1)
        U, S, Vh = torch.linalg.svd(cross_cov, full_matrices=False)
        V = Vh.t()

        results = {
            'U': U.cpu(),
            'V': V.cpu(),
            'S': S.cpu(),
            'img_mean': img_mean.cpu(),
            'txt_mean': txt_mean.cpu(),
            'n_samples': all_img_embeds.size(0)
        }

        self._precomputed_pca['cross_modal'] = results

        logger.info(f"Computed cross-modal PCA: img_dim={U.shape[0]}, txt_dim={V.shape[0]}, n_components={S.shape[0]}, n_samples={results['n_samples']}")

        return results

    def save_precomputed_pca(self, filepath: str) -> None:
        torch.save({
            'image': self._precomputed_pca['image'],
            'text': self._precomputed_pca['text'],
            'cross_modal': self._precomputed_pca.get('cross_modal', {})
        }, filepath)
        logger.info(f"Saved pre-computed PCA statistics to {filepath}")

    def load_precomputed_pca(self, filepath: str) -> None:
        data = torch.load(filepath, map_location='cpu')
        self._precomputed_pca['image'] = data['image']
        self._precomputed_pca['text'] = data['text']
        self._precomputed_pca['cross_modal'] = data.get('cross_modal', {'U': None, 'V': None, 'S': None, 'img_mean': None, 'txt_mean': None})
        logger.info(f"Loaded pre-computed PCA statistics from {filepath}")

    def load_precomputed_pca_modality(self, filepath: str, modality: str) -> None:
        modality = modality.lower()
        if modality not in ("image", "text"):
            raise ValueError(f"Unsupported PCA modality '{modality}'. Expected 'image' or 'text'.")

        data = torch.load(filepath, map_location="cpu")
        required_keys = {"mean", "components", "eigenvalues", "n_samples"}
        if not required_keys.issubset(data.keys()):
            missing = required_keys.difference(set(data.keys()))
            raise ValueError(f"PCA file {filepath} missing required keys: {missing}")

        self._precomputed_pca[modality] = data
        logger.info(f"Loaded pre-computed {modality} PCA statistics from {filepath}")

    def _compute_vision_attention_loss(
        self,
        student_attention: Dict[str, torch.Tensor],
        teacher_attention: Dict[str, torch.Tensor],
        attention_temperature: float = 1.0,
        selected_student_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        layer_losses = []

        layer_mapping = self._get_layer_mapping(
            student_attention, teacher_attention, selected_student_indices
        )

        if not layer_mapping:
            return torch.tensor(0.0, device=self.device)

        for s_layer_key, t_layer_key in layer_mapping.items():
            s_attn = student_attention[s_layer_key]
            t_attn = teacher_attention[t_layer_key]

            s_attn_aligned, t_attn_aligned = self._align_attention_heads(
                s_attn, t_attn, s_layer_key, "vision"
            )

            if s_attn_aligned is None:
                continue

            layer_loss = self._compute_attention_kl_loss(s_attn_aligned, t_attn_aligned, attention_temperature)
            layer_losses.append(layer_loss)

        if not layer_losses:
            logger.warning(f"No valid attention layers for vision attention loss computation")
            return torch.tensor(0.0, device=self.device)

        return torch.stack(layer_losses).mean()

    def _compute_text_attention_loss(
        self,
        student_attention: Dict[str, torch.Tensor],
        teacher_attention: Dict[str, torch.Tensor],
        attention_temperature: float = 1.0,
        selected_student_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        layer_losses = []

        layer_mapping = self._get_layer_mapping(
            student_attention, teacher_attention, selected_student_indices
        )

        if not layer_mapping:
            logger.warning(f"No common attention layers found for text attention loss")
            return torch.tensor(0.0, device=self.device)

        for s_layer_key, t_layer_key in layer_mapping.items():
            s_attn = student_attention[s_layer_key]
            t_attn = teacher_attention[t_layer_key]

            s_attn_aligned, t_attn_aligned = self._align_attention_heads(
                s_attn, t_attn, s_layer_key, "text"
            )

            if s_attn_aligned is None:
                continue

            layer_loss = self._compute_attention_kl_loss(s_attn_aligned, t_attn_aligned, attention_temperature)
            layer_losses.append(layer_loss)

        if not layer_losses:
            logger.warning(f"No valid attention layers for text attention loss computation")
            return torch.tensor(0.0, device=self.device)

        return torch.stack(layer_losses).mean()

    def _align_attention_heads(
        self,
        student_attn: torch.Tensor,
        teacher_attn: torch.Tensor,
        layer_key: str = "default",
        modality: str = "vision"
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:

        if student_attn.ndim != 4 or teacher_attn.ndim != 4:
            logger.warning(f"Unexpected attention tensor dimensions. Student: {student_attn.shape}, Teacher: {teacher_attn.shape}")
            return None, None

        B_s, H_s, L_s, _ = student_attn.shape
        B_t, H_t, L_t, _ = teacher_attn.shape

        if B_s != B_t:
            raise ValueError(f"Batch size mismatch during attention alignment. Student: {B_s}, Teacher: {B_t}")

        min_seq_len = min(L_s, L_t)
        s_attn = student_attn[:, :, :min_seq_len, :min_seq_len]
        t_attn = teacher_attn[:, :, :min_seq_len, :min_seq_len]

        s_attn = s_attn / s_attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        t_attn = t_attn / t_attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)


        if H_s == H_t:
            return s_attn, t_attn

        if H_t > H_s and H_t % H_s == 0:
            heads_per_group = H_t // H_s
            t_attn_pooled = t_attn.reshape(B_t, H_s, heads_per_group, min_seq_len, min_seq_len).mean(dim=2)
            return s_attn, t_attn_pooled

        elif H_s > H_t and H_s % H_t == 0:
            heads_per_group = H_s // H_t
            s_attn_pooled = s_attn.reshape(B_s, H_t, heads_per_group, min_seq_len, min_seq_len).mean(dim=2)
            return s_attn_pooled, t_attn

        else:
            return self._project_attention_heads(s_attn, t_attn, layer_key)

    def _project_attention_heads(
        self,
        student_attn: torch.Tensor,
        teacher_attn: torch.Tensor,
        layer_key: str
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if student_attn.ndim != 4 or teacher_attn.ndim != 4:
            logger.warning(f"Unexpected attention tensor dimensions. Student: {student_attn.shape}, Teacher: {teacher_attn.shape}")
            return None, None

        B_s, H_s, L_s, _ = student_attn.shape
        B_t, H_t, L_t, _ = teacher_attn.shape

        if B_s != B_t:
            raise ValueError(f"Batch size mismatch during attention alignment. Student: {B_s}, Teacher: {B_t}")

        min_seq_len = min(L_s, L_t)
        student_attn_spatial = student_attn[:, :, :min_seq_len, :min_seq_len]
        teacher_attn_spatial = teacher_attn[:, :, :min_seq_len, :min_seq_len]

        student_attn_spatial = student_attn_spatial / student_attn_spatial.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        teacher_attn_spatial = teacher_attn_spatial / teacher_attn_spatial.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if H_s == H_t:
            return student_attn_spatial, teacher_attn_spatial

        try:
            target_heads = min(H_s, H_t)
            if not hasattr(self, '_head_projection_cache'):
                self._head_projection_cache = {}

            cache_key = f"headproj_{layer_key}_{H_s}_{H_t}_{target_heads}"

            def project_heads(tensor: torch.Tensor, in_heads: int, out_heads: int) -> torch.Tensor:
                proj_key = f"{cache_key}_{in_heads}_to_{out_heads}"
                if proj_key not in self._head_projection_cache:
                    linear = nn.Linear(in_heads, out_heads, bias=False).to(tensor.device)
                    nn.init.xavier_uniform_(linear.weight)
                    self._head_projection_cache[proj_key] = linear
                else:
                    linear = self._head_projection_cache[proj_key]

                mix_weight = torch.softmax(linear.weight, dim=1)
                x = tensor.permute(0, 2, 3, 1).contiguous()
                x = torch.matmul(x, mix_weight.t())
                x = x.permute(0, 3, 1, 2).contiguous()
                return x

            if H_s > target_heads:
                student_proj = project_heads(student_attn_spatial, H_s, target_heads)
                teacher_proj = teacher_attn_spatial[:, :target_heads, :, :] if H_t >= target_heads else project_heads(teacher_attn_spatial, H_t, target_heads)
            else:
                teacher_proj = project_heads(teacher_attn_spatial, H_t, target_heads)
                student_proj = student_attn_spatial[:, :target_heads, :, :] if H_s >= target_heads else project_heads(student_attn_spatial, H_s, target_heads)

            logger.debug(f"✅ Head projection: student {student_proj.shape}, teacher {teacher_proj.shape}")
            return student_proj, teacher_proj

        except Exception as e:
            logger.warning(f"Head projection failed, falling back to head selection: {e}")
            target_heads = min(H_s, H_t)
            student_selected = student_attn_spatial[:, :target_heads, :, :]
            teacher_selected = teacher_attn_spatial[:, :target_heads, :, :]
            return student_selected, teacher_selected

    def _compute_qkv_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        apply_layer_norm: bool = True
    ) -> torch.Tensor:
        if apply_layer_norm:
            if not hasattr(self, '_qkv_layer_norm'):
                embed_dim = query.shape[-1]
                self._qkv_layer_norm = nn.LayerNorm(embed_dim).to(query.device)

            B, H, L, D = query.shape
            query = self._qkv_layer_norm(query.view(B * H * L, D)).view(B, H, L, D)
            key = self._qkv_layer_norm(key.view(B * H * L, D)).view(B, H, L, D)
            value = self._qkv_layer_norm(value.view(B * H * L, D)).view(B, H, L, D)

        scale = query.shape[-1] ** -0.5
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        attention_weights = F.softmax(attention_scores, dim=-1)

        return attention_weights

    def match_teacher_last_attention_to_student_layers(
        self,
        teacher_outputs: Dict[str, torch.Tensor],
        student_outputs: Dict[str, torch.Tensor],
        modality: str = "vision"
    ) -> Dict[str, torch.Tensor]:
        teacher_attn_key = f"{modality}_attentions"
        student_attn_key = f"{modality}_attentions"

        if teacher_attn_key not in teacher_outputs or student_attn_key not in student_outputs:
            logger.warning(f"Missing {modality} attention maps for matching")
            return {}

        teacher_attentions = teacher_outputs[teacher_attn_key]
        student_attentions = student_outputs[student_attn_key]

        teacher_last_key = None
        teacher_last_attention = None

        for key in teacher_attentions.keys():
            if "last" in key.lower():
                teacher_last_key = key
                teacher_last_attention = teacher_attentions[key]
                break

        if teacher_last_attention is None:
            layer_nums = []
            for key in teacher_attentions.keys():
                if "layer_" in key:
                    try:
                        layer_num = int(key.split("layer_")[-1])
                        layer_nums.append((layer_num, key))
                    except ValueError:
                        continue

            if layer_nums:
                layer_nums.sort(reverse=True)
                teacher_last_key = layer_nums[0][1]
                teacher_last_attention = teacher_attentions[teacher_last_key]

        if teacher_last_attention is None:
            logger.warning(f"Could not find teacher's last layer attention for {modality}")
            return {}

        matched_attentions = {}
        for student_key in student_attentions.keys():
            matched_attentions[student_key] = teacher_last_attention

        logger.debug(f"Matched teacher's {teacher_last_key} to {len(matched_attentions)} student layers for {modality}")
        return matched_attentions

    def _compute_attention_kl_loss(
        self,
        student_attn: torch.Tensor,
        teacher_attn: torch.Tensor,
        attention_temperature: float = 1.0
    ) -> torch.Tensor:
        s_log_probs = F.log_softmax(student_attn / attention_temperature, dim=-1)
        t_probs = F.softmax(teacher_attn / attention_temperature, dim=-1)

        B, H, Q, K = s_log_probs.shape
        s_log_probs_flat = s_log_probs.view(B * H * Q, K)
        t_probs_flat = t_probs.view(B * H * Q, K)

        kl_loss = F.kl_div(s_log_probs_flat, t_probs_flat, reduction='batchmean') * (attention_temperature ** 2)
        return kl_loss

    def _get_layer_mapping(
        self,
        student_attention: Dict[str, torch.Tensor],
        teacher_attention: Dict[str, torch.Tensor],
        selected_student_indices: Optional[List[int]] = None,
    ) -> Dict[str, str]:
        def get_layer_sort_key(key: str) -> tuple:
            parts = key.split('_')
            if parts[-1] == 'last':
                return (float('inf'),)
            try:
                return (int(parts[-1]),)
            except ValueError:
                return (float('inf') - 1, key)

        all_s_keys = sorted(student_attention.keys(), key=get_layer_sort_key)
        all_t_keys = sorted(teacher_attention.keys(), key=get_layer_sort_key)

        if not all_s_keys or not all_t_keys:
            return {}

        if selected_student_indices is None:
            selected_s_keys = all_s_keys
        else:
            selected_s_keys = []
            for s_key in all_s_keys:
                parts = s_key.split('_')
                if parts[-1] == 'last' or not parts[-1].isdigit():
                    continue
                layer_idx = int(parts[-1])
                if layer_idx in selected_student_indices:
                    selected_s_keys.append(s_key)

        if not selected_s_keys:
            return {}

        num_selected_s_layers = len(selected_s_keys)
        num_t_layers = len(all_t_keys)

        mapping = {}

        if num_selected_s_layers == 1:
            mapping[selected_s_keys[0]] = all_t_keys[-1]
            return mapping

        for i, s_key in enumerate(selected_s_keys):
            t_idx = int(round(i * (num_t_layers - 1) / (num_selected_s_layers - 1)))
            mapping[s_key] = all_t_keys[t_idx]

        return mapping


class MultiModalDistillationLoss(BaseDistillationLoss):
    def __init__(
        self,
        temperature: float = 2.0,
        device: torch.device = torch.device('cuda'),
        # distillation loss
        use_base_distillation: bool = True,
        use_kl_div: bool = True,
        use_relational_distillation: bool = True,
        use_vision_attention_transfer: bool = True,
        use_text_attention_transfer: bool = True,
        use_feature_distillation: bool = True,
        use_reference_distillation: bool = False,
        use_last_layer_attention_matching: bool = False,
        use_orthogonal_projection_distillation: bool = False,
        use_cross_modal_projection_distillation: bool = True,
        use_regularization_distillation: bool = False,
        use_ctc_loss: bool = False,
        # temperature
        attention_temperature: float = 1.0,
        # weight
        base_distillation_weight: float = 1.0,
        relational_distillation_weight: float = 1.0,
        # affinity distillation params (structured)
        affinity_image_enabled: bool = True,
        affinity_image_temperature: float = 0.1,
        affinity_image_weight: float = 1.0,
        affinity_text_enabled: bool = True,
        affinity_text_temperature: float = 0.1,
        affinity_text_weight: float = 1.0,
        affinity_cross_modal_enabled: bool = True,
        affinity_cross_modal_temperature: float = 0.5,
        affinity_cross_modal_weight: float = 1.0,
        affinity_cross_modal_logit_scale_mode: str = "symmetric",
        affinity_cross_modal_progressive_warmup_enabled: bool = False,
        affinity_cross_modal_progressive_warmup_start_iteration: int = 0,
        affinity_cross_modal_progressive_warmup_iterations: int = 0,
        affinity_cross_modal_progressive_warmup_initial_temperature: float = 2.0,
        affinity_cross_modal_progressive_warmup_final_temperature: float = 0.5,
        affinity_cross_modal_progressive_warmup_schedule_type: str = "cosine",
        vision_attention_transfer_weight: float = 1.0,
        text_attention_transfer_weight: float = 1.0,
        feature_distillation_weight: float = 1.0,
        reference_distillation_weight: float = 1.0,
        orthogonal_projection_weight: float = 1.0,
        regularization_distillation_weight: float = 0.01,
        ctc_weight: float = 1.0,
        # feature distillation params
        feature_normalization_type: str = "l2",
        # orthogonal projection params
        orthogonal_projection_k: int = 64,
        orthogonal_projection_regularization: float = 0.01,
        orthogonal_projection_modality_weight: float = 0.5,
        orthogonal_projection_modality: str = 'image',
        orthogonal_projection_use_precomputed: bool = True,
        orthogonal_projection_use_eigenvalue_weighting: bool = True,
        orthogonal_projection_loss_type: str = 'cosine',
        # cross-modal projection params
        cross_modal_projection_weight: float = 1.0,
        cross_modal_projection_k: int = 64,
        cross_modal_projection_regularization: float = 0.1,
        cross_modal_alignment_ratio: float = 0.5,
        cross_modal_projection_use_precomputed: bool = False,
        # regularization distillation params
        regularization_apply_to_image: bool = True,
        regularization_apply_to_text: bool = True,
        regularization_eps: float = 1e-5,
        regularization_center_features: bool = True,
        # ctc loss params
        ctc_lambda: float = 0.1,
        ctc_temperature: float = 0.07,
        # progressive distillation
        progressive_distillation: bool = False,
        start_iteration: int = 0,
        warmup_iterations: int = 100,
        max_lambda: float = 2.0,
        use_smoothstep: bool = True,
        # progressive temperature
        progressive_temperature: bool = False,
        final_temperature: float = 2.0,
        temperature_warmup_iterations: int = 100,
        schedule_type: str = "cosine",
    ) -> None:
        super().__init__(temperature, device)

        self.base_loss = BaseDistillationLoss

        self.use_base_distillation = use_base_distillation
        self.use_kl_div = use_kl_div
        self.use_relational_distillation = use_relational_distillation
        self.use_vision_attention_transfer = use_vision_attention_transfer
        self.use_text_attention_transfer = use_text_attention_transfer
        self.use_feature_distillation = use_feature_distillation
        self.use_reference_distillation = use_reference_distillation
        self.use_last_layer_attention_matching = use_last_layer_attention_matching
        self.use_orthogonal_projection_distillation = use_orthogonal_projection_distillation
        self.use_regularization_distillation = use_regularization_distillation
        self.use_ctc_loss = use_ctc_loss

        self.attention_temperature = attention_temperature

        self.base_distillation_weight = base_distillation_weight
        self.relational_distillation_weight = relational_distillation_weight

        # Affinity distillation params (structured)
        self.affinity_image_enabled = affinity_image_enabled
        self.affinity_image_temperature = affinity_image_temperature
        self.affinity_image_weight = affinity_image_weight

        self.affinity_text_enabled = affinity_text_enabled
        self.affinity_text_temperature = affinity_text_temperature
        self.affinity_text_weight = affinity_text_weight

        self.affinity_cross_modal_enabled = affinity_cross_modal_enabled
        self.affinity_cross_modal_temperature = affinity_cross_modal_temperature
        self.affinity_cross_modal_weight = affinity_cross_modal_weight
        self.affinity_cross_modal_logit_scale_mode = str(
            affinity_cross_modal_logit_scale_mode
        )
        self.affinity_cross_modal_progressive_warmup_enabled = affinity_cross_modal_progressive_warmup_enabled
        self.affinity_cross_modal_progressive_warmup_start_iteration = affinity_cross_modal_progressive_warmup_start_iteration
        self.affinity_cross_modal_progressive_warmup_iterations = affinity_cross_modal_progressive_warmup_iterations
        self.affinity_cross_modal_progressive_warmup_initial_temperature = affinity_cross_modal_progressive_warmup_initial_temperature
        self.affinity_cross_modal_progressive_warmup_final_temperature = affinity_cross_modal_progressive_warmup_final_temperature
        self.affinity_cross_modal_progressive_warmup_schedule_type = affinity_cross_modal_progressive_warmup_schedule_type
        self.vision_attention_transfer_weight = vision_attention_transfer_weight
        self.text_attention_transfer_weight = text_attention_transfer_weight
        self.feature_distillation_weight = feature_distillation_weight
        self.reference_distillation_weight = reference_distillation_weight
        self.orthogonal_projection_weight = orthogonal_projection_weight
        self.regularization_distillation_weight = regularization_distillation_weight
        self.ctc_weight = ctc_weight

        self.feature_normalization_type = feature_normalization_type

        self.orthogonal_projection_k = orthogonal_projection_k
        self.orthogonal_projection_regularization = orthogonal_projection_regularization
        self.orthogonal_projection_modality_weight = orthogonal_projection_modality_weight
        self.orthogonal_projection_modality = orthogonal_projection_modality
        self.orthogonal_projection_use_precomputed = orthogonal_projection_use_precomputed
        self.orthogonal_projection_use_eigenvalue_weighting = orthogonal_projection_use_eigenvalue_weighting
        self.orthogonal_projection_loss_type = orthogonal_projection_loss_type

        self.use_cross_modal_projection_distillation = use_cross_modal_projection_distillation
        self.cross_modal_projection_weight = cross_modal_projection_weight
        self.cross_modal_projection_k = cross_modal_projection_k
        self.cross_modal_projection_regularization = cross_modal_projection_regularization
        self.cross_modal_alignment_ratio = cross_modal_alignment_ratio
        self.cross_modal_projection_use_precomputed = cross_modal_projection_use_precomputed

        self.regularization_apply_to_image = regularization_apply_to_image
        self.regularization_apply_to_text = regularization_apply_to_text
        self.regularization_eps = regularization_eps
        self.regularization_center_features = regularization_center_features

        self.ctc_lambda = ctc_lambda
        self.ctc_temperature = ctc_temperature

        self.current_iteration = 0
        self.progressive_distillation = progressive_distillation
        if self.progressive_distillation:
            self.start_iteration = start_iteration
            self.warmup_iterations = warmup_iterations
            self.max_lambda = max_lambda
            self.use_smoothstep = use_smoothstep
        self.progressive_temperature = progressive_temperature
        self.initial_temperature = self.temperature
        if self.progressive_temperature:
            self.final_temperature = final_temperature
            self.temperature_warmup_iterations = temperature_warmup_iterations
            self.schedule_type = schedule_type
        else:
            self.final_temperature = self.temperature
            self.temperature_warmup_iterations = temperature_warmup_iterations
            self.schedule_type = schedule_type

    def set_iteration(self, iteration: int) -> None:
        self.current_iteration = iteration

    def set_temperature(self, temperature: float) -> None:
        self.temperature = float(temperature)

    def compute_progressive_lambda(self, current_iteration: int) -> float:
        if current_iteration < self.start_iteration:
            return 0.0
        elif current_iteration < self.start_iteration + self.warmup_iterations:
            progress = (current_iteration - self.start_iteration) / self.warmup_iterations
            if self.use_smoothstep:
                smooth_progress = progress * progress * (3 - 2 * progress)
            else:
                smooth_progress = progress
            return self.max_lambda * smooth_progress
        else:
            return self.max_lambda

    def compute_progressive_temperature(self, current_iteration: int) -> float:
        if not self.progressive_temperature:
            return self.initial_temperature

        progress = min(current_iteration / self.temperature_warmup_iterations, 1.0)
        if self.schedule_type == "linear":
            temperature = self.initial_temperature + progress * (
                self.final_temperature - self.initial_temperature
            )
        elif self.schedule_type == "cosine":
            temperature = self.final_temperature + 0.5 * (
                self.initial_temperature - self.final_temperature
            ) * (1 + math.cos(math.pi * progress))
        elif self.schedule_type == "exponential":
            decay_rate = math.log(self.final_temperature / self.initial_temperature)
            temperature = self.initial_temperature * math.exp(decay_rate * progress)
        else:
            raise ValueError(f"Unsupported schedule type: {self.schedule_type}")

        return temperature

    def _compute_warmup_temperature(
        self,
        current_iteration: int,
        enabled: bool,
        start_iteration: int,
        warmup_iterations: int,
        initial_temperature: float,
        final_temperature: float,
        schedule_type: str,
        fallback_temperature: float,
    ) -> float:
        if not enabled:
            return float(fallback_temperature)

        start_iteration = int(start_iteration)
        warmup_iterations = max(1, int(warmup_iterations))
        initial_temperature = float(initial_temperature)
        final_temperature = float(final_temperature)
        schedule_type = str(schedule_type)

        if current_iteration <= start_iteration:
            return initial_temperature

        progress = min(max((current_iteration - start_iteration) / warmup_iterations, 0.0), 1.0)
        if schedule_type == "linear":
            temperature = initial_temperature + progress * (final_temperature - initial_temperature)
        elif schedule_type == "cosine":
            temperature = final_temperature + 0.5 * (
                initial_temperature - final_temperature
            ) * (1 + math.cos(math.pi * progress))
        elif schedule_type == "exponential":
            decay_rate = math.log(final_temperature / initial_temperature)
            temperature = initial_temperature * math.exp(decay_rate * progress)
        else:
            raise ValueError(f"Unsupported warmup schedule type: {schedule_type}")

        return float(temperature)

    def compute_cross_modal_temperature(self, current_iteration: int) -> float:
        return self._compute_warmup_temperature(
            current_iteration,
            self.affinity_cross_modal_progressive_warmup_enabled,
            self.affinity_cross_modal_progressive_warmup_start_iteration,
            self.affinity_cross_modal_progressive_warmup_iterations,
            self.affinity_cross_modal_progressive_warmup_initial_temperature,
            self.affinity_cross_modal_progressive_warmup_final_temperature,
            self.affinity_cross_modal_progressive_warmup_schedule_type,
            self.affinity_cross_modal_temperature,
        )

    def compute_image_temperature(self, current_iteration: int) -> float:
        return self._compute_warmup_temperature(
            current_iteration,
            getattr(self, 'affinity_image_progressive_warmup_enabled', False),
            getattr(self, 'affinity_image_progressive_warmup_start_iteration', 0),
            getattr(self, 'affinity_image_progressive_warmup_iterations', 0),
            getattr(self, 'affinity_image_progressive_warmup_initial_temperature', self.affinity_image_temperature),
            getattr(self, 'affinity_image_progressive_warmup_final_temperature', self.affinity_image_temperature),
            getattr(self, 'affinity_image_progressive_warmup_schedule_type', 'cosine'),
            self.affinity_image_temperature,
        )

    def compute_text_temperature(self, current_iteration: int) -> float:
        return self._compute_warmup_temperature(
            current_iteration,
            getattr(self, 'affinity_text_progressive_warmup_enabled', False),
            getattr(self, 'affinity_text_progressive_warmup_start_iteration', 0),
            getattr(self, 'affinity_text_progressive_warmup_iterations', 0),
            getattr(self, 'affinity_text_progressive_warmup_initial_temperature', self.affinity_text_temperature),
            getattr(self, 'affinity_text_progressive_warmup_final_temperature', self.affinity_text_temperature),
            getattr(self, 'affinity_text_progressive_warmup_schedule_type', 'cosine'),
            self.affinity_text_temperature,
        )

    def forward(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
        vision_layer_indices: Optional[List[int]] = None,
        text_layer_indices: Optional[List[int]] = None,
        dual_teacher_outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:

        s_img_embeds, s_txt_embeds, t_img_embeds, t_txt_embeds = self._prepare_and_validate_inputs(student_outputs, teacher_outputs)
        s_logit_scale, t_logit_scale = student_outputs['logit_scale'], teacher_outputs['logit_scale'].detach()

        losses = {}

        losses['base_image_distillation_loss'], losses['base_text_distillation_loss'] = self._compute_distillation_loss(
            s_img_embeds, s_txt_embeds, t_img_embeds, t_txt_embeds, s_logit_scale, t_logit_scale, self.use_kl_div
        )

        distillation_loss = self.base_distillation_weight * (losses['base_image_distillation_loss'] + losses['base_text_distillation_loss']) / 2

        if self.affinity_image_enabled:
            image_temperature = self.compute_image_temperature(self.current_iteration)
            losses['image_affinity_temperature'] = torch.tensor(
                image_temperature, device=s_img_embeds.device,
            )
            losses['image_affinity_loss'] = self._compute_image_affinity_loss(
                s_img_embeds, t_img_embeds, image_temperature
            )
            distillation_loss += self.affinity_image_weight * losses['image_affinity_loss']

        if self.affinity_text_enabled:
            text_temperature = self.compute_text_temperature(self.current_iteration)
            losses['text_affinity_temperature'] = torch.tensor(
                text_temperature, device=s_txt_embeds.device,
            )
            losses['text_affinity_loss'] = self._compute_text_affinity_loss(
                s_txt_embeds, t_txt_embeds, text_temperature
            )
            distillation_loss += self.affinity_text_weight * losses['text_affinity_loss']

        if self.affinity_cross_modal_enabled:
            cross_modal_logit_scale = student_outputs.get('logit_scale_cross_modal', s_logit_scale)
            teacher_cross_modal_logit_scale = teacher_outputs.get('logit_scale_cross_modal', t_logit_scale).detach()
            cross_modal_temperature = self.compute_cross_modal_temperature(self.current_iteration)
            losses['cross_modal_affinity_temperature'] = torch.tensor(
                cross_modal_temperature,
                device=s_img_embeds.device,
            )
            losses['cross_modal_affinity_loss'] = self._compute_cross_modal_affitnity_loss(
                s_img_embeds, s_txt_embeds, t_img_embeds, t_txt_embeds,
                cross_modal_logit_scale,
                teacher_cross_modal_logit_scale,
                cross_modal_temperature,
                self.affinity_cross_modal_logit_scale_mode,
            )
            distillation_loss += self.affinity_cross_modal_weight * losses['cross_modal_affinity_loss']

        if self.use_relational_distillation:
            losses['relational_distillation_loss'] = self._compute_relational_distillation_loss(
                s_img_embeds, t_img_embeds
            )
            distillation_loss += self.relational_distillation_weight * losses['relational_distillation_loss']

        if self.use_vision_attention_transfer:
            vision_student_has_attention = 'vision_attentions' in student_outputs
            vision_teacher_has_attention = 'vision_attentions' in teacher_outputs

            if vision_student_has_attention and vision_teacher_has_attention:
                student_vision_attention = student_outputs['vision_attentions']
                teacher_vision_attention = teacher_outputs['vision_attentions']

                if self.use_last_layer_attention_matching:
                    teacher_vision_attention = self.match_teacher_last_attention_to_student_layers(
                        teacher_outputs, student_outputs, "vision"
                    )

                losses['vision_attention_transfer_loss'] = self._compute_vision_attention_loss(
                    student_vision_attention, teacher_vision_attention, self.attention_temperature, vision_layer_indices
                )
                distillation_loss += self.vision_attention_transfer_weight * losses['vision_attention_transfer_loss']
            else:
                logger.warning(
                    f"Vision attention transfer enabled but attention missing - "
                    f"Student: {vision_student_has_attention}, Teacher: {vision_teacher_has_attention}. "
                    f"Skipping vision attention transfer."
                )
                losses['vision_attention_transfer_loss'] = torch.tensor(0.0, device=self.device)

        if self.use_text_attention_transfer:
            text_student_has_attention = 'text_attentions' in student_outputs
            text_teacher_has_attention = 'text_attentions' in teacher_outputs

            if text_student_has_attention and text_teacher_has_attention:
                student_text_attention = student_outputs['text_attentions']
                teacher_text_attention = teacher_outputs['text_attentions']

                if self.use_last_layer_attention_matching:
                    teacher_text_attention = self.match_teacher_last_attention_to_student_layers(
                        teacher_outputs, student_outputs, "text"
                    )

                losses['text_attention_transfer_loss'] = self._compute_text_attention_loss(
                    student_text_attention, teacher_text_attention, self.attention_temperature, text_layer_indices
                )
                distillation_loss += self.text_attention_transfer_weight * losses['text_attention_transfer_loss']
            else:
                logger.warning(
                    f"Text attention transfer enabled but attention missing - "
                    f"Student: {text_student_has_attention}, Teacher: {text_teacher_has_attention}. "
                    f"Skipping text attention transfer."
                )
                losses['text_attention_transfer_loss'] = torch.tensor(0.0, device=self.device)

        if self.use_feature_distillation:
            losses['feature_distillation_loss'] = self._compute_feature_distillation_loss(
                s_img_embeds, s_txt_embeds, t_img_embeds, t_txt_embeds,
                student_outputs=student_outputs, teacher_outputs=teacher_outputs,
                feature_normalization=self.feature_normalization_type
            )
            distillation_loss += self.feature_distillation_weight * losses['feature_distillation_loss']

        if self.use_orthogonal_projection_distillation:
            orthogonal_loss, orthogonal_info = self._compute_orthogonal_projection_distillation_loss(
                s_img_embeds, t_img_embeds,
                s_txt_embeds, t_txt_embeds,
                k=self.orthogonal_projection_k,
                regularization_weight=self.orthogonal_projection_regularization,
                modality_weight=self.orthogonal_projection_modality_weight,
                modality=self.orthogonal_projection_modality,
                use_precomputed_pca=self.orthogonal_projection_use_precomputed,
                use_eigenvalue_weighting=self.orthogonal_projection_use_eigenvalue_weighting,
                projection_loss_type=self.orthogonal_projection_loss_type
            )
            losses['orthogonal_projection_loss'] = orthogonal_loss
            losses['orthogonal_projection_info'] = orthogonal_info
            distillation_loss += self.orthogonal_projection_weight * orthogonal_loss

        if self.use_cross_modal_projection_distillation:
            cross_modal_loss, cross_modal_info = self._compute_cross_modal_orthogonal_projection_loss(
                s_img_embeds, t_img_embeds,
                s_txt_embeds, t_txt_embeds,
                k=self.cross_modal_projection_k,
                regularization_weight=self.cross_modal_projection_regularization,
                alignment_ratio=self.cross_modal_alignment_ratio,
                use_precomputed=self.cross_modal_projection_use_precomputed
            )
            losses['cross_modal_projection_loss'] = cross_modal_loss
            losses['cross_modal_projection_info'] = cross_modal_info
            distillation_loss += self.cross_modal_projection_weight * cross_modal_loss

        if self.use_regularization_distillation:
            regularization_loss, regularization_dict = self._compute_regularization_distillation_loss(
                s_img_embeds, s_txt_embeds,
                apply_to_image=self.regularization_apply_to_image,
                apply_to_text=self.regularization_apply_to_text,
                eps=self.regularization_eps,
                center_features=self.regularization_center_features
            )
            losses['regularization_distillation_loss'] = regularization_loss
            losses['regularization_info'] = regularization_dict
            distillation_loss += self.regularization_distillation_weight * regularization_loss

        if self.use_ctc_loss and dual_teacher_outputs is not None:
            frozen_img_embeds = t_img_embeds
            unfrozen_img_embeds = dual_teacher_outputs['image_embeds'].to(s_img_embeds.device).detach()
            unfrozen_img_embeds = F.normalize(unfrozen_img_embeds, dim=-1, p=2)

            ctc_loss, ctc_info = self._compute_contrastive_teacher_consensus_loss(
                s_img_embeds, frozen_img_embeds, unfrozen_img_embeds,
                ctc_lambda=self.ctc_lambda,
                ctc_temperature=self.ctc_temperature
            )
            losses['ctc_loss'] = ctc_loss
            losses['ctc_info'] = ctc_info
            distillation_loss += self.ctc_weight * ctc_loss

        losses['distillation_loss'] = distillation_loss
        losses['component_breakdown'] = self._generate_component_breakdown(losses)

        return losses

    def _generate_component_breakdown(
        self,
        losses: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:

        breakdown = {
            "distillation_loss": float(losses['distillation_loss']),
            "components": {},
            "weights": {},
            "summary": "",
        }

        total_loss_value = float(losses.get('distillation_loss', losses['distillation_loss']))
        breakdown["distillation_loss"] = total_loss_value

        base_image_distillation_loss = losses['base_image_distillation_loss']
        base_text_distillation_loss = losses['base_text_distillation_loss']

        breakdown["components"]["base_distillation"] = {
            "base_image_distillation_loss": float(base_image_distillation_loss),
            "base_text_distillation_loss": float(base_text_distillation_loss),
            "combined_base_distillation_loss": self.base_distillation_weight * float((base_image_distillation_loss + base_text_distillation_loss) / 2),
            "weight": self.base_distillation_weight,
            "temperature": self.temperature,
            "description": "Basic KL divergence between student and teacher similarities"
        }

        if "image_affinity_loss" in losses:
            image_affinity_loss = float(losses['image_affinity_loss'])
            breakdown["components"]["image_affinity_distillation"] = {
                "image_affinity_loss": image_affinity_loss,
                "weight": self.affinity_image_weight,
                "temperature": self.affinity_image_temperature,
                "enabled": self.affinity_image_enabled,
                "description": "Image-to-image affinity distillation"
            }

        if "text_affinity_loss" in losses:
            text_affinity_loss = float(losses['text_affinity_loss'])
            breakdown["components"]["text_affinity_distillation"] = {
                "text_affinity_loss": text_affinity_loss,
                "weight": self.affinity_text_weight,
                "temperature": self.affinity_text_temperature,
                "enabled": self.affinity_text_enabled,
                "description": "Text-to-text affinity distillation"
            }

        if "cross_modal_affinity_loss" in losses:
            cross_modal_affinity_loss = float(losses['cross_modal_affinity_loss'])
            cross_modal_temperature = float(losses.get('cross_modal_affinity_temperature', self.affinity_cross_modal_temperature))
            breakdown["components"]["cross_modal_affinity"] = {
                "cross_modal_affinity_loss": cross_modal_affinity_loss,
                "weight": self.affinity_cross_modal_weight,
                "temperature": cross_modal_temperature,
                "enabled": self.affinity_cross_modal_enabled,
                "description": "Cross-modal affinity distillation"
            }

        if "relational_distillation_loss" in losses:
            relational_distillation_loss = losses['relational_distillation_loss']

            breakdown["components"]["relational_distillation"] = {
                "relational_distillation_loss": float(relational_distillation_loss),
                "weight": self.relational_distillation_weight,
                "description": "Relational distillation"
            }

        if "vision_attention_transfer_loss" in losses or "text_attention_transfer_loss" in losses:
            vision_attention_transfer_loss = float(losses.get('vision_attention_transfer_loss', torch.tensor(0.0)))
            text_attention_transfer_loss = float(losses.get('text_attention_transfer_loss', torch.tensor(0.0)))
            combined_attention_transfer_loss = (self.vision_attention_transfer_weight * vision_attention_transfer_loss + self.text_attention_transfer_weight * text_attention_transfer_loss) / 2

            breakdown["components"]["attention_transfer"] = {
                "vision_attention_transfer_loss": float(vision_attention_transfer_loss),
                "text_attention_transfer_loss": float(text_attention_transfer_loss),
                "combined_attention_transfer_loss": float(combined_attention_transfer_loss),
                "vision_weight": self.vision_attention_transfer_weight,
                "text_weight": self.text_attention_transfer_weight,
                "description": "Vision and text attention transfer (row-wise KL divergence)"
            }

        if "feature_distillation_loss" in losses:
            feature_distillation_loss = losses['feature_distillation_loss']

            breakdown["components"]["feature_distillation"] = {
                "feature_distillation_loss": float(feature_distillation_loss),
                "weight": self.feature_distillation_weight,
                "normalization_type": self.feature_normalization_type,
                "description": f"Feature distillation using MSE with {self.feature_normalization_type} normalization on final + intermediate layer embeddings"
            }

        if "reference_distillation_loss" in losses:
            reference_distillation_loss = losses['reference_distillation_loss']

            breakdown["components"]["reference_distillation"] = {
                "reference_distillation_loss": float(reference_distillation_loss),
                "weight": self.reference_distillation_weight,
                "description": "Reference distillation"
            }

        if "orthogonal_projection_loss" in losses:
            orthogonal_projection_loss = losses['orthogonal_projection_loss']
            orthogonal_info = losses.get('orthogonal_projection_info', {})

            breakdown["components"]["orthogonal_projection"] = {
                "orthogonal_projection_loss": float(orthogonal_projection_loss),
                "weight": self.orthogonal_projection_weight,
                "k": orthogonal_info.get('k', self.orthogonal_projection_k),
                "explained_variance_ratio": orthogonal_info.get('explained_variance_ratio', 0.0),
                "projection_loss": orthogonal_info.get('projection_loss', 0.0),
                "orthogonality_loss": orthogonal_info.get('orthogonality_loss', 0.0),
                "original_dim": orthogonal_info.get('original_dim', 0),
                "image_projection_loss": orthogonal_info.get('image_projection_loss', 0.0),
                "image_orthogonality_loss": orthogonal_info.get('image_orthogonality_loss', 0.0),
                "image_explained_variance_ratio": orthogonal_info.get('image_explained_variance_ratio', 0.0),
                "text_projection_loss": orthogonal_info.get('text_projection_loss', 0.0),
                "text_orthogonality_loss": orthogonal_info.get('text_orthogonality_loss', 0.0),
                "text_explained_variance_ratio": orthogonal_info.get('text_explained_variance_ratio', 0.0),
                "modality_weight": orthogonal_info.get('modality_weight', self.orthogonal_projection_modality_weight),
                "description": f"Orthogonal projection distillation using top-{orthogonal_info.get('k', self.orthogonal_projection_k)} PCA components"
            }

        if "cross_modal_projection_loss" in losses:
            cross_modal_projection_loss = losses['cross_modal_projection_loss']
            cross_modal_projection_info = losses.get('cross_modal_projection_info', {})

            breakdown["components"]["cross_modal_projection"] = {
                "cross_modal_projection_loss": float(cross_modal_projection_loss),
                "weight": self.cross_modal_projection_weight,
                "alignment_ratio": cross_modal_projection_info.get('alignment_ratio', self.cross_modal_alignment_ratio),
                "k": cross_modal_projection_info.get('k', self.cross_modal_projection_k),
                "explained_variance_ratio": cross_modal_projection_info.get('explained_variance_ratio', 0.0),
                "projection_loss": cross_modal_projection_info.get('projection_loss', 0.0),
                "orthogonality_loss": cross_modal_projection_info.get('orthogonality_loss', 0.0),
                "original_dim": cross_modal_projection_info.get('original_dim', 0),
                "image_projection_loss": cross_modal_projection_info.get('image_projection_loss', 0.0),
                "image_orthogonality_loss": cross_modal_projection_info.get('image_orthogonality_loss', 0.0),
                "image_explained_variance_ratio": cross_modal_projection_info.get('image_explained_variance_ratio', 0.0),
                "text_projection_loss": cross_modal_projection_info.get('text_projection_loss', 0.0),
                "text_orthogonality_loss": cross_modal_projection_info.get('text_orthogonality_loss', 0.0),
                "text_explained_variance_ratio": cross_modal_projection_info.get('text_explained_variance_ratio', 0.0),
                "description": f"Cross-modal projection distillation using top-{cross_modal_projection_info.get('k', self.cross_modal_projection_k)} PCA components"
            }

        if "regularization_distillation_loss" in losses:
            regularization_loss = losses['regularization_distillation_loss']
            regularization_info = losses.get('regularization_info', {})

            modalities = []
            if self.regularization_apply_to_image:
                modalities.append("Image")
            if self.regularization_apply_to_text:
                modalities.append("Text")
            modality_str = " + ".join(modalities) if modalities else "None"

            breakdown["components"]["regularization_distillation"] = {
                "regularization_distillation_loss": float(regularization_loss),
                "weight": self.regularization_distillation_weight,
                "image_whitening_loss": regularization_info.get('image_whitening_loss', torch.tensor(0.0)).item() if 'image_whitening_loss' in regularization_info else 0.0,
                "text_whitening_loss": regularization_info.get('text_whitening_loss', torch.tensor(0.0)).item() if 'text_whitening_loss' in regularization_info else 0.0,
                "apply_to_modalities": modality_str,
                "center_features": self.regularization_center_features,
                "description": f"Whitening regularization ({modality_str}) - encourages decorrelated features by pushing covariance towards identity"
            }

        if "ctc_loss" in losses:
            ctc_loss = losses['ctc_loss']
            ctc_info = losses.get('ctc_info', {})

            breakdown["components"]["ctc_distillation"] = {
                "ctc_loss": float(ctc_loss),
                "consensus_loss": ctc_info.get('consensus_loss', 0.0),
                "contrastive_term": ctc_info.get('contrastive_term', 0.0),
                "weight": self.ctc_weight,
                "lambda": self.ctc_lambda,
                "temperature": self.ctc_temperature,
                "description": f"Contrastive Teacher Consensus: learns consensus between dual teachers (λ={self.ctc_lambda}, τ={self.ctc_temperature})"
            }

        summary_parts = []
        total_computed = 0.0

        if self.use_base_distillation and ("base_image_distillation_loss" in losses or "base_text_distillation_loss" in losses):
            base_img = float(losses.get('base_image_distillation_loss', torch.tensor(0.0)))
            base_txt = float(losses.get('base_text_distillation_loss', torch.tensor(0.0)))
            base_w = self.base_distillation_weight * (base_img + base_txt) / 2
            summary_parts.append(f"Base: {base_w:.4f}")
            total_computed += base_w

        if self.affinity_image_enabled and "image_affinity_loss" in losses:
            img_aff_w = self.affinity_image_weight * float(losses['image_affinity_loss'])
            summary_parts.append(f"ImgAff: {img_aff_w:.4f}")
            total_computed += img_aff_w

        if self.affinity_text_enabled and "text_affinity_loss" in losses:
            txt_aff_w = self.affinity_text_weight * float(losses['text_affinity_loss'])
            summary_parts.append(f"TxtAff: {txt_aff_w:.4f}")
            total_computed += txt_aff_w

        if self.affinity_cross_modal_enabled and "cross_modal_affinity_loss" in losses:
            cm_w = self.affinity_cross_modal_weight * float(losses['cross_modal_affinity_loss'])
            summary_parts.append(f"CrossModalAff: {cm_w:.4f}")
            total_computed += cm_w

        if self.use_vision_attention_transfer and "vision_attention_transfer_loss" in losses:
            vision_attn_w = self.vision_attention_transfer_weight * float(losses['vision_attention_transfer_loss'])
            summary_parts.append(f"VisionAttn: {vision_attn_w:.4f}")
            total_computed += vision_attn_w

        if self.use_text_attention_transfer and "text_attention_transfer_loss" in losses:
            text_attn_w = self.text_attention_transfer_weight * float(losses['text_attention_transfer_loss'])
            summary_parts.append(f"TextAttn: {text_attn_w:.4f}")
            total_computed += text_attn_w

        if self.use_relational_distillation and "relational_distillation_loss" in losses:
            rel_w = self.relational_distillation_weight * float(losses['relational_distillation_loss'])
            summary_parts.append(f"Relational: {rel_w:.4f}")
            total_computed += rel_w

        if self.use_feature_distillation and "feature_distillation_loss" in losses:
            feat_w = self.feature_distillation_weight * float(losses['feature_distillation_loss'])
            summary_parts.append(f"Feature: {feat_w:.4f}")
            total_computed += feat_w

        if self.use_orthogonal_projection_distillation and "orthogonal_projection_loss" in losses:
            orth_w = self.orthogonal_projection_weight * float(losses['orthogonal_projection_loss'])
            summary_parts.append(f"OrthProj: {orth_w:.4f}")
            total_computed += orth_w

        if self.use_cross_modal_projection_distillation and "cross_modal_projection_loss" in losses:
            cm_proj_w = self.cross_modal_projection_weight * float(losses['cross_modal_projection_loss'])
            summary_parts.append(f"Cross-Modal Projection: {cm_proj_w:.4f}")
            total_computed += cm_proj_w

        if self.use_regularization_distillation and "regularization_distillation_loss" in losses:
            reg_w = self.regularization_distillation_weight * float(losses['regularization_distillation_loss'])
            summary_parts.append(f"Regularization: {reg_w:.4f}")
            total_computed += reg_w

        if self.use_ctc_loss and "ctc_loss" in losses:
            ctc_w = self.ctc_weight * float(losses['ctc_loss'])
            summary_parts.append(f"CTC: {ctc_w:.4f}")
            total_computed += ctc_w

        breakdown["summary"] = " + ".join(summary_parts)
        breakdown["computed_total"] = total_computed

        breakdown["configuration"] = {
            "temperature": self.temperature,
            "use_base_distillation": self.use_base_distillation,
            "use_kl_div": self.use_kl_div,
            "use_relational_distillation": self.use_relational_distillation,
            "use_vision_attention_transfer": self.use_vision_attention_transfer,
            "use_text_attention_transfer": self.use_text_attention_transfer,
            "use_feature_distillation": self.use_feature_distillation,
            "use_reference_distillation": self.use_reference_distillation,
            "use_orthogonal_projection_distillation": self.use_orthogonal_projection_distillation,
            "use_regularization_distillation": self.use_regularization_distillation,

            "affinity_image_enabled": self.affinity_image_enabled,
            "affinity_image_temperature": self.affinity_image_temperature,
            "affinity_image_weight": self.affinity_image_weight,
            "affinity_text_enabled": self.affinity_text_enabled,
            "affinity_text_temperature": self.affinity_text_temperature,
            "affinity_text_weight": self.affinity_text_weight,
            "affinity_cross_modal_enabled": self.affinity_cross_modal_enabled,
            "affinity_cross_modal_temperature": self.affinity_cross_modal_temperature,
            "affinity_cross_modal_weight": self.affinity_cross_modal_weight,

            "attention_temperature": self.attention_temperature,

            "base_distillation_weight": self.base_distillation_weight,
            "relational_distillation_weight": self.relational_distillation_weight,
            "vision_attention_transfer_weight": self.vision_attention_transfer_weight,
            "text_attention_transfer_weight": self.text_attention_transfer_weight,
            "feature_distillation_weight": self.feature_distillation_weight,
            "feature_normalization_type": self.feature_normalization_type,
            "reference_distillation_weight": self.reference_distillation_weight,
            "orthogonal_projection_weight": self.orthogonal_projection_weight,
            "orthogonal_projection_k": self.orthogonal_projection_k,
            "orthogonal_projection_regularization": self.orthogonal_projection_regularization,
            "orthogonal_projection_modality_weight": self.orthogonal_projection_modality_weight,
            "regularization_distillation_weight": self.regularization_distillation_weight,
            "regularization_apply_to_image": self.regularization_apply_to_image,
            "regularization_apply_to_text": self.regularization_apply_to_text,
            "ctc_weight": self.ctc_weight,
            "ctc_lambda": self.ctc_lambda,
            "ctc_temperature": self.ctc_temperature,
        }

        return breakdown

    def _log_component_breakdown(self, losses: Dict[str, torch.Tensor], logger_instance: None) -> str:

        if logger_instance is None:
            logger_instance = logger

        breakdown = self._generate_component_breakdown(losses)
        output_lines = []
        output_lines.append(f"📊 Knowledge Distillation Component Breakdown:")
        output_lines.append(f"   Total Distillation Loss: {breakdown['total_distillation_loss']:.6f}")
        output_lines.append(f"   Temperature: {breakdown['configuration']['temperature']}")
        output_lines.append("")

        base_image_distillation = breakdown["components"]["base_distillation"]["base_image_distillation_loss"]
        base_text_distillation = breakdown["components"]["base_distillation"]["base_text_distillation_loss"]
        output_lines.append(f"   🔄 Base Distillation:")
        output_lines.append(f"      Image→Text KL: {base_image_distillation:.6f}")
        output_lines.append(f"      Text→Image KL: {base_text_distillation:.6f}")
        output_lines.append(f"      Combined Base: {base_image_distillation + base_text_distillation:.6f}")

        if "image_affinity_distillation" in breakdown["components"]:
            img_aff = breakdown["components"]["image_affinity_distillation"]
            output_lines.append(f"   🔄 Image Affinity Distillation:")
            output_lines.append(f"      Loss: {img_aff['image_affinity_loss']:.6f} × {img_aff['weight']:.1f}")
            output_lines.append(f"      Temperature: {img_aff['temperature']}")

        if "text_affinity_distillation" in breakdown["components"]:
            txt_aff = breakdown["components"]["text_affinity_distillation"]
            output_lines.append(f"   🔄 Text Affinity Distillation:")
            output_lines.append(f"      Loss: {txt_aff['text_affinity_loss']:.6f} × {txt_aff['weight']:.1f}")
            output_lines.append(f"      Temperature: {txt_aff['temperature']}")

        if "cross_modal_affinity" in breakdown["components"]:
            cross_modal_affinity = breakdown["components"]["cross_modal_affinity"]
            output_lines.append(f"   🔄 Cross-Modal Affinity:")
            output_lines.append(f"      Loss: {cross_modal_affinity['cross_modal_affinity_loss']:.6f} × {cross_modal_affinity['weight']:.1f}")
            output_lines.append(f"      Temperature: {cross_modal_affinity['temperature']}")

        if "relational_distillation_loss" in breakdown["components"]:
            relational_distillation = breakdown["components"]["relational_distillation"]
            output_lines.append(f"   🔄 Relational Distillation:")
            output_lines.append(f"      Loss: {relational_distillation['relational_distillation_loss']:.6f} × {relational_distillation['weight']:.1f}")

        if "vision_attention_transfer_loss" in breakdown["components"] or "text_attention_transfer_loss" in breakdown["components"]:
            attention_transfer = breakdown["components"]["attention_transfer"]
            output_lines.append(f"   🔄 Attention Transfer:")
            output_lines.append(f"      Vision: {attention_transfer['vision_attention_transfer_loss']:.6f} × {attention_transfer['vision_weight']:.1f}")
            output_lines.append(f"      Text: {attention_transfer['text_attention_transfer_loss']:.6f} × {attention_transfer['text_weight']:.1f}")

        if "feature_distillation_loss" in breakdown["components"]:
            feature_distillation = breakdown["components"]["feature_distillation"]
            output_lines.append(f"   🔄 Feature Distillation:")
            output_lines.append(f"      Loss: {feature_distillation['feature_distillation_loss']:.6f} × {feature_distillation['weight']:.1f}")

        if "reference_distillation_loss" in breakdown["components"]:
            reference_distillation = breakdown["components"]["reference_distillation"]
            output_lines.append(f"   🔄 Reference Distillation:")
            output_lines.append(f"      Loss: {reference_distillation['reference_distillation_loss']:.6f} × {reference_distillation['weight']:.1f}")

        if "orthogonal_projection" in breakdown["components"]:
            orthogonal_projection = breakdown["components"]["orthogonal_projection"]
            output_lines.append(f"   🔄 Orthogonal Projection Distillation:")

            if orthogonal_projection.get('image_projection_loss', 0) > 0:
                output_lines.append(f"      Image Modality:")
                output_lines.append(f"        Projection Loss: {orthogonal_projection['image_projection_loss']:.6f}")
                output_lines.append(f"        Orthogonality Loss: {orthogonal_projection['image_orthogonality_loss']:.6f}")
                output_lines.append(f"        Explained Variance: {orthogonal_projection['image_explained_variance_ratio']:.2%}")

            if orthogonal_projection.get('text_projection_loss', 0) > 0:
                output_lines.append(f"      Text Modality:")
                output_lines.append(f"        Projection Loss: {orthogonal_projection['text_projection_loss']:.6f}")
                output_lines.append(f"        Orthogonality Loss: {orthogonal_projection['text_orthogonality_loss']:.6f}")
                output_lines.append(f"        Explained Variance: {orthogonal_projection['text_explained_variance_ratio']:.2%}")

            output_lines.append(f"      Combined Loss: {orthogonal_projection['orthogonal_projection_loss']:.6f} × {orthogonal_projection['weight']:.1f}")
            output_lines.append(f"      PCA Components: {orthogonal_projection['k']}/{orthogonal_projection['original_dim']}")
            output_lines.append(f"      Modality Weight (Image): {orthogonal_projection['modality_weight']:.2f}")

        output_lines.append("")
        output_lines.append(f"   📋 Summary: {breakdown['summary']}")

        formatted_output = "\n".join(output_lines)
        logger_instance.info(formatted_output)

        return formatted_output


class OrthogonalGradientDistillationLoss(nn.Module):
    def __init__(
        self,
        projection_strength: float = 1.0,
        num_components: int = 256,
        singular_value_threshold: float = 1e-3,
        target_variance: float = 0.9,
        device: torch.device = torch.device('cuda')
    ):
        super().__init__()
        self.projection_strength = float(projection_strength)
        self.num_components = int(num_components)
        self.singular_value_threshold = float(singular_value_threshold)
        self.target_variance = float(target_variance)
        self.device = device

        self._teacher_gradient_basis = None
        self._gradient_basis_metadata = {
            'num_components': 0,
            'explained_variance': 0.0,
            'num_samples': 0,
            'num_classes': 0,
        }

    def compute_teacher_gradient_basis(
        self,
        teacher_model: Any,
        data_loader: Any,
        class_names: List[str],
        *,
        use_template: bool = True,
        max_samples: int = 1000,
    ) -> Dict[str, Any]:

        teacher_was_training = teacher_model.training
        teacher_model.train()

        logit_gradient_samples = []
        sample_count = 0

        logger.info(f"🔧 Computing teacher gradient basis (OGD) on task data:")
        logger.info(f"   Task classes: {len(class_names)}")
        logger.info(f"   Max samples: {max_samples}")

        with torch.enable_grad():
            for batch in data_loader:
                if sample_count >= max_samples:
                    break

                if len(batch) == 3:
                    images, targets, _ = batch
                else:
                    images, targets = batch

                images = images.to(self.device)
                targets = targets.to(self.device)
                B = images.shape[0]

                teacher_outputs = teacher_model(
                    images,
                    texts=class_names,
                    use_template=bool(use_template),
                    output_attentions=False,
                )
                logits = teacher_outputs["logits_per_image"]
                logits.requires_grad_(True)

                loss = F.cross_entropy(logits, targets)

                logit_grads = torch.autograd.grad(
                    outputs=loss,
                    inputs=logits,
                    create_graph=False,
                )[0]

                if not torch.isnan(logit_grads).any():
                    logit_gradient_samples.append(logit_grads.detach().cpu())
                    sample_count += B
                else:
                    logger.warning(f"NaN in logit gradients, skipping batch")

                if sample_count % 200 == 0:
                    logger.info(f"   Collected {len(logit_gradient_samples)} batches ({sample_count}/{max_samples} samples)")

        if not logit_gradient_samples:
            raise ValueError("No gradient samples collected")

        all_grads = torch.cat(logit_gradient_samples, dim=0)
        grad_mean = all_grads.mean(dim=0, keepdim=True)
        grad_centered = all_grads - grad_mean

        U, S, _ = torch.svd(grad_centered.t())

        if S.numel() == 0:
            raise ValueError("SVD returned empty singular values - insufficient gradient samples")

        singular_value_threshold = self.singular_value_threshold * S[0].item()
        effective_rank = (S > singular_value_threshold).sum().item()

        total_variance = (S ** 2).sum()
        cumulative_variance = torch.cumsum(S ** 2, dim=0) / total_variance

        variance_based_k = (cumulative_variance >= self.target_variance).nonzero(as_tuple=True)[0]
        if len(variance_based_k) > 0:
            variance_based_k = variance_based_k[0].item() + 1
        else:
            variance_based_k = S.numel()

        k = min(self.num_components, S.numel(), U.shape[1], effective_rank, variance_based_k)

        explained_var = (S[:k] ** 2).sum() / total_variance

        logger.info(f"   SVD analysis: {S.numel()} total components, {effective_rank} effective rank (threshold={singular_value_threshold:.6f})")
        logger.info(f"   Variance-based k: {variance_based_k} (target: {self.target_variance:.1%})")
        logger.info(f"   Selected k={k} (requested: {self.num_components}, effective: {effective_rank}, variance: {variance_based_k})")
        logger.info(f"   Explained variance: {explained_var.item():.2%}")

        basis = U[:, :k]
        basis, _ = torch.linalg.qr(basis)

        self._teacher_gradient_basis = basis.cpu()
        self._gradient_basis_metadata = {
            'num_components': k,
            'explained_variance': explained_var.item(),
            'num_samples': all_grads.shape[0],
            'num_classes': all_grads.shape[1],
            'effective_rank': effective_rank,
            'variance_based_k': variance_based_k,
            'requested_components': self.num_components,
            'singular_value_threshold': singular_value_threshold,
            'target_variance': self.target_variance,
        }

        logger.info(f"✅ OGD basis computed: {k} components ({explained_var.item():.2%} variance)")
        logger.info(f"   Total samples: {all_grads.shape[0]}, Num classes: {all_grads.shape[1]}")

        if teacher_was_training:
            teacher_model.train()
        else:
            teacher_model.eval()

        return self._gradient_basis_metadata

    def register_projection_hook(self, logits: torch.Tensor) -> Optional[Any]:
        if self._teacher_gradient_basis is None or self.projection_strength <= 0:
            return None

        basis = self._teacher_gradient_basis
        alpha = self.projection_strength

        def hook(grad):
            if grad is None:
                return grad

            basis_device = basis.to(device=grad.device, dtype=grad.dtype)
            B, C = grad.shape

            proj_grad = grad.clone()
            for i in range(B):
                g = grad[i]  # [C]
                proj = basis_device @ (basis_device.t() @ g)  # [C]
                proj_grad[i] = g - alpha * proj

            return proj_grad

        return logits.register_hook(hook)


class SACrEDDistillationLoss(nn.Module):
    def __init__(self,
                 temperature: float = 1.0,
                 similarity_metric: str = 'cosine',
                 attention_head_reduction: str = 'mean',
                 use_cross_modal_similarity: bool = True,
                 target_space: str = 'attention',
                 attention_objective: str = 'teacher_anchor_reference',
                 device: torch.device = torch.device('cuda')):
        super().__init__()
        self.temperature = temperature
        self.similarity_metric = str(similarity_metric).lower()
        self.attention_head_reduction = attention_head_reduction
        self.use_cross_modal_similarity = use_cross_modal_similarity
        target_space = str(target_space).lower()
        if target_space in {"embedding_based", "embeddings"}:
            target_space = "embedding"
        if target_space not in {"attention", "embedding"}:
            raise ValueError(
                f"Unsupported SACrED target_space: {target_space}. "
                "Choose from 'attention' or 'embedding'."
            )
        self.target_space = target_space
        self.attention_objective = self._normalize_attention_objective(attention_objective)
        self.device = device

    def _normalize_attention_objective(self, attention_objective: str) -> str:
        """Normalize SACrED attention-objective aliases to canonical names."""
        objective = str(attention_objective).lower().strip()
        aliases = {
            "teacher_anchor": "teacher_anchor_reference",
            "teacher_anchored": "teacher_anchor_reference",
            "teacher_anchored_reference": "teacher_anchor_reference",
            "teacher_anchor_reference": "teacher_anchor_reference",
            "reference_anchor": "teacher_anchor_reference",
            "legacy": "cross_image_relation",
            "cross_image": "cross_image_relation",
            "cross_image_relation": "cross_image_relation",
            "algorithm_b": "cross_image_relation",
            "pre_fix": "pre_fix_cross_image_relation",
            "pre_fix_cross_image": "pre_fix_cross_image_relation",
            "pre_fix_cross_image_relation": "pre_fix_cross_image_relation",
        }
        if objective not in aliases:
            raise ValueError(
                f"Unsupported SACrED attention_objective: {attention_objective}. "
                "Choose from 'teacher_anchor_reference', 'cross_image_relation', "
                "or 'pre_fix_cross_image_relation'."
            )
        return aliases[objective]

    def compute_attention_similarity(self,
                                   attention_a: torch.Tensor,
                                   attention_b: torch.Tensor) -> torch.Tensor:
        attn_a = self._reduce_attention_heads(attention_a)
        attn_b = self._reduce_attention_heads(attention_b)

        assert attn_a.shape == attn_b.shape, f"Attention dimensions mismatch: {attn_a.shape} vs {attn_b.shape}"

        batch_size = attn_a.shape[0]

        attn_a_flat = attn_a.view(batch_size, -1)
        attn_b_flat = attn_b.view(batch_size, -1)

        attn_a_norm = F.softmax(attn_a_flat, dim=-1)
        attn_b_norm = F.softmax(attn_b_flat, dim=-1)

        similarity = F.cosine_similarity(attn_a_norm, attn_b_norm, dim=-1)

        return similarity

    def compute_embedding_similarity(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor,
    ) -> torch.Tensor:
        if embedding_a.shape != embedding_b.shape:
            raise ValueError(f"Embedding dimensions mismatch: {embedding_a.shape} vs {embedding_b.shape}")

        embedding_a = F.normalize(embedding_a, dim=-1, p=2)
        embedding_b = F.normalize(embedding_b, dim=-1, p=2)
        return F.cosine_similarity(embedding_a, embedding_b, dim=-1)

    def _compute_cross_modal_similarity(self,
                                      image_embeds: torch.Tensor,
                                      text_embeds: torch.Tensor) -> torch.Tensor:
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        cross_modal_matrix = torch.matmul(image_embeds, text_embeds.T)

        return cross_modal_matrix

    def _reduce_attention_heads(self, attention: torch.Tensor) -> torch.Tensor:
        if self.attention_head_reduction == "mean":
            return attention.mean(dim=1)
        elif self.attention_head_reduction == "max":
            return attention.max(dim=1)[0]
        elif self.attention_head_reduction == "first":
            return attention[:, 0]
        else:
            return attention.mean(dim=1)

    def extract_prediction_similarities(
        self,
        model: nn.Module,
        images: torch.Tensor,
        class_names: List[str]
    ) -> torch.Tensor:
        with torch.no_grad():
            outputs = None

            if hasattr(model, 'zero_shot_classify'):
                try:
                    outputs = model.zero_shot_classify(images, class_names=class_names)
                except Exception as e:
                    logger.debug(f"zero_shot_classify with class_names failed: {e}")
                    try:
                        outputs = model.zero_shot_classify(images, texts=class_names)
                    except Exception as e2:
                        logger.debug(f"zero_shot_classify with texts failed: {e2}")

            if outputs is None:
                try:
                    outputs = model(images, class_names=class_names, output_attentions=False)
                except (TypeError, AttributeError) as e:
                    logger.debug(f"Forward with class_names failed: {e}")

            if outputs is None:
                try:
                    outputs = model(images, texts=class_names, output_attentions=False)
                except (TypeError, AttributeError) as e:
                    logger.debug(f"Forward with texts failed: {e}")

            if outputs is None:
                raise ValueError(f"Could not call model {type(model).__name__} with images and class_names")

            if 'probs' in outputs and outputs['probs'] is not None:
                return outputs['probs']
            elif 'logits_per_image' in outputs and outputs['logits_per_image'] is not None:
                return F.softmax(outputs['logits_per_image'], dim=-1)
            elif 'logits' in outputs and outputs['logits'] is not None:
                return F.softmax(outputs['logits'], dim=-1)
            elif 'image_embeds' in outputs and 'text_embeds' in outputs:
                img_embeds = F.normalize(outputs['image_embeds'], dim=-1, p=2)
                txt_embeds = F.normalize(outputs['text_embeds'], dim=-1, p=2)
                logits = img_embeds @ txt_embeds.t()
                logit_scale = outputs.get('logit_scale', torch.tensor(100.0, device=logits.device))
                return F.softmax(logits * logit_scale, dim=-1)
            else:
                raise ValueError(f"No predictions found in model outputs. Available keys: {list(outputs.keys())}")

    def compute_prediction_relational_distance(
        self,
        pred_a: torch.Tensor,
        pred_b: torch.Tensor,
    ) -> torch.Tensor:

        entropy_a = -(pred_a * torch.log(pred_a + 1e-8)).sum(dim=-1)  # [B]
        entropy_b = -(pred_b * torch.log(pred_b + 1e-8)).sum(dim=-1)  # [B]

        entropy_sim = 1.0 - torch.abs(entropy_a - entropy_b) / (entropy_a + entropy_b + 1e-8)

        conf_a = pred_a.max(dim=-1)[0]  # [B]
        conf_b = pred_b.max(dim=-1)[0]  # [B]
        conf_sim = 1.0 - torch.abs(conf_a - conf_b)

        similarity = (entropy_sim + conf_sim) / 2.0

        return similarity  # [B]

    def _get_expert_class_names(self, expert: nn.Module) -> Optional[List[str]]:
        for attr in ['class_names', '_class_names', 'task_class_names']:
            if hasattr(expert, attr):
                names = getattr(expert, attr)
                if names is not None and len(names) > 0:
                    return names

        if hasattr(expert, 'text_encoder') and hasattr(expert.text_encoder, 'class_names'):
            return expert.text_encoder.class_names

        logger.debug("Could not find class names for reference expert directly")
        return None

    def extract_expert_attention_maps(self,
                                    expert: nn.Module,
                                    images: torch.Tensor,
                                    texts: Optional[List[str]] = None,
                                    allow_grad: bool = False) -> Dict[str, torch.Tensor]:
        try:
            attention_maps: Dict[str, torch.Tensor] = {}
            input_device = images.device

            if hasattr(expert, "extract_vision_attention"):
                try:
                    with torch.no_grad() if not allow_grad else torch.enable_grad():
                        vision_attn = expert.extract_vision_attention(images, layer_indices=None)

                    if isinstance(vision_attn, dict):
                        keys = sorted(k for k in vision_attn.keys() if k.startswith("layer_"))
                        if keys:
                            vision_attn = vision_attn[keys[-1]]

                    if isinstance(vision_attn, torch.Tensor) and vision_attn.numel() > 0:
                        attention_maps["vision_attention"] = vision_attn.to(input_device)
                except RuntimeError as mem_err:
                    if "out of memory" in str(mem_err).lower():
                        logger.warning("OOM in optimized attention extraction, clearing cache and retrying")
                        torch.cuda.empty_cache()
                    else:
                        raise
                except Exception as e:
                    logger.warning(
                        f"Optimized expert vision attention extraction failed, "
                        f"falling back to standard forward: {e}"
                    )

            if "vision_attention" not in attention_maps:
                logger.warning("Standard attention extraction disabled to prevent OOM")

            if not attention_maps:
                raise ValueError("No attention maps found in expert outputs")

            return attention_maps

        except Exception as e:
            logger.error(f"Failed to extract attention from expert: {e}")
            torch.cuda.empty_cache()
            raise e

    def extract_base_vlm_attention_maps(self,
                                      base_model: nn.Module,
                                      images: torch.Tensor,
                                      texts: List[str],
                                      num_references: int) -> Dict[str, Dict[str, torch.Tensor]]:
        try:
            with torch.no_grad():
                attention_maps = {}

                student_attention = self._extract_attention_maps(base_model, images, texts)

                if self.use_cross_modal_similarity:
                    cross_modal = self._extract_cross_modal_similarity(base_model, images, texts)
                    if cross_modal is not None:
                        student_attention["cross_modal_similarity"] = cross_modal

                attention_maps["student"] = student_attention

                attention_maps["references"] = []
                for _ in range(num_references):
                    ref_attention = self._extract_attention_maps(base_model, images, texts)

                    if self.use_cross_modal_similarity:
                        cross_modal = self._extract_cross_modal_similarity(base_model, images, texts)
                        if cross_modal is not None:
                            ref_attention["cross_modal_similarity"] = cross_modal

                    attention_maps["references"].append(ref_attention)

                return attention_maps

        except Exception as e:
            logger.error(f"Failed to extract base VLM attention: {e}")
            from src.comet.utils.gpu_memory import list_gpu_tensors
            list_gpu_tensors()
            raise e

    def _extract_attention_maps(self,
                                model: nn.Module,
                                images: torch.Tensor,
                                texts: List[str]) -> Dict[str, torch.Tensor]:
        try:
            attention_maps: Dict[str, torch.Tensor] = {}
            input_device = images.device

            if hasattr(model, "extract_vision_attention"):
                try:
                    with torch.no_grad():
                        vision_attn = model.extract_vision_attention(images, layer_indices=None)
                    if isinstance(vision_attn, dict):
                        keys = sorted(k for k in vision_attn.keys() if k.startswith("layer_"))
                        if keys:
                            vision_attn = vision_attn[keys[-1]]
                    if isinstance(vision_attn, torch.Tensor) and vision_attn.numel() > 0:
                        attention_maps["vision_attention"] = vision_attn.to(input_device)
                except RuntimeError as mem_err:
                    if "out of memory" in str(mem_err).lower():
                        logger.debug(f"OOM in optimized vision attention extraction")
                        torch.cuda.empty_cache()
                    else:
                        raise
                except Exception as e:
                    logger.debug(f"Optimized base-model vision attention extraction failed: {e}")

            if hasattr(model, "extract_text_attention"):
                try:
                    with torch.no_grad():
                        text_attn = model.extract_text_attention(texts, layer_indices=None)
                    if isinstance(text_attn, dict):
                        keys = sorted(k for k in text_attn.keys() if k.startswith("layer_"))
                        if keys:
                            text_attn = text_attn[keys[-1]]
                    if isinstance(text_attn, torch.Tensor) and text_attn.numel() > 0:
                        attention_maps["text_attention"] = text_attn.to(input_device)
                except RuntimeError as mem_err:
                    if "out of memory" in str(mem_err).lower():
                        logger.debug(f"OOM in optimized text attention extraction")
                        torch.cuda.empty_cache()
                    else:
                        raise
                except Exception as e:
                    logger.debug(f"Optimized base-model text attention extraction failed: {e}")

            if not attention_maps:
                try:
                    with torch.no_grad():
                        outputs = model(images, texts=texts, output_attentions=True)

                    if "vision_attentions" in outputs:
                        vision_attn_dict = outputs["vision_attentions"]
                        vision_keys = sorted(k for k in vision_attn_dict.keys() if k.startswith("layer_"))
                        if vision_keys:
                            vision_attention = vision_attn_dict[vision_keys[-1]]
                            if isinstance(vision_attention, torch.Tensor):
                                attention_maps["vision_attention"] = vision_attention.to(input_device)
                            for k in vision_keys[:-1]:
                                if k in vision_attn_dict:
                                    del vision_attn_dict[k]

                    if "text_attentions" in outputs:
                        text_attn_dict = outputs["text_attentions"]
                        text_keys = sorted(k for k in text_attn_dict.keys() if k.startswith("layer_"))
                        if text_keys:
                            text_attention = text_attn_dict[text_keys[-1]]
                            if isinstance(text_attention, torch.Tensor):
                                attention_maps["text_attention"] = text_attention.to(input_device)
                            for k in text_keys[:-1]:
                                if k in text_attn_dict:
                                    del text_attn_dict[k]
                except RuntimeError as mem_err:
                    if "out of memory" in str(mem_err).lower():
                        logger.warning(f"OOM in standard attention extraction")
                        torch.cuda.empty_cache()
                        raise
                    raise

            if not attention_maps:
                raise ValueError("No attention maps extracted from model")

            return attention_maps

        except Exception as e:
            logger.error(f"Attention extraction failed: {e}")
            torch.cuda.empty_cache()
            raise e

    def _extract_cross_modal_similarity(self,
                                       model: nn.Module,
                                       images: torch.Tensor,
                                       texts: List[str],
                                       allow_grad: bool = False) -> Optional[torch.Tensor]:
        try:
            input_device = images.device
            if allow_grad:
                outputs = model(images, texts=texts, output_attentions=False)
            else:
                with torch.no_grad():
                    outputs = model(images, texts=texts, output_attentions=False)

            if 'image_embeds' in outputs and 'text_embeds' in outputs:
                img_embeds = F.normalize(outputs['image_embeds'], dim=-1)
                txt_embeds = F.normalize(outputs['text_embeds'], dim=-1)

                cross_modal_similarity = img_embeds @ txt_embeds.t()
                return cross_modal_similarity.to(input_device)

            return None

        except RuntimeError as mem_err:
            if "out of memory" in str(mem_err).lower():
                logger.debug(f"OOM in cross-modal similarity extraction")
                torch.cuda.empty_cache()
                return None
            raise
        except Exception as e:
            logger.debug(f"Could not extract cross-modal similarity: {e}")
            return None

    def _extract_embeddings(
        self,
        model: nn.Module,
        images: torch.Tensor,
        texts: Optional[List[str]],
        allow_grad: bool = False,
    ) -> Dict[str, torch.Tensor]:
        input_device = images.device

        def _call_model() -> Dict[str, Any]:
            try:
                return model(images, texts=texts, output_attentions=False)
            except TypeError:
                if texts is None:
                    raise
                return model(images, class_names=texts, output_attentions=False)

        if allow_grad:
            outputs = _call_model()
        else:
            with torch.no_grad():
                outputs = _call_model()

        embeddings: Dict[str, torch.Tensor] = {}
        if "image_embeds" in outputs and outputs["image_embeds"] is not None:
            embeddings["image_embedding"] = outputs["image_embeds"].to(input_device)
        elif "embedding" in outputs and outputs["embedding"] is not None:
            embeddings["image_embedding"] = outputs["embedding"].to(input_device)

        if "text_embeds" in outputs and outputs["text_embeds"] is not None:
            embeddings["text_embedding"] = outputs["text_embeds"].to(input_device)

        if "image_embedding" not in embeddings:
            raise ValueError(f"No image embedding found in model outputs. Available keys: {list(outputs.keys())}")

        return embeddings

    def _apply_sacred_weights(
        self,
        diff: torch.Tensor,
        mask: Optional[torch.Tensor],
        sample_weights: Optional[torch.Tensor],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        weights = torch.ones_like(diff, device=device)

        if sample_weights is not None:
            sample_weights = sample_weights.to(device).float()
            if sample_weights.shape != diff.shape:
                logger.debug(
                    "Skipping SACrED sample weights due to shape mismatch: "
                    f"{sample_weights.shape} vs {diff.shape}"
                )
            else:
                weights = weights * sample_weights

        if mask is not None:
            mask = mask.to(device)
            if mask.shape != diff.shape:
                logger.debug(
                    "Skipping SACrED mask due to shape mismatch: "
                    f"{mask.shape} vs {diff.shape}"
                )
            else:
                weights = weights * mask.float()

        if weights.sum() <= 0:
            return None

        return (weights * diff).sum() / (weights.sum() + 1e-8)

    def _relational_matrix_loss(
        self,
        student_a: torch.Tensor,
        ref_b: torch.Tensor,
        base_a: torch.Tensor,
        base_b: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Full pairwise relational distillation between an A-batch and a B-batch.

        Builds the [Na, Nb] cosine-similarity matrix between A-samples and B-samples
        for both the (student vs reference-expert) pair and the (base vs base) target,
        then matches them. Using every (i, j) pair removes the arbitrary batch-index
        pairing of the previous diagonal-only formulation, where unrelated images at
        the same batch position were compared. Per-reference-sample masks/weights act
        on the B (column) dimension.
        """
        sa = F.normalize(student_a, dim=-1, p=2)
        rb = F.normalize(ref_b, dim=-1, p=2)
        ba = F.normalize(base_a, dim=-1, p=2)
        bb = F.normalize(base_b, dim=-1, p=2)

        student_rel = sa @ rb.t()              # [Na, Nb], gradient flows via student
        target_rel = (ba @ bb.t()).detach()    # [Na, Nb]
        diff = torch.abs(student_rel - target_rel)  # [Na, Nb]

        col_loss = diff.mean(dim=0)            # [Nb], averaged over A-samples
        weights = torch.ones_like(col_loss)
        if sample_weights is not None and sample_weights.numel() == col_loss.numel():
            weights = weights * sample_weights.to(col_loss.device).float().view(-1)
        if mask is not None and mask.numel() == col_loss.numel():
            weights = weights * mask.to(col_loss.device).float().view(-1)
        if weights.sum() <= 0:
            return None
        return (weights * col_loss).sum() / (weights.sum() + 1e-8)

    @staticmethod
    def _ref_key(ref_expert: nn.Module) -> str:
        """Stable per-reference dict key.

        Prefers a stable expert-manager key stamped on the module by the
        co-activation producer; falls back to object identity (valid only within a
        single step, the only scope in which these payload dicts are used).
        """
        key = getattr(ref_expert, "_sacred_ref_key", None)
        return str(key) if key is not None else str(id(ref_expert))

    def _resolve_ref_payload(
        self,
        ref_expert: nn.Module,
        coactivation_masks: Optional[Dict[str, torch.Tensor]],
        coactivation_weights: Optional[Dict[str, torch.Tensor]],
        ref_weights: Optional[Dict[str, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[str, float, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Resolve per-reference key, global weight, co-activation mask and soft
        sample-weights from the optional payload dicts. Shared by every SACrED path."""
        ref_key = self._ref_key(ref_expert)

        ref_global_weight = 1.0
        if ref_weights is not None and ref_key in ref_weights:
            w_val = ref_weights[ref_key]
            ref_global_weight = float(w_val.item()) if isinstance(w_val, torch.Tensor) else float(w_val)

        mask = None
        if coactivation_masks is not None and ref_key in coactivation_masks:
            mask = coactivation_masks[ref_key]
            if mask is not None and mask.dtype != torch.bool:
                mask = mask.bool()

        sample_weights = None
        if coactivation_weights is not None and ref_key in coactivation_weights:
            sample_weights = coactivation_weights[ref_key]
            if sample_weights is not None and sample_weights.dim() > 1:
                sample_weights = sample_weights.view(-1)
            if sample_weights is not None:
                sample_weights = sample_weights.to(device).float()

        return ref_key, ref_global_weight, mask, sample_weights

    def _warn_if_no_comparisons(self, num_valid: int, num_refs: int, objective: str) -> None:
        """Surface the silent-degradation case where SACrED contributes no signal."""
        if num_refs > 0 and num_valid == 0:
            logger.warning(
                "SACrED (%s): 0 of %d reference experts produced a valid comparison; "
                "loss is 0 this step (check co-activation masks / attention extraction).",
                objective, num_refs,
            )

    def _forward_embedding(
        self,
        student_expert: nn.Module,
        reference_experts: List[nn.Module],
        base_model: nn.Module,
        reference_images: torch.Tensor,
        reference_texts: List[str],
        new_task_images: torch.Tensor,
        new_task_texts: List[str],
        coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
        coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
        ref_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        input_device = reference_images.device

        student_embeds = self._extract_embeddings(
            student_expert, new_task_images, new_task_texts, allow_grad=True
        )
        base_new_embeds = self._extract_embeddings(
            base_model, new_task_images, new_task_texts, allow_grad=False
        )
        base_ref_embeds = self._extract_embeddings(
            base_model, reference_images, reference_texts, allow_grad=False
        )

        has_text_target = (
            "text_embedding" in base_new_embeds
            and "text_embedding" in base_ref_embeds
            and "text_embedding" in student_embeds
        )

        sacred_loss = torch.tensor(0.0, device=input_device, requires_grad=True)
        num_valid_comparisons = 0

        for ref_expert in reference_experts:
            ref_key, ref_global_weight, mask, sample_weights = self._resolve_ref_payload(
                ref_expert, coactivation_masks, coactivation_weights, ref_weights, input_device
            )

            original_device = next(ref_expert.parameters()).device
            if original_device != input_device:
                ref_expert.to(input_device)

            ref_embeds = self._extract_embeddings(
                ref_expert, reference_images, reference_texts, allow_grad=False
            )

            if original_device != input_device:
                ref_expert.to(original_device)
                torch.cuda.empty_cache()

            image_loss = self._relational_matrix_loss(
                student_a=student_embeds["image_embedding"],
                ref_b=ref_embeds["image_embedding"],
                base_a=base_new_embeds["image_embedding"],
                base_b=base_ref_embeds["image_embedding"],
                mask=mask,
                sample_weights=sample_weights,
            )

            ref_loss = torch.tensor(0.0, device=input_device)
            ref_terms = 0
            if image_loss is not None:
                ref_loss = ref_loss + image_loss
                ref_terms += 1

            if has_text_target and "text_embedding" in ref_embeds:
                text_loss = self._relational_matrix_loss(
                    student_a=student_embeds["text_embedding"],
                    ref_b=ref_embeds["text_embedding"],
                    base_a=base_new_embeds["text_embedding"],
                    base_b=base_ref_embeds["text_embedding"],
                    mask=None,
                    sample_weights=None,
                )
                if text_loss is not None:
                    ref_loss = ref_loss + text_loss
                    ref_terms += 1

            if ref_terms > 0:
                sacred_loss = sacred_loss + (ref_loss / ref_terms) * ref_global_weight
                num_valid_comparisons += 1

        torch.cuda.empty_cache()
        self._warn_if_no_comparisons(num_valid_comparisons, len(reference_experts), "embedding")
        return sacred_loss / max(num_valid_comparisons, 1)

    def calculate_sacred_loss(self,
                            student_attention_map: torch.Tensor,
                            reference_attention_maps: List[torch.Tensor],
                            base_vlm_student_attention_map: torch.Tensor,
                            base_vlm_reference_attention_maps: List[torch.Tensor],
                            attention_type: str = "vision") -> torch.Tensor:
        sacred_loss = torch.tensor(0.0, device=student_attention_map.device)
        k = len(reference_attention_maps)

        if k == 0:
            return sacred_loss

        for i in range(k):
            ref_attention = reference_attention_maps[i]
            base_ref_attention = base_vlm_reference_attention_maps[i]

            student_ref_sim = self._compute_attention_cosine_similarity(
                student_attention_map, ref_attention
            )

            base_student_ref_sim = self._compute_attention_cosine_similarity(
                base_vlm_student_attention_map, base_ref_attention
            )

            expert_loss = F.l1_loss(student_ref_sim, base_student_ref_sim)

            sacred_loss = sacred_loss + expert_loss

        return sacred_loss

    def _compute_attention_kl_divergence(self,
                                       attention_a: torch.Tensor,
                                       attention_b: torch.Tensor) -> torch.Tensor:

        if attention_a.dim() == 4 and attention_a.shape[1] > 1:
            attention_a = attention_a.mean(dim=1)  # [B, L, L]
            attention_b = attention_b.mean(dim=1)  # [B, L, L]
        elif attention_a.dim() == 4:
            attention_a = attention_a.squeeze(1)  # [B, L, L]
            attention_b = attention_b.squeeze(1)  # [B, L, L]

        batch_size = attention_a.shape[0]

        attention_a_flat = attention_a.view(batch_size, -1)  # [B, L*L]
        attention_b_flat = attention_b.view(batch_size, -1)  # [B, L*L]

        attention_a_dist = F.softmax(attention_a_flat / self.temperature, dim=-1)  # [B, L*L]
        attention_b_dist = F.softmax(attention_b_flat / self.temperature, dim=-1)  # [B, L*L]

        log_attention_a = F.log_softmax(attention_a_flat / self.temperature, dim=-1)
        log_attention_b = F.log_softmax(attention_b_flat / self.temperature, dim=-1)

        kl_div = attention_a_dist * (log_attention_a - log_attention_b)

        kl_per_sample = kl_div.sum(dim=-1)  # [B]

        return kl_per_sample

    def _temper_attention(self, attention: torch.Tensor) -> torch.Tensor:
        """Head-reduce a post-softmax attention map and temperature-temper its rows.

        Transformer attention rows are already probability distributions over keys,
        so we temper in log-space (softmax(log p / T)) rather than running softmax
        on the already-normalized weights a second time. At T=1 this is the identity,
        and the SACrED temperature now actually controls the comparison.
        """
        if attention.dim() == 4:
            attention = self._reduce_attention_heads(attention)  # [B, L, L]
        log_p = torch.log(attention.clamp_min(1e-8))
        return F.softmax(log_p / self.temperature, dim=-1)

    def _compute_attention_cosine_similarity(self,
                                           attention_a: torch.Tensor,
                                           attention_b: torch.Tensor) -> torch.Tensor:
        a = self._temper_attention(attention_a)  # [B, L, L]
        b = self._temper_attention(attention_b)  # [B, L, L]
        row_cos = F.cosine_similarity(a, b, dim=-1)  # [B, L]
        return row_cos.mean(dim=-1)  # [B]

    def _attention_kl_distance(
        self,
        attention_a: torch.Tensor,
        attention_b: torch.Tensor,
    ) -> torch.Tensor:
        """Per-row symmetric KL divergence between two attention maps -> [B, L].

        Each query row of a tempered attention map is a probability distribution over
        keys, so a (symmetrized) KL divergence is the natural distance and has far more
        dynamic range than cosine on the positive orthant. Symmetric so it behaves as a
        proper non-negative distance for the teacher-anchor objective.
        """
        a = self._temper_attention(attention_a)  # [B, L, L]
        b = self._temper_attention(attention_b)  # [B, L, L]
        if a.shape != b.shape:
            raise ValueError(f"Attention distance dimensions mismatch: {a.shape} vs {b.shape}")
        log_a = torch.log(a.clamp_min(1e-8))
        log_b = torch.log(b.clamp_min(1e-8))
        kl_ab = (a * (log_a - log_b)).sum(dim=-1)  # [B, L] KL(a||b) per row
        kl_ba = (b * (log_b - log_a)).sum(dim=-1)  # [B, L] KL(b||a) per row
        return 0.5 * (kl_ab + kl_ba)  # [B, L]

    def _compute_attention_distance(
        self,
        attention_a: torch.Tensor,
        attention_b: torch.Tensor,
    ) -> torch.Tensor:
        """Per-row distance between two attention maps -> [B, L].

        Keeps the full per-query-row structure (no pooling-before-distance), so the
        gradient constrains every attention row instead of only the pooled average.
        Metric is selected by ``similarity_metric`` ('cosine' default, or 'kl').
        """
        if self.similarity_metric == "kl":
            return self._attention_kl_distance(attention_a, attention_b)
        a = self._temper_attention(attention_a)  # [B, L, L]
        b = self._temper_attention(attention_b)  # [B, L, L]
        if a.shape != b.shape:
            raise ValueError(f"Attention distance dimensions mismatch: {a.shape} vs {b.shape}")
        return 1.0 - F.cosine_similarity(a, b, dim=-1)  # [B, L]

    def _compute_cross_modal_similarity_distance(self,
                                                similarity_a: torch.Tensor,
                                                similarity_b: torch.Tensor) -> torch.Tensor:
        sim_a_norm = F.softmax(similarity_a, dim=-1)  # [B, C]
        sim_b_norm = F.softmax(similarity_b, dim=-1)  # [B, C]
        similarity = F.cosine_similarity(sim_a_norm, sim_b_norm, dim=-1)  # [B]

        return similarity

    def _forward_teacher_anchor_attention(
        self,
        student_expert: nn.Module,
        reference_experts: List[nn.Module],
        base_model: nn.Module,
        reference_images: torch.Tensor,
        reference_texts: List[str],
        coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
        coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
        ref_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute teacher-anchored SACED on the shared reference batch."""
        input_device = reference_images.device

        student_attention_maps = self.extract_expert_attention_maps(
            student_expert, reference_images, reference_texts, allow_grad=True
        )
        if "vision_attention" not in student_attention_maps:
            raise RuntimeError("Failed to extract student vision attention on reference_images")
        s_attn = student_attention_maps["vision_attention"]
        del student_attention_maps
        torch.cuda.empty_cache()

        base_ref_attention_maps = self._extract_attention_maps(
            base_model, reference_images, reference_texts
        )
        if "vision_attention" not in base_ref_attention_maps:
            raise RuntimeError("Failed to extract base model vision attention on reference_images")
        base_ref_attn = base_ref_attention_maps["vision_attention"]
        del base_ref_attention_maps
        torch.cuda.empty_cache()

        student_teacher_distance = self._compute_attention_distance(s_attn, base_ref_attn)  # [B, L]

        sacred_loss = torch.tensor(0.0, device=input_device, requires_grad=True)
        num_valid_comparisons = 0

        for ref_idx, ref_expert in enumerate(reference_experts):
            ref_key, ref_global_weight, mask, sample_weights = self._resolve_ref_payload(
                ref_expert, coactivation_masks, coactivation_weights, ref_weights, input_device
            )

            if ref_idx > 0:
                torch.cuda.empty_cache()

            original_device = next(ref_expert.parameters()).device
            if original_device != input_device:
                ref_expert.to(input_device)

            ref_attention_maps = self.extract_expert_attention_maps(
                ref_expert, reference_images, reference_texts, allow_grad=False
            )

            if original_device != input_device:
                ref_expert.to(original_device)
                torch.cuda.empty_cache()

            if "vision_attention" not in ref_attention_maps:
                logger.warning(f"No vision_attention for reference expert {ref_idx}, skipping")
                del ref_attention_maps
                continue

            r_attn = ref_attention_maps["vision_attention"]
            del ref_attention_maps

            ref_teacher_distance = self._compute_attention_distance(r_attn, base_ref_attn).detach()  # [B, L]
            del r_attn
            torch.cuda.empty_cache()

            # Match the student's per-row distance-to-teacher against the reference's,
            # then reduce over rows -> [B]. Diffing before the row-mean constrains each
            # attention row rather than only the per-sample average.
            diff = torch.abs(student_teacher_distance - ref_teacher_distance).mean(dim=-1)  # [B]
            vision_loss = self._apply_sacred_weights(diff, mask, sample_weights, input_device)
            if vision_loss is not None:
                sacred_loss = sacred_loss + vision_loss * ref_global_weight
                num_valid_comparisons += 1

            del ref_teacher_distance

        del s_attn
        del base_ref_attn
        del student_teacher_distance
        torch.cuda.empty_cache()

        self._warn_if_no_comparisons(num_valid_comparisons, len(reference_experts), "teacher_anchor_reference")
        return sacred_loss / max(num_valid_comparisons, 1)

    def _forward_cross_image_attention(
        self,
        student_expert: nn.Module,
        reference_experts: List[nn.Module],
        base_model: nn.Module,
        reference_images: torch.Tensor,
        reference_texts: List[str],
        new_task_images: torch.Tensor,
        new_task_texts: List[str],
        coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
        coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
        ref_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute the legacy cross-image SACrED attention relation."""
        input_device = reference_images.device

        student_attention_maps = self.extract_expert_attention_maps(
            student_expert, new_task_images, new_task_texts, allow_grad=True
        )
        if "vision_attention" not in student_attention_maps:
            raise RuntimeError("Failed to extract student vision attention on new_task_images")
        s_attn = student_attention_maps["vision_attention"]
        del student_attention_maps
        torch.cuda.empty_cache()

        base_new_attention_maps = self._extract_attention_maps(
            base_model, new_task_images, new_task_texts
        )
        if "vision_attention" not in base_new_attention_maps:
            raise RuntimeError("Failed to extract base model vision attention on new_task_images")
        base_new_attn = base_new_attention_maps["vision_attention"]
        del base_new_attention_maps
        torch.cuda.empty_cache()

        base_ref_attention_maps = self._extract_attention_maps(
            base_model, reference_images, reference_texts
        )
        if "vision_attention" not in base_ref_attention_maps:
            raise RuntimeError("Failed to extract base model vision attention on reference_images")
        base_ref_attn = base_ref_attention_maps["vision_attention"]
        del base_ref_attention_maps
        torch.cuda.empty_cache()

        # Flatten tempered attention maps into per-image signatures so the pairwise
        # relation matrix below uses every (new-image, ref-image) pair instead of the
        # arbitrary same-batch-index diagonal.
        s_sig = self._temper_attention(s_attn).flatten(1)                          # [Nn, L*L], grad
        base_new_sig = self._temper_attention(base_new_attn).flatten(1).detach()   # [Nn, L*L]
        base_ref_sig = self._temper_attention(base_ref_attn).flatten(1).detach()   # [Nr, L*L]

        del base_new_attn
        del base_ref_attn
        del s_attn
        torch.cuda.empty_cache()

        sacred_loss = torch.tensor(0.0, device=input_device, requires_grad=True)
        num_valid_comparisons = 0

        for ref_idx, ref_expert in enumerate(reference_experts):
            ref_key, ref_global_weight, mask, sample_weights = self._resolve_ref_payload(
                ref_expert, coactivation_masks, coactivation_weights, ref_weights, input_device
            )

            if ref_idx > 0:
                torch.cuda.empty_cache()

            original_device = next(ref_expert.parameters()).device
            if original_device != input_device:
                ref_expert.to(input_device)

            ref_attention_maps = self.extract_expert_attention_maps(
                ref_expert, reference_images, reference_texts, allow_grad=False
            )

            if original_device != input_device:
                ref_expert.to(original_device)
                torch.cuda.empty_cache()

            if "vision_attention" not in ref_attention_maps:
                logger.warning(f"No vision_attention for reference expert {ref_idx}, skipping")
                del ref_attention_maps
                continue

            r_attn = ref_attention_maps["vision_attention"]
            del ref_attention_maps

            r_sig = self._temper_attention(r_attn).flatten(1)  # [Nr, L*L]
            del r_attn
            torch.cuda.empty_cache()

            vision_loss = self._relational_matrix_loss(
                student_a=s_sig,
                ref_b=r_sig,
                base_a=base_new_sig,
                base_b=base_ref_sig,
                mask=mask,
                sample_weights=sample_weights,
            )
            del r_sig
            if vision_loss is not None:
                sacred_loss = sacred_loss + vision_loss * ref_global_weight
                num_valid_comparisons += 1

        del s_sig
        del base_new_sig
        del base_ref_sig
        torch.cuda.empty_cache()

        self._warn_if_no_comparisons(num_valid_comparisons, len(reference_experts), "cross_image_relation")
        return sacred_loss / max(num_valid_comparisons, 1)

    def _forward_pre_fix_cross_image_attention(
        self,
        student_expert: nn.Module,
        reference_experts: List[nn.Module],
        base_model: nn.Module,
        reference_images: torch.Tensor,
        reference_texts: List[str],
        new_task_images: torch.Tensor,
        new_task_texts: List[str],
        coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
        coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
        ref_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Reproduce the submission-era SACrED cross-image objective.

        This compatibility branch is deliberately opt-in. It keeps the original
        same-index attention relation and 100x internal scaling so a one-factor
        sweep can separate objective migration from the five documented fixes.
        """
        input_device = reference_images.device
        student_maps = self.extract_expert_attention_maps(
            student_expert, new_task_images, new_task_texts, allow_grad=True
        )
        base_new_maps = self._extract_attention_maps(
            base_model, new_task_images, new_task_texts
        )
        base_ref_maps = self._extract_attention_maps(
            base_model, reference_images, reference_texts
        )
        if (
            "vision_attention" not in student_maps
            or "vision_attention" not in base_new_maps
            or "vision_attention" not in base_ref_maps
        ):
            raise RuntimeError("pre-fix SACrED requires vision attention maps")

        student_attention = student_maps["vision_attention"]
        target_similarity = self._compute_attention_cosine_similarity(
            base_new_maps["vision_attention"], base_ref_maps["vision_attention"]
        ).detach()
        sacred_loss = torch.tensor(0.0, device=input_device, requires_grad=True)
        num_valid_comparisons = 0

        for ref_expert in reference_experts:
            _, ref_global_weight, mask, sample_weights = self._resolve_ref_payload(
                ref_expert,
                coactivation_masks,
                coactivation_weights,
                ref_weights,
                input_device,
            )
            original_device = next(ref_expert.parameters()).device
            if original_device != input_device:
                ref_expert.to(input_device)
            ref_maps = self.extract_expert_attention_maps(
                ref_expert, reference_images, reference_texts, allow_grad=False
            )
            if original_device != input_device:
                ref_expert.to(original_device)
            if "vision_attention" not in ref_maps:
                continue

            student_ref_similarity = self._compute_attention_cosine_similarity(
                student_attention, ref_maps["vision_attention"]
            )
            weights = torch.ones_like(student_ref_similarity)
            if sample_weights is not None:
                weights = weights * sample_weights
            if mask is not None:
                weights = weights * mask.float()
            if weights.sum() > 0:
                difference = torch.abs(student_ref_similarity - target_similarity)
                vision_loss = (weights * difference).sum() / (weights.sum() + 1e-8)
                sacred_loss = (
                    sacred_loss + vision_loss * ref_global_weight * 100.0
                )
                num_valid_comparisons += 1

        self._warn_if_no_comparisons(
            num_valid_comparisons,
            len(reference_experts),
            "pre_fix_cross_image_relation",
        )
        return sacred_loss / max(num_valid_comparisons, 1)

    def forward(self,
                student_expert: nn.Module,
                reference_experts: List[nn.Module],
                base_model: nn.Module,
                reference_images: torch.Tensor,
                reference_texts: List[str],
                new_task_images: Optional[torch.Tensor] = None,
                new_task_texts: Optional[List[str]] = None,
                expert_manager: Optional[Any] = None,
                coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
                coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
                ref_weights: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        input_device = reference_images.device

        if not reference_experts:
            return torch.tensor(0.0, device=input_device, requires_grad=True)

        if new_task_texts is None:
            new_task_texts = reference_texts

        if self.target_space == "embedding":
            if new_task_images is None:
                raise ValueError(
                    "SACrED embedding target requires new_task_images. "
                    "Pass current training batch images via new_task_images parameter."
                )
            return self._forward_embedding(
                student_expert=student_expert,
                reference_experts=reference_experts,
                base_model=base_model,
                reference_images=reference_images,
                reference_texts=reference_texts,
                new_task_images=new_task_images,
                new_task_texts=new_task_texts,
                coactivation_masks=coactivation_masks,
                coactivation_weights=coactivation_weights,
                ref_weights=ref_weights,
            )

        if self.attention_objective == "cross_image_relation":
            if new_task_images is None:
                raise ValueError(
                    "Legacy SACrED cross_image_relation requires new_task_images. "
                    "Pass current training batch images via new_task_images parameter."
                )
            return self._forward_cross_image_attention(
                student_expert=student_expert,
                reference_experts=reference_experts,
                base_model=base_model,
                reference_images=reference_images,
                reference_texts=reference_texts,
                new_task_images=new_task_images,
                new_task_texts=new_task_texts,
                coactivation_masks=coactivation_masks,
                coactivation_weights=coactivation_weights,
                ref_weights=ref_weights,
            )

        if self.attention_objective == "pre_fix_cross_image_relation":
            if new_task_images is None:
                raise ValueError(
                    "Pre-fix SACrED requires new_task_images. "
                    "Pass current training batch images via new_task_images."
                )
            return self._forward_pre_fix_cross_image_attention(
                student_expert=student_expert,
                reference_experts=reference_experts,
                base_model=base_model,
                reference_images=reference_images,
                reference_texts=reference_texts,
                new_task_images=new_task_images,
                new_task_texts=new_task_texts,
                coactivation_masks=coactivation_masks,
                coactivation_weights=coactivation_weights,
                ref_weights=ref_weights,
            )

        return self._forward_teacher_anchor_attention(
            student_expert=student_expert,
            reference_experts=reference_experts,
            base_model=base_model,
            reference_images=reference_images,
            reference_texts=reference_texts,
            coactivation_masks=coactivation_masks,
            coactivation_weights=coactivation_weights,
            ref_weights=ref_weights,
        )

    def forward_legacy(self,
                       student_expert: nn.Module,
                       reference_experts: List[nn.Module],
                       base_model: nn.Module,
                       reference_images: torch.Tensor,
                       reference_texts: List[str],
                       expert_manager: Optional[Any] = None,
                       coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
                       coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
                       ref_weights: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """Older same-reference SACrED loss implementation retained for compatibility.

        - Uses optional co-activation soft sample weights (if provided).
        - Uses any provided co-activation masks for per-sample filtering.
        - Optionally includes a cross-modal similarity term when enabled and available.
        """
        input_device = reference_images.device
        if not reference_experts:
            return torch.tensor(0.0, device=input_device)
        try:
            student_attention_maps = self.extract_expert_attention_maps(
                student_expert, reference_images, reference_texts, allow_grad=True
            )

            base_student_attention_maps = self._extract_attention_maps(
                base_model, reference_images, reference_texts
            )

            sacred_loss = torch.tensor(0.0, device=input_device)
            num_valid_comparisons = 0

            for ref_expert in reference_experts:
                try:
                    ref_key, ref_global_weight, mask, sample_weights = self._resolve_ref_payload(
                        ref_expert, coactivation_masks, coactivation_weights, ref_weights, input_device
                    )

                    original_device = next(ref_expert.parameters()).device
                    if original_device != input_device:
                        ref_expert.to(input_device)

                    ref_attention_maps = self.extract_expert_attention_maps(
                        ref_expert, reference_images, reference_texts, allow_grad=False
                    )

                    if original_device != input_device:
                        ref_expert.to(original_device)

                    ref_class_names = self._get_expert_class_names(ref_expert)
                    if ref_class_names is None:
                        ref_class_names = reference_texts
                        logger.debug("Using reference_texts as class names for reference expert")

                    base_ref_attention_maps = self._extract_attention_maps(
                        base_model, reference_images, ref_class_names
                    )

                    if ("vision_attention" in student_attention_maps and
                        "vision_attention" in ref_attention_maps and
                        "vision_attention" in base_student_attention_maps and
                        "vision_attention" in base_ref_attention_maps):

                        s_attn = student_attention_maps["vision_attention"]
                        r_attn = ref_attention_maps["vision_attention"]
                        bs_attn = base_student_attention_maps["vision_attention"]
                        br_attn = base_ref_attention_maps["vision_attention"]

                        sim_sr = self._compute_attention_cosine_similarity(s_attn, r_attn)  # [B]
                        sim_bsbr = self._compute_attention_cosine_similarity(bs_attn, br_attn)  # [B]
                        w = torch.ones_like(sim_sr)
                        if sample_weights is not None:
                            w = w * sample_weights
                        if mask is not None:
                            w = w * mask.float()
                        if w.sum() > 0:
                            diff = torch.abs(sim_sr - sim_bsbr)  # [B]
                            vision_loss = (w * diff).sum() / (w.sum() + 1e-8)
                            sacred_loss = sacred_loss + vision_loss * ref_global_weight
                            num_valid_comparisons += 1

                    if self.use_cross_modal_similarity:
                        if ("cross_modal_similarity" in student_attention_maps and
                            "cross_modal_similarity" in ref_attention_maps and
                            "cross_modal_similarity" in base_student_attention_maps and
                            "cross_modal_similarity" in base_ref_attention_maps):

                            s_cm = student_attention_maps["cross_modal_similarity"]
                            r_cm = ref_attention_maps["cross_modal_similarity"]
                            bs_cm = base_student_attention_maps["cross_modal_similarity"]
                            br_cm = base_ref_attention_maps["cross_modal_similarity"]

                            sim_sr = self._compute_cross_modal_similarity_distance(s_cm, r_cm)  # [B]
                            sim_bsbr = self._compute_cross_modal_similarity_distance(bs_cm, br_cm)  # [B]
                            w = torch.ones_like(sim_sr)
                            if sample_weights is not None:
                                w = w * sample_weights
                            if mask is not None:
                                w = w * mask.float()
                            if w.sum() > 0:
                                diff = torch.abs(sim_sr - sim_bsbr)  # [B]
                                cm_loss = (w * diff).sum() / (w.sum() + 1e-8)
                                sacred_loss = sacred_loss + cm_loss * ref_global_weight
                                num_valid_comparisons += 1

                except Exception as ref_error:
                    logger.warning(f"Failed to compute SACrED for reference expert (legacy): {ref_error}")
                    continue
            self._warn_if_no_comparisons(num_valid_comparisons, len(reference_experts), "legacy")
            return sacred_loss / max(num_valid_comparisons, 1)

        except Exception as e:
            logger.error(f"SACrED legacy computation failed: {e}")
            return torch.tensor(0.0, device=input_device)

    def _compute_sacred_attention_loss(self,
                                      student_attn: torch.Tensor,
                                      ref_attn: torch.Tensor,
                                      base_student_attn: torch.Tensor,
                                      base_ref_attn: torch.Tensor) -> torch.Tensor:
        student_ref_sim = self._compute_attention_cosine_similarity(
            student_attn, ref_attn
        )
        base_student_ref_sim = self._compute_attention_cosine_similarity(
            base_student_attn, base_ref_attn
        )

        return F.l1_loss(student_ref_sim, base_student_ref_sim) * 100

    def _compute_sacred_cross_modal_loss(self,
                                        student_cm: torch.Tensor,
                                        ref_cm: torch.Tensor,
                                        base_student_cm: torch.Tensor,
                                        base_ref_cm: torch.Tensor) -> torch.Tensor:
        student_ref_sim = self._compute_cross_modal_similarity_distance(
            student_cm, ref_cm
        )
        base_student_ref_sim = self._compute_cross_modal_similarity_distance(
            base_student_cm, base_ref_cm
        )

        return F.l1_loss(student_ref_sim, base_student_ref_sim) * 100


class KnowledgeDistillationManager(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()

        self.config = config
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        kd_cfg = self.config['knowledge_distillation']

        self.temperature = kd_cfg['temperature']
        self.use_base_distillation = kd_cfg['use_base_distillation']
        self.use_kl_div = kd_cfg['use_kl_div']
        self.use_relational_distillation = kd_cfg['use_relational_distillation']
        self.use_vision_attention_transfer = kd_cfg['use_vision_attention_transfer']
        self.use_text_attention_transfer = kd_cfg['use_text_attention_transfer']
        self.use_feature_distillation = kd_cfg['use_feature_distillation']
        self.use_reference_distillation = kd_cfg['use_reference_distillation']

        self.vision_layer_indices = kd_cfg['vision_layer_indices']
        self.text_layer_indices = kd_cfg['text_layer_indices']

        self.affinity_image_enabled = kd_cfg['affinity_distillation']['image']['enabled']
        self.affinity_image_temperature = kd_cfg['affinity_distillation']['image']['temperature']
        self.affinity_image_weight = kd_cfg['affinity_distillation']['image']['weight']
        self.affinity_text_enabled = kd_cfg['affinity_distillation']['text']['enabled']
        self.affinity_text_temperature = kd_cfg['affinity_distillation']['text']['temperature']
        self.affinity_text_weight = kd_cfg['affinity_distillation']['text']['weight']
        self.affinity_cross_modal_enabled = kd_cfg['affinity_distillation']['cross_modal']['enabled']
        self.affinity_cross_modal_temperature = kd_cfg['affinity_distillation']['cross_modal']['temperature']
        self.affinity_cross_modal_weight = kd_cfg['affinity_distillation']['cross_modal']['weight']
        self.affinity_cross_modal_logit_scale_mode = str(
            kd_cfg['affinity_distillation']['cross_modal'].get(
                'logit_scale_mode', 'symmetric'
            )
        )
        cross_modal_warmup_cfg = kd_cfg['affinity_distillation']['cross_modal'].get('progressive_warmup', {})
        self.affinity_cross_modal_progressive_warmup_enabled = bool(cross_modal_warmup_cfg.get('enabled', False))
        self.affinity_cross_modal_progressive_warmup_start_iteration = int(cross_modal_warmup_cfg.get('start_iteration', 0))
        self.affinity_cross_modal_progressive_warmup_iterations = int(cross_modal_warmup_cfg.get('warmup_iterations', 0))
        self.affinity_cross_modal_progressive_warmup_initial_temperature = float(cross_modal_warmup_cfg.get('initial_temperature', self.affinity_cross_modal_temperature))
        self.affinity_cross_modal_progressive_warmup_final_temperature = float(cross_modal_warmup_cfg.get('final_temperature', self.affinity_cross_modal_temperature))
        self.affinity_cross_modal_progressive_warmup_schedule_type = str(cross_modal_warmup_cfg.get('schedule_type', 'cosine'))

        image_warmup_cfg = kd_cfg['affinity_distillation']['image'].get('progressive_warmup', {})
        self.affinity_image_progressive_warmup_enabled = bool(image_warmup_cfg.get('enabled', False))
        self.affinity_image_progressive_warmup_start_iteration = int(image_warmup_cfg.get('start_iteration', 0))
        self.affinity_image_progressive_warmup_iterations = int(image_warmup_cfg.get('warmup_iterations', 0))
        self.affinity_image_progressive_warmup_initial_temperature = float(image_warmup_cfg.get('initial_temperature', self.affinity_image_temperature))
        self.affinity_image_progressive_warmup_final_temperature = float(image_warmup_cfg.get('final_temperature', self.affinity_image_temperature))
        self.affinity_image_progressive_warmup_schedule_type = str(image_warmup_cfg.get('schedule_type', 'cosine'))

        text_warmup_cfg = kd_cfg['affinity_distillation']['text'].get('progressive_warmup', {})
        self.affinity_text_progressive_warmup_enabled = bool(text_warmup_cfg.get('enabled', False))
        self.affinity_text_progressive_warmup_start_iteration = int(text_warmup_cfg.get('start_iteration', 0))
        self.affinity_text_progressive_warmup_iterations = int(text_warmup_cfg.get('warmup_iterations', 0))
        self.affinity_text_progressive_warmup_initial_temperature = float(text_warmup_cfg.get('initial_temperature', self.affinity_text_temperature))
        self.affinity_text_progressive_warmup_final_temperature = float(text_warmup_cfg.get('final_temperature', self.affinity_text_temperature))
        self.affinity_text_progressive_warmup_schedule_type = str(text_warmup_cfg.get('schedule_type', 'cosine'))

        self.attention_temperature = kd_cfg['attention_temperature']

        self.base_distillation_weight = kd_cfg['base_distillation_weight']
        self.relational_distillation_weight = kd_cfg['relational_distillation_weight']
        self.vision_attention_transfer_weight = kd_cfg['vision_attention_transfer_weight']
        self.text_attention_transfer_weight = kd_cfg['text_attention_transfer_weight']
        self.feature_distillation_weight = kd_cfg['feature_distillation_weight']
        self.reference_distillation_weight = kd_cfg['reference_distillation_weight']

        self.feature_normalization_type = kd_cfg['feature_normalization_type']

        image_enabled = bool(kd_cfg['orthogonal_projection']['image']['enabled'])
        text_enabled = bool(kd_cfg['orthogonal_projection']['text']['enabled'])

        image_weight = float(kd_cfg['orthogonal_projection']['image']['weight']) if image_enabled else 0.0
        text_weight = float(kd_cfg['orthogonal_projection']['text']['weight']) if text_enabled else 0.0
        total_weight = image_weight + text_weight

        self.orthogonal_projection_k = int(kd_cfg['orthogonal_projection']['k'])
        self.orthogonal_projection_regularization = float(kd_cfg['orthogonal_projection']['regularization'])
        self.orthogonal_projection_use_precomputed = bool(kd_cfg['orthogonal_projection']['use_precomputed'])
        self.orthogonal_projection_use_eigenvalue_weighting = bool(kd_cfg['orthogonal_projection']['use_eigenvalue_weighting'])
        self.orthogonal_projection_loss_type = str(kd_cfg['orthogonal_projection']['projection_loss_type'])

        self.use_orthogonal_projection_distillation = image_enabled or text_enabled
        if self.use_orthogonal_projection_distillation and total_weight > 0.0:
            self.orthogonal_projection_weight = total_weight
            self.orthogonal_projection_modality_weight = image_weight / total_weight
        else:
            self.orthogonal_projection_weight = 0.0
            self.orthogonal_projection_modality_weight = 0.5

        if image_enabled and text_enabled:
            self.orthogonal_projection_modality = "both"
        elif image_enabled:
            self.orthogonal_projection_modality = "image"
        elif text_enabled:
            self.orthogonal_projection_modality = "text"
        else:
            self.orthogonal_projection_modality = "image"
        self.use_cross_modal_projection_distillation = bool(kd_cfg['orthogonal_projection']['cross_modal']['enabled'])
        if self.use_cross_modal_projection_distillation:
            self.cross_modal_projection_weight = float(kd_cfg['orthogonal_projection']['cross_modal']['weight'])
            self.cross_modal_projection_k = int(kd_cfg['orthogonal_projection']['k'])
            self.cross_modal_projection_regularization = float(kd_cfg['orthogonal_projection']['cross_modal']['regularization'])
            self.cross_modal_alignment_ratio = float(kd_cfg['orthogonal_projection']['cross_modal']['alignment_ratio'])
            self.cross_modal_projection_use_precomputed = bool(kd_cfg['orthogonal_projection']['use_precomputed'])
        else:
            self.cross_modal_projection_weight = 0.0
            self.cross_modal_projection_k = int(kd_cfg['orthogonal_projection']['k'])
            self.cross_modal_projection_regularization = float(kd_cfg['orthogonal_projection']['cross_modal']['regularization'])
            self.cross_modal_alignment_ratio = float(kd_cfg['orthogonal_projection']['cross_modal']['alignment_ratio'])
            self.cross_modal_projection_use_precomputed = bool(kd_cfg['orthogonal_projection']['use_precomputed'])

        self.use_regularization_distillation = bool(kd_cfg['use_regularization_distillation'])
        self.regularization_distillation_weight = float(kd_cfg['regularization_distillation_weight'])
        self.regularization_apply_to_image = bool(kd_cfg['regularization_apply_to_image'])
        self.regularization_apply_to_text = bool(kd_cfg['regularization_apply_to_text'])
        self.regularization_eps = float(kd_cfg['regularization_eps'])
        self.regularization_center_features = bool(kd_cfg['regularization_center_features'])

        self.use_ctc_loss = kd_cfg['use_ctc_loss']
        self.ctc_weight = kd_cfg['ctc_weight']
        self.ctc_lambda = kd_cfg['ctc_lambda']
        self.ctc_temperature = kd_cfg['ctc_temperature']

        self.progressive_distillation = kd_cfg['progressive_distillation']['enabled']
        self.start_iteration = kd_cfg['progressive_distillation']['start_iteration']
        self.warmup_iterations = kd_cfg['progressive_distillation']['warmup_iterations']
        self.max_lambda = kd_cfg['progressive_distillation']['max_lambda']
        self.use_smoothstep = kd_cfg['progressive_distillation']['use_smoothstep']

        self.progressive_temperature = kd_cfg['progressive_temperature']['enabled']
        self.initial_temperature = self.temperature
        self.final_temperature = kd_cfg['progressive_temperature']['final_temperature']
        self.temperature_warmup_iterations = kd_cfg['progressive_temperature']['warmup_iterations']
        self.schedule_type = kd_cfg['progressive_temperature']['schedule_type']

        kd_device = self.device

        self.use_sacred_distillation = kd_cfg['use_sacred_distillation']
        self.sacred_weight = kd_cfg['sacred_weight']
        self.sacred_temperature = kd_cfg['sacred_temperature']
        self.sacred_similarity_metric = kd_cfg['sacred_similarity_metric']
        self.sacred_attention_head_reduction = kd_cfg['sacred_attention_head_reduction']
        self.sacred_use_cross_modal_similarity = kd_cfg['sacred_use_cross_modal_similarity']
        self.sacred_target_space = str(kd_cfg.get('sacred_target_space', 'attention'))
        self.sacred_attention_objective = str(
            kd_cfg.get('sacred_attention_objective', 'teacher_anchor_reference')
        )
        self.sacred_start_task = validate_sacred_start_task(
            kd_cfg.get('sacred_start_task', 0)
        )
        self.log_sacred_grad_norm: bool = bool(kd_cfg.get('log_sacred_grad_norm', False))
        self.sacred_grad_norm_log_interval: int = int(kd_cfg.get('sacred_grad_norm_log_interval', 200))
        sacred_gradient_gate_cfg = kd_cfg.get('sacred_gradient_conflict_gate', {})
        self.sacred_gradient_conflict_gate_enabled: bool = bool(
            sacred_gradient_gate_cfg.get('enabled', False)
        )
        self.sacred_gradient_conflict_gate_threshold: float = float(
            sacred_gradient_gate_cfg.get('threshold', 0.0)
        )
        if (
            not math.isfinite(self.sacred_gradient_conflict_gate_threshold)
            or not -1.0 <= self.sacred_gradient_conflict_gate_threshold <= 1.0
        ):
            raise ValueError(
                "knowledge_distillation.sacred_gradient_conflict_gate.threshold "
                "must be finite and within [-1, 1]"
            )
        self.sacred_gradient_conflict_gate_log_interval: int = max(
            1, int(sacred_gradient_gate_cfg.get('log_interval', 50))
        )

        self.use_orthogonal_gradient_distillation = kd_cfg['use_orthogonal_gradient_distillation']
        self.orthogonal_gradient_num_components = int(kd_cfg['orthogonal_gradient_num_components'])
        self.orthogonal_gradient_max_samples = int(kd_cfg['orthogonal_gradient_max_samples'])
        self.orthogonal_gradient_singular_value_threshold = float(kd_cfg['orthogonal_gradient_singular_value_threshold'])
        self.orthogonal_gradient_target_variance = float(kd_cfg['orthogonal_gradient_target_variance'])

        if self.use_sacred_distillation:
            self.sacred_loss_fn = SACrEDDistillationLoss(
                temperature=self.sacred_temperature,
                similarity_metric=self.sacred_similarity_metric,
                attention_head_reduction=self.sacred_attention_head_reduction,
                use_cross_modal_similarity=self.sacred_use_cross_modal_similarity,
                target_space=self.sacred_target_space,
                attention_objective=self.sacred_attention_objective,
                device=kd_device
            )

        if self.use_orthogonal_gradient_distillation:
            self.ogd_loss_fn = OrthogonalGradientDistillationLoss(
                num_components=self.orthogonal_gradient_num_components,
                singular_value_threshold=self.orthogonal_gradient_singular_value_threshold,
                target_variance=self.orthogonal_gradient_target_variance,
                device=kd_device
            )

        self.loss_fn = MultiModalDistillationLoss(
            temperature=self.temperature,
            device=kd_device,
            use_base_distillation=self.use_base_distillation,
            use_kl_div=self.use_kl_div,
            use_relational_distillation=self.use_relational_distillation,
            use_vision_attention_transfer=self.use_vision_attention_transfer,
            use_text_attention_transfer=self.use_text_attention_transfer,
            use_feature_distillation=self.use_feature_distillation,
            use_reference_distillation=self.use_reference_distillation,
            use_orthogonal_projection_distillation=self.use_orthogonal_projection_distillation,
            use_regularization_distillation=self.use_regularization_distillation,
            use_ctc_loss=self.use_ctc_loss,
            attention_temperature=self.attention_temperature,
            base_distillation_weight=self.base_distillation_weight,
            relational_distillation_weight=self.relational_distillation_weight,
            affinity_image_enabled=self.affinity_image_enabled,
            affinity_image_temperature=self.affinity_image_temperature,
            affinity_image_weight=self.affinity_image_weight,
            affinity_text_enabled=self.affinity_text_enabled,
            affinity_text_temperature=self.affinity_text_temperature,
            affinity_text_weight=self.affinity_text_weight,
            affinity_cross_modal_enabled=self.affinity_cross_modal_enabled,
            affinity_cross_modal_temperature=self.affinity_cross_modal_temperature,
            affinity_cross_modal_weight=self.affinity_cross_modal_weight,
            affinity_cross_modal_logit_scale_mode=self.affinity_cross_modal_logit_scale_mode,
            affinity_cross_modal_progressive_warmup_enabled=self.affinity_cross_modal_progressive_warmup_enabled,
            affinity_cross_modal_progressive_warmup_start_iteration=self.affinity_cross_modal_progressive_warmup_start_iteration,
            affinity_cross_modal_progressive_warmup_iterations=self.affinity_cross_modal_progressive_warmup_iterations,
            affinity_cross_modal_progressive_warmup_initial_temperature=self.affinity_cross_modal_progressive_warmup_initial_temperature,
            affinity_cross_modal_progressive_warmup_final_temperature=self.affinity_cross_modal_progressive_warmup_final_temperature,
            affinity_cross_modal_progressive_warmup_schedule_type=self.affinity_cross_modal_progressive_warmup_schedule_type,
            vision_attention_transfer_weight=self.vision_attention_transfer_weight,
            text_attention_transfer_weight=self.text_attention_transfer_weight,
            feature_distillation_weight=self.feature_distillation_weight,
            reference_distillation_weight=self.reference_distillation_weight,
            orthogonal_projection_weight=self.orthogonal_projection_weight,
            regularization_distillation_weight=self.regularization_distillation_weight,
            ctc_weight=self.ctc_weight,
            feature_normalization_type=self.feature_normalization_type,
            orthogonal_projection_k=self.orthogonal_projection_k,
            orthogonal_projection_regularization=self.orthogonal_projection_regularization,
            orthogonal_projection_modality_weight=self.orthogonal_projection_modality_weight,
            orthogonal_projection_modality=self.orthogonal_projection_modality,
            orthogonal_projection_use_precomputed=self.orthogonal_projection_use_precomputed,
            orthogonal_projection_use_eigenvalue_weighting=self.orthogonal_projection_use_eigenvalue_weighting,
            orthogonal_projection_loss_type=self.orthogonal_projection_loss_type,
            use_cross_modal_projection_distillation=self.use_cross_modal_projection_distillation,
            cross_modal_projection_weight=self.cross_modal_projection_weight,
            cross_modal_projection_k=self.cross_modal_projection_k,
            cross_modal_projection_regularization=self.cross_modal_projection_regularization,
            cross_modal_alignment_ratio=self.cross_modal_alignment_ratio,
            cross_modal_projection_use_precomputed=self.cross_modal_projection_use_precomputed,
            regularization_apply_to_image=self.regularization_apply_to_image,
            regularization_apply_to_text=self.regularization_apply_to_text,
            regularization_eps=self.regularization_eps,
            regularization_center_features=self.regularization_center_features,
            ctc_lambda=self.ctc_lambda,
            ctc_temperature=self.ctc_temperature,
            # Progressive distillation parameters
            progressive_distillation=self.progressive_distillation,
            start_iteration=self.start_iteration,
            warmup_iterations=self.warmup_iterations,
            max_lambda=self.max_lambda,
            use_smoothstep=self.use_smoothstep,
            # Progressive temperature parameters
            progressive_temperature=self.progressive_temperature,
            final_temperature=self.final_temperature,
            temperature_warmup_iterations=self.temperature_warmup_iterations,
            schedule_type=self.schedule_type,
        )

        # P4: Per-modality affinity warmup config injection (backward-compatible;
        # defaults are enabled=False so existing behavior is preserved)
        self.loss_fn.affinity_image_progressive_warmup_enabled = self.affinity_image_progressive_warmup_enabled
        self.loss_fn.affinity_image_progressive_warmup_start_iteration = self.affinity_image_progressive_warmup_start_iteration
        self.loss_fn.affinity_image_progressive_warmup_iterations = self.affinity_image_progressive_warmup_iterations
        self.loss_fn.affinity_image_progressive_warmup_initial_temperature = self.affinity_image_progressive_warmup_initial_temperature
        self.loss_fn.affinity_image_progressive_warmup_final_temperature = self.affinity_image_progressive_warmup_final_temperature
        self.loss_fn.affinity_image_progressive_warmup_schedule_type = self.affinity_image_progressive_warmup_schedule_type
        self.loss_fn.affinity_text_progressive_warmup_enabled = self.affinity_text_progressive_warmup_enabled
        self.loss_fn.affinity_text_progressive_warmup_start_iteration = self.affinity_text_progressive_warmup_start_iteration
        self.loss_fn.affinity_text_progressive_warmup_iterations = self.affinity_text_progressive_warmup_iterations
        self.loss_fn.affinity_text_progressive_warmup_initial_temperature = self.affinity_text_progressive_warmup_initial_temperature
        self.loss_fn.affinity_text_progressive_warmup_final_temperature = self.affinity_text_progressive_warmup_final_temperature
        self.loss_fn.affinity_text_progressive_warmup_schedule_type = self.affinity_text_progressive_warmup_schedule_type

        # P4 invariant: per-modality warmup attrs must be all-or-nothing.
        # Guards against silent misconfiguration if a future field is added
        # to the config but not to the injection block above.
        _image_attrs = [
            "affinity_image_progressive_warmup_enabled",
            "affinity_image_progressive_warmup_start_iteration",
            "affinity_image_progressive_warmup_iterations",
            "affinity_image_progressive_warmup_initial_temperature",
            "affinity_image_progressive_warmup_final_temperature",
            "affinity_image_progressive_warmup_schedule_type",
        ]
        _text_attrs = [a.replace("_image_", "_text_") for a in _image_attrs]
        for _group, _attrs in (("image", _image_attrs), ("text", _text_attrs)):
            _present = [hasattr(self.loss_fn, a) for a in _attrs]
            assert all(_present) or not any(_present), (
                f"P4 invariant violation: {_group} warmup attrs are "
                f"partially configured. Present: "
                f"{[a for a, p in zip(_attrs, _present) if p]}"
            )

        logger.info(f"Parameters: temperature={self.temperature}, max_lambda={self.max_lambda}")
        if self.progressive_temperature:
            logger.info(f"Progressive temperature: {self.initial_temperature} → {self.final_temperature}")
        if self.use_feature_distillation:
            logger.info(f"🔄 Feature distillation enabled - normalization_type={self.feature_normalization_type}")
        if self.use_reference_distillation:
            logger.info("🔄 Reference distillation enabled - will use external datasets when provided")
        if self.use_orthogonal_projection_distillation:
            logger.info(f"🔄 Orthogonal projection distillation enabled - k={self.orthogonal_projection_k}, regularization={self.orthogonal_projection_regularization}, modality={self.orthogonal_projection_modality}")
        if self.use_regularization_distillation:
            modalities = []
            if self.regularization_apply_to_image:
                modalities.append("Image")
            if self.regularization_apply_to_text:
                modalities.append("Text")
            modality_str = " + ".join(modalities) if modalities else "None"
            logger.info(f"🎨 Whitening regularization enabled - modalities: {modality_str}, weight={self.regularization_distillation_weight}")
        if self.use_sacred_distillation:
            logger.info(f"🔮 SACrED distillation enabled - Prediction-based relational preservation (entropy + confidence)")
            logger.info(
                f"   Temperature: {self.sacred_temperature}, Weight: {self.sacred_weight}, "
                f"Target space: {self.sacred_target_space}, Attention objective: {self.sacred_attention_objective}"
            )
            if self.sacred_gradient_conflict_gate_enabled:
                logger.info(
                    "   Gradient-conflict gate enabled with cosine threshold %.4f",
                    self.sacred_gradient_conflict_gate_threshold,
                )
        if self.use_orthogonal_gradient_distillation:
            logger.info(f"🎯 Orthogonal Gradient Distillation:")
            logger.info(f"   Num components (k): {self.orthogonal_gradient_num_components}")
            logger.info(f"   Max samples: {self.orthogonal_gradient_max_samples}")
            logger.info(f"   Singular value threshold: {self.orthogonal_gradient_singular_value_threshold} (relative to largest)")
            logger.info(f"   Target variance: {self.orthogonal_gradient_target_variance:.1%}")
            logger.info(f"   Method: Logit-space projection on task data (teacher-only, architecture-agnostic)")
        if self.use_ctc_loss:
            logger.info(f"🎯 CTC (Contrastive Teacher Consensus) enabled - λ={self.ctc_lambda}, τ={self.ctc_temperature}, weight={self.ctc_weight}")

    def set_iteration(self, iteration: int) -> None:
        if hasattr(self.loss_fn, 'set_iteration'):
            self.loss_fn.set_iteration(iteration)

    def set_temperature(self, temperature: float) -> None:
        if hasattr(self.loss_fn, 'set_temperature'):
            self.loss_fn.set_temperature(temperature)

    def compute_loss(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
        dual_teacher_outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:

        if self.progressive_temperature:
            temperature = self.loss_fn.compute_progressive_temperature(self.loss_fn.current_iteration)
            self.set_temperature(temperature)

        losses = self.loss_fn(
            student_outputs,
            teacher_outputs,
            vision_layer_indices=self.vision_layer_indices,
            text_layer_indices=self.text_layer_indices,
            dual_teacher_outputs=dual_teacher_outputs
        )

        distillation_loss = losses['distillation_loss']
        if self.progressive_distillation:
            weight = self.loss_fn.compute_progressive_lambda(self.loss_fn.current_iteration)
            total_distillation_loss = weight * distillation_loss
        else:
            total_distillation_loss = distillation_loss

        losses['total_distillation_loss'] = total_distillation_loss

        return losses

    def get_component_breakdown(self, losses: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        loss_fn = self.loss_fn
        return loss_fn._generate_component_breakdown(losses)

    def get_detailed_summary(self, losses: Dict[str, torch.Tensor]) -> str:
        breakdown = self.get_component_breakdown(losses)
        return breakdown.get("summary", f"Total: {float(losses['total_distillation_loss']):.4f}")

    def log_component_breakdown(self, losses: Dict[str, torch.Tensor], logger_instance: None) -> str:
        loss_fn = self.loss_fn
        return loss_fn._log_component_breakdown(losses, logger_instance)

    def precompute_pca_statistics(
        self,
        data_loader: Any,
        teacher_model: Any,
        modality: str = 'both',
        max_samples: int = 10000,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        return self.loss_fn.precompute_pca_statistics(
            data_loader, teacher_model, modality, max_samples, device
        )

    def save_precomputed_pca(self, filepath: str) -> None:
        self.loss_fn.save_precomputed_pca(filepath)

    def load_precomputed_pca(self, filepath: str) -> None:
        self.loss_fn.load_precomputed_pca(filepath)

    def load_precomputed_pca_modality(self, filepath: str, modality: str) -> None:
        if not hasattr(self.loss_fn, "load_precomputed_pca_modality"):
            raise AttributeError(
                "Underlying loss function does not support load_precomputed_pca_modality"
            )
        self.loss_fn.load_precomputed_pca_modality(filepath, modality)

    def precompute_cross_modal_pca_statistics(
        self,
        data_loader: Any,
        teacher_model: Any,
        max_samples: int = 10000,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.loss_fn.precompute_cross_modal_pca_statistics(
            data_loader, teacher_model, max_samples, device
        )

    def save_precomputed_cross_modal_pca(self, filepath: str) -> None:
        torch.save({
            'cross_modal': self.loss_fn._precomputed_pca['cross_modal']
        }, filepath)
        logger.info(f"Saved cross-modal PCA statistics to {filepath}")

    def load_precomputed_cross_modal_pca(self, filepath: str) -> None:
        data = torch.load(filepath, map_location='cpu')
        self.loss_fn._precomputed_pca['cross_modal'] = data['cross_modal']
        logger.info(f"Loaded cross-modal PCA statistics from {filepath}")

    def compute_ogd_basis_on_task_data(
        self,
        teacher_model: Any,
        data_loader: Any,
        class_names: List[str],
        *,
        use_template: bool = True,
    ) -> Dict[str, Any]:

        if not hasattr(self, 'ogd_loss_fn'):
            raise ValueError("OGD not enabled. Set use_orthogonal_gradient_distillation=true")

        return self.ogd_loss_fn.compute_teacher_gradient_basis(
            teacher_model=teacher_model,
            data_loader=data_loader,
            class_names=class_names,
            use_template=bool(use_template),
            max_samples=self.orthogonal_gradient_max_samples,
        )

    def register_ogd_hook(self, logits: torch.Tensor) -> Optional[Any]:
        if not hasattr(self, 'ogd_loss_fn'):
            return None
        return self.ogd_loss_fn.register_projection_hook(logits)

    def compute_sacred_loss(self,
                          student_expert,
                          reference_experts: List[Any],
                          base_model,
                          reference_images: torch.Tensor,
                          reference_texts: List[str],
                          new_task_images: Optional[torch.Tensor] = None,
                          new_task_texts: Optional[List[str]] = None,
                          current_iteration: Optional[int] = None,
                          coactivation_masks: Optional[Dict[str, torch.Tensor]] = None,
                          coactivation_weights: Optional[Dict[str, torch.Tensor]] = None,
                          ref_weights: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:

        if not self.use_sacred_distillation:
            return {'sacred_loss': torch.tensor(0.0, device=reference_images.device)}

        scale = 1.0
        if self.progressive_distillation and current_iteration is not None:
            if current_iteration < self.start_iteration:
                scale = 0.0
            elif current_iteration < self.start_iteration + self.warmup_iterations:
                progress = (current_iteration - self.start_iteration) / self.warmup_iterations
                if self.use_smoothstep:
                    progress = progress * progress * (3.0 - 2.0 * progress)
                scale = progress * self.max_lambda
            else:
                scale = self.max_lambda

        sacred_loss = self.sacred_loss_fn(
            student_expert=student_expert,
            reference_experts=reference_experts,
            base_model=base_model,
            reference_images=reference_images,
            reference_texts=reference_texts,
            new_task_images=new_task_images,
            new_task_texts=new_task_texts,
            coactivation_masks=coactivation_masks,
            coactivation_weights=coactivation_weights,
            ref_weights=ref_weights
        )

        return {
            'sacred_loss': sacred_loss * self.sacred_weight * scale,
            'sacred_raw_loss': sacred_loss,
            'sacred_scale_factor': scale,
        }

    def compute_combined_distillation_loss(self,
                                         student_outputs: Dict[str, torch.Tensor],
                                         teacher_outputs: Dict[str, torch.Tensor],
                                         reference_student_outputs: Optional[Dict[str, torch.Tensor]] = None,
                                         current_iteration: Optional[int] = None,
                                         student_expert=None,
                                         reference_experts: Optional[List[Any]] = None,
                                         base_model=None,
                                         reference_images: Optional[torch.Tensor] = None,
                                         reference_texts: Optional[List[str]] = None,
                                         new_task_images: Optional[torch.Tensor] = None,
                                         new_task_texts: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:

        losses = self.compute_loss(
            student_outputs=student_outputs,
            teacher_outputs=teacher_outputs,
        )

        if self.use_sacred_distillation and reference_experts and reference_images is not None and reference_texts is not None:
            sacred_losses = self.compute_sacred_loss(
                student_expert=student_expert,
                reference_experts=reference_experts,
                base_model=base_model,
                reference_images=reference_images,
                reference_texts=reference_texts,
                new_task_images=new_task_images,
                new_task_texts=new_task_texts,
                current_iteration=current_iteration
            )

            losses['sacred_loss'] = sacred_losses['sacred_loss']

            losses['total_distillation_loss'] = losses['total_distillation_loss'] + sacred_losses['sacred_loss']

            if 'component_breakdown' in losses:
                breakdown = losses['component_breakdown']

                description = "Prediction-based Cross-Expert Relational Distillation (entropy + confidence similarity)"

                scale_factor = float(sacred_losses.get('sacred_scale_factor', 1.0))
                raw_weight = float(self.sacred_weight)
                effective_weight = raw_weight * scale_factor
                breakdown['components']['sacred'] = {
                    'loss': float(sacred_losses['sacred_loss']),
                    'weight': raw_weight,
                    'raw_weight': raw_weight,
                    'effective_weight': effective_weight,
                    'scale_factor': scale_factor,
                    'raw_loss': float(sacred_losses.get('sacred_raw_loss', 0.0)),
                    'description': description
                }
                breakdown['summary'] = self._generate_summary_with_sacred(breakdown)
                losses['component_breakdown'] = breakdown

        return losses

    def _generate_summary_with_sacred(self, breakdown: Dict[str, Any]) -> str:
        components = breakdown['components']
        total_loss = breakdown.get('distillation_loss', 0.0)

        if 'sacred' in components:
            sacred_loss = components['sacred']['loss']
            total_loss += sacred_loss

        summary_parts = []
        for comp_name, comp_data in components.items():
            if isinstance(comp_data, dict) and 'loss' in comp_data:
                loss_val = comp_data['loss']
                if loss_val > 0:
                    summary_parts.append(f"{comp_name}: {loss_val:.4f}")

        return f"Total: {total_loss:.4f} ({', '.join(summary_parts)})"
