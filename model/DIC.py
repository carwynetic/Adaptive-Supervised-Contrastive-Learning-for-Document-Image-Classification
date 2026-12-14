from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules.ee_modules import entropy, max_confidence, top12_margin
from model.modules.layoutlmv3 import (
    LayoutLMv3Backbone,
    pool_hidden_states,
)
from model.modules.projector import SupConProjector


@dataclass
class DICOutput:

    logits_dict: Dict[int, torch.Tensor]
    final_logits: Optional[torch.Tensor] = None
    projections_dict: Optional[Dict[int, torch.Tensor]] = None
    pooled_features_dict: Optional[Dict[int, torch.Tensor]] = None


class LeanExitHead(nn.Module):

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(float(dropout))
        self.fc = nn.Linear(in_dim, int(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.norm(x)))


class DIC(nn.Module):

    def __init__(
        self,
        num_classes: int = 16,
        exit_layers: Sequence[int] = (1, 4, 8, 10, 12),
        projection_dim: int = 128,
        projection_hidden_dim: int = 768,
        dropout_prob: float = 0.25,
        config_dir: Optional[Union[str, Path]] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        include_projectors: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.exit_layers = tuple(sorted(int(l) for l in exit_layers))
        self.projection_dim = int(projection_dim)
        self.projection_hidden_dim = int(projection_hidden_dim)
        self.dropout_prob = float(dropout_prob)

        self.backbone = LayoutLMv3Backbone(
            config_dir=config_dir,
            checkpoint_dir=checkpoint_dir,
            output_hidden_states=True,
        )
        hidden_size = self.backbone.hidden_size

        self.projection_heads = nn.ModuleDict(
            {
                str(layer): SupConProjector(
                    in_dim=hidden_size,
                    hidden_dim=self.projection_hidden_dim,
                    out_dim=self.projection_dim,
                    l2_normalize=True,
                )
                for layer in self.exit_layers
            }
            if include_projectors
            else {}
        )
        self.exit_heads = nn.ModuleDict(
            {
                str(layer): LeanExitHead(
                    in_dim=hidden_size,
                    num_classes=self.num_classes,
                    dropout=self.dropout_prob,
                )
                for layer in self.exit_layers
            }
        )

    def arch_meta(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "exit_layers": list(self.exit_layers),
            "pooling_mode": "hybrid",
            "head_type": "lean",
            "dropout_prob": self.dropout_prob,
            "projection_dim": self.projection_dim,
            "projection_hidden_dim": self.projection_hidden_dim,
        }

    def freeze_encoder(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_encoder(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_word_embeddings(self) -> None:
        word_emb = getattr(self.backbone.model.embeddings, "word_embeddings", None)
        if word_emb is not None:
            for p in word_emb.parameters():
                p.requires_grad = False

    @property
    def is_encoder_frozen(self) -> bool:
        return all(not p.requires_grad for p in self.backbone.parameters())

    def set_exit_heads(
        self,
        exit_layers: Sequence[int],
        dropout_prob: Optional[float] = None,
    ) -> None:
        self.exit_layers = tuple(sorted(int(l) for l in exit_layers))
        if dropout_prob is not None:
            self.dropout_prob = float(dropout_prob)
        device = next(self.backbone.parameters()).device
        self.exit_heads = nn.ModuleDict(
            {
                str(layer): LeanExitHead(
                    in_dim=self.backbone.hidden_size,
                    num_classes=self.num_classes,
                    dropout=self.dropout_prob,
                ).to(device)
                for layer in self.exit_layers
            }
        )

    def strip_projection_heads(self) -> None:
        self.projection_heads = nn.ModuleDict()

    def inference_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("projection_heads.")}

    def pool_features(
        self,
        hidden_states: torch.Tensor,
        valid_text_mask: Optional[torch.Tensor],
        text_len: Optional[int],
    ) -> torch.Tensor:
        return pool_hidden_states(
            hidden_states=hidden_states,
            valid_text_mask=valid_text_mask,
            text_len=text_len,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        compute_projections: bool = True,
        compute_logits: bool = True,
        target_layers: Optional[Sequence[int]] = None,
    ) -> DICOutput:
        layers = tuple(sorted(int(l) for l in target_layers)) if target_layers is not None else self.exit_layers

        if self.is_encoder_frozen:
            with torch.no_grad():
                bb_out = self.backbone(input_ids=input_ids, bbox=bbox, pixel_values=pixel_values, attention_mask=attention_mask)
                hidden_states = tuple(h.detach() for h in bb_out.hidden_states)
        else:
            bb_out = self.backbone(input_ids=input_ids, bbox=bbox, pixel_values=pixel_values, attention_mask=attention_mask)
            hidden_states = bb_out.hidden_states

        logits_dict: Dict[int, torch.Tensor] = {}
        projections_dict: Optional[Dict[int, torch.Tensor]] = {} if compute_projections else None
        pooled_dict: Dict[int, torch.Tensor] = {}

        for layer in layers:
            feat = self.pool_features(hidden_states[layer], bb_out.valid_text_mask, bb_out.text_len)
            pooled_dict[layer] = feat
            if compute_logits and str(layer) in self.exit_heads:
                logits_dict[layer] = self.exit_heads[str(layer)](feat)
            if compute_projections and projections_dict is not None and str(layer) in self.projection_heads:
                projections_dict[layer] = self.projection_heads[str(layer)](feat)

        final_logits = logits_dict.get(layers[-1]) if (compute_logits and layers) else None
        return DICOutput(
            logits_dict=logits_dict,
            final_logits=final_logits,
            projections_dict=projections_dict,
            pooled_features_dict=pooled_dict,
        )

    @torch.no_grad()
    def forward_early_exit(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        criterion: str = "max_confidence",
        threshold: float = 0.8,
        exit_thresholds: Optional[Dict[int, float]] = None,
        temperatures: Optional[Dict[int, float]] = None,
        fusion_weights: Optional[Dict[int, Sequence[float]]] = None,
    ) -> Tuple[torch.Tensor, int]:
        final_layer = self.exit_layers[-1]
        seen_probs: List[torch.Tensor] = []

        def exit_step(layer: int, feat: torch.Tensor) -> Tuple[torch.Tensor, bool]:
            logits = self.exit_heads[str(layer)](feat)
            if temperatures is not None and layer in temperatures:
                logits = logits / float(temperatures[layer])

            eval_logits = logits
            if fusion_weights is not None:
                seen_probs.append(F.softmax(logits.float(), dim=-1))
                w_seq = fusion_weights.get(layer)
                if w_seq is not None and len(w_seq) == len(seen_probs):
                    fused = sum(float(w) * p for w, p in zip(w_seq, seen_probs))
                    eval_logits = torch.log(fused.clamp(min=1e-12))

            if layer == final_layer:
                return eval_logits, True

            tau = float(exit_thresholds[layer]) if (exit_thresholds is not None and layer in exit_thresholds) else float(threshold)
            if criterion == "max_confidence":
                should_stop = bool((max_confidence(eval_logits) >= tau).all())
            elif criterion == "entropy":
                should_stop = bool((entropy(eval_logits) <= tau).all())
            elif criterion == "top12_margin":
                should_stop = bool((top12_margin(eval_logits) >= tau).all())
            else:
                raise ValueError(f"Unsupported criterion: {criterion}")
            return eval_logits, should_stop

        return self.backbone.forward_early_exit(
            input_ids=input_ids,
            bbox=bbox,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            exit_layers=self.exit_layers,
            exit_fn=exit_step,
        )
