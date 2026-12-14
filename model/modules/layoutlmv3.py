from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from transformers import LayoutLMv3Config, LayoutLMv3Model


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[1]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs" / "layoutlmv3-base"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "layoutlmv3-base"


def ensure_local_checkpoint(ckpt_dir: Path, repo_id: str = "microsoft/layoutlmv3-base") -> Path:
    has_weights = ckpt_dir.exists() and any(
        (ckpt_dir / fname).exists() for fname in ("pytorch_model.bin", "model.safetensors")
    )
    if not has_weights:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(ckpt_dir),
            allow_patterns=["*.json", "*.bin", "*.safetensors", "*.txt"],
        )
    return ckpt_dir


def build_compact_extended_mask(attn_mask_1d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mask = attn_mask_1d[:, None, None, :].to(dtype=dtype)
    return (1.0 - mask) * torch.finfo(dtype).min


def build_valid_text_mask(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cls_token_id: int = 0,
    pad_token_id: int = 1,
    sep_token_id: int = 2,
) -> torch.Tensor:
    valid = (input_ids != cls_token_id) & (input_ids != pad_token_id) & (input_ids != sep_token_id)
    if attention_mask is not None:
        valid = valid & (attention_mask.bool())
    return valid


def pool_hidden_states(
    hidden_states: torch.Tensor,
    valid_text_mask: Optional[torch.Tensor] = None,
    text_len: Optional[int] = None,
) -> torch.Tensor:
    cls_vec = hidden_states[:, 0, :]
    seq_len = int(hidden_states.shape[1])
    if text_len is None:
        if valid_text_mask is not None:
            t_len = int(valid_text_mask.shape[1])
        else:
            t_len = max(1, seq_len - 197) if seq_len > 197 else seq_len
    else:
        t_len = int(text_len)

    has_vis = seq_len > t_len
    vis_mean = hidden_states[:, t_len:, :].mean(dim=1) if has_vis else None

    if valid_text_mask is not None and t_len > 0:
        w = valid_text_mask[:, :t_len].unsqueeze(-1).to(dtype=hidden_states.dtype, device=hidden_states.device)
        cnt = w.sum(dim=1)
        has_text = cnt > 0.5
        text_mean = (hidden_states[:, :t_len, :] * w).sum(dim=1) / cnt.clamp(min=1.0)
    else:
        has_text = torch.zeros((hidden_states.shape[0], 1), dtype=torch.bool, device=hidden_states.device)
        text_mean = torch.zeros_like(cls_vec)

    if vis_mean is not None:
        with_text = (cls_vec + text_mean + vis_mean) / 3.0
        without_text = (cls_vec + vis_mean) / 2.0
        return torch.where(has_text, with_text, without_text)

    with_text = (cls_vec + text_mean) / 2.0
    return torch.where(has_text, with_text, cls_vec)


def call_rel_pos_1d(encoder: nn.Module, hidden_states: Optional[torch.Tensor], pos_ids: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if not getattr(encoder, "has_relative_attention_bias", False) or pos_ids is None:
        return None
    try:
        return encoder._cal_1d_pos_emb(pos_ids)
    except TypeError:
        return encoder._cal_1d_pos_emb(hidden_states, pos_ids)


def call_rel_pos_2d(encoder: nn.Module, hidden_states: Optional[torch.Tensor], bbox: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if not getattr(encoder, "has_spatial_attention_bias", False) or bbox is None:
        return None
    try:
        return encoder._cal_2d_pos_emb(bbox)
    except TypeError:
        return encoder._cal_2d_pos_emb(hidden_states, bbox)


def enable_layoutlmv3_checkpointing(model: nn.Module) -> int:
    encoder = None
    if hasattr(model, "backbone") and hasattr(model.backbone, "model"):
        encoder = model.backbone.model.encoder
    elif hasattr(model, "model") and hasattr(model.model, "encoder"):
        encoder = model.model.encoder
    elif hasattr(model, "encoder"):
        encoder = model.encoder
    if encoder is None or not hasattr(encoder, "layer"):
        return 0

    wrapped = 0
    for layer_mod in encoder.layer:
        if getattr(layer_mod, "dic_ckpt_wrapped", False):
            continue
        orig_forward = layer_mod.forward

        def make_wrapped(fn: Callable[..., Any], mod: nn.Module) -> Callable[..., Any]:
            def ckpt_forward(
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                output_attentions: bool = False,
                rel_pos: Optional[torch.Tensor] = None,
                rel_2d_pos: Optional[torch.Tensor] = None,
                **kwargs: Any,
            ) -> Any:
                needs_grad = hidden_states.requires_grad or any(p.requires_grad for p in mod.parameters())
                if mod.training and torch.is_grad_enabled() and needs_grad:
                    def run_layer(h: torch.Tensor, m: Optional[torch.Tensor], rp: Optional[torch.Tensor], r2: Optional[torch.Tensor]) -> Any:
                        return fn(h, m, output_attentions=output_attentions, rel_pos=rp, rel_2d_pos=r2, **kwargs)

                    return cp.checkpoint(run_layer, hidden_states, attention_mask, rel_pos, rel_2d_pos, use_reentrant=False)
                return fn(hidden_states, attention_mask, output_attentions=output_attentions, rel_pos=rel_pos, rel_2d_pos=rel_2d_pos, **kwargs)

            return ckpt_forward

        layer_mod.forward = make_wrapped(orig_forward, layer_mod)
        layer_mod.dic_ckpt_wrapped = True
        wrapped += 1
    return wrapped


@dataclass
class LayoutLMv3BackboneOutput:

    last_hidden_state: torch.Tensor
    cls_token: torch.Tensor
    hidden_states: Tuple[torch.Tensor, ...]
    valid_text_mask: torch.Tensor
    text_len: int


class LayoutLMv3Backbone(nn.Module):

    def __init__(
        self,
        config_dir: Optional[Union[str, Path]] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        output_hidden_states: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.config_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CHECKPOINT_DIR
        if checkpoint_dir is None:
            ensure_local_checkpoint(self.checkpoint_dir)
        if not self.config_dir.exists():
            raise FileNotFoundError(f"Config directory not found: {self.config_dir}")
        if not self.checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")

        self.config = LayoutLMv3Config.from_pretrained(str(self.config_dir), local_files_only=True)
        self.config.output_hidden_states = output_hidden_states

        self.model, loading_info = LayoutLMv3Model.from_pretrained(
            str(self.checkpoint_dir),
            config=self.config,
            local_files_only=True,
            output_loading_info=True,
        )
        benign_buffers = ("position_ids", "visual_bbox")
        missing = [k for k in loading_info.get("missing_keys", []) if not k.endswith(benign_buffers)]
        unexpected = [k for k in loading_info.get("unexpected_keys", []) if not k.endswith(benign_buffers)]
        if missing or unexpected:
            raise RuntimeError(f"Weight mismatch loading LayoutLMv3: missing={missing}, unexpected={unexpected}")

        if gradient_checkpointing:
            enable_layoutlmv3_checkpointing(self.model)

        self.hidden_size: int = int(self.config.hidden_size)
        self.num_layers: int = int(self.config.num_hidden_layers)

    def compute_embeddings_and_meta(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, int]:
        m = self.model
        cfg = m.config
        batch_size, seq_length = input_ids.size()
        device = input_ids.device

        text_attn = attention_mask if attention_mask is not None else torch.ones((batch_size, seq_length), dtype=torch.long, device=device)
        valid_text_mask = build_valid_text_mask(input_ids, text_attn)
        token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long, device=device)
        if bbox is None:
            bbox = torch.zeros((batch_size, seq_length, 4), dtype=torch.long, device=device)

        emb_out = m.embeddings(
            input_ids=input_ids,
            bbox=bbox,
            position_ids=None,
            token_type_ids=token_type_ids,
            inputs_embeds=None,
        )

        final_bbox = final_pos_ids = None
        attn_1d = text_attn
        if pixel_values is not None:
            vis_emb = m.forward_image(pixel_values)
            vis_mask = torch.ones((batch_size, vis_emb.shape[1]), dtype=text_attn.dtype, device=device)
            attn_1d = torch.cat([text_attn, vis_mask], dim=1)

            if cfg.has_relative_attention_bias or cfg.has_spatial_attention_bias:
                if cfg.has_spatial_attention_bias:
                    vis_bbox = m.calculate_visual_bbox(device, dtype=torch.long, batch_size=batch_size)
                    final_bbox = torch.cat([bbox, vis_bbox], dim=1)
                vis_pos = torch.arange(0, vis_emb.shape[1], dtype=torch.long, device=device).repeat(batch_size, 1)
                txt_pos = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, seq_length)
                final_pos_ids = torch.cat([txt_pos, vis_pos], dim=1)

            emb_out = m.dropout(m.LayerNorm(torch.cat([emb_out, vis_emb], dim=1)))
        elif cfg.has_relative_attention_bias or cfg.has_spatial_attention_bias:
            if cfg.has_spatial_attention_bias:
                final_bbox = bbox
            if cfg.has_relative_attention_bias:
                final_pos_ids = m.embeddings.position_ids[:, :seq_length].expand_as(input_ids)

        return emb_out, attn_1d, final_pos_ids, final_bbox, valid_text_mask, seq_length

    def compute_rel_pos_biases(
        self,
        final_pos_ids: Optional[torch.Tensor],
        final_bbox: Optional[torch.Tensor],
        hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        enc = self.model.encoder
        return call_rel_pos_1d(enc, hidden_states, final_pos_ids), call_rel_pos_2d(enc, hidden_states, final_bbox)

    def get_embedding_modules(self) -> List[nn.Module]:
        m = self.model
        mods: List[nn.Module] = [m.embeddings]
        for attr in ("patch_embed", "pos_drop", "norm", "LayerNorm", "dropout"):
            sub = getattr(m, attr, None)
            if isinstance(sub, nn.Module):
                mods.append(sub)
        return mods

    def forward(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> LayoutLMv3BackboneOutput:
        emb_out, attn_1d, final_pos_ids, final_bbox, valid_text_mask, text_len = self.compute_embeddings_and_meta(
            input_ids, bbox, pixel_values, attention_mask
        )
        ext_mask = build_compact_extended_mask(attn_1d, dtype=emb_out.dtype)
        rel_pos, rel_2d_pos = self.compute_rel_pos_biases(final_pos_ids, final_bbox, emb_out)

        hidden_states = emb_out
        all_states: List[torch.Tensor] = [hidden_states]
        for layer_mod in self.model.encoder.layer:
            out = layer_mod(hidden_states, ext_mask, rel_pos=rel_pos, rel_2d_pos=rel_2d_pos)
            hidden_states = out[0] if isinstance(out, tuple) else out
            all_states.append(hidden_states)

        return LayoutLMv3BackboneOutput(
            last_hidden_state=hidden_states,
            cls_token=hidden_states[:, 0, :],
            hidden_states=tuple(all_states),
            valid_text_mask=valid_text_mask,
            text_len=text_len,
        )

    def forward_embeddings_state(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, int]:
        if not eval_mode:
            return self.compute_embeddings_and_meta(input_ids, bbox, pixel_values, attention_mask)

        mods = self.get_embedding_modules()
        prev_modes = [mod.training for mod in mods]
        try:
            for mod in mods:
                mod.eval()
            with torch.no_grad():
                emb_out, attn_1d, final_pos_ids, final_bbox, valid_text_mask, text_len = self.compute_embeddings_and_meta(
                    input_ids, bbox, pixel_values, attention_mask
                )
        finally:
            for mod, mode in zip(mods, prev_modes):
                mod.train(mode)
        return emb_out.detach(), attn_1d.detach(), final_pos_ids, final_bbox, valid_text_mask.detach(), text_len

    def forward_layer_slice(
        self,
        hidden_states: torch.Tensor,
        ext_mask: torch.Tensor,
        rel_pos: Optional[torch.Tensor],
        rel_2d_pos: Optional[torch.Tensor],
        start_layer: int,
        end_layer: int,
        eval_mode: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
        enc = self.model.encoder
        capture_set = set(int(l) for l in capture_layers) if capture_layers is not None else None
        captured: Dict[int, torch.Tensor] = {}

        def run_slice(h_in: torch.Tensor) -> torch.Tensor:
            h = h_in
            if capture_set is not None and 0 in capture_set and start_layer == 0:
                captured[0] = h
            for idx in range(start_layer, end_layer):
                out = enc.layer[idx](h, ext_mask, rel_pos=rel_pos, rel_2d_pos=rel_2d_pos)
                h = out[0] if isinstance(out, tuple) else out
                layer_num = idx + 1
                if capture_set is not None and layer_num in capture_set:
                    captured[layer_num] = h
            return h

        if not eval_mode:
            h_out = run_slice(hidden_states)
            return (h_out, captured) if capture_set is not None else h_out

        slice_mods = [enc.layer[i] for i in range(start_layer, end_layer)]
        prev_modes = [mod.training for mod in slice_mods]
        try:
            for mod in slice_mods:
                mod.eval()
            with torch.no_grad():
                h_out = run_slice(hidden_states)
        finally:
            for mod, mode in zip(slice_mods, prev_modes):
                mod.train(mode)

        h_out = h_out.detach()
        if capture_set is not None:
            captured = {k: v.detach() for k, v in captured.items()}
            return h_out, captured
        return h_out

    def forward_early_exit(
        self,
        input_ids: torch.Tensor,
        bbox: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        exit_layers: Sequence[int],
        exit_fn: Callable[[int, torch.Tensor], Tuple[torch.Tensor, bool]],
    ) -> Tuple[torch.Tensor, int]:
        sorted_exits = sorted(int(l) for l in exit_layers)
        exit_set = set(sorted_exits)
        final_layer = sorted_exits[-1]

        emb_out, attn_1d, final_pos_ids, final_bbox, valid_text_mask, text_len = self.compute_embeddings_and_meta(
            input_ids, bbox, pixel_values, attention_mask
        )

        if 0 in exit_set:
            feat_0 = pool_hidden_states(emb_out, valid_text_mask, text_len)
            logits_0, should_stop = exit_fn(0, feat_0)
            if should_stop or final_layer == 0:
                return logits_0, 0

        ext_mask = build_compact_extended_mask(attn_1d, dtype=emb_out.dtype)
        rel_pos, rel_2d_pos = self.compute_rel_pos_biases(final_pos_ids, final_bbox, emb_out)

        hidden_states = emb_out
        last_logits: Optional[torch.Tensor] = None
        for layer_idx, layer_mod in enumerate(self.model.encoder.layer, start=1):
            out = layer_mod(hidden_states, ext_mask, rel_pos=rel_pos, rel_2d_pos=rel_2d_pos)
            hidden_states = out[0] if isinstance(out, tuple) else out
            if layer_idx in exit_set:
                feat = pool_hidden_states(hidden_states, valid_text_mask, text_len)
                last_logits, should_stop = exit_fn(layer_idx, feat)
                if should_stop or layer_idx == final_layer:
                    return last_logits, layer_idx

        if last_logits is None:
            raise RuntimeError(f"Early-exit loop finished without hitting any exit in {sorted_exits}")
        return last_logits, final_layer
