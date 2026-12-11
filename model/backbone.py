"""Qwen3-VL embedding backbone: one causal pass, two readouts.

The sequence is ``[instruction; content; readout token]``. A single forward
returns everything both readouts need:

* GRE -- the last-layer state at the terminal readout position.
* the content tokens TRE pools, plus the final-layer attention the readout
  position pays to them, which ranks the tokens when a caption is longer than
  the caption budget.

Image content tokens come from the vision tower (the merged patch grid before
the language model), text content tokens from the decoder's last layer at the
caption positions.
"""

import copy
import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _causal_mask_for_eager(module: nn.Module, args: tuple, kwargs: Dict[str, Any]):
    """Restore the causal mask an eager layer loses inside an SDPA model.

    The text model builds one mask for all layers from its SDPA config, and
    with no padding SDPA returns ``None`` and relies on ``is_causal=True``.
    ``eager_attention_forward`` treats ``None`` as "no mask", so an eager layer
    would silently become bidirectional on unpadded batches (every image batch).
    """
    mask = kwargs.get("attention_mask")
    hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
    if mask is not None:
        return None
    length = hidden.shape[1]
    mask = torch.full(
        (length, length), torch.finfo(hidden.dtype).min, device=hidden.device, dtype=hidden.dtype
    )
    kwargs["attention_mask"] = mask.triu(1)[None, None]
    return args, kwargs


@dataclass
class ReadoutDetails:
    """One forward's outputs for both readouts."""

    global_embedding: torch.Tensor  # [B, D] normalised GRE
    token_features: torch.Tensor  # [B, L, D] content tokens for TRE
    token_scores: torch.Tensor  # [B, L] readout-position attention over them
    token_mask: torch.Tensor  # [B, L] which positions are content


def _load_qwen_embedding_class(model_path: str):
    script_path = os.path.join(model_path, "scripts", "qwen3_vl_embedding.py")
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Qwen embedding implementation not found: {script_path}")
    module_name = "qwen3_vl_embedding_local"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.Qwen3VLForEmbedding


def pool_last_hidden(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool the last valid position from right-padded sequences."""
    if hidden_state.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("Expected hidden_state [B,L,D] and attention_mask [B,L]")
    lengths = attention_mask.long().sum(dim=1).clamp_min(1)
    rows = torch.arange(hidden_state.size(0), device=hidden_state.device)
    return hidden_state[rows, lengths - 1]


class QwenBackbone(nn.Module):
    """Shared Qwen3-VL-Embedding trunk feeding both readouts."""

    def __init__(
        self,
        model_path: str,
        instruction: str,
        image_size: Tuple[int, int] = (768, 256),
        text_max_length: int = 112,
        image_max_length: int = 8192,
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        from transformers import Qwen3VLProcessor
        from qwen_vl_utils import process_vision_info

        qwen_class = _load_qwen_embedding_class(model_path)
        self.processor = Qwen3VLProcessor.from_pretrained(model_path, padding_side="right")
        self.model = qwen_class.from_pretrained(
            model_path, torch_dtype=dtype, trust_remote_code=True
        )
        self.instruction = instruction
        self.image_size = image_size
        self.text_max_length = text_max_length
        self.image_max_length = image_max_length
        self.process_vision_info = process_vision_info
        self.model.config.use_cache = False

        tokenizer = self.processor.tokenizer
        # Only `<|im_start|>user`, without the template's trailing newline: BPE
        # merges that newline with any whitespace the caption itself starts with,
        # so the three-token form is absent whenever a caption is prefixed by a
        # newline (30 CUHK-PEDES captions; `\n` + `\n` becomes one `\n\n` token).
        self._caption_header_ids = tokenizer.encode("<|im_start|>user", add_special_tokens=False)
        self._caption_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        # Only the final layer needs explicit attention weights; earlier layers
        # keep SDPA to limit the memory and speed overhead.
        self._last_attention = None
        self._last_vision_features = None
        final_attention = self.model.model.language_model.layers[-1].self_attn
        final_attention.config = copy.deepcopy(final_attention.config)
        final_attention.config._attn_implementation = "eager"
        final_attention.register_forward_pre_hook(_causal_mask_for_eager, with_kwargs=True)
        final_attention.register_forward_hook(self._capture_final_attention)
        self.model.model.visual.register_forward_hook(self._capture_vision_features)

        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()

    # ------------------------------------------------------------------ hooks
    def _capture_final_attention(self, module, inputs, output) -> None:
        del module, inputs
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            raise RuntimeError("Qwen final-layer attention weights were not produced")
        # TRE only needs mean-head scores. Reduce and detach immediately so the
        # multi-head map is not retained through token post-processing.
        self._last_attention = output[1].mean(dim=1).detach()

    def _capture_vision_features(self, module, inputs, output) -> None:
        del module, inputs
        features = getattr(output, "pooler_output", None)
        if not isinstance(features, torch.Tensor):
            raise RuntimeError("Qwen vision tower did not return patch features")
        # The parent model later splits this tensor into per-image lists. Keep
        # the reference before that step so gradients still reach the tower.
        self._last_vision_features = features

    # ------------------------------------------------------------- tokenizing
    def _resize_image(self, image: Image.Image) -> Image.Image:
        height, width = self.image_size
        return image.resize((width, height), Image.Resampling.BICUBIC)

    def _conversation(self, text=None, image=None) -> List[dict]:
        content: List[dict] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        if text is not None:
            content.append({"type": "text", "text": text})
        return [
            {"role": "system", "content": [{"type": "text", "text": self.instruction}]},
            {"role": "user", "content": content},
        ]

    def _prepare(self, conversations: List[List[dict]], max_length: int) -> Dict[str, Any]:
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )
        # Match the Qwen embedding reference path. Its 16px patch grid keeps the
        # fixed image shape divisible by Qwen's spatial merge when do_resize=False.
        images, videos = self.process_vision_info(conversations, image_patch_size=16)
        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            padding=True,
            truncation=True,
            max_length=max_length,
            # Images are resized to the fixed resolution above; letting Qwen
            # resize again can change the visual token count across versions.
            do_resize=False,
            return_tensors="pt",
        )
        return {
            key: value.to(self.model.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    def _content_mask(self, inputs: Dict[str, Any], modality: str) -> torch.Tensor:
        """Positions holding actual input content.

        Excludes the instruction, the chat-template scaffolding, the padding and
        the generation prompt, so TRE pools only caption or image tokens.
        """
        if modality == "image":
            mask = inputs["input_ids"].eq(self.model.config.image_token_id)
        elif modality == "text":
            mask = self._caption_token_mask(inputs["input_ids"])
        else:
            raise ValueError(f"Unsupported modality: {modality}")
        return mask & inputs["attention_mask"].bool()

    def _caption_token_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Mask the user caption while excluding instructions and chat tokens."""
        header = input_ids.new_tensor(self._caption_header_ids)
        header_len, length = header.numel(), input_ids.shape[1]
        if length < header_len:
            raise RuntimeError("Could not locate the Qwen user-caption span")
        hits = (input_ids.unfold(1, header_len, 1) == header).all(dim=-1)
        if not hits.any(dim=1).all():
            raise RuntimeError("Could not locate the Qwen user-caption span")
        positions = torch.arange(hits.shape[1], device=input_ids.device)
        # Last header match; +1 skips the single newline-bearing token that
        # always follows `user`, whether it is `\n` or a `\n\n` merged with the
        # caption's own leading newline.
        start = torch.where(hits, positions, -1).max(dim=1).values + header_len + 1
        cols = torch.arange(length, device=input_ids.device)
        is_end = input_ids.eq(self._caption_end_id) & (cols >= start[:, None])
        end = torch.where(is_end, cols, length).min(dim=1).values
        return (cols >= start[:, None]) & (cols < end[:, None])

    # --------------------------------------------------------------- encoding
    def _encode(self, inputs: Dict[str, Any], modality: str) -> ReadoutDetails:
        self._last_attention = None
        self._last_vision_features = None
        content_mask = self._content_mask(inputs, modality)
        outputs = self.model(**inputs)
        attention = self._last_attention
        vision_features = self._last_vision_features
        self._last_attention = None
        self._last_vision_features = None
        if attention is None:
            raise RuntimeError("Qwen final-layer attention hook did not run")

        hidden = outputs.last_hidden_state
        lengths = inputs["attention_mask"].long().sum(dim=1).clamp_min(1)
        rows = torch.arange(hidden.size(0), device=hidden.device)
        global_embedding = F.normalize(
            pool_last_hidden(hidden, inputs["attention_mask"]).float(), dim=-1
        )
        token_scores = attention[rows, lengths - 1, :]
        token_features = hidden
        token_mask = content_mask

        if modality == "image":
            if vision_features is None:
                raise RuntimeError("Qwen vision features were not captured")
            image_counts = token_mask.sum(dim=1)
            if not torch.all(image_counts == image_counts[0]):
                raise RuntimeError("TRE requires the same number of image tokens per sample")
            image_count = int(image_counts[0].item())
            if vision_features.shape[0] != hidden.shape[0] * image_count:
                raise RuntimeError(
                    "Vision patch features do not match image token count: "
                    f"{vision_features.shape[0]} vs {hidden.shape[0]}*{image_count}"
                )
            token_scores = token_scores[token_mask].view(hidden.shape[0], image_count)
            token_features = vision_features.view(
                hidden.shape[0], image_count, vision_features.shape[-1]
            )
            token_mask = torch.ones_like(token_scores, dtype=torch.bool)
        if (token_mask.sum(dim=1) == 0).any():
            raise RuntimeError(f"At least one {modality} input has no content token")

        return ReadoutDetails(
            global_embedding=global_embedding,
            token_features=token_features,
            token_scores=token_scores,
            token_mask=token_mask,
        )

    def encode_images(self, images: List[Image.Image]) -> ReadoutDetails:
        resized = [self._resize_image(image) for image in images]
        inputs = self._prepare(
            [self._conversation(image=image) for image in resized],
            max_length=self.image_max_length,
        )
        return self._encode(inputs, modality="image")

    def encode_texts(self, captions: List[str]) -> ReadoutDetails:
        inputs = self._prepare(
            [self._conversation(text=caption) for caption in captions],
            max_length=self.text_max_length,
        )
        return self._encode(inputs, modality="text")
