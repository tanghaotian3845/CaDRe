"""CaDRe: Causal Dual Readout over a shared Qwen3-VL embedding trunk."""

import torch
import torch.nn as nn

from . import objectives
from .backbone import QwenBackbone
from .tre import TokenReadout


class CaDRe(nn.Module):
    """Shared trunk, two readouts (GRE + TRE), one SDM term per readout."""

    def __init__(self, args, num_classes=None):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self.backbone = QwenBackbone(
            model_path=args.model_path,
            instruction=args.instruction,
            image_size=tuple(args.img_size),
            text_max_length=args.text_length,
            dtype=torch.bfloat16,
            gradient_checkpointing=not args.no_gradient_checkpointing,
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / args.temperature).log())
        hidden_size = self.backbone.model.config.text_config.hidden_size
        # Separate heads: the image side reads vision-tower patches and the text
        # side decoder states, two distributions that no shared head would fit.
        self.visual_tre = TokenReadout(hidden_size, args.tre_dim, max_tokens=None)
        self.textual_tre = TokenReadout(hidden_size, args.tre_dim, max_tokens=args.tre_text_tokens)

    def encode_image(self, images):
        """Return (GRE, TRE) for a list of PIL images."""
        details = self.backbone.encode_images(images)
        tre = self.visual_tre(details.token_features, details.token_scores, details.token_mask)
        return details.global_embedding, tre

    def encode_text(self, captions):
        """Return (GRE, TRE) for a list of raw captions."""
        details = self.backbone.encode_texts(captions)
        tre = self.textual_tre(details.token_features, details.token_scores, details.token_mask)
        return details.global_embedding, tre

    def forward(self, batch):
        ret = dict()
        pids = batch['pids']
        image_gre, image_tre = self.encode_image(batch['images'])
        text_gre, text_tre = self.encode_text(batch['captions'])

        ret.update({'temperature': 1 / self.logit_scale.exp().detach()})
        ret.update({'gre_loss': objectives.compute_sdm(image_gre, text_gre, pids, self.logit_scale)})
        ret.update({'tre_loss': objectives.compute_sdm(image_tre, text_tre, pids, self.logit_scale)})
        # Kept for the look-alike identity bank, which is filled after each step.
        ret.update({'image_gre': image_gre.detach(), 'image_tre': image_tre.detach()})
        return ret


def build_model(args, num_classes=None):
    return CaDRe(args, num_classes)
