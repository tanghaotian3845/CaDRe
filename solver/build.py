import torch

from .lr_scheduler import CosineLRScheduler


def build_optimizer(args, model):
    """AdamW; the freshly built TRE heads train at ``tre_lr_factor`` x lr."""
    head_params = list(model.visual_tre.parameters()) + list(model.textual_tre.parameters())
    head_ids = {id(p) for p in head_params}
    trunk_params = [p for p in model.parameters() if id(p) not in head_ids]
    params = [
        {"params": trunk_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.tre_lr_factor},
    ]
    return torch.optim.AdamW(params, weight_decay=args.weight_decay)


def build_lr_scheduler(args, optimizer):
    return CosineLRScheduler(optimizer, num_epochs=args.num_epoch, target_lr=args.target_lr)
