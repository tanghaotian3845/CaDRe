import logging
import os

import torch

# Checkpoints written by the original Qwen-ReID code name the TRE heads "tse".
LEGACY_PREFIXES = {"visual_tse.": "visual_tre.", "textual_tse.": "textual_tre."}


def model_state_from_checkpoint(checkpoint):
    state = checkpoint["model"] if "model" in checkpoint else checkpoint["model_state_dict"]
    renamed = {}
    for key, value in state.items():
        for old, new in LEGACY_PREFIXES.items():
            if key.startswith(old):
                key = new + key[len(old):]
                break
        renamed[key] = value
    return renamed


class Checkpointer:
    def __init__(self, model, optimizer=None, scheduler=None, save_dir="", save_to_disk=None, logger=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.save_dir = save_dir
        self.save_to_disk = save_to_disk
        self.logger = logger or logging.getLogger("CaDRe.checkpoint")

    def save(self, name, **kwargs):
        if not self.save_dir or not self.save_to_disk:
            return
        data = {"model": self.model.state_dict()}
        if self.optimizer is not None:
            data["optimizer"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            data["scheduler"] = self.scheduler.state_dict()
        data.update(kwargs)

        save_file = os.path.join(self.save_dir, "{}.pth".format(name))
        self.logger.info("Saving checkpoint to {}".format(save_file))
        torch.save(data, save_file)

    def load(self, f=None):
        if not f:
            self.logger.info("No checkpoint found.")
            return {}
        self.logger.info("Loading checkpoint from {}".format(f))
        checkpoint = self._load_file(f)
        self.model.load_state_dict(model_state_from_checkpoint(checkpoint), strict=True)
        return checkpoint

    def resume(self, f=None):
        if not f:
            raise IOError(f"No Checkpoint file found on {f}")
        checkpoint = self.load(f)
        if "optimizer" in checkpoint and self.optimizer:
            self.logger.info("Loading optimizer from {}".format(f))
            self.optimizer.load_state_dict(checkpoint.pop("optimizer"))
        if "scheduler" in checkpoint and self.scheduler:
            self.logger.info("Loading scheduler from {}".format(f))
            self.scheduler.load_state_dict(checkpoint.pop("scheduler"))
        return checkpoint

    def _load_file(self, f):
        return torch.load(f, map_location=torch.device("cpu"), weights_only=False)
