import argparse
import os
import os.path as op

import torch
from easydict import EasyDict as edict

from datasets import build_dataloader
from model import build_model
from processor.processor import do_inference
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs
from utils.logger import setup_logger

# Checkpoints written by the original Qwen-ReID code store their own argument
# dict under different names; map it onto the options this repo reads.
LEGACY_DATASETS = {"cuhkpedes": "CUHK-PEDES", "icfgpedes": "ICFG-PEDES", "rstpreid": "RSTPReid"}


def args_from_legacy(stored):
    dataset_name = LEGACY_DATASETS[stored["dataset"]]
    return edict(
        model_path=stored["model_path"],
        instruction=stored["instruction"],
        temperature=stored["temperature"],
        img_size=[stored["image_height"], stored["image_width"]],
        text_length=stored["text_max_length"],
        tre_dim=stored["tse_dim"],
        tre_text_tokens=stored["tse_text_tokens"],
        no_gradient_checkpointing=True,
        dataset_name=dataset_name,
        root_dir=stored["data_root"],
        test_batch_size=1,
        num_workers=2,
        output_dir=op.join("run_logs", dataset_name, "eval"),
        training=False,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CaDRe Test")
    parser.add_argument("--config_file", default="", help="configs.yaml of a run dir; evaluates its best.pth and last.pth")
    parser.add_argument("--checkpoint", default="", help="evaluate this checkpoint only")
    cli = parser.parse_args()

    if cli.config_file:
        args = load_train_configs(cli.config_file)
        args.output_dir = op.dirname(op.abspath(cli.config_file))
        checkpoints = [cli.checkpoint] if cli.checkpoint else [
            op.join(args.output_dir, name) for name in ['best.pth', 'last.pth']]
    elif cli.checkpoint:
        stored = torch.load(cli.checkpoint, map_location="cpu", weights_only=False).get("args")
        if stored is None:
            raise ValueError("checkpoint carries no args; pass --config_file of its run dir")
        args = args_from_legacy(stored)
        checkpoints = [cli.checkpoint]
    else:
        raise ValueError("pass --config_file and/or --checkpoint")

    args.training = False
    args.no_gradient_checkpointing = True
    logger = setup_logger('CaDRe', save_dir=args.output_dir, if_train=args.training)
    logger.info(args)

    test_img_loader, test_txt_loader, num_classes = build_dataloader(args)
    for ckpt in checkpoints:
        if os.path.exists(ckpt):
            model = build_model(args, num_classes)
            checkpointer = Checkpointer(model)
            checkpointer.load(f=ckpt)
            model = model.cuda()
            do_inference(model, test_img_loader, test_txt_loader)
            del model, checkpointer
            torch.cuda.empty_cache()
