import gc
import os
import os.path as op
import random
import time
import warnings

import numpy as np
import torch

from datasets import build_dataloader
from model import build_model
from processor.processor import do_inference, do_train
from solver import build_lr_scheduler, build_optimizer
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from utils.metrics import Evaluator
from utils.options import get_args

warnings.filterwarnings("ignore")


def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


if __name__ == '__main__':
    args = get_args()
    set_seed(args.seed)
    name = args.name

    device = "cuda"
    cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.output_dir = op.join(args.output_dir, args.dataset_name, f'{cur_time}_{name}')
    logger = setup_logger('CaDRe', save_dir=args.output_dir, if_train=args.training)
    logger.info(
        "Batch size: {} (P={} x K={}) | LR: {:.6g} | TRE LR: {:.6g} | epochs: {}".format(
            args.batch_size, args.batch_size // args.num_instance, args.num_instance,
            args.lr, args.lr * args.tre_lr_factor, args.num_epoch,
        )
    )
    logger.info(str(args).replace(',', '\n'))
    save_train_configs(args.output_dir, args)

    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
    model = build_model(args, num_classes)
    logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    model.to(device)

    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, True)
    evaluator = Evaluator(val_img_loader, val_txt_loader)

    start_epoch = 1
    if args.resume:
        checkpoint = checkpointer.resume(args.resume_ckpt_file)
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"===================>start {start_epoch}")

    do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer)

    # test
    logger.info("===================>start test")
    del model, optimizer, scheduler, checkpointer, evaluator, train_loader
    gc.collect()
    torch.cuda.empty_cache()
    args.training = False
    test_img_loader, test_txt_loader, num_classes = build_dataloader(args)

    for ckpt in ['best.pth', 'last.pth']:
        if os.path.exists(op.join(args.output_dir, ckpt)):
            model = build_model(args, num_classes)
            checkpointer = Checkpointer(model)
            checkpointer.load(f=op.join(args.output_dir, ckpt))
            model = model.cuda()
            do_inference(model, test_img_loader, test_txt_loader)
            del model, checkpointer
            gc.collect()
            torch.cuda.empty_cache()
