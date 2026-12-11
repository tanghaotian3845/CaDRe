import json
import logging
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from utils.meter import AverageMeter
from utils.metrics import Evaluator


def observe_identity_bank(sampler, args, batch, ret):
    """Feed the batch's detached image readouts to the look-alike identity bank.

    The bank lives in the space retrieval ranks in, so the neighbour graph
    groups the identities the fused score confuses.
    """
    features = ret['image_gre'].float()
    if args.lib_space == 'fused':
        features = torch.cat([F.normalize(features, dim=-1),
                              F.normalize(ret['image_tre'].float(), dim=-1)], dim=1)
    sampler.observe(batch['image_ids'], features)


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):

    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("CaDRe.train")
    logger.info('start training')

    meters = {
        "loss": AverageMeter(),
        "gre_loss": AverageMeter(),
        "tre_loss": AverageMeter(),
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)
    sampler = train_loader.batch_sampler if hasattr(train_loader.batch_sampler, 'observe') else None

    best_top1 = 0.0
    best_epoch = start_epoch

    # train
    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        for meter in meters.values():
            meter.reset()
        if sampler is not None:
            sampler.set_epoch(epoch)
            sampler.rebuild()
            if sampler.stats:
                logger.info(f"LIB graph epoch {epoch}: {json.dumps(sampler.stats)}")
        model.train()

        num_iter = len(train_loader) if not args.max_steps else min(args.max_steps, len(train_loader))
        for n_iter, batch in enumerate(train_loader):
            batch['pids'] = batch['pids'].to(device)

            ret = model(batch)
            total_loss = sum([v for k, v in ret.items() if "loss" in k])

            batch_size = batch['pids'].shape[0]
            meters['loss'].update(total_loss.item(), batch_size)
            meters['gre_loss'].update(ret.get('gre_loss', 0).item(), batch_size)
            meters['tre_loss'].update(ret.get('tre_loss', 0).item(), batch_size)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            if sampler is not None:
                observe_identity_bank(sampler, args, batch, ret)

            if (n_iter + 1) % log_period == 0 or n_iter + 1 == num_iter:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{num_iter}]"
                # log loss and acc info
                for k, v in meters.items():
                    if v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", temperature: {ret['temperature'].item():.4f}"
                info_str += f", Base Lr: {scheduler.get_last_lr()[0]:.2e}"
                info_str += f", TRE Lr: {scheduler.get_last_lr()[1]:.2e}"
                logger.info(info_str)

            if args.max_steps and n_iter + 1 >= args.max_steps:
                break

        tb_writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)
        tb_writer.add_scalar('temperature', ret['temperature'].item(), epoch)
        for k, v in meters.items():
            if v.avg > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        end_time = time.time()
        time_per_batch = (end_time - start_time) / num_iter
        logger.info(
            "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
            .format(epoch, time_per_batch, args.batch_size / time_per_batch))

        if epoch % eval_period == 0:
            logger.info("Validation Results - Epoch: {}".format(epoch))
            top1 = evaluator.eval(model.eval())
            torch.cuda.empty_cache()
            if best_top1 < top1:
                best_top1 = top1
                best_epoch = epoch
                arguments["epoch"] = epoch
                checkpointer.save("best", **arguments)

    logger.info(f"best R1: {best_top1} at epoch {best_epoch}")
    arguments["epoch"] = num_epoch
    checkpointer.save("last", **arguments)
    tb_writer.close()


def do_inference(model, test_img_loader, test_txt_loader):

    logger = logging.getLogger("CaDRe.test")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    top1 = evaluator.eval(model.eval())
    return top1
