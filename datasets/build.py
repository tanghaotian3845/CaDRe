import logging
import random

import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader

from .bases import ImageDataset, ImageTextDataset, TextDataset
from .cuhkpedes import CUHKPEDES
from .icfgpedes import ICFGPEDES
from .rstpreid import RSTPReid
from .sampler import LookAlikeBatchSampler

__factory = {'CUHK-PEDES': CUHKPEDES, 'ICFG-PEDES': ICFGPEDES, 'RSTPReid': RSTPReid}


class QwenImageTransform:
    """The IRRA training augmentation applied to PIL images.

    Qwen's processor takes PIL inputs and normalises them itself, so flip, pad
    + crop and random erasing all happen in pixel space; the erased box is
    filled with the CLIP mean colour, as IRRA's RandomErasing does.
    """

    def __init__(self, img_size=(768, 256), aug=False):
        self.height, self.width = img_size
        self.aug = aug

    def __call__(self, image):
        if not self.aug:
            return image  # the backbone resizes to img_size itself
        image = image.resize((self.width, self.height), Image.Resampling.BICUBIC)
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        image = ImageOps.expand(image, border=10, fill=0)
        left = random.randint(0, 20)
        top = random.randint(0, 20)
        image = image.crop((left, top, left + self.width, top + self.height))

        if random.random() < 0.5:
            erase_area = random.uniform(0.02, 0.4) * self.height * self.width
            aspect = random.uniform(0.3, 1.0 / 0.3)
            erase_height = max(1, min(self.height, int((erase_area * aspect) ** 0.5)))
            erase_width = max(1, min(self.width, int((erase_area / aspect) ** 0.5)))
            if erase_height < self.height and erase_width < self.width:
                top = random.randint(0, self.height - erase_height)
                left = random.randint(0, self.width - erase_width)
                ImageDraw.Draw(image).rectangle(
                    (left, top, left + erase_width - 1, top + erase_height - 1),
                    fill=(123, 117, 104),
                )
        return image


def build_transforms(img_size=(768, 256), aug=False, is_train=True):
    return QwenImageTransform(img_size, aug=aug and is_train)


def collate(batch):
    """Stack ids into tensors; keep PIL images and raw captions as lists."""
    return {
        'pids': torch.tensor([b['pids'] for b in batch]),
        'image_ids': torch.tensor([b['image_ids'] for b in batch]),
        'index': torch.tensor([b['index'] for b in batch]),
        'images': [b['images'] for b in batch],
        'captions': [b['captions'] for b in batch],
    }


def collate_eval(batch):
    pids, items = zip(*batch)
    return torch.tensor(pids), list(items)


def build_dataloader(args):
    logger = logging.getLogger("CaDRe.dataset")

    num_workers = args.num_workers
    dataset = __factory[args.dataset_name](root=args.root_dir)
    num_classes = len(dataset.train_id_container)

    if args.training:
        train_transforms = build_transforms(img_size=args.img_size, aug=args.img_aug, is_train=True)
        train_set = ImageTextDataset(dataset.train, train_transforms)

        if args.sampler == 'lib':
            num_ids = args.batch_size // args.num_instance
            logger.info(
                f'using look-alike identity batching: batch_size: {args.batch_size}, '
                f'id: {num_ids}, instance: {args.num_instance}, rho: {args.lib_ratio}, '
                f'mode: {args.lib_mode}, space: {args.lib_space}'
            )
            batch_sampler = LookAlikeBatchSampler(
                pair_pids=[pair[0] for pair in dataset.train],
                pair_image_ids=[pair[1] for pair in dataset.train],
                batch_size=args.batch_size,
                ids_per_batch=num_ids,
                hard_ratio=args.lib_ratio,
                mode=args.lib_mode,
                pool=args.lib_pool,
                seed=args.seed,
            )
            train_loader = DataLoader(train_set,
                                      batch_sampler=batch_sampler,
                                      num_workers=num_workers,
                                      collate_fn=collate)
        elif args.sampler == 'random':
            logger.info('using random sampler')
            train_loader = DataLoader(train_set,
                                      batch_size=args.batch_size,
                                      shuffle=True,
                                      num_workers=num_workers,
                                      collate_fn=collate)
        else:
            raise ValueError(f'unsupported sampler {args.sampler}, expected lib or random')

        # use test set as validate set
        ds = dataset.val if args.val_dataset == 'val' else dataset.test
    else:
        ds = dataset.test

    img_set = ImageDataset(ds['image_pids'], ds['img_paths'])
    txt_set = TextDataset(ds['caption_pids'], ds['captions'])
    # Batch size 1 is the evaluation protocol: padding a caption batch changes
    # the readout attention that ranks caption tokens.
    img_loader = DataLoader(img_set,
                            batch_size=args.test_batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            collate_fn=collate_eval)
    txt_loader = DataLoader(txt_set,
                            batch_size=args.test_batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            collate_fn=collate_eval)

    if args.training:
        return train_loader, img_loader, txt_loader, num_classes
    return img_loader, txt_loader, num_classes
