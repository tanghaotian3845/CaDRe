from math import cos, pi

from torch.optim.lr_scheduler import _LRScheduler


class CosineLRScheduler(_LRScheduler):
    """Per-epoch cosine annealing from base lr to ``target_lr``.

    Stepped once per epoch. Epoch e (1-based) of N trains at
    ``target + 0.5 * (base - target) * (1 + cos(pi * e / N))``, so the anneal
    already starts in the first epoch and the last epoch reaches ``target_lr``.
    """

    def __init__(self, optimizer, num_epochs, target_lr=0.0, last_epoch=-1):
        self.num_epochs = num_epochs
        self.target_lr = target_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        progress = min(self.last_epoch + 1, self.num_epochs) / self.num_epochs
        factor = 0.5 * (1.0 + cos(pi * progress))
        return [self.target_lr + (base_lr - self.target_lr) * factor for base_lr in self.base_lrs]
