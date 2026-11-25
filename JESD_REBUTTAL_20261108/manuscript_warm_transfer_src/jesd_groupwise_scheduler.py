"""Deterministic group-relative warmup/cosine schedule for JESD.

Preserves optimizer group peak rates; does not decide whether those peaks
are appropriate for the dataset. Constant is_stage2 groups stay constant.
Epochs use the existing trainer's one-based step-before-training convention.
"""
import math


class GroupwiseScheduler:
    def __init__(self, optimizer, epochs, warmup, start_factor=0.1, min_factor=0.001):
        if not 0 <= warmup < epochs:
            raise ValueError('Require 0 <= warmup < epochs')
        if not 0 < min_factor <= start_factor <= 1:
            raise ValueError('Invalid relative LR factors')
        self.optimizer = optimizer
        self.epochs = epochs
        self.warmup = warmup
        self.start_factor = start_factor
        self.min_factor = min_factor
        self.base_values = [float(g['lr']) for g in optimizer.param_groups]
        self.constant = [bool(g.get('is_stage2', False)) for g in optimizer.param_groups]
        self.step(0)

    def get_epoch_values(self, epoch):
        if not 0 <= epoch <= self.epochs:
            raise ValueError('Epoch outside configured schedule')
        if self.warmup and epoch <= self.warmup:
            factor = self.start_factor + (1 - self.start_factor) * epoch / self.warmup
        else:
            progress = (epoch - self.warmup) / (self.epochs - self.warmup)
            factor = self.min_factor + (1 - self.min_factor) * (1 + math.cos(math.pi * progress)) / 2
        return [base if fixed else base * factor
                for base, fixed in zip(self.base_values, self.constant)]

    def step(self, epoch, metric=None):
        for group, lr in zip(self.optimizer.param_groups, self.get_epoch_values(epoch)):
            group['lr'] = lr

    def _get_lr(self, epoch):
        return self.get_epoch_values(epoch)

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != 'optimizer'}

    def load_state_dict(self, state):
        if len(state['base_values']) != len(self.optimizer.param_groups):
            raise ValueError('Optimizer group mismatch')
        self.__dict__.update(state)


def create_scheduler(cfg, optimizer):
    return GroupwiseScheduler(optimizer, cfg.SOLVER.MAX_EPOCHS,
                             cfg.SOLVER.WARMUP_ITERS)
