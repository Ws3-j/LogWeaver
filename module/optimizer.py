import torch

class Optimizer:
    def __init__(self, parameter, lr):
        self.optim = torch.optim.Adam(parameter, lr=lr, betas=(.9, .9),
                                      eps=1e-12)
        # 固定学习率，无衰减
        self.scheduler = None

    def step(self):
        self.optim.step()
        self.optim.zero_grad()

    def zero_grad(self):
        self.optim.zero_grad()

    @property
    def lr(self):
        return [self.optim.param_groups[0]['lr']]
