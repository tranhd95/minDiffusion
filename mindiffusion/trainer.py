"""
Simple training loop, as in minGPT. Nothing here is specific to diffusion: the model returns its own loss.
The trainer also keeps an EMA of the weights (an average over the last steps): sample from trainer.ema.module.
The weights of one step have a small bias that changes from step to step, and 1000 sampling steps add it up.
"""
from collections import defaultdict

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, RandomSampler

from mindiffusion.utils import CfgNode as CN


class Trainer:

    @staticmethod
    def get_default_config():
        C = CN()
        C.max_iters = 20000
        C.batch_size = 64
        C.learning_rate = 2e-4
        C.ema_decay = 0.999  # an average over about the last 1000 steps
        return C

    def __init__(self, config, model, train_dataset):
        self.config = config
        self.train_dataset = train_dataset
        self.callbacks = defaultdict(list)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = model.to(self.device)
        self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay))
        self.ema.eval()
        print("running on device", self.device)

    def add_callback(self, onevent, callback):
        self.callbacks[onevent].append(callback)

    def trigger_callbacks(self, onevent):
        for callback in self.callbacks[onevent]:
            callback(self)

    def run(self):
        model, config = self.model, self.config
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        # an endless stream of random batches
        sampler = RandomSampler(self.train_dataset, replacement=True, num_samples=int(1e10))
        data_iter = iter(DataLoader(self.train_dataset, batch_size=config.batch_size, sampler=sampler))

        model.train()
        self.iter_num = 0
        while self.iter_num < config.max_iters:
            batch = next(data_iter)
            if isinstance(batch, (tuple, list)):
                self.loss = model(*(t.to(self.device) for t in batch))
            else:
                self.loss = model(batch.to(self.device))
            model.zero_grad(set_to_none=True)
            self.loss.backward()
            optimizer.step()
            self.ema.update_parameters(model)
            self.iter_num += 1
            self.trigger_callbacks('on_batch_end')
