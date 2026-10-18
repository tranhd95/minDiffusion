"""
Trains an unconditional DDPM on the Pokémon artwork from scrape.py (run both from the repo root).
"""
import glob
import os
import sys

import torch
import wandb
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from mindiffusion.model import DDPM
from mindiffusion.trainer import Trainer
from mindiffusion.utils import CfgNode as CN

# -----------------------------------------------------------------------------

def get_config():
    C = CN()
    # system
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/pokemon'
    # model
    C.model = DDPM.get_default_config()
    # trainer
    C.trainer = Trainer.get_default_config()
    return C

# -----------------------------------------------------------------------------

if __name__ == '__main__':

    config = get_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    os.makedirs(config.system.work_dir, exist_ok=True)
    torch.manual_seed(config.system.seed)

    # all images in memory: N x 3 x 80 x 80, pixels scaled to [-1, 1]
    files = sorted(glob.glob('data/pokemon/*.png'))
    train_dataset = torch.stack([read_image(f, ImageReadMode.RGB) for f in files]).float() / 127.5 - 1

    config.model.img_size = train_dataset.size(-1)
    model = DDPM(config.model)
    trainer = Trainer(config.trainer, model, train_dataset)
    wandb.init(project='minDiffusion', config=config.to_dict())

    def batch_end_callback(trainer):
        wandb.log({'loss': trainer.loss.item()}, step=trainer.iter_num)
        if trainer.iter_num % 1000 == 0:
            # show 16 samples and save the weights
            model.eval()
            x = model.sample(16)
            model.train()
            grid = make_grid((x.clamp(-1, 1) + 1) / 2, nrow=4)
            wandb.log({'samples': wandb.Image(to_pil_image(grid.cpu()))}, step=trainer.iter_num)
            torch.save(model.state_dict(), os.path.join(config.system.work_dir, 'model.pt'))

    trainer.add_callback('on_batch_end', batch_end_callback)
    trainer.run()
