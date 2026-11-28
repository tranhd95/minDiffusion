"""
Trains a DDPM on the Pokémon artwork from scrape.py (run both from the repo root).
Pass --system.embeddings=data/pokemon/embeddings.pt (from captions.py) for Stage 2 text
conditioning with classifier-free guidance (CFG).
"""
import glob
import os
import random
import sys

import torch
from torch.utils.data import Dataset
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
    C.system.embeddings = ''        # path to captions.py embeddings.pt; empty = unconditional
    C.system.cond_drop = 0.1        # fraction of steps using the empty caption (for CFG)
    C.system.full_prompt_prob = 0.5 # fraction of conditional steps using all 4 attributes vs a random subset
    # model
    C.model = DDPM.get_default_config()
    # trainer
    C.trainer = Trainer.get_default_config()
    return C


class ConditionalPokemonDataset(Dataset):
    """Pairs each sprite with a cached prompt embedding, applying CFG and attribute dropout on the fly."""

    def __init__(self, images, emb_data, cond_drop=0.1, full_prompt_prob=0.5):
        self.images = images
        self.embeddings = emb_data['embeddings'].float()
        self.null_idx = emb_data['null_idx']
        self.full_indices = emb_data['full_indices']
        self.subset_indices = emb_data['subset_indices']
        self.cond_drop = cond_drop
        self.full_prompt_prob = full_prompt_prob

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if random.random() < self.cond_drop:
            emb_idx = self.null_idx
        elif random.random() < self.full_prompt_prob:
            emb_idx = self.full_indices[idx]
        else:
            emb_idx = random.choice(self.subset_indices[idx])
        return self.images[idx], self.embeddings[emb_idx]

# -----------------------------------------------------------------------------

if __name__ == '__main__':

    config = get_config()
    config.merge_from_args(sys.argv[1:])
    os.makedirs(config.system.work_dir, exist_ok=True)
    random.seed(config.system.seed)
    torch.manual_seed(config.system.seed)

    # all images in memory: N x 3 x 80 x 80, pixels scaled to [-1, 1]
    files = sorted(glob.glob('data/pokemon/*.png'))
    images = torch.stack([read_image(f, ImageReadMode.RGB) for f in files]).float() / 127.5 - 1

    emb_data = None
    if config.system.embeddings:
        emb_data = torch.load(config.system.embeddings, map_location='cpu', weights_only=False)
        train_dataset = ConditionalPokemonDataset(
            images, emb_data, cond_drop=config.system.cond_drop, full_prompt_prob=config.system.full_prompt_prob
        )
        config.model.cond_dim = emb_data['embeddings'].size(-1)
    else:
        train_dataset = images

    config.model.img_size = images.size(-1)
    print(config)
    model = DDPM(config.model)
    trainer = Trainer(config.trainer, model, train_dataset)
    wandb_cfg = config.to_dict()
    if emb_data is not None:
        wandb_cfg['encoder'] = emb_data['encoder']
        wandb_cfg['eval_prompts'] = emb_data['eval_prompts']
    wandb.init(project='minDiffusion', config=wandb_cfg)

    eval_cond = emb_data['embeddings'][emb_data['eval_indices']].float() if emb_data is not None else None
    null_cond = emb_data['embeddings'][emb_data['null_idx']:emb_data['null_idx'] + 1].float() if emb_data is not None else None

    def batch_end_callback(trainer):
        wandb.log({'loss': trainer.loss.item()}, step=trainer.iter_num)
        if trainer.iter_num % 1000 == 0:
            if eval_cond is not None:
                # fixed noise seed across guidance scales so s=1, 3, 5 compare the exact same draws
                scales = (1.0, 3.0, 5.0) if trainer.iter_num % 5000 == 0 else (3.0,)
                log_imgs = {}
                for s in scales:
                    g = torch.Generator(device=trainer.device).manual_seed(config.system.seed)
                    x = trainer.ema.module.sample(
                        len(eval_cond), cond=eval_cond, null_cond=null_cond, guidance_scale=s, generator=g
                    )
                    grid = make_grid((x.clamp(-1, 1) + 1) / 2, nrow=4)
                    key = 'samples' if s == 3.0 else f'samples_s{int(s)}'
                    log_imgs[key] = wandb.Image(to_pil_image(grid.cpu()))
                wandb.log(log_imgs, step=trainer.iter_num)
            else:
                x = trainer.ema.module.sample(16)
                grid = make_grid((x.clamp(-1, 1) + 1) / 2, nrow=4)
                wandb.log({'samples': wandb.Image(to_pil_image(grid.cpu()))}, step=trainer.iter_num)
            torch.save(trainer.ema.module.state_dict(), os.path.join(config.system.work_dir, 'model.pt'))

    trainer.add_callback('on_batch_end', batch_end_callback)
    trainer.run()
