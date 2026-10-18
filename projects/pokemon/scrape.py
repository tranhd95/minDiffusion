"""
Gets the Pokémon Diamond/Pearl front sprites (National Dex 1 ... 493, 80 x 80) from the PokeAPI sprites
repo into data/pokemon/ (run it from the repo root). The transparent background becomes white.
The sprites are Nintendo/Game Freak's: keep the data and anything trained on it private.
"""
import os
import subprocess

from PIL import Image

DP_DIR = 'sprites/pokemon/versions/generation-iv/diamond-pearl'

# a sparse clone: only the files in DP_DIR (a few MB), not the multi-GB repo
subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', '--depth', '1',
                'https://github.com/PokeAPI/sprites.git', 'data/sprites'], check=True)
subprocess.run(['git', 'sparse-checkout', 'set', '--no-cone', f'/{DP_DIR}/*.png'], cwd='data/sprites', check=True)
subprocess.run(['git', 'checkout', '-q', 'HEAD'], cwd='data/sprites', check=True)

os.makedirs('data/pokemon', exist_ok=True)
for i in range(1, 494):
    rgba = Image.open(f'data/sprites/{DP_DIR}/{i}.png').convert('RGBA')
    img = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    img.save(f'data/pokemon/{i:04d}.png')
