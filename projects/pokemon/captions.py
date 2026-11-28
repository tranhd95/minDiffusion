"""
Builds structured visual captions for the 493 Pokémon Diamond/Pearl sprites in data/pokemon/
(size from sprite pixels, outline-eroded dominant sprite colour, PokeAPI shape and types) and
precomputes frozen pooled embeddings for every attribute-dropout subset + the empty caption
for classifier-free guidance (CFG). Run from the repo root after projects/pokemon/scrape.py.

usage:
  python projects/pokemon/captions.py                           # build captions + encode with SigLIP
  python projects/pokemon/captions.py --no-encode               # only build data/pokemon/captions.json
  python projects/pokemon/captions.py --encoder google/siglip-large-patch16-256
"""
import argparse
import csv
import itertools
import json
import os
import urllib.request
from collections import defaultdict

import numpy as np
from PIL import Image

POKEAPI_CSV_BASE = 'https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv'
CSV_FILES = [
    'pokemon_species.csv',
    'pokemon_shapes.csv',
    'pokemon_types.csv',
    'types.csv',
    'pokemon_species_names.csv',
]

# Plain-English shape descriptions so pretrained text encoders get natural visual concepts
SHAPE_TEXT = {
    'ball': 'round',
    'squiggle': 'serpent-like',
    'fish': 'fish-like',
    'arms': 'floating with arms',
    'blob': 'blob-like',
    'upright': 'bipedal with a tail',
    'legs': 'round with legs',
    'quadruped': 'four-legged',
    'wings': 'winged',
    'tentacles': 'tentacled',
    'heads': 'multi-bodied',
    'humanoid': 'humanoid',
    'bug-wings': 'four-winged insectoid',
    'armor': 'armored insectoid',
}

# Fixed 4x4 evaluation prompt grid (rows = colour families; col 3 = unseen compositional combos)
EVAL_PROMPTS = [
    # Row 0: blue
    'a small blue round water creature',
    'a medium blue four-legged ice creature',
    'a large blue serpent-like dragon creature',
    'a small blue winged fire creature',             # unseen combo
    # Row 1: orange / red
    'a small orange bipedal with a tail fire creature',
    'a large orange winged fire and flying creature',
    'a medium red fish-like water creature',
    'a large red four-legged electric creature',     # unseen combo
    # Row 2: green / yellow
    'a medium green four-legged grass creature',
    'a large green serpent-like dragon creature',
    'a small yellow round electric creature',
    'a medium yellow winged ghost creature',         # unseen combo
    # Row 3: purple / pink / black
    'a medium purple humanoid psychic creature',
    'a small pink round fairy creature',
    'a large black winged dark creature',
    'a large purple fish-like fire creature',        # unseen combo
]


def download_pokeapi_csvs(out_dir='data/pokeapi'):
    os.makedirs(out_dir, exist_ok=True)
    for fname in CSV_FILES:
        dst = os.path.join(out_dir, fname)
        if not os.path.exists(dst):
            urllib.request.urlretrieve(f'{POKEAPI_CSV_BASE}/{fname}', dst)


def load_csv(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def sprite_stats(path):
    """Return (foreground_fraction, dominant_visual_color) directly from the 80x80 RGB sprite."""
    arr = np.asarray(Image.open(path), dtype=np.float32) / 255.0
    fg_mask = ~((arr[:, :, 0] > 0.99) & (arr[:, :, 1] > 0.99) & (arr[:, :, 2] > 0.99))
    fg_frac = float(fg_mask.mean())

    # Erode 1px border to strip dark pixel-art outlines before binning interior colours
    pad = np.pad(fg_mask, 1, constant_values=False)
    interior = fg_mask & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    px = arr[interior] if interior.sum() >= 30 else arr[fg_mask]

    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    v = mx
    s = np.where(mx > 0, df / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    m_r = (df > 1e-6) & (mx == r)
    m_g = (df > 1e-6) & (mx == g) & ~m_r
    m_b = (df > 1e-6) & ~m_r & ~m_g
    h[m_r] = (60.0 * ((g[m_r] - b[m_r]) / df[m_r])) % 360.0
    h[m_g] = (60.0 * ((b[m_g] - r[m_g]) / df[m_g]) + 120.0) % 360.0
    h[m_b] = (60.0 * ((r[m_b] - g[m_b]) / df[m_b]) + 240.0) % 360.0

    counts = defaultdict(int)
    for hi, si, vi in zip(h, s, v):
        if vi < 0.36 and (si < 0.55 or vi < 0.25):
            col = 'black'
        elif si < 0.16:
            col = 'white' if vi > 0.80 else 'gray'
        elif hi < 12 or hi >= 340:
            col = 'pink' if (vi > 0.72 and si < 0.55) else 'red'
        elif hi < 40:
            col = 'brown' if (vi < 0.65 or (si < 0.52 and vi < 0.82)) else 'orange'
        elif hi < 68:
            col = 'yellow' if vi > 0.58 else 'brown'
        elif hi < 165:
            col = 'green'
        elif hi < 252:
            col = 'blue'
        elif hi < 305:
            col = 'purple'
        else:
            col = 'pink'
        counts[col] += 1

    color = max(counts, key=counts.get)
    return fg_frac, color


def format_prompt(size=None, color=None, shape=None, types=None):
    parts = [p for p in (size, color, shape, ' and '.join(types) if types else None) if p]
    if not parts:
        return ''
    article = 'an' if parts[0][0] in 'aeiou' else 'a'
    return f"{article} {' '.join(parts)} creature"


def all_subset_prompts(rec):
    """Return (full_prompt, list_of_all_non_empty_subset_prompts) for one sprite record."""
    fields = [rec['size'], rec['color'], rec['shape'], rec['types']]
    prompts = []
    for mask in itertools.product((False, True), repeat=4):
        if not any(mask):
            continue
        args = [v if keep else None for v, keep in zip(fields, mask)]
        prompts.append(format_prompt(*args))
    full = format_prompt(*fields)
    return full, sorted(set(prompts))


def build_captions(pokeapi_dir='data/pokeapi', sprite_dir='data/pokemon'):
    download_pokeapi_csvs(pokeapi_dir)
    shapes = {int(r['id']): r['identifier'] for r in load_csv(f'{pokeapi_dir}/pokemon_shapes.csv')}
    types_map = {int(r['id']): r['identifier'] for r in load_csv(f'{pokeapi_dir}/types.csv')}
    names_en = {int(r['pokemon_species_id']): r['name']
                for r in load_csv(f'{pokeapi_dir}/pokemon_species_names.csv') if int(r['local_language_id']) == 9}

    poke_types = defaultdict(list)
    for r in load_csv(f'{pokeapi_dir}/pokemon_types.csv'):
        pid = int(r['pokemon_id'])
        if 1 <= pid <= 493:
            poke_types[pid].append((int(r['slot']), types_map[int(r['type_id'])]))
    poke_types = {pid: [t for _, t in sorted(v)] for pid, v in poke_types.items()}

    species_shape = {}
    for r in load_csv(f'{pokeapi_dir}/pokemon_species.csv'):
        pid = int(r['id'])
        if 1 <= pid <= 493:
            species_shape[pid] = SHAPE_TEXT[shapes[int(r['shape_id'])]]

    raw_stats = {i: sprite_stats(f'{sprite_dir}/{i:04d}.png') for i in range(1, 494)}
    q25, q75 = np.quantile([v[0] for v in raw_stats.values()], [0.25, 0.75])

    records = []
    for i in range(1, 494):
        fg_frac, color = raw_stats[i]
        size = 'small' if fg_frac < q25 else ('large' if fg_frac > q75 else 'medium')
        rec = {
            'id': i,
            'file': f'{i:04d}.png',
            'name': names_en[i],
            'size': size,
            'color': color,
            'shape': species_shape[i],
            'types': poke_types[i],
        }
        rec['prompt'] = format_prompt(rec['size'], rec['color'], rec['shape'], rec['types'])
        records.append(rec)

    out_json = os.path.join(sprite_dir, 'captions.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2)
    print(f'wrote {len(records)} captions to {out_json}')
    return records


def encode_captions(records, encoder_name='google/siglip-base-patch16-224', out_path='data/pokemon/embeddings.pt',
                    batch_size=128):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    # Collect every unique subset prompt, the empty CFG prompt, and the 16 eval prompts
    unique_prompts = {'', *EVAL_PROMPTS}
    sprite_full, sprite_subsets = [], []
    for rec in records:
        full, subsets = all_subset_prompts(rec)
        unique_prompts.add(full)
        unique_prompts.update(subsets)
        sprite_full.append(full)
        sprite_subsets.append(subsets)

    prompt_list = sorted(unique_prompts)
    prompt_to_idx = {p: i for i, p in enumerate(prompt_list)}
    print(f'encoding {len(prompt_list)} unique prompts with {encoder_name}...')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device).eval()

    # SigLIP text pooling reads the last token, so pad to max_length as in training
    is_siglip = 'siglip' in encoder_name.lower()
    pad_mode = 'max_length' if is_siglip else True

    vecs = []
    with torch.no_grad():
        for start in range(0, len(prompt_list), batch_size):
            batch = prompt_list[start:start + batch_size]
            tok = tokenizer(batch, padding=pad_mode, truncation=True, return_tensors='pt').to(device)
            if hasattr(model, 'get_text_features'):
                out = model.get_text_features(**tok)
                v = out if isinstance(out, torch.Tensor) else out.pooler_output
            else:
                out = model(**tok)
                if getattr(out, 'pooler_output', None) is not None:
                    v = out.pooler_output
                else:
                    mask = tok['attention_mask'].unsqueeze(-1).float()
                    v = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            vecs.append(F.normalize(v.float(), dim=-1).cpu())

    embeddings = torch.cat(vecs, dim=0)  # (M, D) float32 unit vectors
    payload = {
        'encoder': encoder_name,
        'prompts': prompt_list,
        'embeddings': embeddings.half(),
        'null_idx': prompt_to_idx[''],
        'full_indices': [prompt_to_idx[p] for p in sprite_full],
        'subset_indices': [[prompt_to_idx[p] for p in subs] for subs in sprite_subsets],
        'eval_prompts': EVAL_PROMPTS,
        'eval_indices': [prompt_to_idx[p] for p in EVAL_PROMPTS],
    }
    torch.save(payload, out_path)
    print(f'saved {tuple(embeddings.shape)} embeddings to {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', default='google/siglip-base-patch16-224')
    parser.add_argument('--out', default='data/pokemon/embeddings.pt')
    parser.add_argument('--no-encode', action='store_true')
    args = parser.parse_args()

    records = build_captions()
    if not args.no_encode:
        encode_captions(records, encoder_name=args.encoder, out_path=args.out)
