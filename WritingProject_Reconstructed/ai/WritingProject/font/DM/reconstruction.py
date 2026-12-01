"""Shared reconstruction utilities. Model architecture is the supplied DMFont MACore."""
from pathlib import Path
import json
import torch
import yaml
from project_paths import project_path
from generator import MACore
from datasets.kor_decompose import decompose, N_COMPONENTS


def config(path):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for split in ('train', 'val'):
        for key in ('data_dir', 'chars'):
            cfg[split][key] = str(project_path(cfg[split][key]))
    return cfg


def model_config(cfg):
    return {k: cfg[k] for k in ('C','g_args')}


def build_generator(cfg):
    return MACore(1, cfg['C'], 1, **cfg['g_args'], n_comps=N_COMPONENTS,
                  n_comp_types=3, language='kor')


def choose_device(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


def missing_components(refs, targets):
    coverage = { (i, v) for c in refs for i,v in enumerate(decompose(c)) }
    return {c: [(i,v) for i,v in enumerate(decompose(c)) if (i,v) not in coverage]
            for c in targets if any((i,v) not in coverage for i,v in enumerate(decompose(c)))}


def encode_refs(gen, data, font, refs, device, batch_size):
    gen.reset_dynamic_memory()
    for i in range(0, len(refs), batch_size):
        chars = refs[i:i+batch_size]
        imgs = torch.stack([data.get(font,c) for c in chars]).to(device)
        ids = torch.zeros(len(chars), dtype=torch.long, device=device)
        comp = torch.tensor([decompose(c) for c in chars], device=device)
        gen.encode_write(ids, comp, imgs, reset_dynamic_memory=False)


def decode_chars(gen, chars, device):
    ids = torch.zeros(len(chars), dtype=torch.long, device=device)
    comp = torch.tensor([decompose(c) for c in chars], device=device)
    return gen.read_decode(ids, comp)
