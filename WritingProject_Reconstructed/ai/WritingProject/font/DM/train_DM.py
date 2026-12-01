"""Reconstructed PNG-based training entry point; original DMFont trainer/model reused."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import utils
from project_paths import DEFAULT_CONFIG, RESULT_ROOT
from logger import Logger
from discriminator import Discriminator
from aux_classifier import AuxClassifier
from modules import weights_init
from datasets import get_ma_dataset
from datasets.png_data import PNGData, read_chars
from datasets.kor_decompose import N_COMPONENTS
from trainer import Trainer, load_checkpoint
from reconstruction import config, model_config, build_generator, choose_device, missing_components, encode_refs, decode_chars


class PNGValidation:
    def __init__(self, data, train_data, chars, cfg, logger, writer, device):
        self.data, self.train_data, self.chars = data, train_data, chars
        self.cfg, self.logger, self.writer, self.device = cfg, logger, writer, device

    def merge_and_log_image(self, tag, out, target, step):
        self.writer.add_image(tag, utils.make_merged_grid([out.detach(), target], 1), step)

    @torch.no_grad()
    def validation(self, gen, step, extra_tag=''):
        mode = gen.training
        gen.eval()
        total, n, skipped = 0., 0, 0
        try:
            for font in self.data.fonts[:self.cfg['val']['n_font']]:
                targets = [c for c in self.chars if self.data.is_avail(font,c)][:self.cfg['val']['n_gen']]
                # References must be different glyphs from the evaluation targets.
                ref_data = self.train_data if font in self.train_data.fonts else self.data
                refs = [c for c in ref_data.get_avail_chars(font) if c not in targets]
                missing = missing_components(refs, targets)
                skipped += len(missing)
                targets = [c for c in targets if c not in missing]
                if not targets:
                    continue
                encode_refs(gen, ref_data, font, refs, self.device, self.cfg['batch_size'])
                for i in range(0,len(targets), self.cfg['batch_size']):
                    chars = targets[i:i+self.cfg['batch_size']]
                    out = decode_chars(gen, chars, self.device)
                    truth = torch.stack([self.data.get(font,c) for c in chars]).to(self.device)
                    total += (out-truth).abs().flatten(1).mean(1).sum().item()
                    n += len(chars)
        finally:
            gen.reset_dynamic_memory()
            gen.train(mode)
        self.logger.info(f'Validation{extra_tag}: count={n}, missing component targets={skipped}')
        if not n:
            self.logger.warning('No evaluable targets; check disjoint reference glyph coverage.')
            return {}
        l1 = total/n
        self.logger.info(f'Validation{extra_tag} L1={l1:.6f}')
        self.writer.add_scalars({f'val/l1{extra_tag}': l1}, step)
        return {'l1': l1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name', nargs='?', default='dm_train_png_omg')
    p.add_argument('config', nargs='?', default=str(DEFAULT_CONFIG))
    p.add_argument('--resume'); p.add_argument('--device', default='auto')
    p.add_argument('--max-iter', type=int); p.add_argument('--batch-size', type=int)
    p.add_argument('--output-root', default=str(RESULT_ROOT)); p.add_argument('--debug', action='store_true')
    args = p.parse_args()
    cfg = config(args.config)
    if args.max_iter is not None: cfg['max_iter'] = args.max_iter
    if args.batch_size is not None: cfg['batch_size'] = args.batch_size
    if args.debug: cfg.update(max_iter=2, print_freq=1, val_freq=1, tb_freq=1)
    if cfg['batch_size'] < 2 or cfg['max_iter'] < 1:
        p.error('batch-size must be >=2 (decoder BatchNorm); max-iter must be positive')
    device = choose_device(args.device)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    out = Path(args.output_root)/args.name; out.mkdir(parents=True, exist_ok=True)
    cfg.update(name=args.name, unique_name=args.name, checkpoint_dir=str(out/'checkpoints'))
    logger = Logger.get(out/'train.log', colorize=False)
    writer = utils.TBDiskWriter(out/'runs', out/'images')
    train_data = PNGData(cfg['train']['data_dir']); train_chars = read_chars(cfg['train']['chars'])
    val_data = PNGData(cfg['val']['data_dir']); val_chars = read_chars(cfg['val']['chars'])
    dset, collate = get_ma_dataset(train_data, train_data.fonts, train_chars, language='kor', **cfg['dset_args'])
    for font, chars in dset.avails.items():
        if len(chars) < 4: raise ValueError(f'{font}: at least four training glyphs required')
    loader = DataLoader(dset, batch_size=cfg['batch_size'], shuffle=True, drop_last=True,
                        num_workers=cfg['n_workers'], collate_fn=collate)
    if not len(loader): raise ValueError('Empty training loader')
    cfg['dataset_index'] = {'fonts': dset.fonts, 'chars': dset.chars}
    cfg['model_config'] = model_config(cfg)
    gen = build_generator(cfg).to(device)
    disc = Discriminator(cfg['C'], dset.n_fonts, dset.n_chars, **cfg['d_args']).to(device)
    ac = AuxClassifier(gen.mem_shape[0], N_COMPONENTS, **cfg['ac_args']).to(device)
    for m in (gen,disc,ac): m.apply(weights_init(cfg['init']))
    opts = [torch.optim.Adam(m.parameters(), lr=cfg[k], betas=tuple(cfg['adam_betas']))
            for m,k in zip((gen,disc,ac),('g_lr','d_lr','ac_lr'))]
    start = 1; ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        if ckpt.get('dataset_index') != cfg['dataset_index']:
            raise ValueError('Resume requires matching saved font/character index; historical checkpoints without index are not accepted for training resume.')
        if ckpt.get('model_config') != cfg['model_config']:
            raise ValueError('Resume model config mismatch')
        start, _ = load_checkpoint(args.resume,gen,disc,ac,*opts)
    logger.info(f'Device={device}, fonts={dset.n_fonts}, chars={dset.n_chars}, start={start}')
    evaluator = PNGValidation(val_data,train_data,val_chars,cfg,logger,writer,device)
    trainer = Trainer(gen,disc,opts[0],opts[1],ac,opts[2],writer,logger,evaluator,cfg)
    if ckpt is not None:
        trainer.gen_ema.load_state_dict(ckpt['generator_ema'])
        trainer.best_train_loss = ckpt.get('best_train_loss',float('inf'))
        trainer.best_val_l1 = ckpt.get('best_val_l1',float('inf'))
    trainer.train(loader,start)

if __name__ == '__main__': main()
