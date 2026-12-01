"""Reconstructed 2-stage PNG inference CLI using original DMFont memory interface."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "font/DM"))
from project_paths import DEFAULT_CONFIG, RESULT_ROOT
import torch
from PIL import Image
from datasets.png_data import PNGData, read_chars
from reconstruction import config, build_generator, choose_device, missing_components, encode_refs, decode_chars


def target_chars(path=None):
    if path: return read_chars(path)
    # KS X 1001 Hangul syllables: 25 rows of 94 characters.
    return [bytes([a,b]).decode('euc_kr') for a in range(0xb0,0xc9) for b in range(0xa1,0xff)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=str(RESULT_ROOT/'dm_train_png_omg/checkpoints/last.pth')); p.add_argument('--user-png-dir', required=True)
    p.add_argument('--ref-chars'); p.add_argument('--target-chars'); p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--output', required=True); p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=4); p.add_argument('--allow-partial', action='store_true')
    a=p.parse_args()
    if a.batch_size<1: p.error('batch-size must be positive')
    data=PNGData(a.user_png_dir, single_font=True); font=data.fonts[0]
    refs=read_chars(a.ref_chars) if a.ref_chars else data.get_avail_chars(font)
    absent=[c for c in refs if not data.is_avail(font,c)]
    if absent: raise ValueError(f'Reference PNG files missing: {absent}')
    targets=target_chars(a.target_chars); missing=missing_components(refs,targets)
    output=Path(a.output); output.mkdir(parents=True,exist_ok=True)
    (output/'coverage.json').write_text(json.dumps({'references':refs,'requested':len(targets),'missing':missing},ensure_ascii=False,indent=2),encoding='utf-8')
    if missing and not a.allow_partial:
        raise ValueError(f'{len(missing)} targets lack reference components; see {output}/coverage.json')
    targets=[c for c in targets if c not in missing]
    if not targets: raise ValueError('No targets can be generated')
    device=choose_device(a.device); cfg=config(a.config)
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if 'model_config' in ckpt and ckpt['model_config']: cfg.update(ckpt['model_config'])
    gen=build_generator(cfg).to(device)
    state=ckpt.get('generator_ema',ckpt.get('generator',ckpt))
    gen.load_state_dict(state,strict=True); gen.eval()
    with torch.inference_mode():
        encode_refs(gen,data,font,refs,device,a.batch_size)
        for i in range(0,len(targets),a.batch_size):
            chars=targets[i:i+a.batch_size]; out=decode_chars(gen,chars,device)
            for c,img in zip(chars,out):
                pixels=((img[0].clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
                Image.fromarray(pixels).save(output/f'{c}.png')
        gen.reset_dynamic_memory()
    print(f'Generated {len(targets)}/{len(targets)+len(missing)} PNG files in {output}')

if __name__=='__main__': main()
