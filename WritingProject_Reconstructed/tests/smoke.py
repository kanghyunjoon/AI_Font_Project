"""Synthetic smoke test only, not a handwriting quality benchmark."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import yaml
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/'ai/WritingProject'
DM=APP/'font/DM'
sys.path[:0]=[str(DM),str(APP)]
from project_paths import DEFAULT_CONFIG, RESULT_ROOT
from reconstruction import config
from datasets.kor_decompose import compose
from Inference import target_chars


def main():
    assert len(set(target_chars()))==2350
    assert RESULT_ROOT == ROOT/'Font/result'
    assert Path(config(DEFAULT_CONFIG)['train']['data_dir']) == ROOT/'data_example/kor/png/mergedfonts'
    assert Path(config(DEFAULT_CONFIG)['val']['data_dir']) == ROOT/'data_example/kor/png/val'
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); chars=[compose(*v) for v in itertools.product(range(3),repeat=3)]
        for split in ('train','val'):
            d=p/split/'synthetic'; d.mkdir(parents=True)
            for i,c in enumerate(chars):
                im=Image.new('L',(128,128),255); ImageDraw.Draw(im).rectangle((20+i%10,20,90,100),outline=0,width=3); im.save(d/f'{c}.png')
            (p/f'{split}.json').write_text(json.dumps(chars if split=='train' else chars[:2],ensure_ascii=False),encoding='utf8')
        cfg=yaml.safe_load((DEFAULT_CONFIG).read_text()); cfg['C']=4
        cfg['train']={'data_dir':str(p/'train'),'chars':str(p/'train.json')}
        cfg['val'].update(data_dir=str(p/'val'),chars=str(p/'val.json'))
        cfg.update(batch_size=2,max_iter=1,print_freq=1,val_freq=1,tb_freq=1)
        (p/'smoke.yaml').write_text(yaml.safe_dump(cfg))
        def run(script,*args): subprocess.run([sys.executable,str(script),*map(str,args)],cwd=p,env=env,check=True)
        common=['smoke',p/'smoke.yaml','--device','cpu','--output-root',p/'results']
        run(DM/'train_DM.py',*common)
        ckpt=p/'results/smoke/checkpoints/last.pth'; assert ckpt.is_file()
        run(APP/'run_font_generation_pipeline.py','--checkpoint',ckpt,'--user-png-dir',p/'train/synthetic','--user-id','smoke','--target-chars',p/'val.json','--result-dir',p/'generated','--device','cpu','--png-only')
        assert len(list((p/'generated/smoke').glob('*.png')))==2
        run(DM/'train_DM.py',*common,'--max-iter','2','--resume',ckpt)
        import torch
        assert torch.load(ckpt,map_location='cpu',weights_only=True)['step']==2
    print('Smoke test passed: train, validation, checkpoint, inference, resume.')

if __name__=='__main__': main()
