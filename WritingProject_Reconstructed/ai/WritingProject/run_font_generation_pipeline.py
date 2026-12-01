"""Reconstructed orchestration; does not claim compatibility with the lost 2025 CLI."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "font/DM"))
import subprocess
import shutil
from project_paths import DEFAULT_CONFIG, RESULT_ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--user-png-dir',required=True); p.add_argument('--checkpoint',default=str(RESULT_ROOT/'dm_train_png_omg/checkpoints/last.pth'))
    p.add_argument('--user-id',required=True); p.add_argument('--config',default=str(DEFAULT_CONFIG))
    p.add_argument('--ref-chars'); p.add_argument('--target-chars'); p.add_argument('--device',default='auto')
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--result-dir',default=str(RESULT_ROOT/'infer_test'))
    p.add_argument('--png-only',action='store_true'); p.add_argument('--family',default='RebuiltHandwriting')
    a=p.parse_args()
    if not a.user_id or a.user_id in ('.','..') or '/' in a.user_id or '\\' in a.user_id: p.error('user-id must be a single directory name')
    if not a.png_only:
        for exe in ('potrace','fontforge'):
            if not shutil.which(exe): raise SystemExit(f'Install {exe} or pass --png-only.')
    root=Path(__file__).resolve().parent; out=Path(a.result_dir)/a.user_id
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Choose a new user-id/output directory: {out}')
    cmd=[sys.executable,str(root/'Inference.py'),'--checkpoint',a.checkpoint,'--user-png-dir',a.user_png_dir,
         '--config',a.config,'--output',str(out),'--device',a.device,'--batch-size',str(a.batch_size)]
    for flag,value in (('--ref-chars',a.ref_chars),('--target-chars',a.target_chars)):
        if value: cmd += [flag,value]
    subprocess.run(cmd,check=True)
    if not a.png_only:
        subprocess.run([sys.executable,str(root/'convert_to_svg.py'),str(out),'--output-dir',str(out/'svg')],check=True)
        subprocess.run(['fontforge','-lang=py','-script',str(root/'generate_font.py'),str(out/'svg'),str(out/'user_font.ttf'),'--family',a.family],check=True)

if __name__=='__main__': main()
