"""Reconstructed PNG → SVG adapter; Potrace is an external executable."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "font/DM"))
import shutil
import subprocess
import tempfile
from PIL import Image
from datasets.kor_decompose import COMPLETE_SET


def main():
    p=argparse.ArgumentParser()
    p.add_argument('png_dir'); p.add_argument('--output-dir')
    p.add_argument('--threshold',type=int,default=128)
    a=p.parse_args()
    if not 0 <= a.threshold <= 255: p.error('threshold must be between 0 and 255')
    if not shutil.which('potrace'): raise SystemExit('Install Potrace and put it on PATH.')
    source=Path(a.png_dir); output=Path(a.output_dir) if a.output_dir else source
    output.mkdir(parents=True,exist_ok=True)
    files=sorted(f for f in source.glob('*.png') if f.stem in COMPLETE_SET)
    if not files: raise ValueError(f'No Hangul PNG files in {source}')
    with tempfile.TemporaryDirectory() as tmp:
        bitmap=Path(tmp)/'glyph.pbm'
        for f in files:
            with Image.open(f) as im:
                gray=im.convert('L')
                if gray.getextrema()[0] >= a.threshold:
                    raise ValueError(f'Blank glyph at threshold {a.threshold}: {f}')
                gray.point(lambda x: 255 if x>=a.threshold else 0,mode='1').save(bitmap)
            subprocess.run(['potrace','-s','-o',str(output/f'{f.stem}.svg'),str(bitmap)],check=True)
    print(f'Converted {len(files)} glyphs to {output}')

if __name__=='__main__': main()
