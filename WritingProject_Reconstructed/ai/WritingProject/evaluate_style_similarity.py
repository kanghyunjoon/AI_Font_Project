"""New diagnostic: matched-character grayscale similarity, NOT the historical style score."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def pixels(p):
    with Image.open(p) as im:
        return np.asarray(ImageOps.pad(im.convert('L'),(128,128),color=255),dtype=np.float32)/255


def main():
    p=argparse.ArgumentParser(); p.add_argument('generated'); p.add_argument('reference'); a=p.parse_args()
    gen=Path(a.generated); ref=Path(a.reference)
    scores={}
    for f in sorted(gen.glob('*.png')):
        r=ref/f.name
        if not r.is_file(): continue
        x,y=pixels(f),pixels(r)
        mask=(x<.9)|(y<.9)
        if mask.any(): scores[f.stem]=float(1-np.mean(np.abs(x-y)[mask]))
    if not scores: raise ValueError('No matched nonblank PNG glyphs')
    print(json.dumps({'metric':'foreground_union_pixel_similarity','matched_count':len(scores),'mean':float(np.mean(list(scores.values()))),'per_glyph':scores},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
