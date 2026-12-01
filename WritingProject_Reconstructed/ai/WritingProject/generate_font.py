"""New FontForge conversion implementation. Run via fontforge -lang=py -script."""
import argparse
from pathlib import Path
import fontforge
import psMat


def main():
    p=argparse.ArgumentParser()
    p.add_argument('svg_dir'); p.add_argument('output'); p.add_argument('--family',default='RebuiltHandwriting')
    a=p.parse_args()
    files=sorted(f for f in Path(a.svg_dir).glob('*.svg') if len(f.stem)==1 and 0xac00<=ord(f.stem)<=0xd7a3)
    if not files: raise ValueError('No valid Hangul SVG glyphs')
    output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True)
    font=fontforge.font()
    try:
        font.encoding='UnicodeFull'; font.em=1000; font.ascent=850; font.descent=150
        font.familyname=a.family; font.fullname=a.family; font.fontname=''.join(c for c in a.family if c.isascii() and c.isalnum()) or 'RebuiltHandwriting'
        space=font.createChar(32); space.width=500
        for f in files:
            g=font.createChar(ord(f.stem)); g.importOutlines(str(f.resolve()))
            if not g.isWorthOutputting(): raise ValueError(f'Empty glyph: {f}')
            xmin,ymin,xmax,ymax=g.boundingBox()
            w,h=xmax-xmin,ymax-ymin
            if w<=0 or h<=0: raise ValueError(f'Invalid glyph bounds: {f}')
            # New metric policy: fit each glyph to a 900x800 box, center on a 1000-unit advance.
            scale=min(900/w,800/h)
            g.transform(psMat.translate(-xmin,-ymin)); g.transform(psMat.scale(scale))
            g.transform(psMat.translate((1000-w*scale)/2, (800-h*scale)/2))
            g.width=1000; g.correctDirection(); g.round()
        font.generate(str(output.resolve()))
    finally:
        font.close()
    print(f'Generated font with {len(files)} Hangul glyphs: {output}')

if __name__=='__main__': main()
