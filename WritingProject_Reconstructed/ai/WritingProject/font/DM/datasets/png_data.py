"""PNG adapter for the reconstructed Korean DMFont workflow (new implementation)."""
from pathlib import Path
import json
from PIL import Image, ImageOps
from torchvision import transforms
from .kor_decompose import COMPLETE_SET


def read_chars(path):
    with open(path, encoding='utf-8-sig') as f:
        chars = json.load(f)
    if not isinstance(chars, (str, list)) or any(not isinstance(c, str) or c not in COMPLETE_SET for c in chars):
        raise ValueError(f'{path}: expected a JSON list or string of complete Hangul syllables')
    return list(dict.fromkeys(chars))


class PNGData:
    def __init__(self, root, single_font=False):
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        dirs = [root] if single_font else sorted(p for p in root.iterdir() if p.is_dir())
        self.cmap = {p.name: {f.stem: f for f in sorted(p.iterdir())
                     if f.is_file() and f.suffix.lower() == '.png' and f.stem in COMPLETE_SET}
                     for p in dirs}
        self.cmap = {k: v for k,v in self.cmap.items() if v}
        self.fonts = list(self.cmap)
        if not self.fonts:
            raise ValueError(f'No Hangul-named PNG files found: {root}')
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([.5], [.5])])

    def get_avail_chars(self, font_name):
        return list(self.cmap[font_name])

    def is_avail(self, font_name, char):
        return char in self.cmap.get(font_name, {})

    def get(self, font_name, char, default=None, transform=None):
        if default is not None and not self.is_avail(font_name, char):
            return default
        with Image.open(self.cmap[font_name][char]) as img:
            rgba = img.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, 'white')
            bg.alpha_composite(rgba)
            gray = bg.convert('L')
            gray = ImageOps.pad(gray, (128,128), method=Image.Resampling.LANCZOS, color=255)
        return (transform or self.transform)(gray)
