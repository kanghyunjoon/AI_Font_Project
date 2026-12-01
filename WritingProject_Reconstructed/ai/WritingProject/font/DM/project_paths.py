"""Report-layout paths independent of working directory."""
from pathlib import Path
DM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DM_DIR.parents[3]
DEFAULT_CONFIG = DM_DIR / 'cfgs/kor_png.yaml'
RESULT_ROOT = PROJECT_ROOT / 'Font/result'
def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
