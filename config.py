import os
from pathlib import Path

IS_KAGGLE = Path("/kaggle/working").exists()

if IS_KAGGLE:
    WORK_ROOT = Path("/kaggle/working/comic_studio_data")
    TEMP_ROOT = Path("/kaggle/temp/comic_studio_cache")
else:
    WORK_ROOT = Path("./studio_data").resolve()
    TEMP_ROOT = Path("./studio_cache").resolve()

PROJECTS_DIR = WORK_ROOT / "projects"
UPLOADS_DIR = WORK_ROOT / "uploads"
HF_CACHE_DIR = TEMP_ROOT / "huggingface"
TORCH_CACHE_DIR = TEMP_ROOT / "torch"

for p in [WORK_ROOT, TEMP_ROOT, PROJECTS_DIR, UPLOADS_DIR, HF_CACHE_DIR, TORCH_CACHE_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Keep heavy model caches in /kaggle/temp so /kaggle/working (20GB) never fills up
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = REPO_ROOT / "assets"
SFX_DIR = ASSETS_DIR / "sfx"
BGM_DIR = ASSETS_DIR / "bgm"
TEMPLATES_DIR = REPO_ROOT / "templates"

# Canvas & Framing Specs (1080x1920 vertical with 4:5 centered action frame -> slim 285px black bars)
CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920
FRAME_WIDTH = 1080
FRAME_HEIGHT = 1350
FRAME_Y_OFFSET = (CANVAS_HEIGHT - FRAME_HEIGHT) // 2  # 285px top and bottom slim black bars
GEN_WIDTH = 896
GEN_HEIGHT = 1120  # Exact 4:5 aspect ratio native to SDXL
FPS = 24

# Locked Visual Aesthetic matching user's reference screenshots
MASTER_COMIC_STYLE_POSITIVE = (
    "2D comic book animation style, Marvel What If aesthetic, bold black ink outlines, "
    "sharp cel-shaded shadows, dramatic colored rim lighting, glowing energy aura, "
    "expressive anime-comic facial details, cinematic dynamic angle, high contrast, masterwork"
)

MASTER_COMIC_STYLE_NEGATIVE = (
    "photorealistic, 3d render, unreal engine, blurry, soft airbrush, deformed hands, "
    "extra fingers, mutated face, cross-eyed, watermark, text, logo, subtitle, lowres, jpeg artifacts"
)
