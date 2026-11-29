import random
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image, ImageDraw, ImageFilter

try:
    import torch
    from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
except ImportError:
    torch = None

from config import (
    GEN_WIDTH,
    GEN_HEIGHT,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    MASTER_COMIC_STYLE_POSITIVE,
    MASTER_COMIC_STYLE_NEGATIVE,
)
from engine.gpu_manager import flush_vram, run_parallel_on_gpus


def _build_full_prompt(shot: Dict[str, Any], bible: Dict[str, Dict[str, Any]]) -> str:
    char_descs = []
    for cname in shot.get("characters_in_shot", []):
        if cname in bible:
            char_descs.append(f"{cname} ({bible[cname]['visual_traits']})")
        else:
            char_descs.append(cname)

    char_block = ", ".join(char_descs) if char_descs else "comic book warrior"
    base_scene = shot.get("image_prompt", "")
    return f"{MASTER_COMIC_STYLE_POSITIVE}, {char_block}, {base_scene}"


def _pick_primary_ref_image(shot: Dict[str, Any], bible: Dict[str, Dict[str, Any]]) -> Optional[Image.Image]:
    """Selects Priority 1 or Priority 2 reference image for the main character in this shot."""
    candidates = []
    speaker = shot.get("speaker", "")
    if speaker and speaker in bible:
        candidates.append(bible[speaker])
    for cname in shot.get("characters_in_shot", []):
        if cname in bible and bible[cname] not in candidates:
            candidates.append(bible[cname])

    candidates.sort(key=lambda c: 0 if c.get("source") == "priority_1_user_upload" else 1)
    for c in candidates:
        p = c.get("ref_image_path", "")
        if p and Path(p).exists():
            return Image.open(p).convert("RGB")
    return None


def _render_styled_placeholder(out_path: Path, shot: Dict[str, Any], ref_img: Optional[Image.Image]):
    """Fallback stylized comic card if diffusers is unavailable."""
    canvas = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (18, 12, 24))
    if ref_img is not None:
        bg = ref_img.resize((FRAME_WIDTH, FRAME_HEIGHT)).filter(ImageFilter.GaussianBlur(8))
        canvas.paste(bg, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([30, 30, FRAME_WIDTH - 30, FRAME_HEIGHT - 30], outline=(235, 45, 75), width=8)
    draw.text((60, 70), f"{shot['shot_id'].upper()} | {shot.get('shot_type', '').upper()}", fill=(255, 220, 120))
    draw.text((60, 130), shot.get("image_prompt", "")[:90], fill=(240, 240, 245))
    canvas.save(out_path, format="PNG")


def generate_keyframes_for_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bible: Dict[str, Dict[str, Any]],
    log_cb=None,
    on_shot_image_done=None,
):
    """
    Generates 4:5 (896x1120 -> 1080x1350) locked comic-book keyframes across Dual T4 GPUs.
    Uses Animagine XL 3.1 (SDXL) + IP-Adapter when character reference images are available.
    """
    if not shots:
        return

    model_id = "cagliostrolab/animagine-xl-3.1"

    def _gpu_worker(shot: Dict[str, Any], device: str):
        shot_dir = project_dir / "shots" / shot["shot_id"]
        shot_dir.mkdir(parents=True, exist_ok=True)
        out_img_path = shot_dir / "keyframe.png"

        ref_img = _pick_primary_ref_image(shot, bible)
        full_prompt = _build_full_prompt(shot, bible)

        if torch is None or device == "cpu":
            _render_styled_placeholder(out_img_path, shot, ref_img)
            return str(out_img_path)

        cache_key = f"_sdxl_pipe_{device}"
        pipe = getattr(_gpu_worker, cache_key, None)
        if pipe is None:
            if log_cb:
                log_cb(f"[{device}] Loading Comic Keyframe Engine ({model_id})...")
            pipe = StableDiffusionXLPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            pipe.to(device)
            pipe.enable_vae_slicing()

            try:
                pipe.load_ip_adapter(
                    "h94/IP-Adapter",
                    subfolder="sdxl_models",
                    weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                )
                pipe._has_ip_adapter = True
            except Exception:
                pipe._has_ip_adapter = False

            setattr(_gpu_worker, cache_key, pipe)

        seed = random.randint(10000, 99999999)
        generator = torch.Generator(device=device).manual_seed(seed)

        kwargs = {
            "prompt": full_prompt,
            "negative_prompt": MASTER_COMIC_STYLE_NEGATIVE,
            "width": GEN_WIDTH,
            "height": GEN_HEIGHT,
            "num_inference_steps": 26,
            "guidance_scale": 7.0,
            "generator": generator,
        }

        if getattr(pipe, "_has_ip_adapter", False):
            if ref_img is not None:
                pipe.set_ip_adapter_scale(0.58)
                kwargs["ip_adapter_image"] = ref_img
            else:
                pipe.set_ip_adapter_scale(0.0)
                kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), (0, 0, 0))

        with torch.no_grad():
            result = pipe(**kwargs).images[0]

        upscaled = result.resize((FRAME_WIDTH, FRAME_HEIGHT), Image.Resampling.LANCZOS)
        upscaled.save(out_img_path, format="PNG")
        return str(out_img_path)

    try:
        run_parallel_on_gpus(
            shots,
            _gpu_worker,
            on_item_done=lambda shot, path: on_shot_image_done(shot["shot_id"], path) if on_shot_image_done else None,
        )
    finally:
        for attr in list(dir(_gpu_worker)):
            if attr.startswith("_sdxl_pipe_"):
                delattr(_gpu_worker, attr)
        flush_vram()
        if log_cb:
            log_cb("Keyframe generation complete — VRAM flushed for Video Animation stage.")
