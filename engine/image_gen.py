import random
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image

import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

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
            char_descs.append(f"{cname}, {bible[cname]['visual_traits']}")
        else:
            char_descs.append(cname)

    char_block = ", ".join(char_descs) if char_descs else "superhero comic warrior"
    base_scene = shot.get("image_prompt", "")
    # Keep prompt concise & impactful for SDXL CLIP token budget
    prompt = f"{MASTER_COMIC_STYLE_POSITIVE}, {char_block}, {base_scene}"
    return prompt[:420]


def _pick_priority1_ref_image(shot: Dict[str, Any], bible: Dict[str, Dict[str, Any]]) -> Optional[Image.Image]:
    """Only applies IP-Adapter image conditioning for Priority-1 user-uploaded reference photos."""
    candidates = []
    speaker = shot.get("speaker", "")
    if speaker and speaker in bible:
        candidates.append(bible[speaker])
    for cname in shot.get("characters_in_shot", []):
        if cname in bible and bible[cname] not in candidates:
            candidates.append(bible[cname])

    for c in candidates:
        if c.get("source") == "priority_1_user_upload":
            p = c.get("ref_image_path", "")
            if p and Path(p).exists():
                return Image.open(p).convert("RGB")
    return None


def generate_keyframes_for_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bible: Dict[str, Dict[str, Any]],
    log_cb=None,
    on_shot_image_done=None,
):
    """
    Generates crisp 4:5 (896x1120 -> 1080x1350) Marvel What If / Comic Anime keyframes
    using Animagine XL 3.1 on Dual T4 GPUs. NEVER generates blurred placeholder boxes.
    """
    if not shots:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SDXL Comic Keyframe generation! Check Kaggle Accelerator = GPU T4 x2.")

    model_id = "cagliostrolab/animagine-xl-3.1"
    needs_ip_adapter = any(
        c.get("source") == "priority_1_user_upload" and Path(c.get("ref_image_path", "")).exists()
        for c in bible.values()
    )

    def _gpu_worker(shot: Dict[str, Any], device: str):
        shot_dir = project_dir / "shots" / shot["shot_id"]
        shot_dir.mkdir(parents=True, exist_ok=True)
        out_img_path = shot_dir / "keyframe.png"

        ref_img = _pick_priority1_ref_image(shot, bible) if needs_ip_adapter else None
        full_prompt = _build_full_prompt(shot, bible)

        cache_key = f"_sdxl_pipe_{device}"
        pipe = getattr(_gpu_worker, cache_key, None)
        if pipe is None:
            if log_cb:
                log_cb(f"[{device}] Loading Animagine XL 3.1 (SDXL Comic Engine)...")
            pipe = StableDiffusionXLPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            pipe.to(device)
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()

            pipe._has_ip_adapter = False
            if needs_ip_adapter:
                try:
                    pipe.load_ip_adapter(
                        "h94/IP-Adapter",
                        subfolder="sdxl_models",
                        weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                    )
                    pipe._has_ip_adapter = True
                except Exception as ip_err:
                    if log_cb:
                        log_cb(f"[{device}] IP-Adapter optional skip ({ip_err}); continuing with SDXL prompt lock.")

            setattr(_gpu_worker, cache_key, pipe)

        seed = random.randint(10000, 99999999)
        generator = torch.Generator(device=device).manual_seed(seed)

        kwargs = {
            "prompt": full_prompt,
            "negative_prompt": MASTER_COMIC_STYLE_NEGATIVE,
            "width": GEN_WIDTH,
            "height": GEN_HEIGHT,
            "num_inference_steps": 28,
            "guidance_scale": 7.2,
            "generator": generator,
        }

        if getattr(pipe, "_has_ip_adapter", False):
            if ref_img is not None:
                pipe.set_ip_adapter_scale(0.60)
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
            log_cb("All crisp SDXL Comic Keyframes complete — VRAM flushed.")
