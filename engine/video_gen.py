import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image

import torch
from diffusers.utils import export_to_video

from config import FRAME_WIDTH, FRAME_HEIGHT, FPS
from engine.gpu_manager import flush_vram, run_parallel_on_gpus


def _ffmpeg_dynamic_motion_clip(keyframe_path: Path, out_mp4: Path, duration: float, shot_type: str):
    total_frames = max(24, int(round(duration * FPS)))
    if shot_type == "extreme_closeup":
        zoom_expr = "min(zoom+0.0024,1.20)"
    elif shot_type == "low_angle_charge":
        zoom_expr = "max(1.18-0.0024*on,1.0)"
    else:
        zoom_expr = "min(zoom+0.0018,1.15)"

    vf = (
        f"scale={FRAME_WIDTH*2}:{FRAME_HEIGHT*2},"
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={FRAME_WIDTH}x{FRAME_HEIGHT}:fps={FPS},"
        f"format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", str(keyframe_path),
            "-vf", vf, "-t", f"{duration:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _conform_video_to_4x5(src_mp4: Path, dest_mp4: Path, duration: float):
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(src_mp4),
        ],
        text=True,
    ).strip()
    src_dur = float(out) if out else duration
    pts_factor = max(0.7, min(1.5, duration / max(0.5, src_dur)))

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src_mp4),
            "-vf", (
                f"setpts={pts_factor:.3f}*PTS,"
                f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=lanczos,"
                f"fps={FPS},format=yuv420p"
            ),
            "-t", f"{duration:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            str(dest_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def animate_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    video_mode: str = "ltx_video",
    log_cb=None,
    on_shot_video_done=None,
):
    """
    Animates crisp 4:5 comic keyframes into real AI-animated action clips:
      - 'ltx_video': Lightricks/LTX-Video in bfloat16 (prevents T5-XXL fp16 NaN black frames
                     & loads 1 shared offloaded pipeline so Kaggle 29GB CPU RAM never OOMs)
      - 'svd_xt': stabilityai/stable-video-diffusion-img2vid-xt (runs parallel across Dual T4s!)
      - 'wan_5b': Wan-AI/Wan2.2-TI2V-5B-Diffusers (single offloaded pipeline in bfloat16)
      - 'instant_motion': Fast kinetic zoom/pan (only if explicitly selected)
    """
    if not shots:
        return

    if video_mode != "instant_motion" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for AI Video Animation!")

    def _backup_old(shot_dir: Path, raw_clip_path: Path):
        if raw_clip_path.exists():
            ver = 1
            while (shot_dir / f"clip_raw_v{ver}.mp4").exists():
                ver += 1
            shutil.copy2(raw_clip_path, shot_dir / f"clip_raw_v{ver}.mp4")

    if video_mode == "instant_motion":
        for shot in shots:
            shot_dir = project_dir / "shots" / shot["shot_id"]
            raw_clip_path = shot_dir / "clip_raw.mp4"
            _backup_old(shot_dir, raw_clip_path)
            _ffmpeg_dynamic_motion_clip(
                shot_dir / "keyframe.png", raw_clip_path, float(shot.get("duration", 2.8)), shot.get("shot_type", "")
            )
            if on_shot_video_done:
                on_shot_video_done(shot["shot_id"], str(raw_clip_path))
        return

    # Heavy T5-based video pipelines (LTX-Video & Wan 5B): use 1 offloaded pipeline + bfloat16
    # so Kaggle 29GB RAM never OOMs and T5-XXL never produces fp16 NaN black frames!
    if video_mode in {"ltx_video", "wan_5b"}:
        pipe = None
        try:
            if video_mode == "ltx_video":
                from diffusers import LTXImageToVideoPipeline
                if log_cb:
                    log_cb("[cuda:0] Loading LTX-Video I2V Engine (bfloat16, CPU-offload safe)...")
                pipe = LTXImageToVideoPipeline.from_pretrained(
                    "Lightricks/LTX-Video",
                    torch_dtype=torch.bfloat16,
                )
                pipe.enable_model_cpu_offload(gpu_id=0)
                pipe.vae.enable_tiling()
            else:
                from diffusers import WanImageToVideoPipeline
                if log_cb:
                    log_cb("[cuda:0] Loading Wan 2.2 TI2V 5B (bfloat16, CPU-offload safe)...")
                pipe = WanImageToVideoPipeline.from_pretrained(
                    "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                    torch_dtype=torch.bfloat16,
                )
                pipe.enable_model_cpu_offload(gpu_id=0)

            for shot in shots:
                shot_dir = project_dir / "shots" / shot["shot_id"]
                keyframe_path = shot_dir / "keyframe.png"
                raw_clip_path = shot_dir / "clip_raw.mp4"
                duration = float(shot.get("duration", 2.8))
                _backup_old(shot_dir, raw_clip_path)

                motion_prompt = (
                    f"{shot.get('motion_prompt', 'Dynamic comic anime action motion')}, "
                    "2D comic animation, glowing energy sparks, smooth fluid movement, sharp black ink lines"
                )

                tmp_mp4 = shot_dir / "ai_raw.mp4"
                if video_mode == "ltx_video":
                    init_img = Image.open(keyframe_path).convert("RGB").resize((512, 640))
                    with torch.no_grad():
                        frames = pipe(
                            image=init_img,
                            prompt=motion_prompt,
                            negative_prompt="worst quality, blurry, jittery, distorted face, static, deformed",
                            width=512,
                            height=640,
                            num_frames=57,
                            num_inference_steps=30,
                            guidance_scale=3.5,
                        ).frames[0]
                    export_to_video(frames, str(tmp_mp4), fps=24)
                else:
                    init_img = Image.open(keyframe_path).convert("RGB").resize((576, 720))
                    with torch.no_grad():
                        frames = pipe(
                            image=init_img,
                            prompt=motion_prompt,
                            negative_prompt="blurry, static, deformed face, morphing limbs, low quality",
                            height=720,
                            width=576,
                            num_frames=41,
                            guidance_scale=5.0,
                            num_inference_steps=26,
                        ).frames[0]
                    export_to_video(frames, str(tmp_mp4), fps=16)

                _conform_video_to_4x5(tmp_mp4, raw_clip_path, duration)
                tmp_mp4.unlink(missing_ok=True)
                if on_shot_video_done:
                    on_shot_video_done(shot["shot_id"], str(raw_clip_path))
        finally:
            if pipe is not None:
                del pipe
            flush_vram()
            if log_cb:
                log_cb("AI Video Animation complete — VRAM flushed.")
        return

    # SVD-XT is lightweight (~4.5GB) -> safe to run parallel across both T4 GPUs!
    if video_mode == "svd_xt":
        import threading
        svd_lock = threading.Lock()

        def _svd_worker(shot: Dict[str, Any], device: str):
            shot_dir = project_dir / "shots" / shot["shot_id"]
            keyframe_path = shot_dir / "keyframe.png"
            raw_clip_path = shot_dir / "clip_raw.mp4"
            duration = float(shot.get("duration", 2.8))
            _backup_old(shot_dir, raw_clip_path)

            gpu_idx = int(device.split(":")[1]) if ":" in device else 0
            cache_key = f"_svd_pipe_{device}"
            pipe = getattr(_svd_worker, cache_key, None)
            if pipe is None:
                from diffusers import StableVideoDiffusionPipeline
                with svd_lock:
                    if log_cb:
                        log_cb(f"[{device}] Loading Stable Video Diffusion XT...")
                    pipe = StableVideoDiffusionPipeline.from_pretrained(
                        "stabilityai/stable-video-diffusion-img2vid-xt",
                        torch_dtype=torch.float16,
                        variant="fp16",
                    )
                    pipe.enable_model_cpu_offload(gpu_id=gpu_idx)
                    setattr(_svd_worker, cache_key, pipe)

            init_img = Image.open(keyframe_path).convert("RGB").resize((576, 720))
            with torch.no_grad():
                frames = pipe(
                    init_img,
                    decode_chunk_size=6,
                    num_frames=25,
                    motion_bucket_id=145,
                    noise_aug_strength=0.04,
                    num_inference_steps=25,
                ).frames[0]
            tmp_mp4 = shot_dir / "ai_raw.mp4"
            export_to_video(frames, str(tmp_mp4), fps=10)
            _conform_video_to_4x5(tmp_mp4, raw_clip_path, duration)
            tmp_mp4.unlink(missing_ok=True)
            return str(raw_clip_path)

        try:
            run_parallel_on_gpus(
                shots,
                _svd_worker,
                on_item_done=lambda shot, path: on_shot_video_done(shot["shot_id"], path) if on_shot_video_done else None,
            )
        finally:
            for attr in list(dir(_svd_worker)):
                if attr.startswith("_svd_pipe_"):
                    delattr(_svd_worker, attr)
            flush_vram()
            if log_cb:
                log_cb("SVD-XT Animation complete — VRAM flushed.")
        return

    raise ValueError(f"Unknown video_mode: {video_mode}")
