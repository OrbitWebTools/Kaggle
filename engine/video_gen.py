import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image

try:
    import torch
    from diffusers import DiffusionPipeline
    from diffusers.utils import export_to_video
except ImportError:
    torch = None

from config import FRAME_WIDTH, FRAME_HEIGHT, FPS
from engine.gpu_manager import flush_vram, run_parallel_on_gpus


def _ffmpeg_dynamic_motion_clip(keyframe_path: Path, out_mp4: Path, duration: float, shot_type: str):
    """
    Fast fallback / instant motion synthesizer using smooth zoom-in/pan + subtle comic shake
    so every shot always produces a clean 4:5 MP4 even if heavy I2V model is skipped.
    """
    total_frames = max(24, int(round(duration * FPS)))
    if shot_type == "extreme_closeup":
        zoom_expr = "min(zoom+0.0022,1.18)"
    elif shot_type == "low_angle_charge":
        zoom_expr = "max(1.16-0.0022*on,1.0)"
    else:
        zoom_expr = "min(zoom+0.0015,1.12)"

    vf = (
        f"scale={FRAME_WIDTH*2}:{FRAME_HEIGHT*2},"
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={FRAME_WIDTH}x{FRAME_HEIGHT}:fps={FPS},"
        f"format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(keyframe_path),
        "-vf", vf, "-t", f"{duration:.2f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def animate_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    video_mode: str = "fast_wan5b",
    log_cb=None,
    on_shot_video_done=None,
):
    """
    Animates 4:5 keyframes into 2.0-3.5s high-action video clips across Dual T4 GPUs.
    Modes:
      - 'fast_wan5b' : Wan-AI/Wan2.2-TI2V-5B-Diffusers (fast, ~35-50s/clip on T4)
      - 'ultra_wan14b': Wan-AI/Wan2.1-I2V-14B-480P-Diffusers (CPU offload, max action physics)
      - 'instant_motion': Zero-wait FFmpeg kinetic zoom/shake (great for script/audio testing)
    """
    if not shots:
        return

    model_id = (
        "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
        if video_mode == "ultra_wan14b"
        else "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    )

    def _video_worker(shot: Dict[str, Any], device: str):
        shot_dir = project_dir / "shots" / shot["shot_id"]
        keyframe_path = shot_dir / "keyframe.png"
        raw_clip_path = shot_dir / "clip_raw.mp4"
        duration = float(shot.get("duration", 2.5))

        if raw_clip_path.exists():
            ver = 1
            while (shot_dir / f"clip_raw_v{ver}.mp4").exists():
                ver += 1
            shutil.copy2(raw_clip_path, shot_dir / f"clip_raw_v{ver}.mp4")

        if video_mode == "instant_motion" or torch is None or device == "cpu":
            _ffmpeg_dynamic_motion_clip(keyframe_path, raw_clip_path, duration, shot.get("shot_type", ""))
            return str(raw_clip_path)

        try:
            cache_key = f"_wan_pipe_{device}_{video_mode}"
            pipe = getattr(_video_worker, cache_key, None)
            if pipe is None:
                if log_cb:
                    log_cb(f"[{device}] Loading Video Animation Model ({model_id})...")
                pipe = DiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                )
                pipe.enable_model_cpu_offload(gpu_id=int(device.split(":")[1]))
                setattr(_video_worker, cache_key, pipe)

            init_image = Image.open(keyframe_path).convert("RGB").resize((576, 720))
            num_frames = max(33, int(round(duration * 16)))
            num_frames = ((num_frames - 1) // 4) * 4 + 1

            motion_prompt = (
                f"{shot.get('motion_prompt', 'Dynamic anime action motion')}, "
                "2D comic animation, high energy impact, smooth motion, sharp linework"
            )

            with torch.no_grad():
                output = pipe(
                    image=init_image,
                    prompt=motion_prompt,
                    negative_prompt="blurry, static, distorted face, morphing limbs, low quality",
                    height=720,
                    width=576,
                    num_frames=num_frames,
                    guidance_scale=5.0,
                    num_inference_steps=24 if video_mode == "fast_wan5b" else 30,
                )

            temp_gen = shot_dir / "wan_raw.mp4"
            export_to_video(output.frames[0], str(temp_gen), fps=16)

            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(temp_gen),
                    "-vf", f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=lanczos,fps={FPS},format=yuv420p",
                    "-t", f"{duration:.2f}",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    str(raw_clip_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            temp_gen.unlink(missing_ok=True)
            return str(raw_clip_path)

        except Exception as exc:
            if log_cb:
                log_cb(f"[{device}] Video model fallback on {shot['shot_id']} ({exc}) -> kinetic motion.")
            _ffmpeg_dynamic_motion_clip(keyframe_path, raw_clip_path, duration, shot.get("shot_type", ""))
            return str(raw_clip_path)

    try:
        run_parallel_on_gpus(
            shots,
            _video_worker,
            on_item_done=lambda shot, path: on_shot_video_done(shot["shot_id"], path) if on_shot_video_done else None,
        )
    finally:
        for attr in list(dir(_video_worker)):
            if attr.startswith("_wan_pipe_"):
                delattr(_video_worker, attr)
        flush_vram()
        if log_cb:
            log_cb("Video animation stage finished — VRAM cleared.")
