import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import soundfile as sf
from diffusers import AudioLDM2Pipeline

from engine.gpu_manager import flush_vram, get_available_devices


BGM_PROMPTS = {
    "epic_battle": "epic cinematic superhero orchestral battle music, deep hans zimmer brass horns, booming taiko war drums, heroic tension, film score",
    "dark_tension": "dark ominous superhero villain film score, deep cello strings, eerie cinematic sub bass pulse, suspenseful movie soundtrack",
    "emotional_rise": "emotional heroic orchestral strings building up to epic climax, poignant cinematic movie soundtrack",
}


def generate_cinematic_sfx_and_bgm(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bgm_choice: str = "epic_battle",
    log_cb=None,
) -> Optional[Path]:
    """
    Runs AudioLDM2 (native Diffusers pipeline, ~5GB VRAM on T4) to generate REAL,
    movie-grade foley SFX per shot (hammer drop, slap, punch, pain, energy blast, shield clash)
    plus a real orchestral BGM track — then flushes VRAM cleanly.
    """
    devices = get_available_devices()
    if devices[0] == "cpu":
        raise RuntimeError("CUDA GPU required for AudioLDM2 Cinematic SFX generation!")

    model_id = "cvssp/audioldm2"
    if log_cb:
        log_cb(f"Loading Cinematic AI Sound Engine ({model_id}) on {devices[0]}...")

    pipe = AudioLDM2Pipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(devices[0])
    bgm_path: Optional[Path] = None

    try:
        # 1. Generate per-shot micro-detailed foley SFX
        for shot in shots:
            shot_dir = project_dir / "shots" / shot["shot_id"]
            shot_dir.mkdir(parents=True, exist_ok=True)
            raw_sfx = shot_dir / "sfx_raw.wav"
            out_sfx = shot_dir / "sfx_mix.wav"

            dur = float(shot.get("duration", 2.8))
            sfx_prompt = shot.get("sfx_prompt") or "cinematic superhero battle energy whoosh and impact, movie sound effect"

            with torch.no_grad():
                audio = pipe(
                    prompt=sfx_prompt,
                    negative_prompt="low quality, music, singing, speech, talking, buzzing, harsh static noise",
                    num_inference_steps=35,
                    audio_length_in_s=max(2.5, min(5.0, dur)),
                ).audios[0]

            sf.write(str(raw_sfx), audio, 16000)

            # Master to 44.1kHz stereo, clean fade-in/out, keep SFX punchy without drowning dialogue
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_sfx),
                    "-af", (
                        f"aresample=44100,highpass=f=45,lowpass=f=13000,"
                        f"afade=t=in:st=0:d=0.06,afade=t=out:st={max(0.2, dur - 0.12):.2f}:d=0.12,"
                        f"loudnorm=I=-19:TP=-2:LRA=10"
                    ),
                    "-t", f"{dur:.2f}",
                    "-ar", "44100", "-ac", "2",
                    str(out_sfx),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raw_sfx.unlink(missing_ok=True)
            if log_cb:
                log_cb(f"Cinematic SFX generated for {shot['shot_id']}: {sfx_prompt[:65]}...")

        # 2. Generate real orchestral BGM track once per project if requested
        if bgm_choice and bgm_choice != "none" and bgm_choice in BGM_PROMPTS:
            bgm_path = project_dir / f"bgm_{bgm_choice}.wav"
            if not bgm_path.exists():
                if log_cb:
                    log_cb(f"Composing cinematic orchestral BGM ({bgm_choice})...")
                raw_bgm = project_dir / "bgm_raw.wav"
                with torch.no_grad():
                    bgm_arr = pipe(
                        prompt=BGM_PROMPTS[bgm_choice],
                        negative_prompt="low quality, talking, speech, harsh noise, distortion",
                        num_inference_steps=45,
                        audio_length_in_s=10.0,
                    ).audios[0]
                sf.write(str(raw_bgm), bgm_arr, 16000)
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", str(raw_bgm),
                        "-af", "aresample=44100,afade=t=in:st=0:d=0.4,afade=t=out:st=9.4:d=0.6,loudnorm=I=-22:TP=-2:LRA=8",
                        "-ar", "44100", "-ac", "2",
                        str(bgm_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                raw_bgm.unlink(missing_ok=True)

    finally:
        del pipe
        flush_vram()
        if log_cb:
            log_cb("Cinematic SFX & BGM generation complete — VRAM flushed.")

    return bgm_path
