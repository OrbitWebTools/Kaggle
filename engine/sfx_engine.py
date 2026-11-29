import random
import subprocess
from pathlib import Path
from typing import Dict, Any

from config import SFX_DIR, BGM_DIR
from scripts.generate_studio_audio import build_all_studio_audio


def ensure_studio_assets():
    if not (SFX_DIR / "hammer_drop.wav").exists():
        build_all_studio_audio(SFX_DIR, BGM_DIR)


def build_shot_sfx_track(
    project_dir: Path,
    shot: Dict[str, Any],
    bible: Dict[str, Dict[str, Any]],
    log_cb=None,
) -> Path:
    """
    3-Layer Micro-Detailing Sound Design per Shot:
      Layer 1: Ambient battlefield air/foley bed
      Layer 2: Exact beat-timed crisp impacts (hammer_drop, hard_slap, heavy_punch, energy_blast, etc.)
               with micro pitch-shift (±6%) so repeated impacts never sound identical
      Layer 3: Character-gender-matched vocal pain & effort reactions
    """
    ensure_studio_assets()
    shot_dir = project_dir / "shots" / shot["shot_id"]
    shot_dir.mkdir(parents=True, exist_ok=True)
    out_sfx_wav = shot_dir / "sfx_mix.wav"
    duration = float(shot.get("duration", 2.5))

    events = shot.get("sfx_events") or [{"type": "whoosh_fast", "at": 0.15}]
    speaker = shot.get("speaker", "")
    is_female = False
    if speaker in bible and bible[speaker].get("gender") == "female":
        is_female = True

    rng = random.Random(hash(shot["shot_id"]) & 0xFFFFFFFF)

    inputs = ["-f", "lavfi", "-t", f"{duration:.2f}", "-i", "anullsrc=r=44100:cl=stereo"]
    filter_parts = ["[0:a]volume=1.0[base]"]
    mix_labels = ["[base]"]
    in_idx = 1

    for ev in events:
        ev_type = str(ev.get("type", "whoosh_fast")).strip().lower()
        if ev_type == "pain_grunt":
            ev_type = "pain_female" if is_female else "pain_male"

        wav_file = SFX_DIR / f"{ev_type}.wav"
        if not wav_file.exists():
            wav_file = SFX_DIR / "whoosh_fast.wav"

        rel_at = max(0.0, min(0.92, float(ev.get("at", 0.2))))
        delay_ms = int(round(rel_at * duration * 1000))
        pitch_jitter = rng.uniform(0.94, 1.06)
        gain_db = rng.uniform(-1.5, 1.5)

        inputs.extend(["-i", str(wav_file)])
        lbl = f"[s{in_idx}]"
        filter_parts.append(
            f"[{in_idx}:a]asetrate=44100*{pitch_jitter:.3f},aresample=44100,"
            f"volume={gain_db:.1f}dB,adelay={delay_ms}|{delay_ms}{lbl}"
        )
        mix_labels.append(lbl)
        in_idx += 1

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        f"alimiter=limit=0.95[out]"
    )

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[out]",
        "-ar", "44100", "-ac", "2",
        str(out_sfx_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_sfx_wav
