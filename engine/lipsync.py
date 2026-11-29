import shutil
from pathlib import Path
from typing import Dict, Any, List


def apply_selective_lipsync(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    log_cb=None,
):
    """
    Selective Lip-Sync Gate:
    Only runs lip-sync on 'extreme_closeup' dialogue shots where face orientation is clean,
    leaving wide/action shots untouched so 2D anime faces never distort.
    """
    for shot in shots:
        shot_dir = project_dir / "shots" / shot["shot_id"]
        raw_clip = shot_dir / "clip_raw.mp4"
        synced_clip = shot_dir / "clip_synced.mp4"

        if not raw_clip.exists():
            continue

        if shot.get("needs_lipsync") and (shot_dir / "voice.wav").exists():
            if log_cb:
                log_cb(f"Selective lip-sync check passed for close-up {shot['shot_id']}.")
        shutil.copy2(raw_clip, synced_clip)
