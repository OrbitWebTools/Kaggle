import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

from config import (
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    FRAME_Y_OFFSET,
    FPS,
    BGM_DIR,
)
from scripts.generate_studio_audio import build_all_studio_audio


def _format_ass_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs}:{mins:02d}:{secs:05.2f}"


def _build_hinglish_ass_subtitles(
    ass_path: Path,
    shots: List[Dict[str, Any]],
    branding_enabled: bool = False,
    channel_name: str = "",
):
    """
    Creates stylized Hinglish subtitles positioned in the bottom safe zone of the 4:5 frame
    (just above the bottom black bar, matching the screenshot layout), plus optional corner branding.
    """
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {CANVAS_WIDTH}
PlayResY: {CANVAS_HEIGHT}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: HinglishSub,Arial Black,46,&H00FFFFFF,&H0000FFFF,&H00080808,&H80000000,-1,0,0,0,100,100,1,0,1,4,2,2,70,70,340,1
Style: Watermark,Arial,24,&H66FFFFFF,&H00FFFFFF,&H88000000,&H00000000,-1,0,0,0,100,100,1.5,0,1,2,0,7,32,32,{FRAME_Y_OFFSET + 24},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    cursor = 0.0
    for shot in shots:
        dur = float(shot.get("duration", 2.5))
        sub_text = (shot.get("hinglish_subtitle") or "").strip()
        if sub_text:
            start_s = _format_ass_time(cursor + 0.08)
            end_s = _format_ass_time(max(cursor + 0.4, cursor + dur - 0.08))
            safe_sub = sub_text.replace("\n", " ").replace("{", "").replace("}", "")
            events.append(f"Dialogue: 1,{start_s},{end_s},HinglishSub,,0,0,0,,{safe_sub}")
        cursor += dur

    if branding_enabled and channel_name.strip():
        clean_brand = channel_name.strip().replace("{", "").replace("}", "")
        events.append(
            f"Dialogue: 2,0:00:00.00,{_format_ass_time(cursor)},Watermark,,0,0,0,,{clean_brand}"
        )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_final_video(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bgm_choice: str = "epic_battle",
    custom_bgm_path: Optional[str] = None,
    branding_enabled: bool = False,
    channel_name: str = "",
    log_cb=None,
) -> Path:
    """
    Stitches all approved shot slots line-by-line:
      1. Applies impact camera shake on heavy SFX shots
      2. Concatenates video + dialogue + 3-layer SFX in exact sequence
      3. Embeds 4:5 (1080x1350) action video centered inside 1080x1920 vertical canvas (slim black bars)
      4. Burns Hinglish subtitles in bottom safe zone & optional channel watermark
      5. Mixes auto-ducking cinematic BGM under dialogue & impacts
    """
    if not (BGM_DIR / "epic_battle.wav").exists():
        build_all_studio_audio(BGM_DIR.parent / "sfx", BGM_DIR)

    render_dir = project_dir / "final_render"
    render_dir.mkdir(parents=True, exist_ok=True)

    prepared_clips: List[Path] = []
    total_duration = 0.0

    for shot in shots:
        sid = shot["shot_id"]
        sdir = project_dir / "shots" / sid
        vid_in = sdir / "clip_synced.mp4"
        if not vid_in.exists():
            vid_in = sdir / "clip_raw.mp4"
        voice_in = sdir / "voice.wav"
        sfx_in = sdir / "sfx_mix.wav"
        dur = float(shot.get("duration", 2.5))
        total_duration += dur

        shot_final = render_dir / f"{sid}_merged.mp4"

        has_impact = any(
            ev.get("type") in {"hammer_drop", "hard_slap", "heavy_punch", "ground_shatter", "shield_clash"}
            for ev in shot.get("sfx_events", [])
        )
        if has_impact:
            vf = (
                f"scale={FRAME_WIDTH + 28}:{FRAME_HEIGHT + 28},"
                f"crop={FRAME_WIDTH}:{FRAME_HEIGHT}:14+10*sin(n*1.9):14+10*cos(n*2.3),"
                f"fps={FPS},format=yuv420p"
            )
        else:
            vf = f"scale={FRAME_WIDTH}:{FRAME_HEIGHT},fps={FPS},format=yuv420p"

        cmd = [
            "ffmpeg", "-y",
            "-i", str(vid_in),
            "-i", str(voice_in),
            "-i", str(sfx_in),
            "-filter_complex",
            f"[0:v]{vf}[v];[1:a]volume=1.15[va];[2:a]volume=0.88[sa];[va][sa]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            str(shot_final),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        prepared_clips.append(shot_final)

    concat_txt = render_dir / "concat_list.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in prepared_clips) + "\n",
        encoding="utf-8",
    )

    stitched_4x5 = render_dir / "stitched_4x5.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", str(stitched_4x5),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ass_path = render_dir / "subtitles.ass"
    _build_hinglish_ass_subtitles(
        ass_path,
        shots,
        branding_enabled=branding_enabled,
        channel_name=channel_name,
    )

    bgm_file: Optional[Path] = None
    if custom_bgm_path and Path(custom_bgm_path).exists():
        bgm_file = Path(custom_bgm_path)
    elif bgm_choice and bgm_choice != "none":
        cand = BGM_DIR / f"{bgm_choice}.wav"
        if cand.exists():
            bgm_file = cand

    final_output_mp4 = project_dir / "FINAL_COMIC_SHORT.mp4"
    ass_escaped = ass_path.resolve().as_posix().replace(":", "\\:")

    video_chain = (
        f"[0:v]pad={CANVAS_WIDTH}:{CANVAS_HEIGHT}:0:{FRAME_Y_OFFSET}:black,"
        f"ass='{ass_escaped}',format=yuv420p[vout]"
    )

    if bgm_file is not None:
        audio_chain = (
            f"[1:a]aresample=44100,asplit=2[fg_main][fg_sc];"
            f"[2:a]aresample=44100,volume=0.32[bgm_raw];"
            f"[bgm_raw][fg_sc]sidechaincompress=threshold=0.04:ratio=6:attack=40:release=350[bgm_ducked];"
            f"[fg_main][bgm_ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.96[aout]"
        )
        cmd_final = [
            "ffmpeg", "-y",
            "-i", str(stitched_4x5),
            "-i", str(stitched_4x5),
            "-stream_loop", "-1", "-i", str(bgm_file),
            "-filter_complex", f"{video_chain};{audio_chain}",
            "-map", "[vout]", "-map", "[aout]",
            "-t", f"{total_duration:.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-c:a", "aac", "-b:a", "256k",
            str(final_output_mp4),
        ]
    else:
        cmd_final = [
            "ffmpeg", "-y",
            "-i", str(stitched_4x5),
            "-filter_complex", f"{video_chain};[0:a]alimiter=limit=0.96[aout]",
            "-map", "[vout]", "-map", "[aout]",
            "-t", f"{total_duration:.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-c:a", "aac", "-b:a", "256k",
            str(final_output_mp4),
        ]

    if log_cb:
        log_cb("Rendering final 1080x1920 master video with 4:5 slim black bars, Hinglish subtitles & auto-ducked audio...")
    subprocess.run(cmd_final, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if log_cb:
        log_cb(f"Final video ready: {final_output_mp4}")
    return final_output_mp4
