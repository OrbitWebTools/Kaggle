import asyncio
import subprocess
from pathlib import Path
from typing import Dict, Any, List


# 5 Distinct Indian Character Voice Profiles using Native Neural Pitch (NO 24kHz asetrate bug!)
ACTOR_PROFILES: Dict[str, Dict[str, Any]] = {
    "villain_heavy": {
        "edge_voice": "hi-IN-MadhurNeural",
        "edge_pitch": "-22Hz",
        "edge_rate": "-6%",
        "kokoro_voice": "hm_omega",
        "eq": "bass=g=5:f=105,treble=g=2:f=4200,acompressor=threshold=-16dB:ratio=3:attack=8:release=100",
    },
    "hero_intense": {
        "edge_voice": "hi-IN-MadhurNeural",
        "edge_pitch": "-4Hz",
        "edge_rate": "+4%",
        "kokoro_voice": "hm_psi",
        "eq": "equalizer=f=2400:width_type=h:width=800:g=2.5,acompressor=threshold=-16dB:ratio=2.8:attack=8:release=100",
    },
    "female_fierce": {
        "edge_voice": "hi-IN-SwaraNeural",
        "edge_pitch": "-6Hz",
        "edge_rate": "+3%",
        "kokoro_voice": "hf_alpha",
        "eq": "equalizer=f=2800:width_type=h:width=900:g=2.5,acompressor=threshold=-16dB:ratio=2.8:attack=8:release=100",
    },
    "mentor_deep": {
        "edge_voice": "hi-IN-MadhurNeural",
        "edge_pitch": "-14Hz",
        "edge_rate": "-8%",
        "kokoro_voice": "hm_omega",
        "eq": "bass=g=3.5:f=130,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120",
    },
    "young_fighter": {
        "edge_voice": "hi-IN-MadhurNeural",
        "edge_pitch": "+14Hz",
        "edge_rate": "+8%",
        "kokoro_voice": "hm_psi",
        "eq": "treble=g=2:f=3600,acompressor=threshold=-16dB:ratio=2.5:attack=8:release=100",
    },
}


def _get_audio_duration(wav_path: Path) -> float:
    if not wav_path.exists():
        return 0.0
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path),
        ],
        text=True,
    ).strip()
    return float(out) if out else 0.0


def _master_voice_wav(in_audio: Path, out_wav: Path, eq_filter: str):
    """
    Resamples cleanly to 44.1kHz stereo FIRST (never alters playback speed/pitch!),
    then applies subtle cinematic dubbing EQ & studio room presence.
    """
    af = f"aresample=44100,{eq_filter},loudnorm=I=-16:TP=-1.5:LRA=11"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(in_audio), "-af", af, "-ar", "44100", "-ac", "2", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def _edge_tts_generate(text: str, out_mp3: Path, voice_name: str, rate: str, pitch: str):
    import edge_tts
    communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate, pitch=pitch)
    await communicate.save(str(out_mp3))


def generate_voices_for_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bible: Dict[str, Dict[str, Any]],
    voice_mode: str = "neural_hindi",
    log_cb=None,
) -> List[Dict[str, Any]]:
    """
    Generates crystal-clear, natural multi-character Indian Hindi voices (ZERO chipmunk bug!):
      - 'neural_hindi': Edge-TTS Native Neural Pitch/Rate (5 distinct Hindi dubbing actors)
      - 'kokoro_hindi': Offline Kokoro-82M Hindi (hf_alpha / hm_omega / hm_psi) with automatic Neural fallback
    """
    kokoro_pipe = None
    if voice_mode == "kokoro_hindi":
        try:
            from kokoro import KPipeline
            import soundfile as sf  # noqa: F401
            kokoro_pipe = KPipeline(lang_code="h")
            if log_cb:
                log_cb("Loaded Offline Kokoro-82M Hindi Voice Engine.")
        except Exception as exc:
            if log_cb:
                log_cb(f"Kokoro-82M not installed ({exc}) — using Neural Hindi Multi-Actor Engine.")
            kokoro_pipe = None

    for shot in shots:
        shot_dir = project_dir / "shots" / shot["shot_id"]
        shot_dir.mkdir(parents=True, exist_ok=True)
        voice_wav = shot_dir / "voice.wav"

        dialogue = (shot.get("hindi_dialogue") or "").strip()
        speaker = (shot.get("speaker") or "").strip()

        if not dialogue:
            dur = float(shot.get("duration", 2.8))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", f"{dur:.2f}", str(voice_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            shot["voice_duration"] = 0.0
            continue

        archetype = "hero_intense"
        if speaker in bible:
            archetype = bible[speaker].get("voice_archetype", "hero_intense")
        elif speaker and any(w in speaker.lower() for w in ["wanda", "witch", "queen", "girl", "devi"]):
            archetype = "female_fierce"

        profile = ACTOR_PROFILES.get(archetype, ACTOR_PROFILES["hero_intense"])
        generated_ok = False

        if kokoro_pipe is not None:
            try:
                import numpy as np
                import soundfile as sf
                chunks = [audio for _, _, audio in kokoro_pipe(dialogue, voice=profile["kokoro_voice"], speed=1.05)]
                if chunks:
                    full_arr = np.concatenate(chunks)
                    raw_wav = shot_dir / "voice_kokoro.wav"
                    sf.write(str(raw_wav), full_arr, 24000)
                    _master_voice_wav(raw_wav, voice_wav, profile["eq"])
                    raw_wav.unlink(missing_ok=True)
                    generated_ok = True
            except Exception:
                generated_ok = False

        if not generated_ok:
            tmp_mp3 = shot_dir / "voice_edge.mp3"
            asyncio.run(
                _edge_tts_generate(
                    dialogue,
                    tmp_mp3,
                    profile["edge_voice"],
                    profile["edge_rate"],
                    profile["edge_pitch"],
                )
            )
            _master_voice_wav(tmp_mp3, voice_wav, profile["eq"])
            tmp_mp3.unlink(missing_ok=True)

        v_dur = _get_audio_duration(voice_wav)
        shot["voice_duration"] = round(v_dur, 2)
        if v_dur + 0.35 > float(shot.get("duration", 2.8)):
            shot["duration"] = round(min(4.8, v_dur + 0.35), 2)

        if log_cb:
            log_cb(f"Voice ready: {shot['shot_id']} ({speaker or 'Actor'} / {archetype}) — {v_dur:.2f}s")

    return shots
