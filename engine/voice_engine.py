import asyncio
import subprocess
from pathlib import Path
from typing import Dict, Any, List

try:
    import torch
    import soundfile as sf
except ImportError:
    torch = None

from engine.gpu_manager import flush_vram, get_available_devices


ACTOR_PROFILES: Dict[str, Dict[str, Any]] = {
    "villain_heavy": {
        "parler_desc": "A deep, gravelly, menacing Indian male villain speaking Hindi with dark authority and intense rage, close studio microphone, crystal clear audio.",
        "edge_voice": "hi-IN-MadhurNeural",
        "pitch_factor": 0.86,
        "rate": "-4%",
        "eq": "bass=g=6:f=110,treble=g=2:f=4000",
    },
    "hero_intense": {
        "parler_desc": "A passionate, determined young Indian male hero speaking Hindi with fierce energy and courage, crisp studio dubbing quality.",
        "edge_voice": "hi-IN-MadhurNeural",
        "pitch_factor": 1.03,
        "rate": "+4%",
        "eq": "equalizer=f=2500:width_type=h:width=800:g=3",
    },
    "female_fierce": {
        "parler_desc": "An emotional, powerful Indian female warrior speaking Hindi with trembling anger and intensity, high-clarity anime dubbing voice.",
        "edge_voice": "hi-IN-SwaraNeural",
        "pitch_factor": 0.98,
        "rate": "+2%",
        "eq": "equalizer=f=3000:width_type=h:width=900:g=3",
    },
    "mentor_deep": {
        "parler_desc": "A wise, resonant older Indian male master speaking Hindi calmly with heavy gravitas, clean studio recording.",
        "edge_voice": "hi-IN-MadhurNeural",
        "pitch_factor": 0.91,
        "rate": "-7%",
        "eq": "bass=g=4:f=140",
    },
    "young_fighter": {
        "parler_desc": "An energetic, sharp teenage Indian fighter speaking Hindi urgently during combat, crisp studio audio.",
        "edge_voice": "hi-IN-SwaraNeural",
        "pitch_factor": 1.12,
        "rate": "+7%",
        "eq": "treble=g=3:f=3500",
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


def _shape_actor_voice(raw_wav: Path, final_wav: Path, profile: Dict[str, Any]):
    """Applies FFmpeg pitch/formant + dramatic dubbing compression so 5 characters never sound identical."""
    pf = float(profile.get("pitch_factor", 1.0))
    eq = profile.get("eq", "anull")
    af = (
        f"asetrate=44100*{pf:.3f},aresample=44100,atempo={1.0/pf:.3f},"
        f"{eq},acompressor=threshold=-18dB:ratio=3:attack=10:release=120,"
        f"aecho=0.8:0.7:28:0.12"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_wav), "-af", af, "-ar", "44100", "-ac", "2", str(final_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def _edge_tts_generate(text: str, out_mp3: Path, voice_name: str, rate: str):
    import edge_tts
    communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate)
    await communicate.save(str(out_mp3))


def generate_voices_for_shots(
    project_dir: Path,
    shots: List[Dict[str, Any]],
    bible: Dict[str, Dict[str, Any]],
    voice_mode: str = "indic_parler",
    log_cb=None,
) -> List[Dict[str, Any]]:
    """
    Generates Devanagari Hindi emotional dialogue per shot using 100% free engines:
      - 'indic_parler': AI4Bharat Indic Parler-TTS on GPU (with automatic Edge-TTS fallback)
      - 'edge_actor': Fast neural Edge-TTS + FFmpeg multi-character timbre shaping
    """
    devices = get_available_devices()
    parler_model = None
    parler_tokenizer = None
    desc_tokenizer = None

    if voice_mode == "indic_parler" and torch is not None and devices[0] != "cpu":
        try:
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer

            model_id = "ai4bharat/indic-parler-tts"
            if log_cb:
                log_cb(f"Loading Indic Parler-TTS ({model_id}) on {devices[0]}...")
            parler_model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(devices[0])
            parler_tokenizer = AutoTokenizer.from_pretrained(model_id)
            desc_tokenizer = AutoTokenizer.from_pretrained(parler_model.config.text_encoder._name_or_path)
        except Exception as exc:
            if log_cb:
                log_cb(f"Indic Parler-TTS unavailable ({exc}) — switching cleanly to Multi-Actor Neural Hindi.")
            parler_model = None

    try:
        for shot in shots:
            shot_dir = project_dir / "shots" / shot["shot_id"]
            shot_dir.mkdir(parents=True, exist_ok=True)
            voice_wav = shot_dir / "voice.wav"

            dialogue = (shot.get("hindi_dialogue") or "").strip()
            speaker = (shot.get("speaker") or "").strip()

            if not dialogue:
                dur = float(shot.get("duration", 2.5))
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
            emotion = shot.get("emotion", "intense")
            raw_wav = shot_dir / "voice_raw.wav"

            generated_ok = False
            if parler_model is not None:
                try:
                    desc = f"{profile['parler_desc']} Emotion: {emotion}."
                    input_ids = desc_tokenizer(desc, return_tensors="pt").input_ids.to(devices[0])
                    prompt_ids = parler_tokenizer(dialogue, return_tensors="pt").input_ids.to(devices[0])
                    with torch.no_grad():
                        gen_audio = parler_model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
                    audio_arr = gen_audio.cpu().numpy().squeeze()
                    sf.write(str(raw_wav), audio_arr, parler_model.config.sampling_rate)
                    _shape_actor_voice(raw_wav, voice_wav, profile)
                    generated_ok = True
                except Exception:
                    generated_ok = False

            if not generated_ok:
                tmp_mp3 = shot_dir / "voice_edge.mp3"
                asyncio.run(
                    _edge_tts_generate(dialogue, tmp_mp3, profile["edge_voice"], profile["rate"])
                )
                _shape_actor_voice(tmp_mp3, voice_wav, profile)
                tmp_mp3.unlink(missing_ok=True)

            raw_wav.unlink(missing_ok=True)
            v_dur = _get_audio_duration(voice_wav)
            shot["voice_duration"] = round(v_dur, 2)
            if v_dur + 0.35 > float(shot.get("duration", 2.5)):
                shot["duration"] = round(min(5.0, v_dur + 0.35), 2)

            if log_cb:
                log_cb(f"Voice ready for {shot['shot_id']} ({speaker or 'Actor'}): {v_dur:.2f}s")

    finally:
        if parler_model is not None:
            del parler_model, parler_tokenizer, desc_tokenizer
            flush_vram()

    return shots
