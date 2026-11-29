import math
import wave
import struct
import random
from pathlib import Path

SAMPLE_RATE = 44100


def _write_stereo_wav(path: Path, samples_l, samples_r):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for l_val, r_val in zip(samples_l, samples_r):
            li = max(-32767, min(32767, int(l_val * 32767)))
            ri = max(-32767, min(32767, int(r_val * 32767)))
            frames.extend(struct.pack("<hh", li, ri))
        wf.writeframes(bytes(frames))


def build_all_studio_audio(sfx_dir: Path, bgm_dir: Path):
    rng = random.Random(42)

    # 1. hammer_drop.wav
    dur = 1.4
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        sub = math.sin(2 * math.pi * (85 * math.exp(-t * 9) + 34) * t) * math.exp(-t * 4.5) * 0.85
        metal = (
            math.sin(2 * math.pi * 620 * t) * 0.35
            + math.sin(2 * math.pi * 1490 * t) * 0.25
            + math.sin(2 * math.pi * 2380 * t) * 0.15
        ) * math.exp(-t * 11)
        grit = rng.uniform(-1, 1) * math.exp(-t * 22) * 0.65
        val = math.tanh((sub + metal + grit) * 1.4) * 0.92
        sl.append(val)
        sr.append(val * 0.96)
    _write_stereo_wav(sfx_dir / "hammer_drop.wav", sl, sr)

    # 2. hard_slap.wav
    dur = 0.65
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        crack = rng.uniform(-1, 1) * math.exp(-t * 48) * 0.95
        mid = math.sin(2 * math.pi * 260 * math.exp(-t * 18) * t) * math.exp(-t * 24) * 0.6
        echo = rng.uniform(-1, 1) * math.exp(-max(0.0, t - 0.055) * 35) * 0.35 if t > 0.055 else 0.0
        val = math.tanh((crack + mid + echo) * 1.6) * 0.92
        sl.append(val)
        sr.append(val * 0.92)
    _write_stereo_wav(sfx_dir / "hard_slap.wav", sl, sr)

    # 3. heavy_punch.wav
    dur = 0.85
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        thump = math.sin(2 * math.pi * (130 * math.exp(-t * 14) + 42) * t) * math.exp(-t * 7.5) * 0.9
        snap = rng.uniform(-1, 1) * math.exp(-t * 32) * 0.55
        val = math.tanh((thump + snap) * 1.5) * 0.92
        sl.append(val)
        sr.append(val)
    _write_stereo_wav(sfx_dir / "heavy_punch.wav", sl, sr)

    # 4. energy_blast.wav
    dur = 1.8
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = min(1.0, t / 0.18) * math.exp(-max(0.0, t - 0.5) * 2.1)
        freq = 140 + 420 * (1 - math.exp(-t * 3))
        beam = math.sin(2 * math.pi * freq * t) * 0.45 + math.sin(2 * math.pi * (freq * 1.5) * t) * 0.3
        plasma = rng.uniform(-1, 1) * 0.35
        val = math.tanh((beam + plasma) * env * 1.5) * 0.88
        sl.append(val)
        sr.append(val * (0.9 + 0.1 * math.sin(t * 12)))
    _write_stereo_wav(sfx_dir / "energy_blast.wav", sl, sr)

    # 5. shield_clash.wav
    dur = 1.3
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 3.8)
        hum = math.sin(2 * math.pi * 310 * t + 3 * math.sin(2 * math.pi * 45 * t)) * 0.5
        spark = rng.uniform(-1, 1) * math.exp(-t * 14) * 0.7
        val = math.tanh((hum + spark) * env * 1.5) * 0.9
        sl.append(val)
        sr.append(val * 0.95)
    _write_stereo_wav(sfx_dir / "shield_clash.wav", sl, sr)

    # 6. sword_slash.wav
    dur = 0.8
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        whoosh = rng.uniform(-1, 1) * math.sin(min(math.pi, t * 8)) * math.exp(-t * 6) * 0.65
        ring = math.sin(2 * math.pi * 3150 * t) * math.exp(-t * 9) * 0.4
        val = math.tanh((whoosh + ring) * 1.4) * 0.88
        sl.append(val)
        sr.append(val)
    _write_stereo_wav(sfx_dir / "sword_slash.wav", sl, sr)

    # 7. thunder_rumble.wav & ground_shatter.wav
    for name, decay in [("thunder_rumble.wav", 1.7), ("ground_shatter.wav", 2.6)]:
        dur = 2.0
        n = int(SAMPLE_RATE * dur)
        sl, sr = [], []
        prev = 0.0
        for i in range(n):
            t = i / SAMPLE_RATE
            white = rng.uniform(-1, 1)
            prev = 0.92 * prev + 0.08 * white
            sub = math.sin(2 * math.pi * 48 * t) * 0.4
            val = math.tanh((prev * 4.5 + sub) * math.exp(-t * decay)) * 0.9
            sl.append(val)
            sr.append(val * 0.94)
        _write_stereo_wav(sfx_dir / name, sl, sr)

    # 8. whoosh_fast.wav
    dur = 0.55
    n = int(SAMPLE_RATE * dur)
    sl, sr = [], []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.sin(math.pi * min(1.0, t / dur)) ** 2
        val = rng.uniform(-1, 1) * env * 0.65
        sl.append(val)
        sr.append(val)
    _write_stereo_wav(sfx_dir / "whoosh_fast.wav", sl, sr)

    # 9. pain_male.wav, pain_female.wav, pain_grunt.wav
    vocal_specs = [
        ("pain_male.wav", 135.0, 0.72),
        ("pain_grunt.wav", 148.0, 0.55),
        ("pain_female.wav", 245.0, 0.72),
    ]
    for fname, base_f, dur in vocal_specs:
        n = int(SAMPLE_RATE * dur)
        sl, sr = [], []
        for i in range(n):
            t = i / SAMPLE_RATE
            env = math.sin(min(math.pi / 2, t * 24)) * math.exp(-t * 4.2)
            f0 = base_f * (1.15 - 0.35 * (t / dur))
            glottal = (
                math.sin(2 * math.pi * f0 * t) * 0.55
                + math.sin(2 * math.pi * f0 * 2 * t) * 0.35
                + math.sin(2 * math.pi * f0 * 3 * t) * 0.25
                + math.sin(2 * math.pi * 720 * t) * 0.2
            )
            breath = rng.uniform(-1, 1) * 0.14
            val = math.tanh((glottal + breath) * env * 1.4) * 0.85
            sl.append(val)
            sr.append(val)
        _write_stereo_wav(sfx_dir / fname, sl, sr)

    # 10. Seamless Cinematic BGM Loops
    bgm_specs = [
        ("epic_battle.wav", 55.0, 110.0, 3.2),
        ("dark_tension.wav", 41.2, 61.7, 1.6),
        ("emotional_rise.wav", 65.4, 98.0, 2.0),
    ]
    for fname, root_hz, fifth_hz, pulse_hz in bgm_specs:
        dur = 12.0
        n = int(SAMPLE_RATE * dur)
        sl, sr = [], []
        for i in range(n):
            t = i / SAMPLE_RATE
            pulse = 0.55 + 0.45 * math.sin(2 * math.pi * pulse_hz * t)
            drone = (
                math.sin(2 * math.pi * root_hz * t) * 0.42
                + math.sin(2 * math.pi * fifth_hz * t) * 0.28
                + math.sin(2 * math.pi * (root_hz * 2) * t) * 0.16 * pulse
            )
            perc = math.sin(2 * math.pi * 52 * t) * math.exp(-((t % (1.0 / pulse_hz)) * 12)) * 0.35
            val = math.tanh((drone + perc) * 0.9) * 0.45
            sl.append(val)
            sr.append(val * 0.98)
        _write_stereo_wav(bgm_dir / fname, sl, sr)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_all_studio_audio(root / "assets" / "sfx", root / "assets" / "bgm")
    print("Generated all studio SFX and BGM WAV assets.")
