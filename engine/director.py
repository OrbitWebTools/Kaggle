import json
import re
from typing import Dict, Any, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.gpu_manager import flush_vram, get_available_devices


DIRECTOR_SYSTEM_PROMPT = """You are an elite Marvel What If / Anime Fight Scene Director.
Convert the user's fight script into a structured JSON storyboard of 2.5 to 3.5 second high-action shots.

CRITICAL RULES:
1. NEVER include stage directions, camera angles, or text inside parentheses (...) or brackets [...] inside "hindi_dialogue" or "hinglish_subtitle"!
   - Put ONLY the actual spoken words in "hindi_dialogue" (pure Devanagari Hindi for natural Indian TTS pronunciation) and "hinglish_subtitle" (punchy uppercase Hinglish).
   - Put all visual actions, camera directions, and lighting into "image_prompt" and "motion_prompt".
2. Vary camera angles aggressively:
   - "extreme_closeup", "over_the_shoulder", "low_angle_charge", "side_profile_clash", "wide_battle".
3. Identify EVERY character, their gender ("male" or "female"), their voice_archetype
   ("villain_heavy", "hero_intense", "female_fierce", "mentor_deep", "young_fighter"),
   and concrete iconic visual_traits (costume colors, hair, face, armor, weapon, glowing magic color).
4. For each shot, write a vivid cinematic "sfx_prompt" describing exact real-world movie foley sounds
   (e.g., "heavy iron hammer slamming onto stone ground with deep earth-shattering shockwave, cinematic movie sound effect"
   or "loud crisp slap impact followed by intense punch and male grunt of pain, action movie foley"
   or "massive red plasma energy blast colliding against glowing electric magic shield with crackling sparks").
5. Set "has_impact": true if the shot has a hammer slam, slap, punch, explosion, or shield clash (for impact camera shake).

Return ONLY valid JSON:
{
  "title": "Short title",
  "characters": [
    {
      "name": "Wanda",
      "gender": "female",
      "voice_archetype": "female_fierce",
      "visual_traits": "Scarlet Witch, crimson headpiece crown, dark wavy hair, glowing red eyes, dark crimson battle armor, swirling red chaos magic"
    }
  ],
  "shots": [
    {
      "shot_id": "shot_01",
      "duration": 2.8,
      "shot_type": "extreme_closeup",
      "characters_in_shot": ["Wanda"],
      "speaker": "Wanda",
      "hindi_dialogue": "तुमने मेरे परिवार को चोट पहुँचाने की हिम्मत कैसे की!",
      "hinglish_subtitle": "TUMNE MERE PARIVAAR KO CHOT PAHUCHANE KI HIMMAT KAISE KI!",
      "emotion": "furious_scream",
      "has_impact": true,
      "image_prompt": "Extreme close-up of Wanda Scarlet Witch, glowing fiery crimson eyes, tears of rage, dark red chaos energy flames swirling around her raised trembling hands",
      "motion_prompt": "Dramatic fast camera push-in, glowing red chaos magic swirling upward, hair blowing violently, intense sparks flying",
      "sfx_prompt": "intense crackling chaos magic energy surge with deep low thunder rumble, cinematic movie sound effect"
    }
  ]
}"""


def split_dialogue_and_directions(raw_line: str) -> Tuple[str, str]:
    """
    Strictly separates spoken dialogue from (...) or [...] visual/SFX stage directions
    so TTS NEVER speaks camera instructions out loud!
    """
    directions = re.findall(r"[\(\[]([^\)\]]+)[\)\]]", raw_line)
    spoken = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", raw_line)
    spoken = re.sub(r"\s+", " ", spoken).strip(" -–—")
    dir_text = ", ".join(d.strip() for d in directions if d.strip())
    return spoken, dir_text


def _clean_shot_fields(shot: Dict[str, Any], idx: int) -> Dict[str, Any]:
    shot["shot_id"] = f"shot_{idx:02d}"
    shot["duration"] = max(2.0, min(4.5, float(shot.get("duration", 2.8))))
    shot.setdefault("shot_type", "wide_battle")
    shot.setdefault("characters_in_shot", [])
    shot.setdefault("speaker", "")

    # Strip ANY leaked parentheses from dialogue & subtitles!
    clean_hi, extra_dir_hi = split_dialogue_and_directions(str(shot.get("hindi_dialogue", "")))
    clean_hing, extra_dir_hing = split_dialogue_and_directions(str(shot.get("hinglish_subtitle", "")))
    shot["hindi_dialogue"] = clean_hi
    shot["hinglish_subtitle"] = (clean_hing or clean_hi).upper()

    extra_vis = extra_dir_hi or extra_dir_hing
    if extra_vis and extra_vis.lower() not in str(shot.get("image_prompt", "")).lower():
        shot["image_prompt"] = f"{shot.get('image_prompt', '')}, {extra_vis}".strip(", ")

    shot.setdefault("motion_prompt", "Dynamic comic anime camera movement, glowing energy particles, dramatic hair and cape motion")
    shot.setdefault("sfx_prompt", "cinematic superhero battle atmosphere, energy hum and wind whoosh, movie sound effect")
    shot.setdefault("has_impact", False)
    return shot


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", raw_text)
    if not match:
        raise ValueError("No JSON object found in Director LLM output")
    return json.loads(match.group(0))


def _smart_structured_parser(script_text: str) -> Dict[str, Any]:
    """Clean parser that ALWAYS strips (...) stage directions into visual/SFX prompts."""
    lines = [ln.strip() for ln in script_text.strip().splitlines() if ln.strip()]
    char_map: Dict[str, Dict[str, Any]] = {}
    shots: List[Dict[str, Any]] = []
    angles = ["wide_battle", "low_angle_charge", "extreme_closeup", "side_profile_clash", "over_the_shoulder"]

    known_traits = {
        "doctor doom": ("male", "villain_heavy", "Doctor Doom wearing metallic silver iron mask, dark green hooded cloak, ornate armored gauntlets, glowing emerald green magic"),
        "doom": ("male", "villain_heavy", "Doctor Doom wearing metallic silver iron mask, dark green hooded cloak, ornate armored gauntlets, glowing emerald green magic"),
        "thor": ("male", "hero_intense", "Thor Odinson, muscular Asgardian warrior, long blonde hair, red flowing cape, silver chest armor, wielding lightning-charged Mjolnir hammer"),
        "spider-man": ("male", "young_fighter", "Spider-Man in red and blue webbed comic superhero suit, large expressive white mask lenses, dynamic acrobatic battle pose"),
        "spiderman": ("male", "young_fighter", "Spider-Man in red and blue webbed comic superhero suit, large expressive white mask lenses, dynamic acrobatic battle pose"),
        "doctor strange": ("male", "mentor_deep", "Doctor Strange, dark hair with silver temples, sharp goatee, navy mystic tunic, flowing red Cloak of Levitation, glowing orange Eldritch magic mandalas"),
        "wanda": ("female", "female_fierce", "Scarlet Witch Wanda Maximoff, crimson tiara crown, dark wavy hair, glowing fiery red eyes, dark red armored corset, intense swirling red chaos magic"),
        "scarlet witch": ("female", "female_fierce", "Scarlet Witch Wanda Maximoff, crimson tiara crown, dark wavy hair, glowing fiery red eyes, dark red armored corset, intense swirling red chaos magic"),
        "sentry": ("male", "hero_intense", "Sentry superhero, golden yellow armored suit with blue cape, glowing golden aura, shoulder-length blonde hair, fierce glowing eyes"),
    }

    for idx, line in enumerate(lines[:14], start=1):
        if ":" in line:
            speaker, rest = line.split(":", 1)
            speaker = speaker.strip()
        else:
            speaker, rest = "", line

        spoken, stage_dir = split_dialogue_and_directions(rest)
        low_dir = (stage_dir + " " + rest).lower()

        if speaker and speaker not in char_map:
            key = speaker.lower()
            if key in known_traits:
                g, arch, traits = known_traits[key]
            else:
                is_fem = any(w in key for w in ["wanda", "witch", "queen", "girl", "lady", "natasha", "devi", "priya"])
                g = "female" if is_fem else "male"
                arch = "female_fierce" if is_fem else ("villain_heavy" if idx % 2 == 1 else "hero_intense")
                traits = f"{speaker}, detailed 2D comic book warrior costume, expressive face, dramatic glowing aura"
            char_map[speaker] = {
                "name": speaker,
                "gender": g,
                "voice_archetype": arch,
                "visual_traits": traits,
            }

        shot_type = angles[(idx - 1) % len(angles)]
        if "closeup" in low_dir or "close-up" in low_dir:
            shot_type = "extreme_closeup"
        elif "over the shoulder" in low_dir:
            shot_type = "over_the_shoulder"
        elif "low angle" in low_dir:
            shot_type = "low_angle_charge"
        elif "side profile" in low_dir or "clash" in low_dir:
            shot_type = "side_profile_clash"
        elif "wide" in low_dir:
            shot_type = "wide_battle"

        # Build cinematic movie SFX prompt based on action keywords
        sfx_bits = []
        has_impact = False
        if any(w in low_dir for w in ["hammer", "hathoda", "shatter", "slam"]):
            sfx_bits.append("massive heavy metal hammer slamming onto stone ground, deep earth shattering shockwave boom")
            has_impact = True
        if any(w in low_dir for w in ["slap", "thappad"]):
            sfx_bits.append("sharp loud slap impact across face")
            has_impact = True
        if any(w in low_dir for w in ["punch", "mukka", "hit", "shockwave"]):
            sfx_bits.append("heavy cinematic superhero punch impact thud")
            has_impact = True
        if any(w in low_dir for w in ["blast", "beam", "chaos", "magic", "shield", "clash"]):
            sfx_bits.append("roaring plasma energy beam colliding with crackling electric magic forcefield shield")
            has_impact = True
        if any(w in low_dir for w in ["pain", "aaaah", "grunt", "hurt"]):
            sfx_bits.append("dramatic male groan of pain during battle")
        if any(w in low_dir for w in ["thunder", "lightning", "storm"]):
            sfx_bits.append("deep rumbling thunderclap")
        if not sfx_bits:
            sfx_bits.append("dramatic fast cinematic whoosh and tense energy hum")

        active_chars = [speaker] if speaker else list(char_map.keys())[:2]
        vis_prompt = stage_dir if stage_dir else f"{shot_type.replace('_', ' ')} of {speaker or 'superhero'} in dramatic combat, glowing energy aura, dark ruined battlefield"

        shots.append(_clean_shot_fields({
            "duration": 2.8,
            "shot_type": shot_type,
            "characters_in_shot": active_chars,
            "speaker": speaker,
            "hindi_dialogue": spoken,
            "hinglish_subtitle": spoken.upper(),
            "emotion": "furious_scream" if "!" in spoken else "intense",
            "has_impact": has_impact,
            "image_prompt": vis_prompt,
            "motion_prompt": f"Dynamic comic animation camera motion, {stage_dir or 'glowing energy surging, debris and sparks flying'}",
            "sfx_prompt": ", ".join(sfx_bits) + ", high quality cinematic movie sound effect",
        }, idx))

    return {
        "title": "Comic Fight Battle",
        "characters": list(char_map.values()),
        "shots": shots,
    }


def generate_storyboard(script_text: str, log_cb=None) -> Dict[str, Any]:
    """
    Runs Qwen2.5-3B-Instruct in native FP16 on GPU (zero bitsandbytes dependency issues!)
    to convert raw script into clean Hindi + Hinglish + Visual + Movie SFX storyboard.
    """
    devices = get_available_devices()
    if devices[0] == "cpu":
        if log_cb:
            log_cb("No GPU detected — using clean structured script parser.")
        return _smart_structured_parser(script_text)

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    try:
        if log_cb:
            log_cb(f"Loading AI Director ({model_id} FP16) on {devices[0]}...")

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map={"": devices[0]},
        )

        messages = [
            {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Convert this fight script into shots. Remember: NEVER put (...) stage directions inside dialogue or subtitles!\n\n{script_text}"},
        ]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt_str], return_tensors="pt").to(devices[0])

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2200,
                temperature=0.35,
                top_p=0.9,
                do_sample=True,
            )

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        raw_reply = tokenizer.decode(generated_ids, skip_special_tokens=True)
        storyboard = _extract_json_block(raw_reply)

        cleaned_shots = [
            _clean_shot_fields(shot, idx)
            for idx, shot in enumerate(storyboard.get("shots", []), start=1)
        ]
        if not cleaned_shots:
            raise ValueError("LLM returned empty shots list")
        storyboard["shots"] = cleaned_shots

        del model, tokenizer, inputs, outputs
        flush_vram()
        if log_cb:
            log_cb(f"AI Director locked {len(cleaned_shots)} clean shots (zero stage directions in speech) & flushed VRAM.")
        return storyboard

    except Exception as exc:
        flush_vram()
        if log_cb:
            log_cb(f"AI Director switched to clean structured parser ({exc}).")
        return _smart_structured_parser(script_text)
