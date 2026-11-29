import json
import re
from typing import Dict, Any, List

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:
    torch = None

from engine.gpu_manager import flush_vram, get_available_devices


DIRECTOR_SYSTEM_PROMPT = """You are an elite Marvel What If / Anime Fight Scene Director.
Convert the user's story/fight script into a structured JSON storyboard of 2.5-second high-action shots.

STRICT RULES:
1. Break the scene into 6 to 12 dynamic shots (2.0 to 3.5 seconds each).
2. Vary camera angles aggressively like a viral fight reel:
   - "extreme_closeup" (glowing eyes, screaming dialogue, intense emotion)
   - "over_the_shoulder" (hero facing giant villain across battlefield)
   - "low_angle_charge" (power buildup, hands raised with glowing energy vortex, flying rocks)
   - "side_profile_clash" (red energy beam colliding against green magic shield)
   - "wide_battle" (full battlefield impact, shockwave)
3. DUAL LANGUAGE RULE:
   - "hindi_dialogue": Write spoken dialogue in pure Devanagari Hindi (e.g., "तुमने मेरे बच्चों को चोट पहुँचाई!") so Hindi TTS pronounces every word naturally with emotion. Keep empty "" if it is a pure action shot.
   - "hinglish_subtitle": Write the exact same dialogue in punchy uppercase Hinglish (e.g., "TUMNE MERE BACHON KO CHOT PAHUCHAI!") for on-screen subtitles.
4. MULTI-CHARACTER CASTING:
   - Identify every character in the script, their gender ("male" or "female"), and voice_archetype ("villain_heavy", "hero_intense", "female_fierce", "mentor_deep", "young_fighter").
5. MICRO-SFX TIMING:
   - Add beat-accurate sound events inside "sfx_events" using ONLY these exact types:
     ["hammer_drop", "hard_slap", "heavy_punch", "energy_blast", "shield_clash", "sword_slash", "thunder_rumble", "ground_shatter", "whoosh_fast"]
   - Each event has {"type": "...", "at": 0.0_to_1.0}.
   - If a character gets slapped, punched, or hit by a hammer, include {"type": "pain_grunt", "at": 0.65}.
6. Set "needs_lipsync": true ONLY when shot_type is "extreme_closeup" AND hindi_dialogue is non-empty.

Return ONLY valid JSON matching this exact schema:
{
  "title": "Short title",
  "characters": [
    {
      "name": "Wanda",
      "gender": "female",
      "voice_archetype": "female_fierce",
      "visual_traits": "Scarlet Witch wearing crimson crown and dark red battle armor, glowing red eyes, dark wavy hair"
    }
  ],
  "shots": [
    {
      "shot_id": "shot_01",
      "duration": 2.5,
      "shot_type": "extreme_closeup",
      "characters_in_shot": ["Wanda"],
      "speaker": "Wanda",
      "hindi_dialogue": "तुमने मेरे बच्चों को चोट पहुँचाई!",
      "hinglish_subtitle": "TUMNE MERE BACHON KO CHOT PAHUCHAI!",
      "emotion": "furious_scream",
      "needs_lipsync": true,
      "image_prompt": "Extreme close-up of Wanda Scarlet Witch, glowing bright crimson eyes, tears of rage, red chaos magic swirling around her raised trembling hands",
      "motion_prompt": "Fast dramatic camera zoom-in, glowing red energy flames rising around hands, hair blowing violently in magic shockwave",
      "sfx_events": [
        {"type": "energy_blast", "at": 0.15},
        {"type": "thunder_rumble", "at": 0.5}
      ]
    }
  ]
}"""


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", raw_text)
    if not match:
        raise ValueError("No JSON object found in LLM output")
    return json.loads(match.group(0))


def _fallback_rule_director(script_text: str) -> Dict[str, Any]:
    """Deterministic fallback storyboard builder if LLM fails or runs on CPU."""
    lines = [ln.strip() for ln in script_text.strip().splitlines() if ln.strip()]
    if not lines:
        lines = [
            "Wanda: Tumne mere bachon ko chot pahuchai!",
            "Doom: Tumhari shakti mere samne kuch nahi hai.",
            "Wanda: Aaj tumhara ant hoga!",
        ]

    char_map: Dict[str, Dict[str, Any]] = {}
    shots: List[Dict[str, Any]] = []
    angles = ["extreme_closeup", "over_the_shoulder", "low_angle_charge", "side_profile_clash", "wide_battle"]

    for idx, line in enumerate(lines[:12], start=1):
        shot_id = f"shot_{idx:02d}"
        if ":" in line:
            speaker, dialogue = line.split(":", 1)
            speaker = speaker.strip()
            dialogue = dialogue.strip()
        else:
            speaker = "Narrator"
            dialogue = line

        if speaker and speaker != "Narrator" and speaker not in char_map:
            is_fem = any(k in speaker.lower() for k in ["wanda", "witch", "queen", "girl", "lady", "natasha", "devi", "priya"])
            char_map[speaker] = {
                "name": speaker,
                "gender": "female" if is_fem else "male",
                "voice_archetype": "female_fierce" if is_fem else ("villain_heavy" if idx % 2 == 0 else "hero_intense"),
                "visual_traits": f"{speaker} in dramatic comic book battle armor with glowing energy aura",
            }

        shot_type = angles[(idx - 1) % len(angles)]
        sfx_events = [{"type": "whoosh_fast", "at": 0.1}]
        low = line.lower()
        if any(w in low for w in ["hammer", "hathoda", "thor", "slam"]):
            sfx_events.append({"type": "hammer_drop", "at": 0.55})
            sfx_events.append({"type": "ground_shatter", "at": 0.6})
        elif any(w in low for w in ["slap", "thappad", "chaanta"]):
            sfx_events.append({"type": "hard_slap", "at": 0.45})
            sfx_events.append({"type": "pain_grunt", "at": 0.55})
        elif any(w in low for w in ["punch", "mukka", "hit", "dard", "pain"]):
            sfx_events.append({"type": "heavy_punch", "at": 0.45})
            sfx_events.append({"type": "pain_grunt", "at": 0.55})
        elif any(w in low for w in ["shield", "blast", "beam", "magic", "shakti", "attack"]):
            sfx_events.append({"type": "energy_blast", "at": 0.25})
            sfx_events.append({"type": "shield_clash", "at": 0.65})
        else:
            sfx_events.append({"type": "thunder_rumble", "at": 0.4})

        active_chars = [speaker] if speaker != "Narrator" else list(char_map.keys())[:2]
        shots.append({
            "shot_id": shot_id,
            "duration": 2.5,
            "shot_type": shot_type,
            "characters_in_shot": active_chars,
            "speaker": speaker if speaker != "Narrator" else "",
            "hindi_dialogue": dialogue,
            "hinglish_subtitle": dialogue.upper(),
            "emotion": "furious_scream" if "!" in dialogue else "determined",
            "needs_lipsync": bool(shot_type == "extreme_closeup" and speaker != "Narrator" and dialogue),
            "image_prompt": f"{shot_type.replace('_', ' ')} of {', '.join(active_chars) or 'comic warrior'} in intense battle, glowing energy aura, flying debris, dramatic battlefield sky",
            "motion_prompt": "Dynamic camera zoom, intense glowing energy particles swirling, wind and debris flying across frame",
            "sfx_events": sfx_events,
        })

    if not char_map:
        char_map["Hero"] = {
            "name": "Hero",
            "gender": "male",
            "voice_archetype": "hero_intense",
            "visual_traits": "Comic book superhero with glowing aura and battle-worn suit",
        }

    return {
        "title": "Epic Comic Battle",
        "characters": list(char_map.values()),
        "shots": shots,
    }


def generate_storyboard(script_text: str, log_cb=None) -> Dict[str, Any]:
    """
    Runs Qwen2.5-7B-Instruct (4-bit) on GPU to convert raw script into
    shot-by-shot Hindi + Hinglish + Camera + SFX JSON, then flushes VRAM.
    """
    devices = get_available_devices()
    if torch is None or devices[0] == "cpu":
        if log_cb:
            log_cb("CPU mode detected — using fast rule-based Director.")
        return _fallback_rule_director(script_text)

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    try:
        if log_cb:
            log_cb(f"Loading AI Director ({model_id} 4-bit) on {devices[0]}...")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map={"": devices[0]},
        )

        messages = [
            {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Create a high-retention comic fight storyboard for this script:\n\n{script_text}"},
        ]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt_str], return_tensors="pt").to(devices[0])

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2400,
                temperature=0.45,
                top_p=0.9,
                do_sample=True,
            )

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        raw_reply = tokenizer.decode(generated_ids, skip_special_tokens=True)
        storyboard = _extract_json_block(raw_reply)

        for idx, shot in enumerate(storyboard.get("shots", []), start=1):
            shot["shot_id"] = f"shot_{idx:02d}"
            shot.setdefault("duration", 2.5)
            shot.setdefault("shot_type", "medium_action")
            shot.setdefault("characters_in_shot", [])
            shot.setdefault("speaker", "")
            shot.setdefault("hindi_dialogue", "")
            shot.setdefault("hinglish_subtitle", shot["hindi_dialogue"].upper())
            shot.setdefault("emotion", "determined")
            shot.setdefault("needs_lipsync", False)
            shot.setdefault("sfx_events", [{"type": "whoosh_fast", "at": 0.15}])

        del model, tokenizer, inputs, outputs
        flush_vram()
        if log_cb:
            log_cb(f"AI Director created {len(storyboard.get('shots', []))} shots & flushed VRAM.")
        return storyboard

    except Exception as exc:
        flush_vram()
        if log_cb:
            log_cb(f"AI Director fallback activated ({exc}) — using structured parser.")
        return _fallback_rule_director(script_text)
