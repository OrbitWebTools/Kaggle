import re
import json
import urllib.parse
from pathlib import Path
from typing import Dict, Any, List

import requests
from PIL import Image


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_") or "character"


def _fetch_wikipedia_visual_summary(character_name: str) -> str:
    headers = {"User-Agent": "ComicFightStudio/2.0 (Educational Research)"}
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(character_name + ' fictional character')}&format=json&srlimit=1"
        )
        r = requests.get(search_url, headers=headers, timeout=8)
        if r.ok:
            hits = r.json().get("query", {}).get("search", [])
            if hits:
                title = hits[0]["title"]
                sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
                sr = requests.get(sum_url, headers=headers, timeout=8)
                if sr.ok:
                    extract = sr.json().get("extract", "")
                    return re.sub(r"\s+", " ", extract).strip()[:180]
    except Exception:
        pass
    return ""


def build_character_bible(
    project_dir: Path,
    characters: List[Dict[str, Any]],
    uploaded_refs: Dict[str, str],
    log_cb=None,
) -> Dict[str, Dict[str, Any]]:
    """
    Priority 1: User-uploaded reference photo (used with IP-Adapter face/outfit lock).
    Priority 2: Wikipedia character lore + detailed visual prompt lock (never grabs random wrong photos).
    """
    refs_dir = project_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)

    normalized_uploads = {_sanitize_name(k): Path(v) for k, v in uploaded_refs.items() if v and Path(v).exists()}
    bible: Dict[str, Dict[str, Any]] = {}

    for char in characters:
        raw_name = char.get("name", "Fighter")
        slug = _sanitize_name(raw_name)
        target_img = refs_dir / f"{slug}_ref.png"

        entry = {
            "name": raw_name,
            "slug": slug,
            "gender": char.get("gender", "male"),
            "voice_archetype": char.get("voice_archetype", "hero_intense"),
            "visual_traits": char.get("visual_traits", raw_name),
            "source": "priority_2_lore_lock",
            "ref_image_path": "",
        }

        matched_upload = None
        for up_slug, up_path in normalized_uploads.items():
            if up_slug == slug or up_slug in slug or slug in up_slug:
                matched_upload = up_path
                break

        if matched_upload and matched_upload.exists():
            with Image.open(matched_upload) as im:
                im.convert("RGB").save(target_img, format="PNG")
            entry["source"] = "priority_1_user_upload"
            entry["ref_image_path"] = str(target_img)
            if log_cb:
                log_cb(f"[Priority 1] Locked uploaded reference image for '{raw_name}'.")
        else:
            wiki_sum = _fetch_wikipedia_visual_summary(raw_name)
            if wiki_sum:
                entry["visual_traits"] = f"{entry['visual_traits']} ({wiki_sum[:120]})"
                if log_cb:
                    log_cb(f"[Priority 2] Enriched '{raw_name}' visual profile from public lore.")
            else:
                if log_cb:
                    log_cb(f"[Priority 2] Locked comic visual traits for '{raw_name}'.")

        bible[raw_name] = entry

    (project_dir / "character_bible.json").write_text(
        json.dumps(bible, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return bible
