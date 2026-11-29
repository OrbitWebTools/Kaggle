import re
import json
import urllib.parse
from pathlib import Path
from typing import Dict, Any, List

import requests
from PIL import Image


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_") or "character"


def _search_web_character_info(character_name: str) -> Dict[str, Any]:
    """
    Priority 2: Fetches public visual summary & reference image URLs from Wikipedia / DuckDuckGo
    when user has not uploaded a custom reference photo.
    """
    info = {
        "summary": "",
        "image_urls": [],
    }
    headers = {"User-Agent": "ComicFightStudio/1.0 (Educational Research)"}

    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(character_name + ' character')}&format=json&srlimit=1"
        )
        r = requests.get(search_url, headers=headers, timeout=8)
        if r.ok:
            hits = r.json().get("query", {}).get("search", [])
            if hits:
                title = hits[0]["title"]
                sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
                sr = requests.get(sum_url, headers=headers, timeout=8)
                if sr.ok:
                    sdata = sr.json()
                    info["summary"] = sdata.get("extract", "")[:320]
                    thumb = sdata.get("originalimage", {}).get("source") or sdata.get("thumbnail", {}).get("source")
                    if thumb:
                        info["image_urls"].append(thumb)
    except Exception:
        pass

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.images(f"{character_name} comic anime character art", max_results=4))
            for item in results:
                img_u = item.get("image")
                if img_u and img_u not in info["image_urls"]:
                    info["image_urls"].append(img_u)
    except Exception:
        pass

    return info


def _download_and_validate_image(url: str, dest_path: Path) -> bool:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=10, stream=True)
        if not resp.ok:
            return False
        tmp_path = dest_path.with_suffix(".tmp")
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        with Image.open(tmp_path) as img:
            rgb = img.convert("RGB")
            if rgb.width < 128 or rgb.height < 128:
                tmp_path.unlink(missing_ok=True)
                return False
            rgb.save(dest_path, format="PNG")
        tmp_path.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def build_character_bible(
    project_dir: Path,
    characters: List[Dict[str, Any]],
    uploaded_refs: Dict[str, str],
    log_cb=None,
) -> Dict[str, Dict[str, Any]]:
    """
    Builds the master character consistency bible:
    - Priority 1: User-uploaded reference image for that character.
    - Priority 2: Automatic internet search for visual traits & reference image.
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
            "source": "prompt_only",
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
                log_cb(f"[Ref Priority 1] Locked user reference image for '{raw_name}'.")
        else:
            if log_cb:
                log_cb(f"[Ref Priority 2] Searching public visual info & art for '{raw_name}'...")
            web_info = _search_web_character_info(raw_name)
            if web_info["summary"]:
                clean_sum = re.sub(r"\s+", " ", web_info["summary"]).strip()
                entry["visual_traits"] = f"{entry['visual_traits']}. Public lore: {clean_sum[:180]}"

            downloaded = False
            for url in web_info["image_urls"]:
                if _download_and_validate_image(url, target_img):
                    downloaded = True
                    break

            if downloaded and target_img.exists():
                entry["source"] = "priority_2_web_search"
                entry["ref_image_path"] = str(target_img)
                if log_cb:
                    log_cb(f"[Ref Priority 2] Fetched web reference image for '{raw_name}'.")
            else:
                if log_cb:
                    log_cb(f"[Ref Text Lock] Using detailed visual prompt lock for '{raw_name}'.")

        bible[raw_name] = entry

    bible_path = project_dir / "character_bible.json"
    bible_path.write_text(json.dumps(bible, indent=2, ensure_ascii=False), encoding="utf-8")
    return bible
