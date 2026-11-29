import os
import json
import time
import uuid
import signal
import shutil
import zipfile
import asyncio
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from config import PROJECTS_DIR, UPLOADS_DIR, TEMPLATES_DIR, TEMP_ROOT
from engine.gpu_manager import get_system_telemetry, flush_vram
from engine.director import generate_storyboard
from engine.reference_manager import build_character_bible
from engine.image_gen import generate_keyframes_for_shots
from engine.video_gen import animate_shots
from engine.voice_engine import generate_voices_for_shots
from engine.lipsync import apply_selective_lipsync
from engine.sfx_engine import build_shot_sfx_track
from engine.renderer import render_final_video

app = FastAPI(title="AI Comic Fight Studio")

ACTIVE_CONNECTIONS: List[WebSocket] = []
PIPELINE_LOCK = threading.Lock()
CURRENT_STATE: Dict[str, Any] = {
    "status": "idle",
    "stage": "Ready",
    "stage_index": 0,
    "total_stages": 5,
    "completed_shots": 0,
    "total_shots": 0,
    "project_id": "",
    "logs": [],
}


def _broadcast_sync(payload: Dict[str, Any]):
    for ws in list(ACTIVE_CONNECTIONS):
        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(ws.send_json(payload))
            loop.close()
        except Exception:
            pass


def log_event(msg: str, extra: Optional[Dict[str, Any]] = None):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    CURRENT_STATE["logs"].append(line)
    CURRENT_STATE["logs"] = CURRENT_STATE["logs"][-120:]
    if extra:
        CURRENT_STATE.update(extra)
    _broadcast_sync({"type": "state", "state": CURRENT_STATE, "telemetry": get_system_telemetry()})


def _project_dir(project_id: str) -> Path:
    p = PROJECTS_DIR / project_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_project_json(project_id: str, data: Dict[str, Any]):
    pdir = _project_dir(project_id)
    data["updated_at"] = time.time()
    (pdir / "project.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_project_json(project_id: str) -> Dict[str, Any]:
    pfile = _project_dir(project_id) / "project.json"
    if not pfile.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    return json.loads(pfile.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = TEMPLATES_DIR / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    ACTIVE_CONNECTIONS.append(websocket)
    await websocket.send_json({"type": "state", "state": CURRENT_STATE, "telemetry": get_system_telemetry()})
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in ACTIVE_CONNECTIONS:
            ACTIVE_CONNECTIONS.remove(websocket)


@app.get("/api/telemetry")
async def api_telemetry():
    return {"state": CURRENT_STATE, "telemetry": get_system_telemetry()}


@app.get("/api/projects")
async def api_list_projects():
    items = []
    for p in sorted(PROJECTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        pf = p / "project.json"
        if pf.exists():
            try:
                d = json.loads(pf.read_text(encoding="utf-8"))
                items.append({
                    "project_id": d.get("project_id", p.name),
                    "title": d.get("title", p.name),
                    "shot_count": len(d.get("shots", [])),
                    "has_final": (p / "FINAL_COMIC_SHORT.mp4").exists(),
                })
            except Exception:
                pass
    return {"projects": items}


@app.get("/api/projects/{project_id}")
async def api_get_project(project_id: str):
    data = _load_project_json(project_id)
    pdir = _project_dir(project_id)
    for shot in data.get("shots", []):
        sid = shot["shot_id"]
        sdir = pdir / "shots" / sid
        shot["has_keyframe"] = (sdir / "keyframe.png").exists()
        shot["has_video"] = (sdir / "clip_synced.mp4").exists() or (sdir / "clip_raw.mp4").exists()
        shot["has_voice"] = (sdir / "voice.wav").exists()
    data["has_final"] = (pdir / "FINAL_COMIC_SHORT.mp4").exists()
    return data


@app.post("/api/upload-reference")
async def api_upload_reference(character_name: str = Form(...), file: UploadFile = File(...)):
    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in character_name.strip()) or "char"
    dest = UPLOADS_DIR / f"{safe_name}_{uuid.uuid4().hex[:6]}.png"
    with open(dest, "wb") as f:
        f.write(await file.read())
    return {"character_name": character_name.strip(), "path": str(dest)}


class StartProjectRequest(BaseModel):
    title: str = "Comic Fight Short"
    script: str
    video_mode: str = "fast_wan5b"
    voice_mode: str = "indic_parler"
    bgm_choice: str = "epic_battle"
    branding_enabled: bool = False
    channel_name: str = ""
    uploaded_refs: Dict[str, str] = {}


def _run_generation_pipeline(project_id: str):
    with PIPELINE_LOCK:
        try:
            data = _load_project_json(project_id)
            pdir = _project_dir(project_id)

            log_event(
                "Stage 1/5: AI Director breaking script into 2-3s shots...",
                {"status": "running", "stage": "Stage 1/5: AI Director", "stage_index": 1, "project_id": project_id},
            )
            sb = generate_storyboard(data["script"], log_cb=log_event)
            data["characters"] = sb.get("characters", [])
            data["shots"] = sb.get("shots", [])
            if not data.get("title") or data["title"] == "Comic Fight Short":
                data["title"] = sb.get("title", "Comic Fight Short")
            _save_project_json(project_id, data)

            total_shots = len(data["shots"])
            log_event(
                f"Storyboard locked: {total_shots} shots, {len(data['characters'])} characters.",
                {"total_shots": total_shots, "completed_shots": 0},
            )

            log_event(
                "Stage 2/5: Building Character Reference Bible...",
                {"stage": "Stage 2/5: Character References", "stage_index": 2},
            )
            bible = build_character_bible(
                pdir,
                data["characters"],
                data.get("uploaded_refs", {}),
                log_cb=log_event,
            )
            data["bible"] = bible
            _save_project_json(project_id, data)

            log_event(
                "Stage 3/5: Generating Multi-Character Hindi Voices & Micro-SFX...",
                {"stage": "Stage 3/5: Hindi Voice & Micro-SFX", "stage_index": 3},
            )
            data["shots"] = generate_voices_for_shots(
                pdir, data["shots"], bible, voice_mode=data.get("voice_mode", "indic_parler"), log_cb=log_event
            )
            for shot in data["shots"]:
                build_shot_sfx_track(pdir, shot, bible, log_cb=log_event)
            _save_project_json(project_id, data)

            log_event(
                "Stage 4/5: Generating Locked Comic Style Keyframes...",
                {"stage": "Stage 4/5: Comic Keyframes", "stage_index": 4, "completed_shots": 0},
            )
            done_kf = [0]

            def _on_kf(sid, _path):
                done_kf[0] += 1
                log_event(f"Keyframe ready: {sid} ({done_kf[0]}/{total_shots})", {"completed_shots": done_kf[0]})

            generate_keyframes_for_shots(pdir, data["shots"], bible, log_cb=log_event, on_shot_image_done=_on_kf)

            log_event(
                "Stage 5/5: Animating High-Action Clips on Dual T4 GPUs...",
                {"stage": "Stage 5/5: Action Animation", "stage_index": 5, "completed_shots": 0},
            )
            done_vid = [0]

            def _on_vid(sid, _path):
                done_vid[0] += 1
                log_event(f"Action clip ready: {sid} ({done_vid[0]}/{total_shots})", {"completed_shots": done_vid[0]})

            animate_shots(
                pdir,
                data["shots"],
                video_mode=data.get("video_mode", "fast_wan5b"),
                log_cb=log_event,
                on_shot_video_done=_on_vid,
            )
            apply_selective_lipsync(pdir, data["shots"], log_cb=log_event)
            _save_project_json(project_id, data)

            log_event(
                "All shots ready for review! Check each card, regenerate any weak shot, then click Generate Final Output.",
                {"status": "review_ready", "stage": "Ready for Shot Review"},
            )

        except Exception as exc:
            flush_vram()
            log_event(f"Pipeline error: {exc}", {"status": "error", "stage": f"Error: {exc}"})


@app.post("/api/projects/start")
async def api_start_project(req: StartProjectRequest):
    if PIPELINE_LOCK.locked():
        raise HTTPException(status_code=409, detail="A GPU job is already running.")
    project_id = f"proj_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    data = req.model_dump()
    data["project_id"] = project_id
    data["shots"] = []
    data["characters"] = []
    data["bible"] = {}
    _save_project_json(project_id, data)

    CURRENT_STATE["project_id"] = project_id
    CURRENT_STATE["logs"] = []
    t = threading.Thread(target=_run_generation_pipeline, args=(project_id,), daemon=True)
    t.start()
    return {"project_id": project_id, "status": "started"}


class RegenerateRequest(BaseModel):
    shot_ids: List[str]
    regenerate_keyframe: bool = True
    updated_shots: Dict[str, Dict[str, Any]] = {}


def _run_regenerate_worker(project_id: str, req: RegenerateRequest):
    with PIPELINE_LOCK:
        try:
            data = _load_project_json(project_id)
            pdir = _project_dir(project_id)
            bible = data.get("bible", {})

            target_shots = []
            for shot in data.get("shots", []):
                sid = shot["shot_id"]
                if sid in req.updated_shots:
                    edits = req.updated_shots[sid]
                    for k in ["image_prompt", "motion_prompt", "hindi_dialogue", "hinglish_subtitle"]:
                        if k in edits:
                            shot[k] = edits[k]
                if sid in req.shot_ids:
                    target_shots.append(shot)

            _save_project_json(project_id, data)

            if not target_shots:
                log_event("No matching shots selected for regeneration.", {"status": "review_ready"})
                return

            total = len(target_shots)
            log_event(
                f"Regenerating {total} selected shot(s) in-place: {[s['shot_id'] for s in target_shots]}",
                {"status": "running", "stage": f"Regenerating {total} Shot(s)", "total_shots": total, "completed_shots": 0},
            )

            generate_voices_for_shots(
                pdir, target_shots, bible, voice_mode=data.get("voice_mode", "indic_parler"), log_cb=log_event
            )
            for s in target_shots:
                build_shot_sfx_track(pdir, s, bible, log_cb=log_event)

            if req.regenerate_keyframe:
                generate_keyframes_for_shots(pdir, target_shots, bible, log_cb=log_event)

            done = [0]

            def _on_done(sid, _path):
                done[0] += 1
                log_event(f"Regenerated {sid} ({done[0]}/{total})", {"completed_shots": done[0]})

            animate_shots(
                pdir,
                target_shots,
                video_mode=data.get("video_mode", "fast_wan5b"),
                log_cb=log_event,
                on_shot_video_done=_on_done,
            )
            apply_selective_lipsync(pdir, target_shots, log_cb=log_event)
            _save_project_json(project_id, data)

            log_event(
                "Selected shot(s) regenerated cleanly in their original timeline slots!",
                {"status": "review_ready", "stage": "Ready for Shot Review"},
            )
        except Exception as exc:
            flush_vram()
            log_event(f"Regeneration error: {exc}", {"status": "error", "stage": f"Error: {exc}"})


@app.post("/api/projects/{project_id}/regenerate")
async def api_regenerate_shots(project_id: str, req: RegenerateRequest):
    if PIPELINE_LOCK.locked():
        raise HTTPException(status_code=409, detail="A GPU job is currently running.")
    t = threading.Thread(target=_run_regenerate_worker, args=(project_id, req), daemon=True)
    t.start()
    return {"status": "regenerating", "shot_ids": req.shot_ids}


class FinalRenderRequest(BaseModel):
    bgm_choice: str = "epic_battle"
    branding_enabled: bool = False
    channel_name: str = ""


@app.post("/api/projects/{project_id}/render-final")
async def api_render_final(project_id: str, req: FinalRenderRequest):
    if PIPELINE_LOCK.locked():
        raise HTTPException(status_code=409, detail="Please wait for the active GPU task to finish.")
    with PIPELINE_LOCK:
        data = _load_project_json(project_id)
        pdir = _project_dir(project_id)
        data["bgm_choice"] = req.bgm_choice
        data["branding_enabled"] = req.branding_enabled
        data["channel_name"] = req.channel_name
        _save_project_json(project_id, data)

        log_event("Assembling final 4:5 vertical video with Hinglish subtitles & 3-layer audio...", {"status": "rendering"})
        render_final_video(
            pdir,
            data["shots"],
            bgm_choice=req.bgm_choice,
            branding_enabled=req.branding_enabled,
            channel_name=req.channel_name,
            log_cb=log_event,
        )
        log_event("Final Master Video ready for 1-click download!", {"status": "completed", "stage": "Final Video Ready"})
        return {"status": "completed", "download_url": f"/api/projects/{project_id}/download-final"}


@app.get("/api/projects/{project_id}/shot/{shot_id}/image")
async def api_shot_image(project_id: str, shot_id: str):
    img = _project_dir(project_id) / "shots" / shot_id / "keyframe.png"
    if not img.exists():
        raise HTTPException(status_code=404, detail="Keyframe not found")
    return FileResponse(str(img), media_type="image/png")


@app.get("/api/projects/{project_id}/shot/{shot_id}/video")
async def api_shot_video(project_id: str, shot_id: str):
    sdir = _project_dir(project_id) / "shots" / shot_id
    vid = sdir / "clip_synced.mp4"
    if not vid.exists():
        vid = sdir / "clip_raw.mp4"
    if not vid.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(str(vid), media_type="video/mp4")


@app.get("/api/projects/{project_id}/download-final")
async def api_download_final(project_id: str):
    mp4 = _project_dir(project_id) / "FINAL_COMIC_SHORT.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Final video not rendered yet")
    return FileResponse(str(mp4), media_type="video/mp4", filename=f"{project_id}_FINAL.mp4")


@app.get("/api/projects/{project_id}/save-checkpoint")
async def api_save_checkpoint(project_id: str):
    """Exports a portable .zip save-point of the project so zero progress is ever lost."""
    pdir = _project_dir(project_id)
    zip_path = TEMP_ROOT / f"{project_id}_checkpoint.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in pdir.rglob("*"):
            if file.is_file():
                zf.write(file, arcname=file.relative_to(pdir))
    return FileResponse(str(zip_path), media_type="application/zip", filename=f"{project_id}_checkpoint.zip")


@app.post("/api/projects/load-checkpoint")
async def api_load_checkpoint(file: UploadFile = File(...)):
    """Restores a previously saved project checkpoint .zip."""
    project_id = f"restored_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    pdir = _project_dir(project_id)
    tmp_zip = TEMP_ROOT / f"{project_id}.zip"
    with open(tmp_zip, "wb") as f:
        f.write(await file.read())
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(pdir)
    tmp_zip.unlink(missing_ok=True)

    data = _load_project_json(project_id)
    data["project_id"] = project_id
    _save_project_json(project_id, data)
    CURRENT_STATE["project_id"] = project_id
    CURRENT_STATE["status"] = "review_ready"
    log_event(f"Checkpoint restored cleanly as {project_id}!")
    return {"project_id": project_id}


@app.post("/api/shutdown")
async def api_shutdown(clear_temp_cache: bool = False):
    """Flushes VRAM, optionally clears temp model cache, and cleanly stops the server."""
    flush_vram()
    if clear_temp_cache and TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    log_event("Shutdown triggered — VRAM flushed. Remember to click Stop Session in Kaggle to save GPU quota.")

    def _delayed_exit():
        time.sleep(1.2)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"status": "shutting_down"}
