import asyncio
import shutil
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dsp_core import analyze_audio, process_audio, process_preview, ProcessParams

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WORKSPACE_DIR = BASE_DIR / ".web_workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

SESSION_TTL_SEC = 24 * 60 * 60  # 24時間経過した一時セッションを自動削除
SUPPORTED_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}


def cleanup_old_workspaces(max_age_sec: int = SESSION_TTL_SEC) -> None:
    """一定時間経過したワークスペース内のセッションフォルダを自動削除"""
    if not WORKSPACE_DIR.exists():
        return
    now = time.time()
    for entry in WORKSPACE_DIR.iterdir():
        if not entry.is_dir():
            continue
        try:
            if now - entry.stat().st_mtime > max_age_sec:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def make_error_detail(code: str, message: str, detail: str = "", hint: str = "") -> dict:
    return {
        "code": code,
        "message": message,
        "detail": detail,
        "hint": hint,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_old_workspaces()
    yield


app = FastAPI(title="Sharitori — AI Audio Cleaner & Mastering Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb_last = traceback.format_exc().strip().splitlines()[-1] if traceback.format_exc() else str(exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": make_error_detail(
                code="INTERNAL_SERVER_ERROR",
                message="サーバー内部で予期しないエラーが発生しました",
                detail=f"{type(exc).__name__}: {exc} ({tb_last})",
                hint="ターミナルのサーバーログを確認し、必要に応じて web_app.py を再起動してください。",
            )
        },
    )


class ProcessRequest(BaseModel):
    file_id: str
    slot: str = "A"
    declip: bool = True
    dechirp_strength: float = 0.50
    deverb_amount: float = 0.0
    side_focus: float = 0.60
    transient_boost: float = 0.30
    tube_warmth: float = 0.20
    exciter_amount: float = 0.20
    mono_below_hz: float = 140.0
    target_lufs: Optional[float] = -16.0
    true_peak_ceiling: float = -1.5


class PreviewRequest(ProcessRequest):
    start_sec: float = 0.0
    duration_sec: float = 12.0


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(
            status_code=500,
            detail=make_error_detail(
                code="UI_NOT_FOUND",
                message="フロントエンドファイル (static/index.html) が見つかりません",
                detail=str(html_path),
                hint="static フォルダ内に index.html が配置されているか確認してください。",
            ),
        )
    return html_path.read_text(encoding="utf-8")


@app.post("/api/analyze")
async def api_analyze(request: Request, file: UploadFile = File(...)):
    cleanup_old_workspaces()

    orig_name = file.filename or "audio.wav"
    ext = Path(orig_name).suffix.lower() or ".wav"
    orig_stem = Path(orig_name).stem

    if ext not in SUPPORTED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="UNSUPPORTED_FORMAT",
                message=f"未対応のファイル形式です ({ext})",
                detail=f"ファイル名: {orig_name} / 対応形式: {', '.join(sorted(SUPPORTED_EXTS))}",
                hint="WAV / MP3 / FLAC / OGG / AIFF のいずれかの音声ファイルを選択してください。",
            ),
        )

    file_id = uuid.uuid4().hex[:12]
    session_dir = WORKSPACE_DIR / file_id
    session_dir.mkdir(parents=True, exist_ok=True)
    input_path = session_dir / f"original{ext}"

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=make_error_detail(
                code="UPLOAD_WRITE_ERROR",
                message="アップロードされた音声ファイルの保存に失敗しました",
                detail=f"{type(e).__name__}: {e}",
                hint="ディスクの空き容量や .web_workspace フォルダの書き込み権限を確認してください。",
            ),
        )

    if not input_path.exists() or input_path.stat().st_size == 0:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="EMPTY_FILE",
                message="音声ファイルが空（0バイト）です",
                detail=f"ファイル名: {orig_name}",
                hint="正常に書き出された音声ファイルを選択してください。",
            ),
        )

    (session_dir / "meta.txt").write_text(f"{orig_stem}\n{ext}", encoding="utf-8")

    if await request.is_disconnected():
        shutil.rmtree(session_dir, ignore_errors=True)
        return JSONResponse(status_code=499, content={"status": "cancelled"})

    try:
        analysis = await asyncio.to_thread(analyze_audio, str(input_path))
    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        hint = "音声ファイルが破損しているか、デコードに対応していないコーデックの可能性があります。"
        if ext == ".mp3":
            hint = "MP3の読み込みに失敗しました。libsndfile のMP3対応版、またはシステムに ffmpeg が導入されているか確認してください。"
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="AUDIO_ANALYZE_ERROR",
                message="音声ファイルの解析に失敗しました",
                detail=f"{type(e).__name__}: {e}",
                hint=hint,
            ),
        )

    if await request.is_disconnected():
        shutil.rmtree(session_dir, ignore_errors=True)
        return JSONResponse(status_code=499, content={"status": "cancelled"})

    return {
        "file_id": file_id,
        "original_filename": orig_name,
        "original_url": f"/api/audio/{file_id}/original{ext}",
        "analysis": analysis,
    }


@app.post("/api/process")
async def api_process(request: Request, req: ProcessRequest):
    if not req.file_id.isalnum():
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="INVALID_FILE_ID",
                message="不正なセッションIDが指定されました",
                detail=f"file_id={req.file_id!r}",
                hint="音声ファイルを再度読み込んでから処理を実行してください。",
            ),
        )

    slot = req.slot.upper()
    if slot not in ("A", "B"):
        slot = "A"

    session_dir = WORKSPACE_DIR / req.file_id
    if not session_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=make_error_detail(
                code="SESSION_NOT_FOUND",
                message="作業セッションが見つかりません（期限切れまたは削除済み）",
                detail=f"session_id={req.file_id}",
                hint="24時間経過したセッションは自動削除されます。LOAD FILE から再度音源を読み込んでください。",
            ),
        )

    meta_lines = (session_dir / "meta.txt").read_text(encoding="utf-8").splitlines()
    orig_stem, ext = meta_lines[0], meta_lines[1]
    input_path = session_dir / f"original{ext}"
    output_filename = f"processed_{slot}.wav"
    delta_filename = f"processed_{slot}_DELTA.wav"
    output_path = session_dir / output_filename

    params = ProcessParams(
        declip=req.declip,
        dechirp_strength=req.dechirp_strength,
        deverb_amount=req.deverb_amount,
        side_focus=req.side_focus,
        transient_boost=req.transient_boost,
        tube_warmth=req.tube_warmth,
        exciter_amount=req.exciter_amount,
        mono_below_hz=req.mono_below_hz,
        target_lufs=req.target_lufs,
        true_peak_ceiling=req.true_peak_ceiling,
        export_delta=True,
    )

    try:
        result = await asyncio.to_thread(
            process_audio, str(input_path), str(output_path), params=params, auto=False
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=make_error_detail(
                code="DSP_PROCESS_ERROR",
                message="64-bit DSP 音声処理中にエラーが発生しました",
                detail=f"{type(e).__name__}: {e}",
                hint="ターゲットLUFSやモノラル化周波数などのパラメータを見直すか、別の音源で試してください。",
            ),
        )

    if await request.is_disconnected():
        return JSONResponse(status_code=499, content={"status": "cancelled"})

    ver = uuid.uuid4().hex[:6]
    return {
        "file_id": req.file_id,
        "slot": slot,
        "original_url": f"/api/audio/{req.file_id}/original{ext}",
        "processed_url": f"/api/audio/{req.file_id}/{output_filename}?v={ver}",
        "delta_url": f"/api/audio/{req.file_id}/{delta_filename}?v={ver}",
        "download_filename": f"{orig_stem}_cleaned_{slot}.wav",
        "result": result,
    }


@app.post("/api/preview")
async def api_preview(request: Request, req: PreviewRequest):
    if not req.file_id.isalnum():
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="INVALID_FILE_ID",
                message="不正なセッションIDが指定されました",
                detail=f"file_id={req.file_id!r}",
            ),
        )
    session_dir = WORKSPACE_DIR / req.file_id
    if not session_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=make_error_detail(
                code="SESSION_NOT_FOUND",
                message="作業セッションが見つかりません",
                detail=f"session_id={req.file_id}",
            ),
        )

    meta_lines = (session_dir / "meta.txt").read_text(encoding="utf-8").splitlines()
    ext = meta_lines[1]
    input_path = session_dir / f"original{ext}"
    output_path = session_dir / "preview.wav"
    orig_seg_path = session_dir / "preview_orig.wav"

    params = ProcessParams(
        declip=req.declip,
        dechirp_strength=req.dechirp_strength,
        deverb_amount=req.deverb_amount,
        side_focus=req.side_focus,
        transient_boost=req.transient_boost,
        tube_warmth=req.tube_warmth,
        exciter_amount=req.exciter_amount,
        mono_below_hz=req.mono_below_hz,
        target_lufs=req.target_lufs,
        true_peak_ceiling=req.true_peak_ceiling,
        export_delta=False,
    )

    try:
        result = await asyncio.to_thread(
            process_preview,
            str(input_path),
            str(output_path),
            params=params,
            start_sec=req.start_sec,
            duration_sec=req.duration_sec,
            orig_seg_path=str(orig_seg_path),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=make_error_detail(
                code="PREVIEW_PROCESS_ERROR",
                message="区間プレビューの生成に失敗しました",
                detail=f"{type(e).__name__}: {e}",
            ),
        )

    ver = uuid.uuid4().hex[:6]
    return {
        "file_id": req.file_id,
        "preview_url": f"/api/audio/{req.file_id}/preview.wav?v={ver}",
        "preview_orig_url": f"/api/audio/{req.file_id}/preview_orig.wav?v={ver}",
        "result": result,
    }


@app.delete("/api/session/{file_id}")
async def api_delete_session(file_id: str):
    """キャンセル時などに一時セッションフォルダを即座に破棄する"""
    if not file_id.isalnum():
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="INVALID_FILE_ID",
                message="不正なセッションIDです",
                detail=f"file_id={file_id!r}",
            ),
        )
    session_dir = WORKSPACE_DIR / file_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    return {"status": "deleted", "file_id": file_id}


@app.get("/api/audio/{file_id}/{filename}")
async def get_audio_file(file_id: str, filename: str):
    if filename in (".", "..") or "/" in filename or "\\" in filename:
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="INVALID_FILENAME",
                message="不正なファイル名が指定されました",
                detail=f"filename={filename!r}",
            ),
        )
    if not file_id.isalnum():
        raise HTTPException(
            status_code=400,
            detail=make_error_detail(
                code="INVALID_FILE_ID",
                message="不正なセッションIDです",
                detail=f"file_id={file_id!r}",
            ),
        )
    file_path = WORKSPACE_DIR / file_id / filename
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=make_error_detail(
                code="AUDIO_FILE_NOT_FOUND",
                message="要求された音声ファイルが見つかりません",
                detail=f"{file_id}/{filename}",
                hint="RENDER DSP を再実行して音声ファイルを再生成してください。",
            ),
        )
    return FileResponse(str(file_path))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
