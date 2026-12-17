import json
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from dsp_core import (
    analyze_audio,
    batch_audit,
    process_audio,
    process_stem_set,
    resolve_preset_params,
    ProcessParams,
)

mcp = FastMCP("Sharitori — AI Audio Cleaner & Mastering Analyzer")

PRESET_STEP_DOWN = {
    "deep": "std",
    "std": "mild",
}


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def tool_analyze_audio(file_path: str) -> str:
    """
    音声ファイル(WAV/MP3/FLAC等)を解析し、LUFSラウドネス、True Peak、ハードクリップ箇所、
    ステレオ位相相関値、高域チャープノイズスコア、Hotspot(最劣化12秒区間)、および推奨補正案をJSONで返します。
    """
    result = analyze_audio(file_path)
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
def tool_clean_audio(
    input_path: str,
    output_path: str,
    auto: bool = True,
    preset: Optional[str] = None,
    output_format: Optional[str] = None,
    declip: Optional[bool] = None,
    dechirp_strength: Optional[float] = None,
    deverb_amount: Optional[float] = None,
    side_focus: Optional[float] = None,
    transient_boost: Optional[float] = None,
    tube_warmth: Optional[float] = None,
    exciter_amount: Optional[float] = None,
    mono_below_hz: Optional[float] = None,
    target_lufs: Optional[float] = None,
    true_peak_ceiling: Optional[float] = None,
    export_delta: bool = False,
) -> str:
    """
    AI生成音源やMP3のシャリ感(チャープノイズ)除去、デクリップ、低域モノラル化、
    真空管風アナログ質感付加(tube_warmth)、LUFSラウドネス正規化、トゥルーピークリミッティングを実行して
    24bit WAV または FLAC で書き出します。

    - preset: "auto" / "mild" / "std" / "deep" から選択可能（省略時は auto=True なら "auto" を使用）。
    - output_format: "wav" または "flac"（省略時は output_path の拡張子から自動判定。他のAIへ聴感レビュー用に渡す場合は軽量な "flac" を推奨）。
    - 明示的に指定されたパラメータ（dechirp_strength, tube_warmth 等）があればプリセット値より優先して上書きします。

    【AIエージェント向け自律リトライ指針】
    戻り値 JSON の `delta_stats.over_process_flag` が `true` の場合は、ボーカルの歯擦音やシンバルの芯まで
    削りすぎている兆候です。`agent_guidance.recommended_retry` に従い、1段階マイルドなプリセット
    （deep -> std -> mild）または `dechirp_strength` を下げて自動的に再実行してください。
    """
    effective_preset = preset if preset is not None else ("auto" if auto else None)
    params = resolve_preset_params(effective_preset, input_path=input_path)

    overrides = {
        "declip": declip,
        "dechirp_strength": dechirp_strength,
        "deverb_amount": deverb_amount,
        "side_focus": side_focus,
        "transient_boost": transient_boost,
        "tube_warmth": tube_warmth,
        "exciter_amount": exciter_amount,
        "mono_below_hz": mono_below_hz,
        "target_lufs": target_lufs,
        "true_peak_ceiling": true_peak_ceiling,
    }
    for key, val in overrides.items():
        if val is not None:
            setattr(params, key, val)

    params.export_delta = export_delta

    result = process_audio(
        input_path,
        output_path,
        params=params,
        auto=False,
        output_format=output_format,
    )

    d_stats = result.get("delta_stats", {})
    if d_stats.get("over_process_flag"):
        next_preset = PRESET_STEP_DOWN.get((effective_preset or "").lower())
        retry_hint = {"dechirp_strength": round(max(0.15, params.dechirp_strength * 0.70), 2)}
        if next_preset:
            retry_hint["preset"] = next_preset
        result["agent_guidance"] = {
            "status": "OVER_PROCESS_WARNING",
            "message": "除去量が過大で音楽本体の成分と相関しています。1段階マイルドな設定での再処理を推奨します。",
            "recommended_retry": retry_hint,
        }
    else:
        result["agent_guidance"] = {
            "status": "OK",
            "message": "過処理の兆候はなく適正範囲内で処理されました。",
        }

    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
def tool_clean_stems(
    folder_path: str,
    output_dir: str,
    deverb_amount: float = 0.0,
    export_delta: bool = False,
    output_format: str = "wav",
) -> str:
    """
    フォルダ内のステム群に共通パラメータで一括クリーン処理を行い、24bit WAV または FLAC で書き出します。
    ラウドネス正規化は行わないため、ステム間の相対バランスは保持されます。
    """
    result = process_stem_set(
        folder_path,
        output_dir,
        deverb_amount=deverb_amount,
        export_delta=export_delta,
        output_format=output_format,
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
def tool_batch_audit(
    folder_path: str,
    export_hotspots: bool = False,
    hotspot_dir: Optional[str] = None,
    hotspot_format: str = "flac",
    hotspot_lufs: Optional[float] = -16.0,
) -> str:
    """
    指定フォルダ内の全音声ファイル(.wav, .mp3, .flac等)をスキャンし、
    位相問題・クリップ・高域劣化・推奨プリセットの診断サマリーを一括で返します。
    export_hotspots=True を指定すると、各曲の最劣化12秒区間(Hotspot)を軽量な24bit FLAC(既定)で切り出して保存するため、
    フル尺を渡さずに他AIの耳へ聴感レビューを依頼する用途に最適です。
    """
    result = batch_audit(
        folder_path=folder_path,
        export_hotspots=export_hotspots,
        hotspot_dir=hotspot_dir,
        hotspot_format=hotspot_format,
        hotspot_lufs=hotspot_lufs,
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
