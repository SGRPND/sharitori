import argparse
import json
from pathlib import Path
from dsp_core import (
    analyze_audio,
    batch_audit,
    process_audio,
    process_stem_set,
    resolve_preset_params,
    ProcessParams,
    SUPPORTED_AUDIO_EXTS,
)


def main():
    parser = argparse.ArgumentParser(description="Sharitori — AI/MP3 Audio Cleaner & Phase/Loudness Tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. analyze
    p_analyze = subparsers.add_parser("analyze", help="音源を解析して診断レポートを表示")
    p_analyze.add_argument("input", help="入力音声ファイルパス")

    # 2. clean
    p_clean = subparsers.add_parser("clean", help="音源のクリア化・位相補正・ラウドネス調整を実行")
    p_clean.add_argument("input", help="入力音声ファイルパス")
    p_clean.add_argument("-o", "--output", required=True, help="出力ファイルパス (.wav / .flac)")
    p_clean.add_argument("--preset", choices=["auto", "mild", "std", "deep"], default=None, help="マクロプリセット (auto / mild / std / deep)")
    p_clean.add_argument("--auto", action="store_true", help="解析結果から自動パラメータで処理 (--preset auto と同等)")
    p_clean.add_argument("--format", choices=["wav", "flac"], default=None, help="出力形式 (wav / flac, 省略時は出力拡張子から自動判定)")
    p_clean.add_argument("--dechirp", type=float, default=None, help="チャープ抑制強度 (0.0~1.0)")
    p_clean.add_argument("--deverb", type=float, default=None, help="残響テール抑制＝簡易ドライ化 (0.0~1.0)")
    p_clean.add_argument("--side-focus", type=float, default=None, help="Side優先度 (0.0~1.0, 0.5=均等)")
    p_clean.add_argument("--transient", type=float, default=None, help="トランジェント強調 (0.0~1.0)")
    p_clean.add_argument("--tube", type=float, default=None, help="真空管風アナログ質感・倍音付加 (0.0~1.0)")
    p_clean.add_argument("--exciter", type=float, default=None, help="高域倍音補完 (0.0~1.0)")
    p_clean.add_argument("--mono-hz", type=float, default=None, help="指定Hz以下をモノラル化")
    p_clean.add_argument("--lufs", type=float, default=None, help="ターゲットLUFS (例: -16.0, -14.0)")
    p_clean.add_argument("--ceiling", type=float, default=None, help="True Peak上限 dBTP")
    p_clean.add_argument("--delta", action="store_true", help="削り取った成分(_DELTA)も出力")

    # 3. stems
    p_stems = subparsers.add_parser("stems", help="ステム一括処理（共通パラメータ適用・バランス保持）")
    p_stems.add_argument("input_dir", help="ステムが入ったフォルダパス")
    p_stems.add_argument("-o", "--output-dir", required=True, help="出力フォルダパス")
    p_stems.add_argument("--format", choices=["wav", "flac"], default="wav", help="出力形式 (wav / flac)")
    p_stems.add_argument("--deverb", type=float, default=0.0, help="残響テール抑制＝簡易ドライ化 (0.0~1.0)")
    p_stems.add_argument("--ceiling", type=float, default=-1.5, help="True Peak上限 dBTP（安全弁）")
    p_stems.add_argument("--delta", action="store_true", help="各ステムの除去成分(_DELTA)も出力")

    # 4. batch
    p_batch = subparsers.add_parser("batch", help="フォルダ内の音源を一括補正")
    p_batch.add_argument("input_dir", help="入力フォルダパス")
    p_batch.add_argument("-o", "--output-dir", required=True, help="出力フォルダパス")
    p_batch.add_argument("--preset", choices=["auto", "mild", "std", "deep"], default="auto", help="適用プリセット (既定: auto)")
    p_batch.add_argument("--format", choices=["wav", "flac"], default="wav", help="出力形式 (wav / flac)")
    p_batch.add_argument("--lufs", type=float, default=-16.0, help="統一ターゲットLUFS")
    p_batch.add_argument("--ceiling", type=float, default=-1.5, help="True Peak上限 dBTP")
    p_batch.add_argument("--delta", action="store_true", help="各曲の除去成分(_DELTA)も出力")

    # 5. audit
    p_audit = subparsers.add_parser("audit", help="フォルダ内の全曲を一括診断し、必要に応じてHotspot 12秒クリップを書き出し")
    p_audit.add_argument("input_dir", help="入力フォルダパス")
    p_audit.add_argument("--export-hotspots", action="store_true", help="各曲の最劣化12秒区間(Hotspot)をクリップ書き出し")
    p_audit.add_argument("--hotspot-dir", default=None, help="Hotspotクリップの出力先フォルダ (省略時は <input_dir>/hotspot_clips)")
    p_audit.add_argument("--format", choices=["flac", "wav"], default="flac", help="Hotspotクリップ形式 (既定: flac)")
    p_audit.add_argument("--lufs", type=float, default=-16.0, help="Hotspotクリップの比較用正規化LUFS")
    p_audit.add_argument("--json", action="store_true", help="結果をJSON形式で出力")

    args = parser.parse_args()

    if args.command == "analyze":
        res = analyze_audio(args.input)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.command == "clean":
        preset_name = args.preset if args.preset else ("auto" if args.auto else None)
        params = resolve_preset_params(preset_name, input_path=args.input)

        overrides = {
            "dechirp_strength": args.dechirp,
            "deverb_amount": args.deverb,
            "side_focus": args.side_focus,
            "transient_boost": args.transient,
            "tube_warmth": args.tube,
            "exciter_amount": args.exciter,
            "mono_below_hz": args.mono_hz,
            "target_lufs": args.lufs,
            "true_peak_ceiling": args.ceiling,
        }
        for k, v in overrides.items():
            if v is not None:
                setattr(params, k, v)
        params.export_delta = args.delta

        res = process_audio(args.input, args.output, params=params, auto=False, output_format=args.format)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.command == "stems":
        res = process_stem_set(
            args.input_dir,
            args.output_dir,
            deverb_amount=args.deverb,
            export_delta=args.delta,
            ceiling_dbtp=args.ceiling,
            output_format=args.format,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.command == "batch":
        in_dir = Path(args.input_dir)
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = args.format

        for f in sorted(in_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                out_path = out_dir / f"{f.stem}_cleaned.{ext}"
                params = resolve_preset_params(args.preset, input_path=str(f))
                params.target_lufs = args.lufs
                params.true_peak_ceiling = args.ceiling
                params.export_delta = args.delta
                res = process_audio(str(f), str(out_path), params=params, auto=False, output_format=ext)
                over_tag = " [OVER-PROCESS!]" if res["delta_stats"]["over_process_flag"] else ""
                print(
                    f"[OK] {f.name} -> {Path(res['output_file']).name} "
                    f"(preset={args.preset}, LUFS: {res['after_metrics']['integrated_lufs']}, "
                    f"TP: {res['after_metrics']['true_peak_dbtp']} dBTP, "
                    f"rem: {res['delta_stats']['removal_ratio_db']} dB){over_tag}"
                )

    elif args.command == "audit":
        res = batch_audit(
            args.input_dir,
            export_hotspots=args.export_hotspots,
            hotspot_dir=args.hotspot_dir,
            hotspot_format=args.format,
            hotspot_lufs=args.lufs,
        )
        if args.json or res.get("status") != "success":
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"=== Sharitori Batch Audit ({res['total_files']} files) ===")
            for r in res["reports"]:
                if "error" in r:
                    print(f"[ERR] {r['file_name']}: {r['error']}")
                    continue
                m = r["metrics"]
                hs = r["hotspot"]
                clip_note = f" -> {Path(r['hotspot_clip']['clip_path']).name}" if "hotspot_clip" in r else ""
                print(
                    f"- {r['file_name']} | LUFS:{m['integrated_lufs']:6.1f} | TP:{m['true_peak_dbtp']:5.1f} | "
                    f"Chirp:{m['high_freq_chirp_score']:.2f} | Clips:{m['clipped_segments']:2d} | "
                    f"PhaseMin:{m['phase_correlation_min']:+.2f} | Rec:{r['suggested_preset'].upper():4s} | "
                    f"Hotspot:{hs['start_sec']:.1f}-{hs['end_sec']:.1f}s{clip_note}"
                )


if __name__ == "__main__":
    main()
