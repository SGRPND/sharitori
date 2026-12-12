# Sharitori

**Sharitori** は、AI生成音楽のためのローカル修復ツールです。完成した2mixを解析し、
AI/MP3音源特有の高域の「シャリ感」（チャープアーティファクト）を検出・修復して、
ラウドネスを仕上げるところまでを、すべて自分のマシンの中で行います。
音声が外部に送信されることはありません。

> **ベータ 0.83** — 開発中のため、1.0までに仕様やDSPの挙動が変わる可能性があります。
> 耳でのフィードバックを歓迎します。
>
> English version: [README.md](README.md)

![Sharitori Web UI](docs/ui.png)

## できること

- **解析** — 統合LUFS（ITU-R BS.1770準拠）、True Peak（4倍オーバーサンプリング）、
  CHIRPスコア（シャリ感の指標）、位相・ステレオ指標を測定し、最も荒れている
  12秒区間（Hotspot）を検出。推奨パラメータとプリセットも提示します
- **修復チェーン** — デクリップ → Mid/Side De-Chirp（STFT）→ デリバーブ（任意）→
  低域モノラル化 → トランジェント整形 → Tube Warmth（実験的）→ ハーモニック
  エキサイター → ラウドネス正規化 → ルックアヘッド True Peak リミッター
- **プリセット** — `auto`（解析連動）/ `mild` / `std` / `deep`
- **Delta出力** — 除去した成分だけを別ファイルに出力し、何が削れたか耳で確認できます
- **バッチ＆監査** — フォルダ一括処理、フォルダ監査＋Hotspotクリップの書き出し
- **ステムモード** — 共通パラメータでステム群を処理し、バランスを保持
- **出力形式** — 24-bit WAV / FLAC
- **3つの入口** — CLI、計器付きWeb UI（VUメーター、ゴニオメーター、位相相関）、
  そしてAIエージェントから使えるMCPサーバー（構造化JSON＋過剰処理時の
  リトライガイダンス付き）

## インストール

Python 3.10+ が必要です。

```bash
git clone https://github.com/SGRPND/sharitori.git
cd sharitori
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 使い方

### CLI

```bash
# 解析
python cli.py analyze song.wav

# プリセットで修復し、FLACで出力
python cli.py clean song.wav -o song_clean.flac --preset std

# 個別パラメータ調整
python cli.py clean song.wav -o song_clean.wav --preset auto --dechirp 0.6 --tube 0.25 --lufs -14

# 除去成分（Delta）も出力して聴き比べ
python cli.py clean song.wav -o song_clean.wav --preset std --delta

# フォルダ一括処理 / 監査＋Hotspot書き出し
python cli.py batch ./songs -o ./cleaned --preset auto --format flac
python cli.py audit ./songs --export-hotspots
```

### Web UI

```bash
python web_app.py
# http://127.0.0.1:8000 を開く
```

### MCPサーバー

```bash
python mcp_server.py
```

ツール: `tool_analyze_audio` / `tool_clean_audio` / `tool_clean_stems` /
`tool_batch_audit`。結果はJSONで、過剰処理と判定された場合は
`agent_guidance` に緩めのリトライ提案が含まれます。

## パラメータ

| パラメータ | 範囲 | 意味 |
|---|---|---|
| `dechirp_strength` | 0–1 | 高域チャープ抑制の強さ |
| `side_focus` | 0–1 | De-ChirpのSide優先度（0.5=均等） |
| `deverb_amount` | 0–1 | 残響テール抑制（主に単体ステム用） |
| `transient_boost` | 0–1 | アタック強調・サステイン制御 |
| `tube_warmth` | 0–1 | *実験的* 真空管風の非対称ウェーブシェイピング（偶数次倍音、高域の丸み、中低域のボディ） |
| `exciter_amount` | 0–1 | 高域倍音・空気感の補完 |
| `mono_below_hz` | Hz | 指定Hz以下をモノラル化（0=無効） |
| `target_lufs` | LUFS | 統合ラウドネス目標（既定 −16） |
| `true_peak_ceiling` | dBTP | True Peak上限（既定 −1.5） |

## 設計メモ

- ラウドネス／True Peak計測は ITU-R BS.1770 準拠＋4倍オーバーサンプリング、
  リミッターはルックアヘッド方式
- De-ChirpはMid/Side処理で、AIアーティファクトが集まりやすいSide成分を
  センターより強く処理できます
- すべてローカル処理。Web UIは `127.0.0.1` のみにバインドします

## ステータス

ベータ版。DSPコアはスタンドアロンアプリ向けにRustへの移植も進めていますが、
このPython版がリファレンス実装であり、現在もっとも機能が揃っています。

## ライセンス

[MIT](LICENSE) © 2026 SGRPnD
