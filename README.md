# Sharitori

**Sharitori** is a local repair tool for AI-generated music. It analyzes a
finished 2-mix, detects the harsh high-frequency "chirp" artifacts typical of
AI/MP3 audio, repairs them, and finishes the track to a broadcast-style
loudness target — all on your own machine. No audio ever leaves your computer.

> **Beta 0.83** — Sharitori is under active development. Interfaces and DSP
> behavior may change before 1.0. Feedback from your ears is very welcome.
>
> 日本語の説明は [README.ja.md](README.ja.md) をどうぞ。

![Sharitori Web UI](docs/ui.png)

## What it does

- **Analyze** — measures integrated LUFS (ITU-R BS.1770), true peak
  (4x oversampling), a CHIRP artifact score, stereo/phase metrics, and finds
  the worst-sounding 12-second "Hotspot" of the track. Recommends processing
  parameters and a preset.
- **Repair chain** — declipping → Mid/Side De-Chirp (STFT) → optional
  de-reverb → mono-below (low-end phase safety) → transient shaping →
  Tube Warmth *(experimental)* → harmonic exciter → loudness normalization →
  lookahead true-peak limiter.
- **Presets** — `auto` (analysis-driven), `mild`, `std`, `deep`.
- **Delta monitoring** — optionally export exactly what was removed, so you
  can hear what the repair took away.
- **Batch & audit** — process a whole folder, or audit a folder and export
  each track's Hotspot clip for quick listening checks.
- **Stems mode** — apply shared parameters to a set of stems while preserving
  their balance.
- **Output** — 24-bit WAV or FLAC.
- **Three front ends** — CLI, a local Web UI with meters (VU, goniometer,
  phase correlation), and an MCP server so AI agents can analyze and repair
  audio with structured JSON results (including retry guidance when a render
  looks over-processed).

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/SGRPND/sharitori.git
cd sharitori
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### CLI

```bash
# Analyze a track
python cli.py analyze song.wav

# Repair with a preset, export FLAC
python cli.py clean song.wav -o song_clean.flac --preset std

# Fine-tune individual parameters
python cli.py clean song.wav -o song_clean.wav --preset auto --dechirp 0.6 --tube 0.25 --lufs -14

# Also export the removed component for A/B checking
python cli.py clean song.wav -o song_clean.wav --preset std --delta

# Batch-process a folder / audit a folder with Hotspot clips
python cli.py batch ./songs -o ./cleaned --preset auto --format flac
python cli.py audit ./songs --export-hotspots
```

### Web UI

```bash
python web_app.py
# open http://127.0.0.1:8000
```

### MCP server

```bash
python mcp_server.py
```

Tools: `tool_analyze_audio`, `tool_clean_audio`, `tool_clean_stems`,
`tool_batch_audit`. Results are JSON; when a render is flagged as
over-processed, the response includes `agent_guidance` with a suggested
gentler retry.

## Parameters

| Parameter | Range | Meaning |
|---|---|---|
| `dechirp_strength` | 0–1 | High-frequency chirp artifact suppression |
| `side_focus` | 0–1 | Side-channel emphasis in De-Chirp (0.5 = neutral) |
| `deverb_amount` | 0–1 | Reverb-tail reduction (mainly for single stems) |
| `transient_boost` | 0–1 | Attack emphasis / sustain control |
| `tube_warmth` | 0–1 | *Experimental.* Triode-style asymmetric waveshaping: even harmonics, gentle HF rolloff, low-mid body |
| `exciter_amount` | 0–1 | High-frequency harmonic/air restoration |
| `mono_below_hz` | Hz | Mono-ize below this frequency (0 = off) |
| `target_lufs` | LUFS | Integrated loudness target (default −16) |
| `true_peak_ceiling` | dBTP | True-peak ceiling (default −1.5) |

## Design notes

- Loudness and true-peak metering follow ITU-R BS.1770 with 4x oversampling;
  the limiter is lookahead-based.
- De-Chirp works in Mid/Side so stereo content — where AI artifacts often
  concentrate — can be treated more strongly than the center.
- Everything runs locally. The Web UI binds to `127.0.0.1` only.

## Status

Beta. The DSP core is also being ported to Rust for standalone desktop/mobile
apps; this Python edition is the reference implementation and currently the
most complete.

## License

[MIT](LICENSE) © 2026 SGRPnD
