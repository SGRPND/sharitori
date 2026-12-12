# Changelog

Version numbers map from the internal development series (v8.3 → 0.83).

## 0.83-beta (2026-12-12)

First public beta.

- Tube Warmth (experimental): triode-style asymmetric waveshaping with
  dynamic bias modulation, gentle HF rolloff and low-mid body. Included in
  presets (mild 0.15 / std 0.25 / deep 0.35) and CLI (`--tube`).
- Everything from 0.82 below.

## 0.82 (internal)

- Preset macros (`auto` / `mild` / `std` / `deep`) shared across CLI and MCP.
- 24-bit FLAC output.
- Batch audit with Hotspot clip export and suggested presets.
- MCP `agent_guidance`: over-process detection with gentler-retry suggestions.

## 0.81 (internal)

- De-Chirp retuning for 2-mix material, revised CHIRP metric, Hotspot
  detection, exciter soft pre-compression, delta statistics.
