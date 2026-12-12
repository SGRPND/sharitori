import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter1d, uniform_filter1d


SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}

PRESET_MACROS: Dict[str, Dict[str, Any]] = {
    "mild": {
        "dechirp_strength": 0.25,
        "side_focus": 0.55,
        "deverb_amount": 0.0,
        "transient_boost": 0.15,
        "tube_warmth": 0.15,
        "exciter_amount": 0.15,
    },
    "std": {
        "dechirp_strength": 0.55,
        "side_focus": 0.65,
        "deverb_amount": 0.0,
        "transient_boost": 0.30,
        "tube_warmth": 0.25,
        "exciter_amount": 0.20,
    },
    "deep": {
        "dechirp_strength": 0.85,
        "side_focus": 0.80,
        "deverb_amount": 0.0,
        "transient_boost": 0.45,
        "tube_warmth": 0.35,
        "exciter_amount": 0.12,
    },
}


@dataclass
class ProcessParams:
    declip: bool = True
    dechirp_strength: float = 0.50       # 0.0 ~ 1.0 (高域チャープノイズ抑制強度)
    deverb_amount: float = 0.0           # 0.0 ~ 1.0 (残響テール抑制＝単体ステム用簡易ドライ化)
    side_focus: float = 0.60             # 0.0 ~ 1.0 (0.5=均等基準, >0.5でSide優先強化, <0.5でMid/Side均等)
    transient_boost: float = 0.30        # 0.0 ~ 1.0 (トランジェントシェイパー: アタック強調＋サステイン制御)
    tube_warmth: float = 0.20            # 0.0 ~ 1.0 (真空管Triode風アナログ倍音・中低域ボディ＆高域ロールオフ)
    exciter_amount: float = 0.20         # 0.0 ~ 1.0 (RMS正規化＋ソフトプリコンプによる高域倍音・空気感補完)
    mono_below_hz: float = 140.0         # 指定Hz以下の低域をモノラル化 (0で無効)
    target_lufs: Optional[float] = -16.0 # ターゲットLUFS (Noneで原音維持)
    true_peak_ceiling: float = -1.5      # トゥルーピーク上限 (dBTP)
    export_delta: bool = False           # 除去されたシャリ感成分(Delta)を別ファイル出力するか


def resolve_preset_params(
    preset: Optional[str] = None,
    input_path: Optional[str] = None,
    base_params: Optional[ProcessParams] = None,
) -> ProcessParams:
    """プリセット名 ('auto' / 'mild' / 'std' / 'deep') から ProcessParams を構築する。"""
    key = preset.strip().lower() if preset else None
    if key == "auto":
        if not input_path:
            raise ValueError("preset='auto' を解決するには input_path が必要です")
        analysis = analyze_audio(input_path)
        params = ProcessParams(**analysis["recommended_params"])
        if base_params is not None:
            params.export_delta = base_params.export_delta
        return params

    if key in PRESET_MACROS:
        if base_params is not None:
            params = ProcessParams(**asdict(base_params))
        elif input_path:
            analysis = analyze_audio(input_path)
            params = ProcessParams(**analysis["recommended_params"])
        else:
            params = ProcessParams()
        for k, v in PRESET_MACROS[key].items():
            setattr(params, k, v)
        return params

    if key is not None:
        raise ValueError(f"未対応のプリセット名です: {preset!r} (対応: auto, mild, std, deep)")

    return ProcessParams(**asdict(base_params)) if base_params is not None else ProcessParams()


def _resolve_output_path_and_format(
    output_path: str, output_format: Optional[str] = None
) -> Tuple[Path, str]:
    """出力パスとフォーマット ('wav' または 'flac') を正規化する。"""
    p = Path(output_path)
    fmt = output_format.strip().lower() if output_format else ""
    if not fmt:
        ext = p.suffix.lower()
        fmt = "flac" if ext == ".flac" else "wav"

    if fmt not in ("wav", "flac"):
        raise ValueError(f"未対応の出力フォーマットです: {output_format!r} ('wav' または 'flac' を指定してください)")

    desired_suffix = f".{fmt}"
    if p.suffix.lower() != desired_suffix:
        p = p.with_suffix(desired_suffix)
    return p, fmt


def _write_audio_file(
    output_path: str,
    audio: np.ndarray,
    sr: int,
    output_format: Optional[str] = None,
) -> Path:
    """24-bit PCM WAV または 24-bit 可逆圧縮 FLAC として音声を書き出す。"""
    out_file, fmt = _resolve_output_path_and_format(output_path, output_format)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "flac":
        sf.write(str(out_file), audio, sr, format="FLAC", subtype="PCM_24")
    else:
        sf.write(str(out_file), audio, sr, format="WAV", subtype="PCM_24")
    return out_file


def load_audio_64bit(file_path: str) -> Tuple[np.ndarray, int]:
    """音声ファイルを読み込み、常に (samples, 2) の 64-bit float 配列で返す"""
    data, sr = sf.read(file_path, dtype="float64", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data, sr


def measure_true_peak_db(audio: np.ndarray) -> float:
    """4倍オーバーサンプリングによる True Peak (dBTP) 計測"""
    upsampled = signal.resample_poly(audio, up=4, down=1, axis=0)
    peak = np.max(np.abs(upsampled))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def detect_clipped_segments(audio: np.ndarray, threshold: float = 0.998) -> int:
    """連続して上限に張り付いているハードクリップ区間数をカウント"""
    is_clipped = np.any(np.abs(audio) >= threshold, axis=1)
    edges = np.diff(is_clipped.astype(int), prepend=0)
    return int(np.sum(edges == 1))


def compute_phase_correlation(audio: np.ndarray, sr: int, window_sec: float = 0.2) -> Tuple[float, float]:
    """ステレオ位相相関値 (-1.0 ~ +1.0) の全体平均とウィンドウ最小値を計算"""
    L, R = audio[:, 0], audio[:, 1]
    denom = np.sqrt(np.sum(L ** 2) * np.sum(R ** 2)) + 1e-12
    overall_corr = float(np.sum(L * R) / denom)

    win_len = max(1, int(sr * window_sec))
    num_wins = len(audio) // win_len
    if num_wins == 0:
        return overall_corr, overall_corr

    min_corr = 1.0
    for i in range(num_wins):
        seg_l = L[i * win_len:(i + 1) * win_len]
        seg_r = R[i * win_len:(i + 1) * win_len]
        d = np.sqrt(np.sum(seg_l ** 2) * np.sum(seg_r ** 2))
        if d > 1e-8:
            c = float(np.sum(seg_l * seg_r) / d)
            if c < min_corr:
                min_corr = c
    return overall_corr, min_corr


def _detect_hotspot(
    audio: np.ndarray,
    sr: int,
    spike_ratio: np.ndarray,
    hop: int,
    window_sec: float = 12.0,
) -> Dict[str, Any]:
    """チャープノイズやクリップが最も集中している問題区間（Hotspot）を特定"""
    duration_sec = len(audio) / sr
    if duration_sec <= window_sec + 1.0:
        return {
            "start_sec": 0.0,
            "end_sec": round(duration_sec, 2),
            "score": 1.0,
            "reason": "FULL TRACK",
        }

    frame_chirp = np.mean(spike_ratio > 1.65, axis=0)
    num_frames = len(frame_chirp)
    win_frames = max(1, int(round((window_sec * sr) / hop)))

    is_clipped = np.any(np.abs(audio) >= 0.995, axis=1).astype(np.float64)
    clip_per_frame = np.zeros(num_frames, dtype=np.float64)
    for i in range(num_frames):
        s = i * hop
        e = min(len(audio), s + hop)
        if e > s:
            clip_per_frame[i] = np.mean(is_clipped[s:e]) * 4.0

    combined = frame_chirp + clip_per_frame
    if win_frames >= num_frames:
        best_frame = 0
        best_val = float(np.mean(combined))
    else:
        kernel = np.ones(win_frames) / win_frames
        moving_avg = np.convolve(combined, kernel, mode="valid")
        best_frame = int(np.argmax(moving_avg))
        best_val = float(moving_avg[best_frame])

    start_sec = round(float(best_frame * hop / sr), 2)
    end_sec = round(min(duration_sec, start_sec + window_sec), 2)
    has_clip = np.mean(clip_per_frame[best_frame:best_frame + win_frames]) > 0.02
    reason = "CHIRP + CLIP HOTSPOT" if has_clip else "HIGH-FREQ CHIRP HOTSPOT"

    return {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "score": round(min(1.0, best_val * 2.5), 3),
        "reason": reason,
    }


def analyze_audio(file_path: str) -> Dict[str, Any]:
    """音源を解析し、メータリング数値・Hotspot区間・推奨補正パラメータを返す"""
    audio, sr = load_audio_64bit(file_path)
    duration_sec = len(audio) / sr

    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(audio))
    true_peak = measure_true_peak_db(audio)
    clipped_count = detect_clipped_segments(audio)
    corr_avg, corr_min = compute_phase_correlation(audio, sr)

    mid = 0.5 * (audio[:, 0] + audio[:, 1])
    side = 0.5 * (audio[:, 0] - audio[:, 1])

    sos_low = signal.butter(4, 150.0, btype="lowpass", fs=sr, output="sos")
    low_m = signal.sosfiltfilt(sos_low, mid)
    low_s = signal.sosfiltfilt(sos_low, side)
    low_side_ratio = float(np.sqrt(np.mean(low_s ** 2)) / (np.sqrt(np.mean(low_m ** 2)) + 1e-12))

    nperseg = 2048
    hop = nperseg // 2
    f, _, Zxx = signal.stft(side, fs=sr, nperseg=nperseg, noverlap=hop)
    mag = np.abs(Zxx)
    high_mask = f >= 4500.0
    high_mag = mag[high_mask, :]
    med_time = signal.medfilt(high_mag, kernel_size=(1, 7)) + 1e-12
    spike_ratio = high_mag / med_time
    chirp_score = float(np.clip(np.mean(spike_ratio > 1.75) * 2.8, 0.0, 1.0))

    hotspot = _detect_hotspot(audio, sr, spike_ratio, hop, window_sec=12.0)

    recommendations = []
    rec_params = ProcessParams()

    if clipped_count > 5 or true_peak > -0.2:
        recommendations.append(
            f"クリップ・ピーク超過を検出 (True Peak: {true_peak:.1f} dBTP, ハードクリップ: {clipped_count}箇所) -> De-clip有効化を推奨"
        )
        rec_params.declip = True
    else:
        rec_params.declip = False

    if chirp_score > 0.22:
        strength = round(float(np.clip(0.30 + chirp_score * 0.55, 0.30, 0.85)), 2)
        rec_params.dechirp_strength = strength
        rec_params.exciter_amount = 0.12 if chirp_score > 0.50 else 0.18
        rec_params.tube_warmth = 0.25 if chirp_score > 0.45 else 0.20
        recommendations.append(
            f"高域にMP3/AI特有のチャープノイズ（シャリ感）を検出 (スコア: {chirp_score:.2f}) -> De-Chirp強度 {strength} / Tube Warmth {rec_params.tube_warmth} を推奨"
        )
    else:
        rec_params.dechirp_strength = 0.25
        rec_params.exciter_amount = 0.22
        rec_params.tube_warmth = 0.15

    if corr_min < 0.15 or low_side_ratio > 0.25:
        recommendations.append(
            f"低域のステレオ広がり/位相の揺らぎを検出 (最小相関: {corr_min:.2f}, 低域Side比: {low_side_ratio:.2f}) -> 140Hz以下のモノラル化を推奨"
        )
        rec_params.mono_below_hz = 140.0
    else:
        rec_params.mono_below_hz = 90.0

    if lufs > -11.0:
        recommendations.append(
            f"音圧が高めです ({lufs:.1f} LUFS) -> DAW作業・クリア化のため -16.0 LUFS / -1.5 dBTP への正規化を推奨"
        )
        rec_params.target_lufs = -16.0
    else:
        recommendations.append(
            f"現在のラウドネスは {lufs:.1f} LUFS です -> -14.0 LUFS への揃える処理を推奨"
        )
        rec_params.target_lufs = -14.0

    suggested_preset = "deep" if chirp_score >= 0.62 else ("std" if chirp_score >= 0.35 else "mild")

    return {
        "file_path": str(Path(file_path).resolve()),
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 2),
        "metrics": {
            "integrated_lufs": round(lufs, 2),
            "true_peak_dbtp": round(true_peak, 2),
            "clipped_segments": clipped_count,
            "phase_correlation_avg": round(corr_avg, 3),
            "phase_correlation_min": round(corr_min, 3),
            "low_end_side_ratio": round(low_side_ratio, 3),
            "high_freq_chirp_score": round(chirp_score, 3),
        },
        "hotspot": hotspot,
        "suggested_preset": suggested_preset,
        "recommendations": recommendations,
        "recommended_params": asdict(rec_params),
    }


def _declip_channel(x: np.ndarray, threshold: float = 0.995) -> np.ndarray:
    """3次スプライン補間を用いた簡易デクリップ処理"""
    y = x.copy()
    clipped = np.abs(y) >= threshold
    if not np.any(clipped):
        return y

    if np.sum(~clipped) < 4:
        return y

    diff = np.diff(clipped.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    for s, e in zip(starts, ends):
        pad = 6
        w_start = max(0, s - pad)
        w_end = min(len(y), e + pad)
        local_idx = np.arange(w_start, w_end)
        local_valid = ~clipped[w_start:w_end]
        if np.sum(local_valid) >= 4:
            cs = CubicSpline(local_idx[local_valid], y[w_start:w_end][local_valid])
            y[s:e] = cs(np.arange(s, e))
    return y


def _dechirp_stft(x: np.ndarray, sr: int, strength: float) -> np.ndarray:
    """UNCHIRP風 (v8.1): 時間軸メディアン基準と高感度カーブで2mixでも明確にチャープを抑制"""
    if strength <= 0.0:
        return x

    nperseg = 2048
    noverlap = 1536
    f, _, Zxx = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    flux = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
    broadband_flux = np.mean(flux, axis=0)
    flux_thresh = np.percentile(broadband_flux, 88) + 1e-12
    is_transient = np.clip(broadband_flux / flux_thresh, 0.0, 1.0)

    smooth_time = signal.medfilt(mag, kernel_size=(1, 9))
    smooth_freq = signal.medfilt(mag, kernel_size=(5, 1))
    baseline = (0.72 * smooth_time + 0.28 * smooth_freq) + 1e-12

    isolation = np.clip((mag / baseline - 1.12) / 1.25, 0.0, 1.0)
    freq_weight = np.clip((f - 2800.0) / 4700.0, 0.0, 1.0)[:, None]
    transient_guard = (1.0 - 0.70 * is_transient)[None, :]

    eff_strength = np.clip(strength, 0.0, 1.35)
    attenuation = 1.0 - (eff_strength * 0.90 * isolation * freq_weight * transient_guard)
    attenuation = np.clip(attenuation, 0.08, 1.0)

    Zxx_clean = (mag * attenuation) * np.exp(1j * phase)
    _, y = signal.istft(Zxx_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)

    if len(y) > len(x):
        y = y[:len(x)]
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def _deverb_stft(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """残響テール抑制（単体ステム向け簡易ドライ化）"""
    if amount <= 0.0:
        return x

    nperseg = 2048
    noverlap = 1536
    hop = nperseg - noverlap
    f, _, Zxx = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    frame_db = 10.0 * np.log10(np.mean(mag ** 2, axis=0) + 1e-12)
    frames_per_sec = sr / hop
    decay_db_per_frame = 15.0 / frames_per_sec
    peak_db = np.empty_like(frame_db)
    cur = frame_db[0]
    for i, v in enumerate(frame_db):
        cur = max(v, cur - decay_db_per_frame)
        peak_db[i] = cur

    below = peak_db - frame_db
    tail_factor = np.clip((below - 4.0) / 18.0, 0.0, 1.0)

    freq_weight = np.clip((f - 250.0) / 250.0, 0.0, 1.0)
    high_taper = np.where(f > 8000.0, np.clip((14000.0 - f) / 6000.0, 0.45, 1.0), 1.0)
    freq_weight = (freq_weight * high_taper)[:, None]

    gain = 1.0 - amount * 0.8 * tail_factor[None, :] * freq_weight
    gain = np.clip(gain, 0.2, 1.0)
    gain = uniform_filter1d(gain, size=5, axis=1, mode="nearest")
    gain = uniform_filter1d(gain, size=3, axis=0, mode="nearest")

    Zxx_clean = (mag * gain) * np.exp(1j * phase)
    _, y = signal.istft(Zxx_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)

    if len(y) > len(x):
        y = y[:len(x)]
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def _enhance_transients(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """トランジェントシェイパー (v8.1)"""
    if amount <= 0.0:
        return x
    rect = np.abs(x)
    b_fast, a_fast = signal.butter(1, 1.0 / (0.002 * sr * np.pi), btype="lowpass")
    b_slow, a_slow = signal.butter(1, 1.0 / (0.035 * sr * np.pi), btype="lowpass")
    env_fast = signal.lfilter(b_fast, a_fast, rect)
    env_slow = signal.lfilter(b_slow, a_slow, rect)

    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    attack_diff = np.maximum(0.0, env_fast - env_slow) / rms
    sustain_diff = np.maximum(0.0, env_slow - env_fast) / rms

    attack_gain = 1.0 + amount * 0.85 * np.tanh(attack_diff * 1.8)
    sustain_duck = 1.0 - amount * 0.28 * np.tanh(sustain_diff * 1.5)
    return x * attack_gain * sustain_duck


def _tube_warmth(audio: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """真空管(Triode)風アナログ質感付加 (v9):
    2倍オーバーサンプリング上で非対称ウェーブシェイピング＋動的バイアス変調を行い、
    エイリアシングを抑えつつ偶数次倍音(2次・4次)の温かみとトランス風の滑らかな高域の丸みを付加"""
    if amount <= 0.0:
        return audio

    amt = float(np.clip(amount, 0.0, 1.0))
    up = signal.resample_poly(audio, up=2, down=1, axis=0)
    sr_os = sr * 2

    b_env, a_env = signal.butter(1, 1.0 / (0.025 * sr_os * np.pi), btype="lowpass")
    rect = np.mean(np.abs(up), axis=1, keepdims=True)
    env = signal.lfilter(b_env, a_env, rect)
    rms = float(np.sqrt(np.mean(up ** 2))) + 1e-12
    bias = 0.16 * amt * np.tanh((env / rms) * 1.5)

    drive = 1.0 + amt * 2.6
    u = up * drive + bias

    pos_gain = 1.18
    neg_gain = 0.84
    shaped = np.where(
        u >= 0.0,
        np.tanh(u * pos_gain) / pos_gain,
        np.tanh(u * neg_gain) / neg_gain,
    )
    dc_ref = np.where(
        bias >= 0.0,
        np.tanh(bias * pos_gain) / pos_gain,
        np.tanh(bias * neg_gain) / neg_gain,
    )
    wet_os = (shaped - dc_ref) / drive

    cutoff_hz = max(11500.0, 18500.0 - amt * 5500.0)
    sos_lp = signal.butter(1, min(cutoff_hz, sr_os * 0.45), btype="lowpass", fs=sr_os, output="sos")
    wet_os = signal.sosfilt(sos_lp, wet_os, axis=0)

    wet = signal.resample_poly(wet_os, up=1, down=2, axis=0)[:len(audio)]

    sos_dc = signal.butter(2, 18.0, btype="highpass", fs=sr, output="sos")
    wet = signal.sosfiltfilt(sos_dc, wet, axis=0)

    sos_body = signal.butter(2, [90.0, 280.0], btype="bandpass", fs=sr, output="sos")
    body = signal.sosfiltfilt(sos_body, wet, axis=0)
    wet = wet + body * (0.14 * amt)

    rms_dry = float(np.sqrt(np.mean(audio ** 2))) + 1e-12
    rms_wet = float(np.sqrt(np.mean(wet ** 2))) + 1e-12
    wet = wet * (rms_dry / rms_wet)

    return audio * (1.0 - amt * 0.65) + wet * (amt * 0.65)


def _harmonic_exciter(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """高域倍音補完 (v8.1)"""
    if amount <= 0.0:
        return x
    sos_bp = signal.butter(4, [4500.0, min(14000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    high_band = signal.sosfiltfilt(sos_bp, x)

    rms_in = float(np.sqrt(np.mean(high_band ** 2)))
    if rms_in <= 1e-9:
        return x

    norm_sig = np.tanh((high_band / rms_in) * 1.25)
    drive = 3.8
    harm_norm = np.tanh(norm_sig * drive) - np.tanh(norm_sig)
    harmonics = harm_norm * rms_in

    sos_hp = signal.butter(4, 8500.0, btype="highpass", fs=sr, output="sos")
    air = signal.sosfiltfilt(sos_hp, harmonics)
    return x + air * (amount * 1.45)


def _lookahead_true_peak_limiter(audio: np.ndarray, sr: int, ceiling_dbtp: float) -> np.ndarray:
    """4倍オーバーサンプリング検知＋先読み(Lookahead)ゲインリダクションによる安全リミッター"""
    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    up_factor = 4
    upsampled = signal.resample_poly(audio, up=up_factor, down=1, axis=0)
    peak_env = np.max(np.abs(upsampled), axis=1)

    pad_len = (-len(peak_env)) % up_factor
    if pad_len > 0:
        peak_env = np.pad(peak_env, (0, pad_len))
    frame_peaks = np.max(peak_env.reshape(-1, up_factor), axis=1)[:len(audio)]

    desired_gain = np.minimum(1.0, ceiling_lin / np.maximum(frame_peaks, 1e-12))

    lookahead_samples = max(1, int(sr * 0.005))
    min_gain = minimum_filter1d(desired_gain, size=lookahead_samples * 2 + 1, mode="nearest")

    release_coeff = np.exp(-1.0 / (sr * 0.050))
    smoothed_gain = np.ones_like(min_gain)
    g = 1.0
    for i in range(len(min_gain)):
        if min_gain[i] < g:
            g = min_gain[i]
        else:
            g = release_coeff * g + (1.0 - release_coeff) * min_gain[i]
        smoothed_gain[i] = g

    out = audio * smoothed_gain[:, None]

    final_tp = measure_true_peak_db(out)
    if final_tp > ceiling_dbtp:
        trim = 10.0 ** ((ceiling_dbtp - final_tp) / 20.0)
        out *= trim
    return out


def _run_chain(audio: np.ndarray, sr: int, params: ProcessParams) -> np.ndarray:
    """修復チェーン本体（declip -> M/S dechirp -> deverb -> mono-below ->
    transient -> tube_warmth -> exciter）。正規化とリミッターは含まない。入力配列は破壊される。"""
    if params.declip:
        audio[:, 0] = _declip_channel(audio[:, 0])
        audio[:, 1] = _declip_channel(audio[:, 1])

    work = audio * 0.5

    mid = 0.5 * (work[:, 0] + work[:, 1])
    side = 0.5 * (work[:, 0] - work[:, 1])

    sf_offset = float(np.clip(params.side_focus, 0.0, 1.0)) - 0.5
    side_mult = 1.0 + max(0.0, sf_offset) * 0.70
    mid_mult = 0.70 - sf_offset * 0.90

    side_strength = params.dechirp_strength * side_mult
    mid_strength = params.dechirp_strength * mid_mult
    mid = _dechirp_stft(mid, sr, mid_strength)
    side = _dechirp_stft(side, sr, side_strength)

    if params.deverb_amount > 0:
        mid = _deverb_stft(mid, sr, params.deverb_amount)
        side = _deverb_stft(side, sr, params.deverb_amount)

    if params.mono_below_hz > 0:
        sos_hp = signal.butter(4, params.mono_below_hz, btype="highpass", fs=sr, output="sos")
        side = signal.sosfiltfilt(sos_hp, side)

    processed = np.column_stack([mid + side, mid - side])

    for ch in range(2):
        processed[:, ch] = _enhance_transients(processed[:, ch], sr, params.transient_boost)

    if params.tube_warmth > 0:
        processed = _tube_warmth(processed, sr, params.tube_warmth)

    for ch in range(2):
        processed[:, ch] = _harmonic_exciter(processed[:, ch], sr, params.exciter_amount)

    processed *= 2.0
    return processed


def compute_delta_stats(
    orig: np.ndarray, processed_pre_norm: np.ndarray, sr: int
) -> Dict[str, Any]:
    """(原音 - 処理後) の統計 (v8.1)"""
    n = min(len(orig), len(processed_pre_norm))
    o = np.asarray(orig[:n], dtype=np.float64)
    p = np.asarray(processed_pre_norm[:n], dtype=np.float64)
    delta = o - p

    meter = pyln.Meter(sr)
    d_lufs = float(meter.integrated_loudness(delta))
    if not np.isfinite(d_lufs):
        d_lufs = -120.0
    peak = float(np.max(np.abs(delta))) if delta.size else 0.0
    d_peak = float(20.0 * np.log10(peak)) if peak > 0 else -120.0

    rms_o = float(np.sqrt(np.mean(o ** 2))) if o.size else 0.0
    rms_p = float(np.sqrt(np.mean(p ** 2))) if p.size else 0.0
    p_matched = p * (rms_o / (rms_p + 1e-12)) if rms_o > 0 else p
    delta_matched = o - p_matched

    removed_only = np.maximum(0.0, np.abs(o) - np.abs(p_matched))
    rms_rem = float(np.sqrt(np.mean(removed_only ** 2))) if removed_only.size else 0.0
    removal = float(20.0 * np.log10(rms_rem / rms_o)) if rms_o > 0 and rms_rem > 0 else -120.0

    df, of = delta_matched.ravel(), o.ravel()
    if df.size and np.std(df) > 0 and np.std(of) > 0:
        corr = float(np.corrcoef(df, of)[0, 1])
    else:
        corr = 0.0

    return {
        "delta_lufs": round(d_lufs, 2),
        "delta_peak_dbfs": round(d_peak, 2),
        "removal_ratio_db": round(removal, 2),
        "delta_music_corr": round(corr, 3),
        "over_process_flag": bool(removal > -18.5 and corr > 0.35),
    }


def _seg_metrics(audio: np.ndarray, sr: int) -> Dict[str, Any]:
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(audio))
    if not np.isfinite(lufs):
        lufs = -120.0
    tp = measure_true_peak_db(audio)
    side = 0.5 * (audio[:, 0] - audio[:, 1])
    nperseg = 2048
    f, _, Zxx = signal.stft(side, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Zxx)
    high_mag = mag[f >= 4500.0, :]
    med_time = signal.medfilt(high_mag, kernel_size=(1, 7)) + 1e-12
    chirp = float(np.clip(np.mean((high_mag / med_time) > 1.75) * 2.8, 0.0, 1.0))
    return {
        "integrated_lufs": round(lufs, 2),
        "true_peak_dbtp": round(tp, 2),
        "chirp_score": round(chirp, 3),
    }


def process_preview(
    input_path: str,
    output_path: str,
    params: ProcessParams,
    start_sec: float = 0.0,
    duration_sec: float = 12.0,
    orig_seg_path: Optional[str] = None,
    output_format: Optional[str] = None,
) -> Dict[str, Any]:
    """区間プレビュー：前後1.5秒の文脈付きで切り出して処理し、切り戻す。"""
    audio, sr = load_audio_64bit(input_path)
    total = len(audio)
    start_f = int(round(max(0.0, start_sec) * sr))
    dur_f = min(int(round(max(0.5, duration_sec) * sr)), total)
    ctx = int(round(1.5 * sr))
    pad_start = max(0, start_f - ctx)
    pad_end = min(total, start_f + dur_f + ctx)

    padded = audio[pad_start:pad_end].copy()
    processed_padded = _run_chain(padded, sr, params)
    off = start_f - pad_start
    seg = processed_padded[off:off + dur_f]
    orig_seg = audio[start_f:start_f + dur_f]

    before = _seg_metrics(orig_seg, sr)
    delta_stats = compute_delta_stats(orig_seg, seg, sr)

    meter = pyln.Meter(sr)
    cur = float(meter.integrated_loudness(seg))
    if params.target_lufs is not None and np.isfinite(cur):
        seg = pyln.normalize.loudness(seg, cur, params.target_lufs)
    seg = _lookahead_true_peak_limiter(seg, sr, params.true_peak_ceiling)

    out_file = _write_audio_file(output_path, seg, sr, output_format=output_format)
    if orig_seg_path:
        _write_audio_file(orig_seg_path, orig_seg, sr, output_format=output_format)
    after = _seg_metrics(seg, sr)

    return {
        "status": "success",
        "input_file": str(Path(input_path).resolve()),
        "output_file": str(out_file.resolve()),
        "output_format": out_file.suffix.lstrip("."),
        "start_sec": round(start_sec, 2),
        "duration_sec": round(dur_f / sr, 2),
        "applied_params": asdict(params),
        "before": before,
        "after": after,
        "delta_stats": delta_stats,
    }


def process_audio(
    input_path: str,
    output_path: str,
    params: Optional[ProcessParams] = None,
    auto: bool = False,
    preset: Optional[str] = None,
    output_format: Optional[str] = None,
) -> Dict[str, Any]:
    """音声の修復・クリア化・ラウドネス正規化・リミッティングを一括実行"""
    effective_preset = preset if preset is not None else ("auto" if (auto or params is None) else None)
    if effective_preset is not None:
        params = resolve_preset_params(effective_preset, input_path=input_path, base_params=params)

    assert params is not None
    audio, sr = load_audio_64bit(input_path)
    original_for_delta = audio.copy()

    processed = _run_chain(audio, sr, params)
    delta_stats = compute_delta_stats(original_for_delta, processed, sr)

    out_target, resolved_fmt = _resolve_output_path_and_format(output_path, output_format)

    delta_path_str = None
    if params.export_delta:
        delta_audio = original_for_delta - processed
        delta_target = out_target.with_name(f"{out_target.stem}_DELTA{out_target.suffix}")
        delta_written = _write_audio_file(str(delta_target), delta_audio, sr, output_format=resolved_fmt)
        delta_path_str = str(delta_written.resolve())

    meter = pyln.Meter(sr)
    current_lufs = float(meter.integrated_loudness(processed))
    if params.target_lufs is not None and np.isfinite(current_lufs):
        processed = pyln.normalize.loudness(processed, current_lufs, params.target_lufs)

    processed = _lookahead_true_peak_limiter(processed, sr, params.true_peak_ceiling)

    out_file = _write_audio_file(str(out_target), processed, sr, output_format=resolved_fmt)

    final_lufs = float(meter.integrated_loudness(processed))
    final_tp = measure_true_peak_db(processed)
    final_corr_avg, final_corr_min = compute_phase_correlation(processed, sr)

    return {
        "status": "success",
        "input_file": str(Path(input_path).resolve()),
        "output_file": str(out_file.resolve()),
        "output_format": resolved_fmt,
        "preset": effective_preset or "custom",
        "delta_file": delta_path_str,
        "applied_params": asdict(params),
        "delta_stats": delta_stats,
        "after_metrics": {
            "integrated_lufs": round(final_lufs, 2),
            "true_peak_dbtp": round(final_tp, 2),
            "phase_correlation_avg": round(final_corr_avg, 3),
            "phase_correlation_min": round(final_corr_min, 3),
        },
    }


def export_hotspot_clip(
    input_path: str,
    output_dir: str,
    window_sec: float = 12.0,
    output_format: str = "flac",
    target_lufs: Optional[float] = -16.0,
    analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """最もシャリ感・クリップが集中する Hotspot 区間（デフォルト12秒）を切り出して保存する。"""
    ana = analysis if analysis is not None else analyze_audio(input_path)
    hs = ana.get("hotspot") or {}
    start_sec = float(hs.get("start_sec", 0.0))

    audio, sr = load_audio_64bit(input_path)
    start_f = int(round(max(0.0, start_sec) * sr))
    dur_f = min(int(round(max(1.0, window_sec) * sr)), max(1, len(audio) - start_f))
    clip = audio[start_f:start_f + dur_f].copy()

    if target_lufs is not None:
        meter = pyln.Meter(sr)
        cur = float(meter.integrated_loudness(clip))
        if np.isfinite(cur):
            clip = pyln.normalize.loudness(clip, cur, target_lufs)
            peak = float(np.max(np.abs(clip)))
            if peak > 0.98:
                clip *= (0.98 / peak)

    stem = Path(input_path).stem
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / f"{stem}_hotspot.{output_format.lower().lstrip('.')}"
    written = _write_audio_file(str(raw_out), clip, sr, output_format=output_format)

    return {
        "clip_path": str(written.resolve()),
        "output_format": written.suffix.lstrip("."),
        "start_sec": round(start_f / sr, 2),
        "end_sec": round((start_f + dur_f) / sr, 2),
        "reason": hs.get("reason", "HOTSPOT"),
        "score": hs.get("score", 0.0),
    }


def batch_audit(
    folder_path: str,
    export_hotspots: bool = False,
    hotspot_dir: Optional[str] = None,
    hotspot_format: str = "flac",
    hotspot_lufs: Optional[float] = -16.0,
) -> Dict[str, Any]:
    """フォルダ内の全音源を一括診断し、必要に応じて Hotspot 12秒クリップ（FLAC/WAV）を書き出す。"""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        return {"status": "error", "message": f"フォルダが見つかりません: {folder_path}"}

    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS]
    hs_out_dir = Path(hotspot_dir) if hotspot_dir else (folder / "hotspot_clips")

    reports = []
    for f in files:
        try:
            ana = analyze_audio(str(f))
            entry: Dict[str, Any] = {
                "file_name": f.name,
                "file_path": ana["file_path"],
                "duration_sec": ana["duration_sec"],
                "metrics": ana["metrics"],
                "hotspot": ana["hotspot"],
                "suggested_preset": ana["suggested_preset"],
                "recommended_params": ana["recommended_params"],
            }
            if export_hotspots:
                entry["hotspot_clip"] = export_hotspot_clip(
                    str(f),
                    str(hs_out_dir),
                    window_sec=12.0,
                    output_format=hotspot_format,
                    target_lufs=hotspot_lufs,
                    analysis=ana,
                )
            reports.append(entry)
        except Exception as e:
            reports.append({"file_name": f.name, "file_path": str(f), "error": str(e)})

    return {
        "status": "success",
        "folder_path": str(folder.resolve()),
        "total_files": len(files),
        "export_hotspots": export_hotspots,
        "hotspot_dir": str(hs_out_dir.resolve()) if export_hotspots else None,
        "hotspot_format": hotspot_format if export_hotspots else None,
        "reports": reports,
    }


def process_stem_set(
    input_dir: str,
    output_dir: str,
    deverb_amount: float = 0.0,
    export_delta: bool = False,
    ceiling_dbtp: float = -1.5,
    output_format: str = "wav",
) -> Dict[str, Any]:
    """ステム一括処理: フォルダ内の全ステムに共通パラメータを適用する。"""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(in_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS]
    if not files:
        return {"status": "error", "message": f"音声ファイルが見つかりません: {input_dir}"}

    analyses = [analyze_audio(str(p)) for p in files]
    recs = [a["recommended_params"] for a in analyses]

    shared = ProcessParams(
        declip=any(r["declip"] for r in recs),
        dechirp_strength=max(r["dechirp_strength"] for r in recs),
        side_focus=0.60,
        transient_boost=0.30,
        tube_warmth=0.20,
        exciter_amount=0.18,
        mono_below_hz=max(r["mono_below_hz"] for r in recs),
        target_lufs=None,
        true_peak_ceiling=ceiling_dbtp,
        deverb_amount=deverb_amount,
        export_delta=export_delta,
    )

    ext = output_format.lower().lstrip(".") or "wav"
    results = []
    for p in files:
        out_path = out_dir / f"{p.stem}_clean.{ext}"
        res = process_audio(str(p), str(out_path), params=shared, auto=False, output_format=ext)
        results.append(res)

    return {
        "status": "success",
        "mode": "stems",
        "output_format": ext,
        "shared_params": asdict(shared),
        "note": "ラウドネス正規化なし（ステム間の相対バランス保持）。リミッターは天井超過時のみ作動。",
        "files": results,
    }
