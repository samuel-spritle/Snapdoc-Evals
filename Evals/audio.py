"""Audio helpers: duration probing and decoding.

RTFx is audio-seconds per wall-second, so every number in the report depends
on knowing the true duration of each clip.  Durations are read from the
container header where possible (instant, no decode) and cached in the
manifest, falling back to ffprobe for formats we do not parse natively.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np


class AudioError(RuntimeError):
    pass


def _wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            frames, rate = w.getnframes(), w.getframerate()
            return frames / rate if rate else None
    except Exception:
        return None


def _flac_duration(path: Path) -> float | None:
    """Read STREAMINFO: total samples (36 bits) and sample rate (20 bits)."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"fLaC":
                return None
            f.read(4)                       # metadata block header
            info = f.read(34)
        if len(info) < 18:
            return None
        sample_rate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4)
        total_samples = ((info[13] & 0x0F) << 32) | struct.unpack(">I", info[14:18])[0]
        if not sample_rate or not total_samples:
            return None
        return total_samples / sample_rate
    except Exception:
        return None


def _ffprobe_duration(path: Path) -> float | None:
    if not shutil.which("ffprobe"):
        return None
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout
        meta = json.loads(out)
        if "format" in meta and "duration" in meta["format"]:
            return float(meta["format"]["duration"])
        for stream in meta.get("streams", []):
            if "duration" in stream:
                return float(stream["duration"])
    except Exception:
        return None
    return None


@lru_cache(maxsize=100_000)
def get_duration(path: str | Path) -> float:
    """Duration in seconds. Raises AudioError if it cannot be determined."""
    p = Path(path)
    if not p.exists():
        raise AudioError(f"audio file not found: {p}")
    suffix = p.suffix.lower()
    probes = []
    if suffix == ".wav":
        probes = [_wav_duration, _ffprobe_duration]
    elif suffix == ".flac":
        probes = [_flac_duration, _ffprobe_duration]
    else:
        probes = [_ffprobe_duration]
    for probe in probes:
        duration = probe(p)
        if duration and duration > 0:
            return float(duration)
    raise AudioError(
        f"could not determine duration of {p}. Install ffmpeg/ffprobe, or add a "
        f"'duration' field to the manifest row."
    )


def load_waveform(path: str | Path, sample_rate: int = 16_000) -> np.ndarray:
    """Decode to mono float32 in [-1, 1] at ``sample_rate``.

    Uses soundfile when installed (fast, no subprocess) and otherwise shells
    out to ffmpeg, which handles every format the harness is likely to meet.
    """
    p = Path(path)
    try:
        import soundfile as sf  # optional dependency

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
        if sr != sample_rate:
            audio = _resample(audio, sr, sample_rate)
        return audio.astype(np.float32, copy=False)
    except ImportError:
        pass

    if not shutil.which("ffmpeg"):
        raise AudioError(
            "need either the 'soundfile' package or ffmpeg on PATH to decode audio"
        )
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "1", "-i", str(p),
         "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg failed on {p}: {proc.stderr.decode()[-500:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resampling -- adequate for feeding 16 kHz ASR front-ends."""
    if src_rate == dst_rate:
        return audio
    duration = audio.shape[0] / src_rate
    n_out = int(round(duration * dst_rate))
    src_idx = np.linspace(0, audio.shape[0] - 1, num=n_out, dtype=np.float64)
    return np.interp(src_idx, np.arange(audio.shape[0]), audio).astype(np.float32)
