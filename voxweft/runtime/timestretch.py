"""Pitch-preserving streaming time-stretch (WSOLA) for VoxWeft TTS output.

``speed`` < 1 slows speech down (0.85 ⇒ audio lasts 1/0.85 ≈ 1.18× longer);
pitch is preserved because whole waveform grains are relocated rather than
resampled. Works chunk by chunk, so it adds only ~one grain of latency
(≈ 40 ms) to the first audio packet.

Config: the file ``~/VoxWeft/tts_speed`` (one number; written by the app's
语速 slider) if present, else env ``VOXWEFT_TTS_SPEED``, else 0.85. The file is re-read at the start of every spoken
sentence, so editing it takes effect on the next sentence without a restart.
Added 2026-12-09 to make translated speech rate adjustable.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger("voxweft.v2")

DEFAULT_SPEED = 0.85
MIN_SPEED, MAX_SPEED = 0.5, 1.5
SPEED_FILE = Path(os.environ.get("VOXWEFT_TTS_SPEED_FILE",
                                 str(Path.home() / "VoxWeft" / "tts_speed")))


def get_speed() -> float:
    # The app's 语速 slider writes SPEED_FILE, so the file wins over the env
    # var; otherwise a stray env setting would silently disable the slider.
    raw = None
    src = str(SPEED_FILE)
    try:
        raw = SPEED_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        raw = ""
    if not raw:
        raw = os.environ.get("VOXWEFT_TTS_SPEED")
        src = "env VOXWEFT_TTS_SPEED"
    if not raw:
        return DEFAULT_SPEED
    try:
        v = float(raw.split()[0])
    except (ValueError, IndexError):
        log.warning("tts speed %r from %s is not a number; using %.2f", raw, src, DEFAULT_SPEED)
        return DEFAULT_SPEED
    if not (MIN_SPEED <= v <= MAX_SPEED):
        c = min(max(v, MIN_SPEED), MAX_SPEED)
        log.warning("tts speed %.3f from %s out of range [%.1f, %.1f]; clamped to %.2f",
                    v, src, MIN_SPEED, MAX_SPEED, c)
        return c
    return v


class WsolaStretch:
    """Streaming WSOLA. Feed float32 chunks with ``process``; call ``flush`` at
    the end of the utterance to emit the tail."""

    def __init__(self, speed: float, sr: int = 48000,
                 grain_ms: float = 40.0, search_ms: float = 10.0):
        self.speed = float(speed)
        self.bypass = abs(self.speed - 1.0) < 1e-3
        self.N = int(round(sr * grain_ms / 1000))
        if self.N % 2:
            self.N += 1
        self.Hs = self.N // 2                      # synthesis hop (output step)
        self.Ha = self.Hs * self.speed             # analysis hop (input step)
        self.D = int(round(sr * search_ms / 1000))
        n = np.arange(self.N, dtype=np.float64)
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * n / self.N)).astype(np.float32)
        self.x = np.zeros(0, dtype=np.float32)     # input, index 0 == absolute self.base
        self.base = 0
        self.k = 0                                 # output grain index
        self.prev_pos = 0                          # input start of previous grain
        self.ola = np.zeros(self.N + self.Hs, dtype=np.float32)
        self.wsum = np.zeros(self.N + self.Hs, dtype=np.float32)
        self.in_total = 0
        self.out_total = 0
        self.finished = False

    # -- helpers -----------------------------------------------------------
    def _append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size:
            self.x = np.concatenate([self.x, chunk])
            self.in_total += chunk.size

    def _avail_end(self) -> int:
        return self.base + self.x.size

    def _get(self, start: int, length: int) -> np.ndarray:
        """Input samples [start, start+length), zero-padded outside the signal."""
        out = np.zeros(length, dtype=np.float32)
        a = max(start, self.base, 0)
        b = min(start + length, self._avail_end())
        if b > a:
            out[a - start:b - start] = self.x[a - self.base:b - self.base]
        return out

    def _add_grain(self, pos: int) -> None:
        self.ola[:self.N] += self._get(pos, self.N) * self.win
        self.wsum[:self.N] += self.win

    def _emit(self, count: int) -> np.ndarray:
        w = self.wsum[:count]
        y = self.ola[:count] / np.maximum(w, 1e-3)
        y[w < 1e-3] = 0.0
        self.ola = np.concatenate([self.ola[count:], np.zeros(count, dtype=np.float32)])
        self.wsum = np.concatenate([self.wsum[count:], np.zeros(count, dtype=np.float32)])
        self.out_total += count
        return y.astype(np.float32)

    def _best(self, lo: int, hi: int, ref: np.ndarray) -> int:
        """Candidate start in [lo, hi] whose first half best matches ``ref``
        (normalised cross-correlation) — the WSOLA alignment step."""
        n = hi - lo + 1
        seg = self._get(lo, n - 1 + self.Hs)
        segs = np.lib.stride_tricks.sliding_window_view(seg, self.Hs)[:n]
        num = segs @ ref
        den = np.linalg.norm(segs, axis=1) * (np.linalg.norm(ref) + 1e-9) + 1e-9
        return lo + int(np.argmax(num / den))

    def _target_out(self) -> int:
        return int(round(self.in_total / self.speed))

    def _trim_history(self) -> None:
        # keep only what future grains / searches can still need
        keep_from = min(self.prev_pos, int(round(self.k * self.Ha)) - self.D) - self.N
        drop = keep_from - self.base
        if drop > 0:
            self.x = self.x[drop:]
            self.base += drop

    # -- public ------------------------------------------------------------
    def process(self, chunk: np.ndarray) -> np.ndarray:
        if self.bypass:
            chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
            self.in_total += chunk.size
            self.out_total += chunk.size
            return chunk
        self._append(chunk)
        outs = []
        while True:
            nominal = int(round(self.k * self.Ha))
            if self.k == 0:
                pos = 0
                if self._avail_end() < self.N:
                    break
            else:
                need = max(nominal + self.D + self.N, self.prev_pos + 2 * self.Hs)
                if self._avail_end() < need:
                    break
                ref = self._get(self.prev_pos + self.Hs, self.Hs)
                pos = self._best(max(0, nominal - self.D), nominal + self.D, ref)
            self._add_grain(pos)
            self.prev_pos = pos
            self.k += 1
            outs.append(self._emit(self.Hs))
        self._trim_history()
        if not outs:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(outs)

    def flush(self) -> np.ndarray:
        """End of utterance: finish the tail so the total output length is
        round(input_length / speed)."""
        if self.finished:
            return np.zeros(0, dtype=np.float32)
        self.finished = True
        if self.bypass:
            return np.zeros(0, dtype=np.float32)
        target = self._target_out()
        outs = []
        guard = 0
        while self.out_total < target and guard < 100000:
            guard += 1
            nominal = int(round(self.k * self.Ha))
            if self.k > 0 and nominal >= self.in_total + self.N // 2:
                break
            if self.k == 0:
                pos = 0
            else:
                ref = self._get(self.prev_pos + self.Hs, self.Hs)
                lo = max(0, nominal - self.D)
                hi = max(lo, min(nominal + self.D, max(self.in_total - 1, 0)))
                pos = self._best(lo, hi, ref)
            self._add_grain(pos)
            self.prev_pos = pos
            self.k += 1
            outs.append(self._emit(min(self.Hs, target - self.out_total)))
        if self.out_total < target:
            outs.append(self._emit(target - self.out_total))
        if not outs:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(outs)
