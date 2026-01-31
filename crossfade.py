#!/usr/bin/env python3
"""
Seamlessly stitch two interview audio cuts using silence-aware fades.

The process mirrors typical editing steps:
- Find the end of speech in the first cut and the start of speech in the second.
- Extend each marker by up to TIME_GAP seconds of nearby silence if present.
- If silence is available, overlap and fade out/in within a short crossfade.
- Otherwise, apply quick fades and insert a TIME_GAP pause between clips.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

TIME_GAP = 0.5

CROSSFADE_MAX_SECONDS = 1.0
WINDOW_SECONDS = 0.01
SILENCE_THRESHOLD_RATIO = 0.04
QUICK_FADE_SECONDS = TIME_GAP / 2


@dataclasses.dataclass(frozen=True)
class WavData:
    samples: np.ndarray
    nchannels: int
    framerate: int
    nframes: int
    subtype: str
    format: str

    @property
    def duration_seconds(self) -> float:
        if self.framerate == 0:
            return 0.0
        return self.nframes / self.framerate


@dataclasses.dataclass(frozen=True)
class TransitionPlan:
    mode: str
    overlap_frames: int
    fade_out_frames: int
    fade_in_frames: int
    gap_frames: int


def read_wav(path: pathlib.Path) -> WavData:
    info = sf.info(str(path))
    if info.format != "WAV":
        raise ValueError(f"Input file must be WAV: {path} ({info.format})")

    samples, framerate = librosa.load(str(path), sr=None, mono=False)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[np.newaxis, :]

    nframes = samples.shape[1]
    nchannels = samples.shape[0]

    return WavData(
        samples=samples,
        nchannels=nchannels,
        framerate=framerate,
        nframes=nframes,
        subtype=info.subtype,
        format=info.format,
    )


def write_wav(path: pathlib.Path, wav_data: WavData, samples: np.ndarray) -> None:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        samples_to_write = samples
    else:
        samples_to_write = samples.T

    samples_to_write = np.clip(samples_to_write, -1.0, 1.0)
    sf.write(
        str(path),
        samples_to_write,
        wav_data.framerate,
        subtype=wav_data.subtype,
        format=wav_data.format,
    )


def ensure_same_format(left: WavData, right: WavData) -> None:
    if left.nchannels != right.nchannels or left.framerate != right.framerate:
        raise ValueError("Input WAV files must match in channels and sample rate.")
    if left.subtype != right.subtype:
        raise ValueError("Input WAV files must match in sample subtype/bit depth.")
    if left.format != right.format:
        raise ValueError("Input WAV files must match in container format.")


def find_non_silent_bounds(
    samples: np.ndarray,
    framerate: int,
    window_seconds: float,
    threshold_ratio: float,
) -> Tuple[Optional[int], Optional[int]]:
    total_frames = samples.shape[1]
    if total_frames == 0 or framerate == 0:
        return None, None

    window_frames = max(1, int(window_seconds * framerate))
    mono = librosa.to_mono(samples)

    remainder = len(mono) % window_frames
    if remainder:
        pad_width = window_frames - remainder
        mono = np.pad(mono, (0, pad_width), mode="constant")

    rms = librosa.feature.rms(
        y=mono,
        frame_length=window_frames,
        hop_length=window_frames,
        center=False,
    )[0]

    if rms.size == 0:
        return None, None

    max_rms = float(rms.max())
    if max_rms == 0.0:
        return None, None

    threshold = max_rms * threshold_ratio
    active_indices = np.where(rms >= threshold)[0]
    if active_indices.size == 0:
        return None, None

    first_non_silent = int(active_indices[0] * window_frames)
    last_non_silent = int(min(total_frames, (active_indices[-1] + 1) * window_frames))
    return first_non_silent, last_non_silent


def compute_markers(
    total_frames: int,
    framerate: int,
    first_non_silent: Optional[int],
    last_non_silent: Optional[int],
) -> Tuple[int, int, int, int]:
    extra_frames = int(TIME_GAP * framerate)

    if last_non_silent is None:
        marker_end = total_frames
        tail_silence = total_frames
    else:
        marker_end = min(total_frames, last_non_silent + extra_frames)
        tail_silence = max(0, marker_end - last_non_silent)

    if first_non_silent is None:
        marker_start = 0
        lead_silence = total_frames
    else:
        marker_start = max(0, first_non_silent - extra_frames)
        lead_silence = max(0, first_non_silent - marker_start)

    return marker_end, marker_start, tail_silence, lead_silence


def apply_fade_in(samples: np.ndarray, fade_frames: int) -> np.ndarray:
    if fade_frames <= 0:
        return samples

    total_frames = samples.shape[1]
    fade_frames = min(fade_frames, total_frames)
    ramp = np.linspace(0.0, 1.0, fade_frames, endpoint=True, dtype=samples.dtype)

    output = samples.copy()
    output[:, :fade_frames] *= ramp
    return output


def apply_fade_out(samples: np.ndarray, fade_frames: int) -> np.ndarray:
    if fade_frames <= 0:
        return samples

    total_frames = samples.shape[1]
    fade_frames = min(fade_frames, total_frames)
    ramp = np.linspace(1.0, 0.0, fade_frames, endpoint=True, dtype=samples.dtype)

    output = samples.copy()
    output[:, total_frames - fade_frames :] *= ramp
    return output


def mix_overlap(
    clip1_tail: np.ndarray,
    clip2_head: np.ndarray,
    overlap_frames: int,
    fade_out_frames: int,
    fade_in_frames: int,
) -> np.ndarray:
    if overlap_frames <= 0:
        return np.zeros_like(clip1_tail[:, :0])

    fade_out_start = max(0, overlap_frames - fade_out_frames)
    gain1 = np.ones(overlap_frames, dtype=clip1_tail.dtype)
    if fade_out_frames > 0:
        gain1[fade_out_start:] = np.linspace(
            1.0, 0.0, overlap_frames - fade_out_start, endpoint=True, dtype=clip1_tail.dtype
        )

    gain2 = np.ones(overlap_frames, dtype=clip2_head.dtype)
    if fade_in_frames > 0:
        gain2[:fade_in_frames] = np.linspace(
            0.0, 1.0, fade_in_frames, endpoint=True, dtype=clip2_head.dtype
        )

    tail = clip1_tail[:, :overlap_frames] * gain1
    head = clip2_head[:, :overlap_frames] * gain2
    mixed = np.clip(tail + head, -1.0, 1.0)
    return mixed


def stitch_clips(
    clip1: np.ndarray,
    clip2: np.ndarray,
    framerate: int,
    tail_silence_frames: int,
    lead_silence_frames: int,
) -> Tuple[np.ndarray, TransitionPlan]:
    clip1_frames = clip1.shape[1]
    clip2_frames = clip2.shape[1]

    if clip1_frames == 0:
        return clip2, TransitionPlan("passthrough", 0, 0, 0, 0)
    if clip2_frames == 0:
        return clip1, TransitionPlan("passthrough", 0, 0, 0, 0)

    overlap_frames = 0
    if tail_silence_frames > 0 or lead_silence_frames > 0:
        desired_overlap = max(tail_silence_frames, lead_silence_frames)
        desired_overlap = min(desired_overlap, int(CROSSFADE_MAX_SECONDS * framerate))
        overlap_frames = min(desired_overlap, clip1_frames, clip2_frames)

    if overlap_frames > 0:
        fade_out_frames = min(tail_silence_frames, overlap_frames)
        fade_in_frames = min(lead_silence_frames, overlap_frames)

        head_frames = clip1_frames - overlap_frames
        clip1_head = clip1[:, :head_frames]
        clip1_tail = clip1[:, head_frames:]
        clip2_head = clip2[:, :overlap_frames]
        clip2_tail = clip2[:, overlap_frames:]

        mixed = mix_overlap(
            clip1_tail,
            clip2_head,
            overlap_frames,
            fade_out_frames,
            fade_in_frames,
        )
        output = np.concatenate([clip1_head, mixed, clip2_tail], axis=1)
        plan = TransitionPlan(
            mode="crossfade",
            overlap_frames=overlap_frames,
            fade_out_frames=fade_out_frames,
            fade_in_frames=fade_in_frames,
            gap_frames=0,
        )
        return output, plan

    fade_frames = min(int(QUICK_FADE_SECONDS * framerate), clip1_frames, clip2_frames)
    clip1_faded = apply_fade_out(clip1, fade_frames)
    clip2_faded = apply_fade_in(clip2, fade_frames)
    gap_frames = int(TIME_GAP * framerate)
    silence_gap = np.zeros((clip1.shape[0], gap_frames), dtype=clip1.dtype)
    output = np.concatenate([clip1_faded, silence_gap, clip2_faded], axis=1)
    plan = TransitionPlan(
        mode="gap",
        overlap_frames=0,
        fade_out_frames=fade_frames,
        fade_in_frames=fade_frames,
        gap_frames=gap_frames,
    )
    return output, plan


def format_time(frames: int, framerate: int) -> str:
    if framerate == 0:
        return "0.000"
    return f"{frames / framerate:.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch two WAV cuts using silence-aware crossfades."
    )
    parser.add_argument("from_wav", type=pathlib.Path, help="Path to the cut to transition from.")
    parser.add_argument("to_wav", type=pathlib.Path, help="Path to the cut to transition into.")
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("stitched.wav"),
        help="Output WAV file path.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=WINDOW_SECONDS,
        help="Analysis window size in seconds for RMS scanning.",
    )
    parser.add_argument(
        "--threshold-ratio",
        type=float,
        default=SILENCE_THRESHOLD_RATIO,
        help="Silence threshold as a ratio of max RMS.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    wav_from = read_wav(args.from_wav)
    wav_to = read_wav(args.to_wav)

    try:
        ensure_same_format(wav_from, wav_to)
    except ValueError as exc:
        print(f"Format error: {exc}", file=sys.stderr)
        return 2

    from_bounds = find_non_silent_bounds(
        wav_from.samples,
        wav_from.framerate,
        args.window_seconds,
        args.threshold_ratio,
    )
    to_bounds = find_non_silent_bounds(
        wav_to.samples,
        wav_to.framerate,
        args.window_seconds,
        args.threshold_ratio,
    )

    marker_end, _, tail_silence, _ = compute_markers(
        wav_from.nframes,
        wav_from.framerate,
        first_non_silent=from_bounds[0],
        last_non_silent=from_bounds[1],
    )
    _, marker_start, _, lead_silence = compute_markers(
        wav_to.nframes,
        wav_to.framerate,
        first_non_silent=to_bounds[0],
        last_non_silent=to_bounds[1],
    )

    clip1 = wav_from.samples[:, :marker_end]
    clip2 = wav_to.samples[:, marker_start:]

    stitched, plan = stitch_clips(
        clip1,
        clip2,
        wav_from.framerate,
        tail_silence,
        lead_silence,
    )

    write_wav(args.output, wav_from, stitched)

    print("Stitch complete.")
    print(f"From cut duration: {wav_from.duration_seconds:.3f}s")
    print(f"To cut duration: {wav_to.duration_seconds:.3f}s")
    if from_bounds[0] is not None and from_bounds[1] is not None:
        print(
            "From cut non-silent bounds:"
            f" {format_time(from_bounds[0], wav_from.framerate)}s"
            f" to {format_time(from_bounds[1], wav_from.framerate)}s"
        )
    if to_bounds[0] is not None and to_bounds[1] is not None:
        print(
            "To cut non-silent bounds:"
            f" {format_time(to_bounds[0], wav_to.framerate)}s"
            f" to {format_time(to_bounds[1], wav_to.framerate)}s"
        )
    print(f"From marker end: {format_time(marker_end, wav_from.framerate)}s")
    print(f"To marker start: {format_time(marker_start, wav_to.framerate)}s")
    print(
        "Transition plan:"
        f" mode={plan.mode},"
        f" overlap={format_time(plan.overlap_frames, wav_from.framerate)}s,"
        f" fade_out={format_time(plan.fade_out_frames, wav_from.framerate)}s,"
        f" fade_in={format_time(plan.fade_in_frames, wav_from.framerate)}s,"
        f" gap={format_time(plan.gap_frames, wav_from.framerate)}s"
    )
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
