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
import audioop
import dataclasses
import math
import pathlib
import sys
import wave
from typing import Optional, Tuple

TIME_GAP = 0.5

CROSSFADE_MAX_SECONDS = 1.0
WINDOW_SECONDS = 0.01
SILENCE_THRESHOLD_RATIO = 0.04
QUICK_FADE_SECONDS = TIME_GAP / 2


@dataclasses.dataclass(frozen=True)
class WavData:
    frames: bytes
    nchannels: int
    sampwidth: int
    framerate: int
    nframes: int
    comptype: str
    compname: str

    @property
    def frame_size(self) -> int:
        return self.nchannels * self.sampwidth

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
    with wave.open(str(path), "rb") as wav_file:
        nchannels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        framerate = wav_file.getframerate()
        nframes = wav_file.getnframes()
        comptype = wav_file.getcomptype()
        compname = wav_file.getcompname()
        frames = wav_file.readframes(nframes)
    return WavData(
        frames=frames,
        nchannels=nchannels,
        sampwidth=sampwidth,
        framerate=framerate,
        nframes=nframes,
        comptype=comptype,
        compname=compname,
    )


def write_wav(path: pathlib.Path, wav_data: WavData, frames: bytes) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(wav_data.nchannels)
        wav_file.setsampwidth(wav_data.sampwidth)
        wav_file.setframerate(wav_data.framerate)
        wav_file.setcomptype(wav_data.comptype, wav_data.compname)
        wav_file.writeframes(frames)


def ensure_same_format(left: WavData, right: WavData) -> None:
    if (
        left.nchannels != right.nchannels
        or left.sampwidth != right.sampwidth
        or left.framerate != right.framerate
        or left.comptype != right.comptype
    ):
        raise ValueError(
            "Input WAV files must match in channels, sample width, frame rate, and compression."
        )


def find_non_silent_bounds(
    frames: bytes,
    wav_data: WavData,
    window_seconds: float,
    threshold_ratio: float,
) -> Tuple[Optional[int], Optional[int]]:
    total_frames = wav_data.nframes
    frame_size = wav_data.frame_size
    window_frames = max(1, int(window_seconds * wav_data.framerate))

    rms_values = []
    max_rms = 0
    for start in range(0, total_frames, window_frames):
        end = min(total_frames, start + window_frames)
        chunk = frames[start * frame_size : end * frame_size]
        rms = audioop.rms(chunk, wav_data.sampwidth) if chunk else 0
        rms_values.append(rms)
        if rms > max_rms:
            max_rms = rms

    if max_rms == 0:
        return None, None

    threshold = max_rms * threshold_ratio

    first_non_silent = None
    for index, rms in enumerate(rms_values):
        if rms >= threshold:
            first_non_silent = index * window_frames
            break

    last_non_silent = None
    for index in range(len(rms_values) - 1, -1, -1):
        if rms_values[index] >= threshold:
            last_non_silent = min(total_frames, (index + 1) * window_frames)
            break

    if first_non_silent is None or last_non_silent is None:
        return None, None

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


def fade_in_gain(index: int, total_frames: int) -> float:
    if total_frames <= 1:
        return 1.0
    return index / (total_frames - 1)


def fade_out_gain(index: int, total_frames: int) -> float:
    if total_frames <= 1:
        return 0.0
    return (total_frames - 1 - index) / (total_frames - 1)


def apply_fade_in(
    frames: bytes,
    fade_frames: int,
    sampwidth: int,
    channels: int,
) -> bytes:
    if fade_frames <= 0:
        return frames

    frame_size = sampwidth * channels
    total_frames = len(frames) // frame_size
    fade_frames = min(fade_frames, total_frames)

    output = bytearray()
    for index in range(fade_frames):
        gain = fade_in_gain(index, fade_frames)
        frame = frames[index * frame_size : (index + 1) * frame_size]
        output.extend(audioop.mul(frame, sampwidth, gain))

    output.extend(frames[fade_frames * frame_size :])
    return bytes(output)


def apply_fade_out(
    frames: bytes,
    fade_frames: int,
    sampwidth: int,
    channels: int,
) -> bytes:
    if fade_frames <= 0:
        return frames

    frame_size = sampwidth * channels
    total_frames = len(frames) // frame_size
    fade_frames = min(fade_frames, total_frames)
    fade_start = (total_frames - fade_frames) * frame_size

    output = bytearray(frames[:fade_start])
    for index in range(fade_frames):
        gain = fade_out_gain(index, fade_frames)
        start = fade_start + index * frame_size
        frame = frames[start : start + frame_size]
        output.extend(audioop.mul(frame, sampwidth, gain))

    return bytes(output)


def mix_overlap(
    clip1_tail: bytes,
    clip2_head: bytes,
    overlap_frames: int,
    fade_out_frames: int,
    fade_in_frames: int,
    sampwidth: int,
    channels: int,
) -> bytes:
    frame_size = sampwidth * channels
    output = bytearray()
    fade_out_start = max(0, overlap_frames - fade_out_frames)

    for index in range(overlap_frames):
        frame1 = clip1_tail[index * frame_size : (index + 1) * frame_size]
        frame2 = clip2_head[index * frame_size : (index + 1) * frame_size]

        gain1 = 1.0
        if fade_out_frames > 0 and index >= fade_out_start:
            gain1 = fade_out_gain(index - fade_out_start, fade_out_frames)

        gain2 = 1.0
        if fade_in_frames > 0 and index < fade_in_frames:
            gain2 = fade_in_gain(index, fade_in_frames)

        if gain1 != 1.0:
            frame1 = audioop.mul(frame1, sampwidth, gain1)
        if gain2 != 1.0:
            frame2 = audioop.mul(frame2, sampwidth, gain2)

        output.extend(audioop.add(frame1, frame2, sampwidth))

    return bytes(output)


def stitch_clips(
    clip1: bytes,
    clip2: bytes,
    framerate: int,
    sampwidth: int,
    channels: int,
    tail_silence_frames: int,
    lead_silence_frames: int,
) -> Tuple[bytes, TransitionPlan]:
    frame_size = sampwidth * channels
    clip1_frames = len(clip1) // frame_size
    clip2_frames = len(clip2) // frame_size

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
        clip1_head = clip1[: head_frames * frame_size]
        clip1_tail = clip1[head_frames * frame_size :]
        clip2_head = clip2[: overlap_frames * frame_size]
        clip2_tail = clip2[overlap_frames * frame_size :]

        mixed = mix_overlap(
            clip1_tail,
            clip2_head,
            overlap_frames,
            fade_out_frames,
            fade_in_frames,
            sampwidth,
            channels,
        )
        output = clip1_head + mixed + clip2_tail
        plan = TransitionPlan(
            mode="crossfade",
            overlap_frames=overlap_frames,
            fade_out_frames=fade_out_frames,
            fade_in_frames=fade_in_frames,
            gap_frames=0,
        )
        return output, plan

    fade_frames = min(int(QUICK_FADE_SECONDS * framerate), clip1_frames, clip2_frames)
    clip1_faded = apply_fade_out(clip1, fade_frames, sampwidth, channels)
    clip2_faded = apply_fade_in(clip2, fade_frames, sampwidth, channels)
    gap_frames = int(TIME_GAP * framerate)
    silence_gap = b"\x00" * (gap_frames * frame_size)
    output = clip1_faded + silence_gap + clip2_faded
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
        wav_from.frames,
        wav_from,
        args.window_seconds,
        args.threshold_ratio,
    )
    to_bounds = find_non_silent_bounds(
        wav_to.frames,
        wav_to,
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

    clip1 = wav_from.frames[: marker_end * wav_from.frame_size]
    clip2 = wav_to.frames[marker_start * wav_to.frame_size :]

    stitched, plan = stitch_clips(
        clip1,
        clip2,
        wav_from.framerate,
        wav_from.sampwidth,
        wav_from.nchannels,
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
