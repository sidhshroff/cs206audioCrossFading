# cs206audioCrossFading
Implementing an audio splicing algorithm that seamlessly brings together two audio clips from an interview.

## Usage

This repository includes a `crossfade.py` script that:
- Detects the end of speech in the "from" cut and the start of speech in the "to" cut.
- Extends each marker by up to TIME_GAP seconds of nearby silence if present.
- If silence is available, overlaps and crossfades within a short window.
- Otherwise, applies quick fades and inserts a TIME_GAP pause between clips.

## Installation

```bash
python3 -m pip install -r requirements.txt
```

### Example

```bash
python3 crossfade.py "from.wav" "to.wav" -o "stitched.wav"
```

The script expects WAV PCM files with matching sample rate, channels, and bit depth.

You can adjust silence detection with:

```bash
python3 crossfade.py "from.wav" "to.wav" \
  --window-seconds 0.01 \
  --threshold-ratio 0.04
```
