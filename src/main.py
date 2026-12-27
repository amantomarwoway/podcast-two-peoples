
#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
TEMP = ROOT / "temp"
AUDIO = TEMP / "audio"
SEGMENTS = TEMP / "segments"
OUTPUT = ROOT / "output"
FINAL = OUTPUT / "final_podcast.mp4"

ROHAN_VIDEO = INPUT / "rohan_clip.mp4"
TARUN_VIDEO = INPUT / "tarun_clip.mp4"
SCRIPT = INPUT / "rohan_tarun_speech.txt"

WAV2LIP_DIR = ROOT / "Wav2Lip"
WAV2LIP_CHECKPOINT = WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"
WAV2LIP_FACE_MODEL = (
    WAV2LIP_DIR / "face_detection" / "detection" / "sfd" / "s3fd.pth"
)

FPS = 25
WIDTH = 1280
HEIGHT = 720
SAMPLE_RATE = 24000
TRANSITION = 0.35

VOICES = {
    "rohan": {"voice": "hm_psi", "speed": 0.93},
    "tarun": {"voice": "hm_omega", "speed": 1.08},
}

PIPELINE = None


def run(command: list[str], label: str) -> None:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"{label} failed:\n{result.stderr[-7000:]}"
        )


def duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)

    value = float(result.stdout.strip())
    if value <= 0:
        raise RuntimeError(f"Invalid duration: {path}")
    return value


def validate_inputs() -> None:
    for path in (ROHAN_VIDEO, TARUN_VIDEO, SCRIPT):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required input missing: {path}")

    for path in (WAV2LIP_CHECKPOINT, WAV2LIP_FACE_MODEL):
        if not path.is_file():
            raise FileNotFoundError(
                f"Wav2Lip model missing: {path}"
            )

    for path in (ROHAN_VIDEO, TARUN_VIDEO):
        run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json", str(path),
            ],
            f"Video validation: {path.name}",
        )


def parse_script() -> list[dict[str, str]]:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    turns = []
    current_speaker = None
    current_lines = []

    def flush():
        body = " ".join(" ".join(current_lines).split()).strip()

        if current_speaker and body:
            turns.append({
                "speaker": current_speaker,
                "text": body,
            })

        current_lines.clear()

    # Supports English/Hindi labels and optional line numbering.
    # Examples:
    # Rohan:
    # Tarun:
    # रोहन:
    # तरुण:
    # 1. रोहन:
    # 2. Rohan:
    # ३. तरुण:
    pattern = re.compile(
        r"^\s*(?:(?:\d+|[०-९]+)\s*[.)-]\s*)?"
        r"(Rohan|रोहन|Tarun|तरुण)\s*:\s*(.*?)\s*$",
        re.IGNORECASE,
    )

    for raw in text.replace("\r\n", "\n").splitlines():
        line = raw.strip()

        if not line:
            continue

        match = pattern.match(line)

        if match:
            flush()

            speaker_label = match.group(1).strip().lower()

            if speaker_label in ("rohan", "रोहन"):
                current_speaker = "rohan"
            else:
                current_speaker = "tarun"

            dialogue = match.group(2).strip()

            if dialogue:
                current_lines.append(dialogue)

        elif current_speaker:
            # Continue the previous speaker's dialogue.
            current_lines.append(line)

        else:
            raise ValueError(
                f"Script line must start with a valid speaker label "
                f"(Rohan:/रोहन:/Tarun:/तरुण:): {line}"
            )

    flush()

    if not turns:
        raise ValueError("No dialogue turns found.")

    if not any(t["speaker"] == "rohan" for t in turns):
        raise ValueError("Script has no Rohan dialogue.")

    if not any(t["speaker"] == "tarun" for t in turns):
        raise ValueError("Script has no Tarun dialogue.")

    return turns


def get_kokoro():
    global PIPELINE
    if PIPELINE is None:
        PIPELINE = KPipeline(
            lang_code="h",
            repo_id="hexgrad/Kokoro-82M",
            device="cpu",
        )
    return PIPELINE


def make_speech(text: str, speaker: str, target: Path) -> None:
    config = VOICES[speaker]
    chunks = []

    for result in get_kokoro()(
        text,
        voice=config["voice"],
        speed=config["speed"],
    ):
        audio = getattr(result, "audio", None)
        if audio is None:
            try:
                audio = result[2]
            except (TypeError, IndexError, KeyError):
                continue

        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()

        chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
        if chunk.size:
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError(
            f"Kokoro generated no audio for {speaker}: {text[:100]}"
        )

    combined = np.concatenate(chunks)

    if not np.all(np.isfinite(combined)):
        raise RuntimeError("Kokoro produced invalid audio samples.")

    sf.write(
        str(target),
        combined,
        SAMPLE_RATE,
        subtype="PCM_16",
    )


def make_lipsync(
    speaker: str,
    audio_path: Path,
    output_path: Path,
) -> None:
    source_video = (
        ROHAN_VIDEO if speaker == "rohan" else TARUN_VIDEO
    )

    # Loop the speaker's source clip so it covers the full dialogue turn.
    looped = TEMP / f"{speaker}_loop.mp4"

    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-stream_loop", "-1",
            "-i", str(source_video),
            "-t", f"{duration(audio_path):.4f}",
            "-an",
            "-vf",
            (
                f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
                f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
                f"fps={FPS},setsar=1"
            ),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(looped),
        ],
        f"Preparing {speaker} clip",
    )

    run(
        [
            sys.executable,
            str(WAV2LIP_DIR / "inference.py"),
            "--checkpoint_path", str(WAV2LIP_CHECKPOINT),
            "--face", str(looped),
            "--audio", str(audio_path),
            "--outfile", str(output_path),
            "--pads", "0", "20", "0", "0",
            "--nosmooth",
        ],
        f"Wav2Lip {speaker}",
    )

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Wav2Lip output missing: {output_path}")


def add_zoom_effect(source: Path, target: Path, index: int) -> None:
    # Alternate subtle zoom-in and zoom-out across dialogue turns.
    if index % 2 == 0:
        zoom = (
            "zoompan=z='min(zoom+0.0008,1.08)':"
            "d=1:x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"s={WIDTH}x{HEIGHT}:fps={FPS}"
        )
    else:
        zoom = (
            "zoompan=z='if(eq(on,1),1.08,max(zoom-0.0008,1.0))':"
            "d=1:x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"s={WIDTH}x{HEIGHT}:fps={FPS}"
        )

    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-vf", zoom,
            "-af", "aresample=44100",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            "-ac", "2",
            "-movflags", "+faststart",
            str(target),
        ],
        "Zoom effect",
    )


def assemble_video(clips: list[Path]) -> None:
    if not clips:
        raise RuntimeError("No dialogue clips to assemble.")

    if len(clips) == 1:
        shutil.copy2(clips[0], FINAL)
        return

    lengths = [duration(path) for path in clips]
    transition = min(TRANSITION, min(lengths) / 3)

    inputs = []
    for path in clips:
        inputs.extend(["-i", str(path)])

    filters = []
    for i in range(len(clips)):
        filters.append(
            f"[{i}:v]settb=AVTB,setpts=PTS-STARTPTS[v{i}]"
        )
        filters.append(
            f"[{i}:a]aresample=44100,asetpts=PTS-STARTPTS[a{i}]"
        )

    current_v = "v0"
    current_a = "a0"
    elapsed = lengths[0]

    for i in range(1, len(clips)):
        offset = max(0.0, elapsed - transition)
        next_v = f"vx{i}"
        next_a = f"ax{i}"

        filters.append(
            f"[{current_v}][v{i}]"
            f"xfade=transition=fade:duration={transition}:"
            f"offset={offset:.4f}[{next_v}]"
        )
        filters.append(
            f"[{current_a}][a{i}]"
            f"acrossfade=d={transition}:c1=tri:c2=tri[{next_a}]"
        )

        current_v = next_v
        current_a = next_a
        elapsed += lengths[i] - transition

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{current_v}]",
        "-map", f"[{current_a}]",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-movflags", "+faststart",
        str(FINAL),
    ]

    run(command, "Final video assembly")


def validate_output() -> None:
    if not FINAL.is_file() or FINAL.stat().st_size == 0:
        raise RuntimeError("Final podcast video was not created.")

    run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size",
            "-show_entries", "stream=codec_type,width,height",
            "-of", "json", str(FINAL),
        ],
        "Final output validation",
    )

    print(
        f"[done] {FINAL} | "
        f"{FINAL.stat().st_size / 1024 / 1024:.2f} MB"
    )


def main() -> None:
    for folder in (TEMP, AUDIO, SEGMENTS, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)

    validate_inputs()
    turns = parse_script()

    # Remove only generated temporary files from the previous run.
    for folder in (AUDIO, SEGMENTS):
        for old in folder.iterdir():
            if old.is_file():
                old.unlink()

    rendered = []

    for index, turn in enumerate(turns):
        speaker = turn["speaker"]
        print(
            f"[turn {index + 1}/{len(turns)}] "
            f"{speaker}: {turn['text'][:90]}",
            flush=True,
        )

        audio_path = AUDIO / f"turn_{index:04d}.wav"
        lipsync_path = SEGMENTS / f"lipsync_{index:04d}.mp4"
        zoom_path = SEGMENTS / f"zoom_{index:04d}.mp4"

        make_speech(turn["text"], speaker, audio_path)
        make_lipsync(speaker, audio_path, lipsync_path)
        add_zoom_effect(lipsync_path, zoom_path, index)

        rendered.append(zoom_path)

    assemble_video(rendered)
    validate_output()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[FATAL] {error}", file=sys.stderr, flush=True)
        raise
