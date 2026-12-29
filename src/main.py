#!/usr/bin/env python3
"""Two-speaker podcast renderer with phased TTS, lip-sync, zoom and visual effects."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro import KPipeline


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
TEMP = ROOT / "temp"
CACHE = TEMP / "cache"

AUDIO_CACHE = CACHE / "audio"
LIPSYNC_CACHE = CACHE / "lipsync"

SEGMENTS = TEMP / "segments"
ZOOM_SEGMENTS = TEMP / "zoom_segments"

OUTPUT = ROOT / "output"
FINAL = OUTPUT / "final_podcast.mp4"
BASE_VIDEO = TEMP / "podcast_before_zoom.mp4"
CONCAT_LIST = TEMP / "zoom_concat.txt"

ROHAN_VIDEO = INPUT / "rohan_clip.mp4"
TARUN_VIDEO = INPUT / "tarun_clip.mp4"
SCRIPT = INPUT / "rohan_tarun_speech.txt"

WAV2LIP_DIR = ROOT / "Wav2Lip"
WAV2LIP_CHECKPOINT = (
    WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"
)
WAV2LIP_FACE_MODEL = (
    WAV2LIP_DIR / "face_detection" / "detection" / "sfd" / "s3fd.pth"
)

FPS = 25
WIDTH = 1280
HEIGHT = 720
SAMPLE_RATE = 24000

TRANSITION = 0.35
ZOOM_INTERVAL = 60.0
ZOOM_AMOUNT = 1.08
ZOOM_SPEED = 0.00002

# Bump version so previous start-from-zero lip-sync cache is not reused.
CACHE_VERSION = "podcast-phased-cache-v5-offset-effects"
KOKORO_MODEL = "hexgrad/Kokoro-82M"
WAV2LIP_MODEL = "wav2lip_gan"

VOICES = {
    "rohan": {"voice": "hm_psi", "speed": 0.93},
    "tarun": {"voice": "hm_omega", "speed": 1.08},
}

PIPELINE = None
_HASH_CACHE: dict[str, str] = {}


def log(message: str) -> None:
    print(message, flush=True)


def run(command: list[str], label: str) -> None:
    log(f"[{label}] running")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode}):\n"
            f"STDOUT:\n{result.stdout[-5000:]}\n"
            f"STDERR:\n{result.stderr[-7000:]}"
        )


def file_sha256(path: Path) -> str:
    key = str(path.resolve())

    if key not in _HASH_CACHE:
        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        _HASH_CACHE[key] = digest.hexdigest()

    return _HASH_CACHE[key]


def signature(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        encoded.encode("utf-8")
    ).hexdigest()


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration,size",
            "-show_entries", "stream=codec_type,width,height",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"ffprobe failed for {path}: {result.stderr[-3000:]}"
        )

    return json.loads(result.stdout)


def duration(path: Path) -> float:
    data = probe(path)
    value = float(
        data.get("format", {}).get("duration", 0) or 0
    )

    if value <= 0:
        raise RuntimeError(f"Invalid media duration: {path}")

    return value


def valid_media(
    path: Path,
    require_video: bool = False,
    require_audio: bool = False,
    expected_duration: float | None = None,
) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False

    try:
        data = probe(path)
        streams = data.get("streams", [])
        types = {
            stream.get("codec_type")
            for stream in streams
        }

        if require_video and "video" not in types:
            return False

        if require_audio and "audio" not in types:
            return False

        actual = float(
            data.get("format", {}).get("duration", 0) or 0
        )

        if actual <= 0:
            return False

        if (
            expected_duration is not None
            and actual < expected_duration - 0.75
        ):
            return False

        return True

    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
        RuntimeError,
    ):
        return False


def cache_sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def cache_hit(
    path: Path,
    sig: str,
    *,
    require_video: bool = False,
    require_audio: bool = False,
    expected_duration: float | None = None,
) -> bool:
    meta_path = cache_sidecar(path)

    if not path.is_file() or not meta_path.is_file():
        return False

    try:
        meta = json.loads(
            meta_path.read_text(encoding="utf-8")
        )

        return (
            meta.get("signature") == sig
            and meta.get("sha256") == file_sha256(path)
            and valid_media(
                path,
                require_video,
                require_audio,
                expected_duration,
            )
        )

    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ):
        return False


def write_cache_metadata(path: Path, sig: str) -> None:
    meta_path = cache_sidecar(path)
    temp_meta = meta_path.with_suffix(
        meta_path.suffix + ".tmp"
    )

    temp_meta.write_text(
        json.dumps(
            {
                "version": CACHE_VERSION,
                "signature": sig,
                "sha256": file_sha256(path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    temp_meta.replace(meta_path)


def validate_inputs() -> None:
    required = (
        ROHAN_VIDEO,
        TARUN_VIDEO,
        SCRIPT,
        WAV2LIP_CHECKPOINT,
        WAV2LIP_FACE_MODEL,
    )

    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required file missing or empty: {path}"
            )

    for path in (ROHAN_VIDEO, TARUN_VIDEO):
        run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json",
                str(path),
            ],
            f"Validate {path.name}",
        )


def parse_script() -> list[dict[str, str]]:
    source = SCRIPT.read_text(encoding="utf-8-sig")
    turns: list[dict[str, str]] = []

    speaker: str | None = None
    lines: list[str] = []

    def flush() -> None:
        body = " ".join(" ".join(lines).split()).strip()

        if speaker and body:
            turns.append({
                "speaker": speaker,
                "text": body,
            })

        lines.clear()

    pattern = re.compile(
        r"^\s*(?:(?:\d+|[०-९]+)\s*[.)-]\s*)?"
        r"(Rohan|रोहन|Tarun|तरुण)\s*:\s*(.*?)\s*$",
        re.IGNORECASE,
    )

    for raw in source.replace("\r\n", "\n").splitlines():
        line = raw.strip()

        if not line:
            continue

        match = pattern.match(line)

        if match:
            flush()

            label = match.group(1).lower()

            speaker = (
                "rohan"
                if label in ("rohan", "रोहन")
                else "tarun"
            )

            if match.group(2).strip():
                lines.append(match.group(2).strip())

        elif speaker:
            lines.append(line)

        else:
            raise ValueError(
                f"Dialogue line has no valid speaker label: {line}"
            )

    flush()

    if not turns:
        raise ValueError("No dialogue turns found in speech file.")

    for required in ("rohan", "tarun"):
        if not any(
            turn["speaker"] == required
            for turn in turns
        ):
            raise ValueError(
                f"Script has no {required.title()} dialogue."
            )

    return turns


def get_kokoro():
    global PIPELINE

    if PIPELINE is None:
        PIPELINE = KPipeline(
            lang_code="h",
            repo_id=KOKORO_MODEL,
            device="cpu",
        )

    return PIPELINE


# ============================================================
# PHASE 1: GENERATE ALL DIALOGUE AUDIO
# ============================================================

def tts_signature(text: str, speaker: str) -> str:
    voice = VOICES[speaker]

    return signature({
        "cache_version": CACHE_VERSION,
        "kind": "kokoro-tts",
        "text": " ".join(text.split()),
        "speaker": speaker,
        "voice": voice["voice"],
        "speed": voice["speed"],
        "model": KOKORO_MODEL,
        "sample_rate": SAMPLE_RATE,
    })


def synthesize_speech(
    text: str,
    speaker: str,
    target: Path,
) -> None:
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

        chunk = np.asarray(
            audio,
            dtype=np.float32,
        ).reshape(-1)

        if chunk.size:
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError(
            f"Kokoro generated no audio for {speaker}: {text[:100]}"
        )

    combined = np.concatenate(chunks)

    if not np.all(np.isfinite(combined)):
        raise RuntimeError(
            "Kokoro generated invalid audio samples."
        )

    target.parent.mkdir(parents=True, exist_ok=True)

    temp_path = target.with_name(
        target.stem + ".tmp.wav"
    )

    sf.write(
        str(temp_path),
        combined,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    if not valid_media(temp_path, require_audio=True):
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Generated TTS audio failed validation: {target}"
        )

    temp_path.replace(target)


def get_speech(text: str, speaker: str) -> Path:
    sig = tts_signature(text, speaker)
    target = AUDIO_CACHE / f"{sig}.wav"

    if cache_hit(target, sig, require_audio=True):
        log(
            f"[tts-cache] HIT speaker={speaker} "
            f"key={sig[:12]}"
        )
        return target

    log(
        f"[tts-cache] MISS speaker={speaker}; "
        "generating Kokoro speech"
    )

    target.unlink(missing_ok=True)
    cache_sidecar(target).unlink(missing_ok=True)

    synthesize_speech(text, speaker, target)
    write_cache_metadata(target, sig)

    return target


def generate_all_audio(
    turns: list[dict[str, str]],
) -> list[Path]:
    log("")
    log("=" * 60)
    log("PHASE 1/4: GENERATING ALL DIALOGUE AUDIO")
    log("=" * 60)

    audio_files: list[Path] = []

    for index, turn in enumerate(turns):
        speaker = turn["speaker"]

        log(
            f"[TTS {index + 1}/{len(turns)}] "
            f"{speaker}: {turn['text'][:90]}"
        )

        audio_path = get_speech(
            turn["text"],
            speaker,
        )

        audio_files.append(audio_path)

    log(
        f"[PHASE 1 COMPLETE] "
        f"{len(audio_files)} dialogue audio files ready."
    )

    return audio_files


# ============================================================
# PHASE 2: GENERATE ALL LIP-SYNC VIDEOS
# ============================================================

def lipsync_signature(
    speaker: str,
    audio_path: Path,
    source_offset_frames: int = 0,
) -> str:
    source_video = (
        ROHAN_VIDEO
        if speaker == "rohan"
        else TARUN_VIDEO
    )

    target_face_side = (
        "right"
        if speaker == "rohan"
        else "left"
    )

    return signature({
        "cache_version": CACHE_VERSION,
        "kind": "wav2lip",
        "audio_sha256": file_sha256(audio_path),
        "speaker": speaker,
        "speaker_clip_sha256": file_sha256(source_video),
        "checkpoint_sha256": file_sha256(WAV2LIP_CHECKPOINT),
        "face_detector_sha256": file_sha256(WAV2LIP_FACE_MODEL),
        "model": WAV2LIP_MODEL,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "pads": [0, 0, 0, 0],
        "target_face_side": target_face_side,
        "face_selection": "two-highest-confidence-horizontal-v1",
        "source_offset_frames": int(source_offset_frames),
        "nosmooth": True,
    })


def make_lipsync(
    speaker: str,
    audio_path: Path,
) -> Path:
    """Legacy single-task helper. The active pipeline uses wav2lip_batch.py."""

    source_video = (
        ROHAN_VIDEO
        if speaker == "rohan"
        else TARUN_VIDEO
    )

    sig = lipsync_signature(
        speaker,
        audio_path,
        0,
    )

    output_path = LIPSYNC_CACHE / f"{sig}.mp4"
    expected = duration(audio_path)

    if cache_hit(
        output_path,
        sig,
        require_video=True,
        require_audio=True,
        expected_duration=expected,
    ):
        log(
            f"[lipsync-cache] HIT speaker={speaker} "
            f"key={sig[:12]}"
        )
        return output_path

    log(
        f"[lipsync-cache] MISS speaker={speaker}; "
        "running legacy Wav2Lip helper"
    )

    LIPSYNC_CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    looped = TEMP / f"{speaker}_loop_{sig[:12]}.mp4"
    temporary_output = (
        LIPSYNC_CACHE / f"{sig}.building.mp4"
    )

    temporary_output.unlink(missing_ok=True)
    looped.unlink(missing_ok=True)

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-stream_loop", "-1",
            "-i", str(source_video),
            "-t", f"{expected:.4f}",
            "-an",
            "-vf",
            (
                f"scale={WIDTH}:{HEIGHT}:"
                "force_original_aspect_ratio=decrease,"
                f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
                f"fps={FPS},setsar=1"
            ),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(looped),
        ],
        f"Prepare {speaker} source clip",
    )

    try:
        run(
            [
                sys.executable,
                str(WAV2LIP_DIR / "inference.py"),
                "--checkpoint_path",
                str(WAV2LIP_CHECKPOINT),
                "--face",
                str(looped),
                "--audio",
                str(audio_path),
                "--outfile",
                str(temporary_output),
                "--pads", "0", "0", "0", "0",
                "--nosmooth",
            ],
            f"Wav2Lip {speaker}",
        )

        if not valid_media(
            temporary_output,
            require_video=True,
            require_audio=True,
            expected_duration=expected,
        ):
            raise RuntimeError(
                "Wav2Lip output failed media/duration validation: "
                f"{temporary_output}"
            )

        temporary_output.replace(output_path)
        write_cache_metadata(output_path, sig)

    finally:
        looped.unlink(missing_ok=True)
        temporary_output.unlink(missing_ok=True)

    return output_path


def generate_all_lipsync(
    turns: list[dict[str, str]],
    audio_files: list[Path],
) -> list[Path]:
    log("")
    log("=" * 60)
    log("PHASE 2/4: GENERATING ALL LIP-SYNC VIDEOS")
    log("ONE MODEL LOAD; INDEPENDENT SPEAKER SOURCE OFFSETS")
    log("=" * 60)

    if len(turns) != len(audio_files):
        raise RuntimeError(
            "Dialogue turn count does not match audio file count."
        )

    lipsync_files: list[Path | None] = [None] * len(turns)
    pending_tasks: list[dict[str, Any]] = []

    speaker_offsets = {
        "rohan": 0,
        "tarun": 0,
    }

    source_frame_counts = {
        "rohan": max(1, round(duration(ROHAN_VIDEO) * FPS)),
        "tarun": max(1, round(duration(TARUN_VIDEO) * FPS)),
    }

    for index, (turn, audio_path) in enumerate(
        zip(turns, audio_files)
    ):
        speaker = turn["speaker"]

        if speaker not in speaker_offsets:
            raise ValueError(
                f"Unknown speaker in turn {index + 1}: {speaker}"
            )

        expected = duration(audio_path)
        source_frame_count = source_frame_counts[speaker]

        source_offset_frames = (
            speaker_offsets[speaker] % source_frame_count
        )

        sig = lipsync_signature(
            speaker,
            audio_path,
            source_offset_frames,
        )

        output_path = LIPSYNC_CACHE / f"{sig}.mp4"

        if cache_hit(
            output_path,
            sig,
            require_video=True,
            require_audio=True,
            expected_duration=expected,
        ):
            log(
                f"[lipsync-cache] HIT {index + 1}/{len(turns)} "
                f"speaker={speaker} "
                f"offset={source_offset_frames / FPS:.2f}s "
                f"key={sig[:12]}"
            )

            lipsync_files[index] = output_path

        else:
            source_video = (
                ROHAN_VIDEO
                if speaker == "rohan"
                else TARUN_VIDEO
            )

            looped = TEMP / (
                f"{speaker}_loop_{sig[:12]}.mp4"
            )

            building_output = (
                LIPSYNC_CACHE / f"{sig}.building.mp4"
            )

            looped.unlink(missing_ok=True)
            building_output.unlink(missing_ok=True)

            pending_tasks.append({
                "index": index,
                "speaker": speaker,
                "source_video": str(source_video),
                "audio": str(audio_path),
                "looped": str(looped),
                "building_output": str(building_output),
                "output": str(output_path),
                "signature": sig,
                "expected_duration": expected,
                "source_offset_frames": source_offset_frames,
            })

        # Advance the active speaker even on a cache hit.
        # The other speaker's source position remains unchanged.
        speaker_offsets[speaker] += round(expected * FPS)

    log(
        f"[lipsync] Cache hits: "
        f"{len(turns) - len(pending_tasks)}"
    )

    log(
        f"[lipsync] Pending inference tasks: "
        f"{len(pending_tasks)}"
    )

    if pending_tasks:
        LIPSYNC_CACHE.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest = TEMP / "lipsync_batch_tasks.json"

        manifest.write_text(
            json.dumps(
                pending_tasks,
                indent=2,
            ),
            encoding="utf-8",
        )

        helper = ROOT / "src" / "wav2lip_batch.py"

        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(helper),
                    "--manifest",
                    str(manifest),
                    "--checkpoint",
                    str(WAV2LIP_CHECKPOINT),
                ],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            assert process.stdout is not None

            for line in process.stdout:
                print(line, end="", flush=True)

            return_code = process.wait()

            if return_code != 0:
                raise RuntimeError(
                    "Persistent Wav2Lip batch process failed "
                    f"with exit code {return_code}."
                )

            for task in pending_tasks:
                building_output = Path(
                    task["building_output"]
                )

                output_path = Path(
                    task["output"]
                )

                expected = float(
                    task["expected_duration"]
                )

                if not valid_media(
                    building_output,
                    require_video=True,
                    require_audio=True,
                    expected_duration=expected,
                ):
                    raise RuntimeError(
                        "Wav2Lip output failed validation: "
                        f"{building_output}"
                    )

                building_output.replace(output_path)

                write_cache_metadata(
                    output_path,
                    task["signature"],
                )

                lipsync_files[int(task["index"])] = (
                    output_path
                )

        finally:
            manifest.unlink(missing_ok=True)

            for task in pending_tasks:
                Path(task["looped"]).unlink(
                    missing_ok=True
                )

                Path(task["building_output"]).unlink(
                    missing_ok=True
                )

    if any(path is None for path in lipsync_files):
        raise RuntimeError(
            "One or more dialogue lip-sync outputs are missing."
        )

    completed = [
        path
        for path in lipsync_files
        if path is not None
    ]

    if len(completed) != len(turns):
        raise RuntimeError(
            "Final lip-sync output count does not match dialogue count."
        )

    log(
        f"[PHASE 2 COMPLETE] "
        f"{len(completed)} lip-sync videos ready."
    )

    return completed


# ============================================================
# ASSEMBLE ALL DIALOGUE BEFORE ZOOM
# ============================================================

def calculate_transition_duration(clips: list[Path]) -> float:
    if len(clips) < 2:
        return 0.0

    lengths = [
        duration(path)
        for path in clips
    ]

    return min(
        TRANSITION,
        min(lengths) / 3.0,
    )


def assemble_video(clips: list[Path]) -> None:
    if not clips:
        raise RuntimeError(
            "No dialogue clips to assemble."
        )

    if len(clips) == 1:
        shutil.copy2(clips[0], BASE_VIDEO)
        return

    lengths = [
        duration(path)
        for path in clips
    ]

    transition = min(
        TRANSITION,
        min(lengths) / 3.0,
    )

    inputs: list[str] = []

    for path in clips:
        inputs.extend([
            "-i",
            str(path),
        ])

    filters = []

    for index in range(len(clips)):
        filters.append(
            f"[{index}:v]"
            "settb=AVTB,setpts=PTS-STARTPTS"
            f"[v{index}]"
        )

        filters.append(
            f"[{index}:a]"
            "aresample=44100,asetpts=PTS-STARTPTS"
            f"[a{index}]"
        )

    current_v = "v0"
    current_a = "a0"
    elapsed = lengths[0]

    for index in range(1, len(clips)):
        offset = max(
            0.0,
            elapsed - transition,
        )

        next_v = f"vx{index}"
        next_a = f"ax{index}"

        filters.append(
            f"[{current_v}][v{index}]"
            f"xfade=transition=fade:"
            f"duration={transition}:"
            f"offset={offset:.4f}"
            f"[{next_v}]"
        )

        filters.append(
            f"[{current_a}][a{index}]"
            f"acrossfade=d={transition}:"
            "c1=tri:c2=tri"
            f"[{next_a}]"
        )

        current_v = next_v
        current_a = next_a

        elapsed += lengths[index] - transition

    BASE_VIDEO.unlink(missing_ok=True)

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            *inputs,
            "-filter_complex",
            ";".join(filters),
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
            str(BASE_VIDEO),
        ],
        "Assemble complete dialogue video",
    )

    if not valid_media(
        BASE_VIDEO,
        require_video=True,
        require_audio=True,
    ):
        raise RuntimeError(
            "Pre-zoom assembled video is invalid."
        )


# ============================================================
# PHASE 3: APPLY ZOOM ONCE PER 60-SECOND SEGMENT
# ============================================================

def add_zoom_effect(
    source: Path,
    target: Path,
    index: int,
    start: float,
    length: float,
) -> None:
    if index % 2 == 0:
        zoom = (
            f"zoompan=z='min(zoom+{ZOOM_SPEED},{ZOOM_AMOUNT})':"
            "d=1:"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"s={WIDTH}x{HEIGHT}:fps={FPS}"
        )
    else:
        zoom = (
            f"zoompan=z='if(eq(on,1),{ZOOM_AMOUNT},"
            f"max(zoom-{ZOOM_SPEED},1.0))':"
            "d=1:"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"s={WIDTH}x{HEIGHT}:fps={FPS}"
        )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(source),
            "-ss", f"{start:.4f}",
            "-t", f"{length:.4f}",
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
        f"Zoom segment {index + 1}",
    )

    if not valid_media(
        target,
        require_video=True,
        require_audio=True,
    ):
        raise RuntimeError(
            f"Zoom segment failed validation: {target}"
        )


def concat_zoom_segments(
    segments: list[Path],
) -> None:
    if not segments:
        raise RuntimeError(
            "No zoom segments were generated."
        )

    def escape_concat_path(path: Path) -> str:
        return str(path.resolve()).replace(
            "'",
            "'\\''",
        )

    CONCAT_LIST.write_text(
        "".join(
            f"file '{escape_concat_path(path)}'\n"
            for path in segments
        ),
        encoding="utf-8",
    )

    FINAL.unlink(missing_ok=True)

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "concat",
            "-safe", "0",
            "-i", str(CONCAT_LIST),
            "-c", "copy",
            "-movflags", "+faststart",
            str(FINAL),
        ],
        "Join all 60-second zoom segments",
    )


def apply_zoom_every_minute() -> None:
    log("")
    log("=" * 60)
    log("PHASE 3/4: APPLYING ZOOM EVERY 60 SECONDS")
    log("=" * 60)

    if not valid_media(
        BASE_VIDEO,
        require_video=True,
        require_audio=True,
    ):
        raise RuntimeError(
            "Cannot apply zoom: assembled base video is invalid."
        )

    total_duration = duration(BASE_VIDEO)

    total_segments = math.ceil(
        total_duration / ZOOM_INTERVAL
    )

    log(
        f"[zoom] Total video duration: "
        f"{total_duration:.2f} seconds"
    )

    log(
        f"[zoom] Creating {total_segments} "
        f"segments of up to {ZOOM_INTERVAL:.0f} seconds."
    )

    if ZOOM_SEGMENTS.exists():
        shutil.rmtree(ZOOM_SEGMENTS)

    ZOOM_SEGMENTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    rendered_segments: list[Path] = []

    for index in range(total_segments):
        start = index * ZOOM_INTERVAL

        segment_length = min(
            ZOOM_INTERVAL,
            total_duration - start,
        )

        if segment_length <= 0:
            continue

        target = (
            ZOOM_SEGMENTS
            / f"zoom_{index:04d}.mp4"
        )

        log(
            f"[zoom {index + 1}/{total_segments}] "
            f"{start:.1f}s - "
            f"{start + segment_length:.1f}s"
        )

        add_zoom_effect(
            BASE_VIDEO,
            target,
            index,
            start,
            segment_length,
        )

        rendered_segments.append(target)

    concat_zoom_segments(
        rendered_segments
    )

    if not valid_media(
        FINAL,
        require_video=True,
        require_audio=True,
        expected_duration=total_duration,
    ):
        raise RuntimeError(
            "Final zoomed video failed validation."
        )

    log(
        "[PHASE 3 COMPLETE] "
        "60-second zoom segments assembled."
    )


# ============================================================
# FINAL VALIDATION AND MAIN
# ============================================================

def validate_output() -> None:
    if not valid_media(
        FINAL,
        require_video=True,
        require_audio=True,
    ):
        raise RuntimeError(
            "Final podcast video is missing or invalid."
        )

    log(
        f"[done] {FINAL} | "
        f"{FINAL.stat().st_size / 1024 / 1024:.2f} MB | "
        f"{duration(FINAL):.2f} seconds"
    )


def main() -> None:
    for folder in (
        TEMP,
        CACHE,
        AUDIO_CACHE,
        LIPSYNC_CACHE,
        SEGMENTS,
        OUTPUT,
    ):
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    # Keep output directory limited to one final MP4.
    for old in OUTPUT.iterdir():
        if old == FINAL:
            continue

        if old.is_file() or old.is_symlink():
            old.unlink(missing_ok=True)

        elif old.is_dir():
            shutil.rmtree(old)

    validate_inputs()

    turns = parse_script()

    log(
        f"[script] {len(turns)} dialogue turns parsed"
    )

    # Clear temporary render products, not reusable caches.
    for folder in (
        SEGMENTS,
        ZOOM_SEGMENTS,
    ):
        if folder.exists():
            shutil.rmtree(folder)

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    BASE_VIDEO.unlink(missing_ok=True)
    CONCAT_LIST.unlink(missing_ok=True)

    # PHASE 1: All TTS first.
    audio_files = generate_all_audio(turns)

    # PHASE 2: All lip-sync second.
    lipsync_files = generate_all_lipsync(
        turns,
        audio_files,
    )

    # Assemble dialogue in original script order.
    log("")
    log("[assembly] Combining all dialogue clips.")

    assemble_video(lipsync_files)

    # PHASE 3: Zoom only after complete video assembly.
    apply_zoom_every_minute()

    # PHASE 4: Apply the visual package to the completed video.
    from visual_effects import render_visual_effects

    transition_duration = calculate_transition_duration(
        lipsync_files
    )

    log("")
    log("[visual-effects] Applying cinematic grade, billboards and stickers.")

    render_visual_effects(
        video_path=FINAL,
        output_path=FINAL,
        turns=turns,
        audio_files=audio_files,
        audio_duration=duration,
        transition_duration=transition_duration,
    )

    validate_output()

    log("")
    log("=" * 60)
    log("PODCAST PIPELINE COMPLETED SUCCESSFULLY")
    log(f"FINAL OUTPUT: {FINAL}")
    log("=" * 60)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        log(f"[FATAL] {error}")
        raise
