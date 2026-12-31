
#!/usr/bin/env python3
"""Two-speaker podcast renderer: Kokoro TTS -> Rhubarb mouth animation -> final MP4."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro import KPipeline

from vector_lipsync import RhubarbLipSync, SPRITE_VERSION, TRACKER_VERSION

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
TEMP = ROOT / "temp"
CACHE = TEMP / "cache"
AUDIO_CACHE = CACHE / "audio"
LIPSYNC_CACHE = CACHE / "lipsync"
SEGMENTS = TEMP / "segments"
OUTPUT = ROOT / "output"
FINAL = OUTPUT / "final_podcast.mp4"

ROHAN_VIDEO = INPUT / "rohan_clip.mp4"
TARUN_VIDEO = INPUT / "tarun_clip.mp4"
SCRIPT = INPUT / "rohan_tarun_speech.txt"
MOUTH_SHAPES = tuple("ABCDEFGHX")
RHUBARB_BIN = ROOT / "bin" / "rhubarb"

FPS = 25
SAMPLE_RATE = 24000
CACHE_VERSION = "podcast-rhubarb-shared-mouth-pack-v1"
KOKORO_MODEL = "hexgrad/Kokoro-82M"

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
            f"STDOUT:\n{result.stdout[-4000:]}\n"
            f"STDERR:\n{result.stderr[-6000:]}"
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
            f"ffprobe failed for {path}: {result.stderr[-2500:]}"
        )

    return json.loads(result.stdout)


def duration(path: Path) -> float:
    value = float(
        probe(path).get("format", {}).get("duration", 0) or 0
    )

    if value <= 0:
        raise RuntimeError(f"Invalid media duration: {path}")

    return value


def valid_media(
    path: Path,
    *,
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
                require_video=require_video,
                require_audio=require_audio,
                expected_duration=expected_duration,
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
    sidecar = cache_sidecar(path)

    temporary = sidecar.with_suffix(
        sidecar.suffix + ".tmp"
    )

    temporary.write_text(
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

    temporary.replace(sidecar)


def validate_inputs() -> None:
    required = (
        ROHAN_VIDEO,
        TARUN_VIDEO,
        SCRIPT,
        RHUBARB_BIN,
    )

    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required file missing or empty: {path}"
            )

    for shape in MOUTH_SHAPES:
        names = (
            f"{shape.lower()}_png.png",
            f"{shape.lower()}_png",
            f"{shape.lower()}.png",
            shape.lower(),
        )

        if not any(
            (INPUT / name).is_file()
            for name in names
        ):
            raise FileNotFoundError(
                f"Missing mouth PNG for shape {shape}; "
                f"expected input/{shape.lower()}_png.png"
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

    version = subprocess.run(
        [str(RHUBARB_BIN), "--version"],
        capture_output=True,
        text=True,
    )

    if version.returncode:
        raise RuntimeError(
            f"Rhubarb executable failed: {version.stderr[-2000:]}"
        )

    log(
        f"[rhubarb] "
        f"{version.stdout.strip() or version.stderr.strip()}"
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
# PHASE 1 — ALL KOKORO SPEECH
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

    temporary = target.with_name(
        target.stem + ".tmp.wav"
    )

    sf.write(
        str(temporary),
        combined,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    if not valid_media(
        temporary,
        require_audio=True,
    ):
        temporary.unlink(missing_ok=True)

        raise RuntimeError(
            f"Generated TTS audio failed validation: {target}"
        )

    temporary.replace(target)


def get_speech(text: str, speaker: str) -> Path:
    sig = tts_signature(text, speaker)
    target = AUDIO_CACHE / f"{sig}.wav"

    if cache_hit(
        target,
        sig,
        require_audio=True,
    ):
        log(
            f"[tts-cache] HIT speaker={speaker} key={sig[:12]}"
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
    log("PHASE 1/3: GENERATING ALL DIALOGUE AUDIO")
    log("=" * 60)

    audio_files = []

    for index, turn in enumerate(turns, start=1):
        log(
            f"[TTS {index}/{len(turns)}] "
            f"{turn['speaker']}: {turn['text'][:90]}"
        )

        audio_files.append(
            get_speech(
                turn["text"],
                turn["speaker"],
            )
        )

    log(
        f"[PHASE 1 COMPLETE] "
        f"{len(audio_files)} dialogue audio files ready."
    )

    return audio_files


# ============================================================
# PHASE 2 — RHUBARB + TRACKED PNG MOUTH ANIMATION
# ============================================================

def lipsync_signature(
    speaker: str,
    audio_path: Path,
    source_offset_frames: int,
    dialog_text: str,
) -> str:

    source_video = (
        ROHAN_VIDEO
        if speaker == "rohan"
        else TARUN_VIDEO
    )

    sprite_hashes = {}

    for shape in MOUTH_SHAPES:
        candidates = (
            INPUT / f"{shape.lower()}_png.png",
            INPUT / f"{shape.lower()}_png",
            INPUT / f"{shape.lower()}.png",
            INPUT / shape.lower(),
        )

        sprite = next(
            path for path in candidates
            if path.is_file()
        )

        sprite_hashes[shape] = file_sha256(sprite)

    return signature({
        "cache_version": CACHE_VERSION,
        "kind": "rhubarb-png-mouth-composite",
        "audio_sha256": file_sha256(audio_path),
        "dialog": " ".join(dialog_text.split()),
        "speaker": speaker,
        "source_sha256": file_sha256(source_video),
        "rhubarb_sha256": file_sha256(RHUBARB_BIN),
        "sprites": sprite_hashes,
        "sprite_version": SPRITE_VERSION,
        "tracker_version": TRACKER_VERSION,
        "fps": FPS,
        "width": 1280,
        "height": 720,
        "source_offset_frames": int(source_offset_frames),
        "speaker_side": (
            "right" if speaker == "rohan" else "left"
        ),
    })


def generate_all_lipsync(
    turns: list[dict[str, str]],
    audio_files: list[Path],
) -> list[Path]:

    log("")
    log("=" * 60)
    log("PHASE 2/3: RHUBARB + TRACKED PNG MOUTH ANIMATION")
    log("=" * 60)

    if len(turns) != len(audio_files):
        raise RuntimeError(
            "Dialogue turn count does not match audio file count."
        )

    LIPSYNC_CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    renderer = RhubarbLipSync(
        ROOT,
        INPUT,
        TEMP,
    )

    speaker_offsets = {
        "rohan": 0,
        "tarun": 0,
    }

    source_frame_counts = {
        "rohan": max(1, round(duration(ROHAN_VIDEO) * FPS)),
        "tarun": max(1, round(duration(TARUN_VIDEO) * FPS)),
    }

    outputs: list[Path] = []
    hits = 0

    for index, (turn, audio_path) in enumerate(
        zip(turns, audio_files),
        start=1,
    ):
        speaker = turn["speaker"]

        if speaker not in speaker_offsets:
            raise ValueError(
                f"Unknown speaker in turn {index}: {speaker}"
            )

        expected = duration(audio_path)

        offset = (
            speaker_offsets[speaker]
            % source_frame_counts[speaker]
        )

        sig = lipsync_signature(
            speaker,
            audio_path,
            offset,
            turn["text"],
        )

        output = LIPSYNC_CACHE / f"{sig}.mp4"

        if cache_hit(
            output,
            sig,
            require_video=True,
            require_audio=True,
            expected_duration=expected,
        ):
            log(
                f"[lipsync-cache] HIT {index}/{len(turns)} "
                f"{speaker} offset={offset / FPS:.2f}s"
            )

            hits += 1

        else:
            log(
                f"[Rhubarb {index}/{len(turns)}] "
                f"{speaker} offset={offset / FPS:.2f}s"
            )

            building = (
                LIPSYNC_CACHE / f"{sig}.building.mp4"
            )

            building.unlink(missing_ok=True)

            try:
                renderer.render(
                    speaker=speaker,
                    source_video=(
                        ROHAN_VIDEO
                        if speaker == "rohan"
                        else TARUN_VIDEO
                    ),
                    audio_path=audio_path,
                    output_path=building,
                    source_offset_frames=offset,
                    dialog_text=turn["text"],
                    cache_key=sig,
                )

                if not valid_media(
                    building,
                    require_video=True,
                    require_audio=True,
                    expected_duration=expected,
                ):
                    raise RuntimeError(
                        f"Rhubarb lip-sync segment failed validation: {building}"
                    )

                building.replace(output)
                write_cache_metadata(output, sig)

            finally:
                building.unlink(missing_ok=True)

        outputs.append(output)

        # Only the active speaker's source position advances.
        # This happens on cache hits and cache misses alike.
        speaker_offsets[speaker] += round(expected * FPS)

    log(
        f"[lipsync] Cache hits: {hits}; "
        f"rendered: {len(turns) - hits}"
    )

    log(
        f"[PHASE 2 COMPLETE] "
        f"{len(outputs)} lip-sync videos ready."
    )

    return outputs


# ============================================================
# ASSEMBLY
# ============================================================

def assemble_video(clips: list[Path]) -> None:
    if not clips:
        raise RuntimeError("No dialogue clips to assemble.")

    if len(clips) == 1:
        shutil.copy2(clips[0], FINAL)
        return

    inputs: list[str] = []
    filters = []

    for index, path in enumerate(clips):
        inputs.extend([
            "-i",
            str(path),
        ])

        filters.append(
            f"[{index}:v]"
            "settb=AVTB,setpts=PTS-STARTPTS"
            f"[v{index}]"
        )

        filters.append(
            f"[{index}:a]"
            "aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            "asetpts=PTS-STARTPTS"
            f"[a{index}]"
        )

    video_inputs = "".join(
        f"[v{i}]"
        for i in range(len(clips))
    )

    audio_inputs = "".join(
        f"[a{i}]"
        for i in range(len(clips))
    )

    filters.append(
        f"{video_inputs}concat=n={len(clips)}:v=1:a=0[vout]"
    )

    filters.append(
        f"{audio_inputs}concat=n={len(clips)}:v=0:a=1[aout]"
    )

    FINAL.unlink(missing_ok=True)

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            "-ac", "2",
            "-movflags", "+faststart",
            str(FINAL),
        ],
        "Assemble complete dialogue video",
    )

    if not valid_media(
        FINAL,
        require_video=True,
        require_audio=True,
    ):
        raise RuntimeError(
            "Assembled podcast video is invalid."
        )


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

    # Keep output directory limited to the single final MP4.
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

    if SEGMENTS.exists():
        shutil.rmtree(SEGMENTS)

    SEGMENTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Phase 1: generate all audio first.
    audio_files = generate_all_audio(turns)

    # Phase 2: generate all lip-sync videos second.
    lipsync_files = generate_all_lipsync(
        turns,
        audio_files,
    )

    log("\n[assembly] Combining all dialogue clips.")

    assemble_video(lipsync_files)

    # Keep the existing billboard and cinematic post-processing stage.
    from visual_effects import render_visual_effects

    log(
        "\n[visual-effects] "
        "Applying billboard effects and cinematic grade."
    )

    render_visual_effects(
        video_path=FINAL,
        output_path=FINAL,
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
