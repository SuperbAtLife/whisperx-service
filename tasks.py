"""Celery task definitions for WhisperX transcription."""

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

from celery import Celery, states
from celery.exceptions import Reject

from config import (
    CELERY_BROKER_URL,
    CELERY_RESULT_BACKEND,
    COMPLETED_DIR,
    DROPBOX_DIR,
    OUTPUT_DIR,
    SUPPORTED_EXTENSIONS,
)
from preprocessor import AudioPreprocessor
from transcriber import Segment, Transcriber

logger = logging.getLogger(__name__)

# Initialize Celery
celery = Celery(
    "whisperx_tasks",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

celery.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=7200,  # 2 hour hard limit
    task_soft_time_limit=6600,  # 1:50 soft limit
    worker_prefetch_multiplier=1,  # One task at a time
    task_acks_late=True,
    task_reject_on_worker_lost=True,
)

# Custom task states
PREPROCESSING = "PREPROCESSING"
TRANSCRIBING = "TRANSCRIBING"
DIARIZING = "DIARIZING"


def _update_state(task, state: str, progress: int, stage: str, file: str):
    """Update task state with progress info."""
    task.update_state(
        state=state,
        meta={
            "progress": progress,
            "current_stage": stage,
            "file": file,
        },
    )


@celery.task(bind=True, max_retries=3, default_retry_delay=60)
def transcribe_file(
    self,
    filename: str,
    subpath: str = "",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    language: str = "en",
) -> dict:
    """Transcribe an audio/video file.

    Args:
        filename: Name of the file in the dropbox directory.
        subpath: Optional subdirectory within dropbox.
        num_speakers: Exact number of speakers (if known).
        min_speakers: Minimum number of speakers.
        max_speakers: Maximum number of speakers.
        language: Language code (default: "en").

    Returns:
        Dict with transcription results and metadata.
    """
    # Build paths
    if subpath:
        input_path = Path(DROPBOX_DIR) / subpath / filename
    else:
        input_path = Path(DROPBOX_DIR) / filename

    # Validate file
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {input_path.suffix}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    preprocessor = AudioPreprocessor()
    processed_path = None

    try:
        # Stage 1: Preprocessing
        _update_state(self, PREPROCESSING, 5, "Preprocessing audio", filename)
        logger.info(f"Preprocessing: {filename}")

        processed_path = preprocessor.preprocess(str(input_path))
        duration = preprocessor.get_duration(processed_path)

        # Stage 2: Transcription
        _update_state(self, TRANSCRIBING, 10, "Starting transcription", filename)
        logger.info(f"Starting transcription: {filename} ({duration/60:.1f} min)")

        transcriber = Transcriber()

        def progress_callback(stage: str, percent: int):
            # Map transcription progress to overall progress (10-90%)
            overall = 10 + int(percent * 0.8)
            _update_state(self, TRANSCRIBING, overall, stage, filename)

        result = transcriber.transcribe(
            processed_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            language=language,
            progress_callback=progress_callback,
        )

        # Stage 3: Save results
        _update_state(self, states.SUCCESS, 95, "Saving results", filename)
        logger.info(f"Saving results: {filename}")

        output_data = _save_results(input_path, result.segments, result.duration, language)

        # Stage 4: Move original to completed
        _move_to_completed(input_path)

        # Cleanup
        if processed_path:
            preprocessor.cleanup(processed_path)
        transcriber.unload_models()

        logger.info(f"Completed: {filename}")

        return {
            "status": "completed",
            "file": filename,
            "duration_seconds": result.duration,
            "num_segments": len(result.segments),
            "language": result.language,
            "output_files": output_data,
        }

    except Exception as e:
        logger.exception(f"Transcription failed: {filename}")

        # Cleanup on failure
        if processed_path:
            preprocessor.cleanup(processed_path)

        # Retry on transient errors
        if self.request.retries < self.max_retries:
            raise self.retry(exc=e)

        # Final failure
        raise Reject(str(e), requeue=False)


def _save_results(
    input_path: Path,
    segments: list[Segment],
    duration: float,
    language: str,
) -> dict:
    """Save transcription results to output directory.

    Returns:
        Dict with paths to output files.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    stem = input_path.stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{stem}_{timestamp}"

    output_files = {}

    # JSON output (full data)
    json_path = Path(OUTPUT_DIR) / f"{base_name}.json"
    json_data = {
        "source_file": input_path.name,
        "duration_seconds": duration,
        "language": language,
        "transcribed_at": datetime.now().isoformat(),
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "speaker": seg.speaker,
            }
            for seg in segments
        ],
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    output_files["json"] = str(json_path)

    # Plain text output
    txt_path = Path(OUTPUT_DIR) / f"{base_name}.txt"
    with open(txt_path, "w") as f:
        current_speaker = None
        for seg in segments:
            if seg.speaker != current_speaker:
                current_speaker = seg.speaker
                f.write(f"\n[{current_speaker or 'Unknown'}]\n")
            f.write(f"{seg.text}\n")
    output_files["txt"] = str(txt_path)

    # SRT subtitles
    srt_path = Path(OUTPUT_DIR) / f"{base_name}.srt"
    with open(srt_path, "w") as f:
        for i, seg in enumerate(segments, 1):
            start_srt = _seconds_to_srt_time(seg.start)
            end_srt = _seconds_to_srt_time(seg.end)
            speaker_prefix = f"[{seg.speaker}] " if seg.speaker else ""
            f.write(f"{i}\n")
            f.write(f"{start_srt} --> {end_srt}\n")
            f.write(f"{speaker_prefix}{seg.text}\n\n")
    output_files["srt"] = str(srt_path)

    logger.info(f"Saved output files: {list(output_files.keys())}")
    return output_files


def _seconds_to_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _move_to_completed(input_path: Path) -> None:
    """Move original file to completed directory."""
    os.makedirs(COMPLETED_DIR, exist_ok=True)

    dest = Path(COMPLETED_DIR) / input_path.name

    # Handle name conflicts
    if dest.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = Path(COMPLETED_DIR) / f"{input_path.stem}_{timestamp}{input_path.suffix}"

    shutil.move(str(input_path), str(dest))
    logger.info(f"Moved to completed: {dest.name}")
