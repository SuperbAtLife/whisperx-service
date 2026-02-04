"""WhisperX transcription module with chunking support for long recordings."""

import gc
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import whisperx

from config import (
    CHUNK_DURATION_SEC,
    CHUNK_OVERLAP_SEC,
    HF_TOKEN,
    TARGET_SAMPLE_RATE,
    WHISPERX_BATCH_SIZE,
    WHISPERX_COMPUTE_TYPE,
    WHISPERX_DEVICE,
    WHISPERX_MODEL,
)

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    """A transcription segment with speaker label."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None


@dataclass
class TranscriptionResult:
    """Complete transcription result."""

    segments: list[Segment]
    language: str
    duration: float


class Transcriber:
    """WhisperX-based transcriber with chunking for long recordings."""

    def __init__(
        self,
        model: str = WHISPERX_MODEL,
        device: str = WHISPERX_DEVICE,
        compute_type: str = WHISPERX_COMPUTE_TYPE,
        batch_size: int = WHISPERX_BATCH_SIZE,
    ):
        """Initialize the transcriber.

        Args:
            model: WhisperX model size (tiny, base, small, medium, large-v2, large-v3).
            device: Device to use (cuda, cpu).
            compute_type: Compute type (float16, int8, float32).
            batch_size: Batch size for transcription.
        """
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.batch_size = batch_size
        self._model = None
        self._align_model = None
        self._align_metadata = None
        self._diarize_model = None
        self._current_align_lang = None

    def _load_model(self) -> None:
        """Load the WhisperX model."""
        if self._model is None:
            logger.info(f"Loading WhisperX model: {self.model_name}")
            self._model = whisperx.load_model(
                self.model_name,
                self.device,
                compute_type=self.compute_type,
            )

    def _load_align_model(self, language: str) -> None:
        """Load the alignment model for a specific language."""
        if self._align_model is None or self._current_align_lang != language:
            logger.info(f"Loading alignment model for language: {language}")
            self._align_model, self._align_metadata = whisperx.load_align_model(
                language_code=language,
                device=self.device,
            )
            self._current_align_lang = language

    def _load_diarize_model(self) -> None:
        """Load the diarization model."""
        if self._diarize_model is None:
            if not HF_TOKEN:
                raise ValueError(
                    "HF_TOKEN environment variable required for diarization. "
                    "Get token from https://huggingface.co/settings/tokens"
                )
            logger.info("Loading diarization model")
            self._diarize_model = whisperx.DiarizationPipeline(
                use_auth_token=HF_TOKEN,
                device=self.device,
            )

    def _clear_gpu_cache(self) -> None:
        """Clear GPU memory cache."""
        if self.device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            logger.debug("Cleared GPU cache")

    def transcribe(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        language: str = "en",
        progress_callback: Optional[Callable[[str, int], None]] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file with speaker diarization.

        Args:
            audio_path: Path to preprocessed audio file (16kHz mono WAV).
            num_speakers: Exact number of speakers (if known).
            min_speakers: Minimum number of speakers.
            max_speakers: Maximum number of speakers.
            language: Language code (e.g., "en", "es", "fr").
            progress_callback: Optional callback(stage: str, percent: int).

        Returns:
            TranscriptionResult with segments and metadata.
        """
        def report_progress(stage: str, percent: int):
            if progress_callback:
                progress_callback(stage, percent)
            logger.info(f"Progress: {stage} - {percent}%")

        # Load audio
        report_progress("Loading audio", 0)
        audio = whisperx.load_audio(audio_path)
        duration = len(audio) / TARGET_SAMPLE_RATE

        logger.info(f"Audio duration: {duration:.1f}s ({duration/60:.1f} min)")

        # Check if chunking is needed
        if duration > CHUNK_DURATION_SEC:
            segments = self._transcribe_chunked(
                audio,
                duration,
                num_speakers,
                min_speakers,
                max_speakers,
                language,
                report_progress,
            )
        else:
            segments = self._transcribe_single(
                audio,
                num_speakers,
                min_speakers,
                max_speakers,
                language,
                report_progress,
            )

        report_progress("Complete", 100)

        return TranscriptionResult(
            segments=segments,
            language=language,
            duration=duration,
        )

    def _transcribe_single(
        self,
        audio,
        num_speakers: Optional[int],
        min_speakers: Optional[int],
        max_speakers: Optional[int],
        language: str,
        report_progress: Callable[[str, int], None],
    ) -> list[Segment]:
        """Transcribe a single audio segment (< 30 min)."""
        # Load models
        self._load_model()

        # Transcribe
        report_progress("Transcribing", 10)
        result = self._model.transcribe(
            audio,
            batch_size=self.batch_size,
            language=language,
        )

        # Align
        report_progress("Aligning", 40)
        self._load_align_model(language)
        result = whisperx.align(
            result["segments"],
            self._align_model,
            self._align_metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

        # Diarize
        report_progress("Diarizing", 60)
        self._load_diarize_model()
        diarize_segments = self._diarize_model(
            audio,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Assign speakers
        report_progress("Assigning speakers", 80)
        result = whisperx.assign_word_speakers(diarize_segments, result)

        # Convert to Segment objects
        segments = []
        for seg in result["segments"]:
            segments.append(Segment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
                speaker=seg.get("speaker"),
            ))

        self._clear_gpu_cache()
        return segments

    def _transcribe_chunked(
        self,
        audio,
        duration: float,
        num_speakers: Optional[int],
        min_speakers: Optional[int],
        max_speakers: Optional[int],
        language: str,
        report_progress: Callable[[str, int], None],
    ) -> list[Segment]:
        """Transcribe long audio by processing in chunks."""
        chunk_samples = CHUNK_DURATION_SEC * TARGET_SAMPLE_RATE
        overlap_samples = CHUNK_OVERLAP_SEC * TARGET_SAMPLE_RATE

        # Calculate chunks
        total_samples = len(audio)
        chunks = []
        start = 0

        while start < total_samples:
            end = min(start + chunk_samples, total_samples)
            chunks.append((start, end))
            start = end - overlap_samples
            if start >= total_samples:
                break

        num_chunks = len(chunks)
        logger.info(f"Processing {num_chunks} chunks")

        # Process each chunk
        all_segments = []

        for i, (start_sample, end_sample) in enumerate(chunks):
            chunk_num = i + 1
            chunk_offset = start_sample / TARGET_SAMPLE_RATE

            # Calculate progress (transcription is ~70% of work)
            base_progress = int(10 + (i / num_chunks) * 60)
            report_progress(f"Processing chunk {chunk_num}/{num_chunks}", base_progress)

            # Extract chunk
            chunk_audio = audio[start_sample:end_sample]

            # Transcribe chunk
            chunk_segments = self._transcribe_single(
                chunk_audio,
                num_speakers,
                min_speakers,
                max_speakers,
                language,
                lambda stage, pct: None,  # Suppress sub-progress
            )

            # Adjust timestamps
            for seg in chunk_segments:
                seg.start += chunk_offset
                seg.end += chunk_offset

            all_segments.extend(chunk_segments)

            # Clear GPU cache between chunks
            self._clear_gpu_cache()
            logger.debug(f"Completed chunk {chunk_num}/{num_chunks}")

        # Merge overlapping segments
        report_progress("Merging chunks", 75)
        merged_segments = self._merge_overlapping_segments(all_segments)

        return merged_segments

    def _merge_overlapping_segments(
        self,
        segments: list[Segment],
    ) -> list[Segment]:
        """Merge segments that overlap due to chunk boundaries.

        Args:
            segments: List of segments, possibly with overlaps.

        Returns:
            Merged segments with duplicates removed.
        """
        if not segments:
            return []

        # Sort by start time
        segments = sorted(segments, key=lambda s: s.start)

        merged = []
        for seg in segments:
            if not merged:
                merged.append(seg)
                continue

            last = merged[-1]

            # Check for overlap (within 0.5s)
            if seg.start < last.end + 0.5:
                # If same speaker and similar text, extend the segment
                if seg.speaker == last.speaker:
                    # Check for duplicate text
                    last_words = set(last.text.lower().split())
                    seg_words = set(seg.text.lower().split())
                    overlap_ratio = len(last_words & seg_words) / max(len(last_words), 1)

                    if overlap_ratio > 0.5:
                        # Highly overlapping, extend the last segment
                        last.end = max(last.end, seg.end)
                        # Combine text, removing duplicates
                        if seg.text.lower() not in last.text.lower():
                            # Append only new content
                            new_text = seg.text
                            for word in last.text.split()[-3:]:
                                if new_text.lower().startswith(word.lower()):
                                    new_text = new_text[len(word):].strip()
                            if new_text:
                                last.text = f"{last.text} {new_text}"
                        continue

            merged.append(seg)

        return merged

    def unload_models(self) -> None:
        """Unload all models to free memory."""
        self._model = None
        self._align_model = None
        self._align_metadata = None
        self._diarize_model = None
        self._clear_gpu_cache()
        logger.info("Unloaded all models")
