"""Audio preprocessing module using FFmpeg."""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from config import TARGET_SAMPLE_RATE, TEMP_DIR

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Handles audio preprocessing for WhisperX transcription."""

    def __init__(self, temp_dir: Optional[str] = None):
        """Initialize preprocessor.

        Args:
            temp_dir: Directory for temporary files. Uses TEMP_DIR config if not specified.
        """
        self.temp_dir = temp_dir or TEMP_DIR
        os.makedirs(self.temp_dir, exist_ok=True)

    def preprocess(
        self,
        input_path: str,
        normalize: bool = True,
        noise_reduce: bool = False,
    ) -> str:
        """Convert audio to 16kHz mono WAV format.

        Args:
            input_path: Path to input audio/video file.
            normalize: Apply loudness normalization.
            noise_reduce: Apply basic noise reduction (high-pass filter).

        Returns:
            Path to processed WAV file in temp directory.

        Raises:
            FileNotFoundError: If input file doesn't exist.
            RuntimeError: If FFmpeg conversion fails.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Create temp output file
        output_fd, output_path = tempfile.mkstemp(
            suffix=".wav",
            prefix=f"{input_path.stem}_",
            dir=self.temp_dir,
        )
        os.close(output_fd)

        # Build FFmpeg command
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output
            "-i", str(input_path),
            "-vn",  # No video
            "-acodec", "pcm_s16le",  # 16-bit PCM
            "-ar", str(TARGET_SAMPLE_RATE),  # Sample rate
            "-ac", "1",  # Mono
        ]

        # Build audio filter chain
        filters = []

        if noise_reduce:
            # High-pass filter to remove low-frequency noise
            filters.append("highpass=f=200")

        if normalize:
            # Loudness normalization to -16 LUFS
            filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

        if filters:
            cmd.extend(["-af", ",".join(filters)])

        cmd.append(output_path)

        logger.info(f"Preprocessing: {input_path.name} -> {Path(output_path).name}")
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            logger.debug(f"FFmpeg stderr: {result.stderr}")
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg failed: {e.stderr}")
            # Clean up failed output file
            if os.path.exists(output_path):
                os.remove(output_path)
            raise RuntimeError(f"Audio preprocessing failed: {e.stderr}")

        return output_path

    def get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds using FFprobe.

        Args:
            audio_path: Path to audio file.

        Returns:
            Duration in seconds.
        """
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            return float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError) as e:
            logger.warning(f"Could not determine duration: {e}")
            return 0.0

    def cleanup(self, file_path: str) -> None:
        """Remove a temporary file.

        Args:
            file_path: Path to file to remove.
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"Cleaned up: {file_path}")
        except OSError as e:
            logger.warning(f"Failed to clean up {file_path}: {e}")
