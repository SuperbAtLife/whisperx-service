"""Configuration settings for WhisperX service."""

import os

# Redis configuration
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")

# WhisperX model settings
WHISPERX_MODEL = os.environ.get("WHISPERX_MODEL", "medium")
WHISPERX_DEVICE = os.environ.get("WHISPERX_DEVICE", "cuda")
WHISPERX_COMPUTE_TYPE = os.environ.get("WHISPERX_COMPUTE_TYPE", "float16")
WHISPERX_BATCH_SIZE = int(os.environ.get("WHISPERX_BATCH_SIZE", "16"))

# Audio processing settings
CHUNK_DURATION_SEC = int(os.environ.get("CHUNK_DURATION_SEC", "1800"))  # 30 minutes
CHUNK_OVERLAP_SEC = int(os.environ.get("CHUNK_OVERLAP_SEC", "30"))  # Overlap for speaker continuity
TARGET_SAMPLE_RATE = 16000  # WhisperX expects 16kHz

# Job settings
MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "2"))

# File paths
DROPBOX_DIR = os.environ.get("DROPBOX_DIR", "/app/dropbox")
TEMP_DIR = os.environ.get("TEMP_DIR", "/tmp/whisperx")
COMPLETED_DIR = os.environ.get("COMPLETED_DIR", "/app/dropbox/completed")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/app/dropbox/output")

# Hugging Face token for pyannote models
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Supported audio/video extensions
SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac",  # Audio
    ".mp4", ".mkv", ".avi", ".mov", ".webm",  # Video
}
