# WhisperX Transcription Service

A production-ready transcription service using WhisperX with speaker diarization, optimized for long recordings (1+ hours).

## Features

- **WhisperX Python API** - Direct API usage instead of CLI wrapper
- **Celery task queue** - Persistent job tracking, retries, cancellation
- **Chunked processing** - Handles recordings >30 min without OOM
- **Speaker diarization** - Automatic speaker identification via pyannote
- **Multiple output formats** - JSON, TXT, SRT subtitles
- **GPU-optimized** - CUDA support with memory management

## Quick Start

1. **Set up environment:**
   ```bash
   cp .env.example .env
   # Edit .env and add your HF_TOKEN
   ```

2. **Start services:**
   ```bash
   docker-compose up --build
   ```

3. **Submit a transcription:**
   ```bash
   # Place audio/video files in ./dropbox/
   curl -X POST http://localhost:5000/transcribe \
     -H "Content-Type: application/json" \
     -d '{"filename": "meeting.mp4"}'
   ```

4. **Check job status:**
   ```bash
   curl http://localhost:5000/jobs/<job_id>
   ```

## API Endpoints

### Submit Transcription
```
POST /transcribe
{
  "filename": "meeting.mp4",    // Required
  "path": "subdir",             // Optional subdirectory
  "num_speakers": 4,            // Optional: exact speaker count
  "min_speakers": 2,            // Optional: minimum speakers
  "max_speakers": 6,            // Optional: maximum speakers
  "language": "en"              // Optional: default "en"
}

Response: {"job_id": "abc123", "status": "queued"}
```

### Get Job Status
```
GET /jobs/<job_id>

Response:
{
  "job_id": "abc123",
  "status": "transcribing",
  "progress": 45,
  "current_stage": "Processing chunk 2/4",
  "file": "meeting.mp4"
}
```

### Get Job Result
```
GET /jobs/<job_id>/result

Response:
{
  "job_id": "abc123",
  "status": "completed",
  "result": {
    "duration_seconds": 3600,
    "num_segments": 256,
    "output_files": {
      "json": "/app/dropbox/output/meeting_20240104_120000.json",
      "txt": "/app/dropbox/output/meeting_20240104_120000.txt",
      "srt": "/app/dropbox/output/meeting_20240104_120000.srt"
    }
  }
}
```

### Cancel Job
```
DELETE /jobs/<job_id>
```

### List Files
```
GET /files?path=subdir
```

### Health Check
```
GET /health
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | - | Hugging Face token (required) |
| `WHISPERX_MODEL` | `medium` | Model size |
| `WHISPERX_DEVICE` | `cuda` | Device (cuda/cpu) |
| `WHISPERX_COMPUTE_TYPE` | `float16` | Compute type |
| `CHUNK_DURATION_SEC` | `1800` | Chunk size (30 min) |
| `CHUNK_OVERLAP_SEC` | `30` | Overlap between chunks |

## Hugging Face Setup

1. Create account at [huggingface.co](https://huggingface.co)
2. Accept terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
3. Create token at Settings → Access Tokens
4. Add token to `.env`

## Architecture

```
Flask API → Celery Worker → WhisperX Pipeline
    ↓           ↓               ↓
  Redis      Redis           GPU (CUDA)
 (Broker)   (Results)
```

Processing pipeline:
1. **Preprocess** - Convert to 16kHz mono WAV
2. **Chunk** - Split recordings >30min
3. **Transcribe** - WhisperX ASR
4. **Align** - Word-level timestamps
5. **Diarize** - Speaker identification
6. **Merge** - Combine chunks, reconcile speakers
7. **Export** - JSON, TXT, SRT outputs
