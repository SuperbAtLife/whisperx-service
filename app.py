"""Flask API for WhisperX transcription service."""

import logging
import os
from pathlib import Path

from celery.result import AsyncResult
from flask import Flask, jsonify, request

from config import DROPBOX_DIR, OUTPUT_DIR, SUPPORTED_EXTENSIONS
from tasks import celery, transcribe_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    # Check Redis connectivity
    try:
        celery.control.ping(timeout=1)
        redis_status = "connected"
    except Exception:
        redis_status = "disconnected"

    return jsonify({
        "status": "healthy",
        "redis": redis_status,
        "dropbox_dir": DROPBOX_DIR,
        "output_dir": OUTPUT_DIR,
    })


@app.route("/transcribe", methods=["POST"])
def submit_transcription():
    """Submit a new transcription job.

    Request body:
        {
            "filename": "meeting.mp4",      # Required
            "path": "subdir",               # Optional subdirectory
            "num_speakers": 4,              # Optional exact speaker count
            "min_speakers": 2,              # Optional minimum speakers
            "max_speakers": 6,              # Optional maximum speakers
            "language": "en"                # Optional, default "en"
        }

    Returns:
        {
            "job_id": "abc123",
            "status": "queued"
        }
    """
    data = request.get_json()

    if not data or "filename" not in data:
        return jsonify({"error": "Missing required field: filename"}), 400

    filename = data["filename"]
    subpath = data.get("path", "")
    num_speakers = data.get("num_speakers")
    min_speakers = data.get("min_speakers")
    max_speakers = data.get("max_speakers")
    language = data.get("language", "en")

    # Validate file exists
    if subpath:
        file_path = Path(DROPBOX_DIR) / subpath / filename
    else:
        file_path = Path(DROPBOX_DIR) / filename

    if not file_path.exists():
        return jsonify({
            "error": f"File not found: {filename}",
            "searched_path": str(file_path),
        }), 404

    # Validate extension
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return jsonify({
            "error": f"Unsupported file type: {file_path.suffix}",
            "supported": list(SUPPORTED_EXTENSIONS),
        }), 400

    # Submit task
    task = transcribe_file.delay(
        filename=filename,
        subpath=subpath,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        language=language,
    )

    logger.info(f"Submitted job {task.id} for {filename}")

    return jsonify({
        "job_id": task.id,
        "status": "queued",
        "file": filename,
    }), 202


@app.route("/jobs/<job_id>", methods=["GET"])
def get_job_status(job_id: str):
    """Get the status of a transcription job.

    Returns:
        {
            "job_id": "abc123",
            "status": "transcribing",
            "progress": 45,
            "current_stage": "Processing chunk 2/4",
            "file": "meeting.mp4"
        }
    """
    task = AsyncResult(job_id, app=celery)

    response = {
        "job_id": job_id,
        "status": task.status.lower(),
    }

    if task.info:
        if isinstance(task.info, dict):
            response.update({
                "progress": task.info.get("progress", 0),
                "current_stage": task.info.get("current_stage", ""),
                "file": task.info.get("file", ""),
            })
        elif isinstance(task.info, Exception):
            response["error"] = str(task.info)

    return jsonify(response)


@app.route("/jobs/<job_id>/result", methods=["GET"])
def get_job_result(job_id: str):
    """Get the result of a completed transcription job.

    Returns:
        Full transcription result if complete, or status if still running.
    """
    task = AsyncResult(job_id, app=celery)

    if task.status == "SUCCESS":
        return jsonify({
            "job_id": job_id,
            "status": "completed",
            "result": task.result,
        })
    elif task.status == "FAILURE":
        return jsonify({
            "job_id": job_id,
            "status": "failed",
            "error": str(task.result),
        }), 500
    else:
        return jsonify({
            "job_id": job_id,
            "status": task.status.lower(),
            "message": "Job not yet complete",
        }), 202


@app.route("/jobs/<job_id>", methods=["DELETE"])
def cancel_job(job_id: str):
    """Cancel a running or pending job."""
    task = AsyncResult(job_id, app=celery)

    if task.status in ("PENDING", "STARTED", "PREPROCESSING", "TRANSCRIBING", "DIARIZING"):
        task.revoke(terminate=True)
        logger.info(f"Cancelled job {job_id}")
        return jsonify({
            "job_id": job_id,
            "status": "cancelled",
        })
    else:
        return jsonify({
            "job_id": job_id,
            "status": task.status.lower(),
            "message": "Job cannot be cancelled (already completed or failed)",
        }), 400


@app.route("/jobs", methods=["GET"])
def list_jobs():
    """List recent jobs.

    Query params:
        limit: Maximum number of jobs to return (default 10)
    """
    # Note: This requires result backend to be configured
    # In production, you might want to use a database for better querying
    limit = request.args.get("limit", 10, type=int)

    # Get active tasks
    inspect = celery.control.inspect()
    active = inspect.active() or {}
    reserved = inspect.reserved() or {}

    jobs = []

    # Add active jobs
    for worker, tasks in active.items():
        for task in tasks:
            jobs.append({
                "job_id": task["id"],
                "status": "running",
                "worker": worker,
            })

    # Add reserved (queued) jobs
    for worker, tasks in reserved.items():
        for task in tasks:
            jobs.append({
                "job_id": task["id"],
                "status": "queued",
                "worker": worker,
            })

    return jsonify({
        "jobs": jobs[:limit],
        "count": len(jobs),
    })


@app.route("/files", methods=["GET"])
def list_files():
    """List files in the dropbox directory.

    Query params:
        path: Subdirectory to list (default: root)
    """
    subpath = request.args.get("path", "")

    if subpath:
        dir_path = Path(DROPBOX_DIR) / subpath
    else:
        dir_path = Path(DROPBOX_DIR)

    if not dir_path.exists():
        return jsonify({"error": f"Directory not found: {subpath}"}), 404

    files = []
    for item in dir_path.iterdir():
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append({
                "name": item.name,
                "size_bytes": item.stat().st_size,
                "extension": item.suffix,
            })
        elif item.is_dir() and not item.name.startswith("."):
            files.append({
                "name": item.name,
                "type": "directory",
            })

    return jsonify({
        "path": subpath or "/",
        "files": files,
    })


if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs(DROPBOX_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    app.run(host="0.0.0.0", port=5000, debug=False)
