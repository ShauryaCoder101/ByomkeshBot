"""
Byomkesh Bot -- FastAPI Web Server
Provides a simple web UI: paste a URL, get a de-identification report.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from pipeline import ByomkeshPipeline

logger = logging.getLogger("byomkesh.web")

app = FastAPI(title="Byomkesh Bot", version="1.0")

STATIC_DIR = Path(__file__).parent / "static"
REPORTS_DIR = Config.OUTPUT_DIR / "web_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── Job tracking ──────────────────────────────────────────────

class Job:
    def __init__(self, url: str):
        self.id = uuid.uuid4().hex[:12]
        self.url = url
        self.status = "queued"
        self.progress = "Waiting to start..."
        self.report_path: str | None = None
        self.error: str | None = None
        self.started_at = time.time()
        self.summary: dict = {}

_jobs: Dict[str, Job] = {}
_MAX_CONCURRENT = 2
_active_count = 0
_lock = threading.Lock()


class AnalyseRequest(BaseModel):
    url: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: str
    report_url: str | None = None
    error: str | None = None
    elapsed_seconds: int = 0
    summary: dict = {}


# ── Pipeline runner (background thread) ──────────────────────

def _run_pipeline(job: Job):
    global _active_count
    tmp_dir = None
    try:
        job.status = "running"
        job.progress = "Scraping URL and extracting content..."

        tmp_dir = Path(tempfile.mkdtemp(prefix="byomkesh_"))
        pipe = ByomkeshPipeline(input_dir=str(tmp_dir), url=job.url)

        job.progress = "Running de-identification pipeline..."
        report = pipe.run()

        report_filename = f"{job.id}.html"
        report_dest = REPORTS_DIR / report_filename

        raw_reports = sorted(Config.OUTPUT_DIR.glob("byomkesh_raw_report_*.html"),
                             key=lambda p: p.stat().st_mtime)
        if raw_reports:
            shutil.copy2(raw_reports[-1], report_dest)

        job.report_path = report_filename
        job.summary = {
            "pii_numbers": len(report.pii_numbers),
            "pii_words": len(report.pii_words),
            "quasi_ids": report.total_quasi_ids_found,
            "linkage_hits": len([
                lr for lr in report.linkage_results if lr.risk_score >= 0.6
            ]),
            "ai_removed": report.ai_findings_removed,
        }
        job.status = "done"
        job.progress = "Analysis complete!"

    except Exception as exc:
        logger.exception("Pipeline failed for job %s", job.id)
        job.status = "error"
        job.error = str(exc)
        job.progress = f"Error: {exc}"

    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        with _lock:
            _active_count -= 1


# ── API endpoints ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/analyse", response_model=JobStatus)
async def analyse(req: AnalyseRequest):
    global _active_count

    url = req.url.strip()
    if not url:
        raise HTTPException(400, "URL is required")
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Invalid URL")

    with _lock:
        if _active_count >= _MAX_CONCURRENT:
            raise HTTPException(429, "Server busy. Please try again in a few minutes.")
        _active_count += 1

    job = Job(url)
    _jobs[job.id] = job

    thread = threading.Thread(target=_run_pipeline, args=(job,), daemon=True)
    thread.start()

    return JobStatus(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
    )


@app.get("/status/{job_id}", response_model=JobStatus)
async def status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    return JobStatus(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        report_url=f"/report/{job.id}" if job.report_path else None,
        error=job.error,
        elapsed_seconds=int(time.time() - job.started_at),
        summary=job.summary,
    )


@app.get("/report/{job_id}", response_class=HTMLResponse)
async def get_report(job_id: str):
    job = _jobs.get(job_id)
    if not job or not job.report_path:
        raise HTTPException(404, "Report not found")

    report_file = REPORTS_DIR / job.report_path
    if not report_file.exists():
        raise HTTPException(404, "Report file not found")

    return FileResponse(str(report_file), media_type="text/html")


@app.get("/download/{job_id}")
async def download_report(job_id: str):
    job = _jobs.get(job_id)
    if not job or not job.report_path:
        raise HTTPException(404, "Report not found")

    report_file = REPORTS_DIR / job.report_path
    if not report_file.exists():
        raise HTTPException(404, "Report file not found")

    return FileResponse(
        str(report_file),
        media_type="text/html",
        filename=f"byomkesh_report_{job_id}.html",
    )
