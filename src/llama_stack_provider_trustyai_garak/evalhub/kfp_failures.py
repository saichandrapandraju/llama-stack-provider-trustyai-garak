"""Why a KFP run failed, so the eval-hub job error can say.

KFP reports which step of a run failed but not why. So every step of the pipeline
runs inside :func:`recording_failure`: when the step raises, it writes a failure
record to the garak S3 bucket and re-raises, and the adapter reads the record back
when the run ends FAILED.

The record lives at ``<failures_prefix>/<run id>/failure.json``. Steps get the run
id from their pod's ``pipeline/runid`` label (``KFP_RUN_ID``) and the prefix as an
input. Neither depends on the eval-hub job, so steps cached across jobs (taxonomy,
SDG) keep their cache. The bucket and credentials come from the same Data
Connection secret the steps and the adapter already use for scan files.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..core.garak_runner import MAX_STDERR_CHARS, GarakScanResult

logger = logging.getLogger(__name__)

# The pipeline's steps, named as KFP reports its tasks (component names with hyphens).
PIPELINE_STEPS = (
    "validate",
    "resolve-taxonomy",
    "sdg-generate",
    "prepare-prompts",
    "garak-scan",
    "write-kfp-outputs",
)

RUN_ID_ENV = "KFP_RUN_ID"
RUN_ID_FIELD_PATH = "metadata.labels['pipeline/runid']"
FAILURE_FILE = "failure.json"


def failures_prefix(s3_prefix: str) -> str:
    """Where a deployment's failure records go, under its configured ``kfp_config.s3_prefix``."""
    return f"{s3_prefix}/kfp-runs"


def failure_key(prefix: str, run_id: str) -> str:
    return f"{prefix}/{run_id}/{FAILURE_FILE}"


def failure_record(step: str, exc: BaseException) -> dict[str, Any]:
    """Describe a failed step. A failed garak run also carries its scan details."""
    record: dict[str, Any] = {"step": step, "error_type": type(exc).__name__, "error": str(exc)}
    result = getattr(exc, "result", None)
    if isinstance(result, GarakScanResult):
        record["scan"] = {
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "incomplete_reason": result.incomplete_reason,
            "stderr": result.stderr[:MAX_STDERR_CHARS] if result.stderr else "",
            "log_errors": result.log_errors,
        }
    return record


def record_step_failure(step: str, exc: BaseException, prefix: str) -> None:
    """Write ``step``'s failure record to S3. Never raises: the step's own error matters more."""
    run_id = os.environ.get(RUN_ID_ENV, "")
    bucket = os.environ.get("AWS_S3_BUCKET", "")
    if not (run_id and bucket and prefix):
        logger.warning(
            "Not recording the failure of step %s (run id=%r, bucket=%r, prefix=%r)", step, run_id, bucket, prefix
        )
        return
    key = failure_key(prefix, run_id)
    try:
        from .s3_utils import create_s3_client

        body = json.dumps(failure_record(step, exc), indent=1).encode("utf-8")
        create_s3_client().put_object(Bucket=bucket, Key=key, Body=body)
        logger.info("Recorded the failure of step %s at s3://%s/%s", step, bucket, key)
    except Exception as write_exc:
        logger.warning("Could not record the failure of step %s: %s", step, write_exc)


@contextmanager
def recording_failure(step: str, prefix: str) -> Iterator[None]:
    """Run a step's body; if it raises, record why and re-raise so the run ends FAILED."""
    try:
        yield
    except Exception as exc:
        record_step_failure(step, exc, prefix)
        raise


def read_failure_record(s3, bucket: str, prefix: str, run_id: str) -> dict[str, Any] | None:
    """The run's failure record, or None when there is none or it can't be parsed."""
    key = failure_key(prefix, run_id)
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as exc:
        if "NoSuchKey" not in type(exc).__name__ and "NoSuchKey" not in str(exc):
            logger.warning("Could not read s3://%s/%s: %s", bucket, key, exc)
        return None
    try:
        record = json.loads(body)
    except ValueError as exc:
        logger.warning("Could not parse s3://%s/%s: %s", bucket, key, exc)
        return None
    return record if isinstance(record, dict) else None


def result_from_failure_record(record: dict[str, Any], report_prefix: Path) -> GarakScanResult:
    """The failed run's result, rebuilt from its failure record.

    A failed garak run keeps its scan details, so the job error reads as in simple
    mode. Any other failure (another step, or the scan step before garak ran) names
    the step, with its error as the result's stderr.
    """
    scan = record.get("scan")
    if isinstance(scan, dict):
        return GarakScanResult(
            returncode=int(scan.get("returncode", 1)),
            stdout="",
            stderr=str(scan.get("stderr") or ""),
            report_prefix=report_prefix,
            timed_out=bool(scan.get("timed_out", False)),
            log_errors=[str(line) for line in scan.get("log_errors") or []],
            incomplete_reason=scan.get("incomplete_reason"),
        )
    error = str(record.get("error") or "")
    error_type = record.get("error_type")
    return GarakScanResult(
        returncode=1,
        stdout="",
        stderr=f"{error_type}: {error}" if error_type else error,
        report_prefix=report_prefix,
        failed_step=str(record.get("step") or "unknown"),
    )


def failed_steps(run) -> list[str]:
    """The pipeline steps KFP reports as FAILED in ``run`` (a ``get_run`` response).

    KFP also lists its own nodes (``root``, ``executor``, drivers, the workflow), so
    only names from :data:`PIPELINE_STEPS` are returned, in pipeline order.
    """
    details = getattr(getattr(run, "run_details", None), "task_details", None) or []
    failed = {getattr(task, "display_name", None) for task in details if getattr(task, "state", None) == "FAILED"}
    return [step for step in PIPELINE_STEPS if step in failed]
