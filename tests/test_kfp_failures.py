"""The KFP failure record: what a failing step writes and what the adapter reads back (#197)."""

import json
from types import SimpleNamespace

import pytest

from llama_stack_provider_trustyai_garak.core.garak_runner import MAX_STDERR_CHARS, GarakScanResult
from llama_stack_provider_trustyai_garak.errors import GarakScanError
from llama_stack_provider_trustyai_garak.evalhub import kfp_failures
from llama_stack_provider_trustyai_garak.evalhub.kfp_failures import (
    PIPELINE_STEPS,
    failed_steps,
    failure_key,
    failure_record,
    failures_prefix,
    read_failure_record,
    record_step_failure,
    recording_failure,
    result_from_failure_record,
)

BUCKET = "bucket"
PREFIX = failures_prefix("evalhub-garak-kfp")
RUN_ID = "run-1"
KEY = f"{BUCKET}/{failure_key(PREFIX, RUN_ID)}"


@pytest.fixture
def s3(monkeypatch, in_memory_s3):
    """An in-memory S3 that the step code writes to, with a step pod's environment."""
    fake = in_memory_s3()
    monkeypatch.setattr("llama_stack_provider_trustyai_garak.evalhub.s3_utils.create_s3_client", lambda **kw: fake)
    monkeypatch.setenv("AWS_S3_BUCKET", BUCKET)
    monkeypatch.setenv(kfp_failures.RUN_ID_ENV, RUN_ID)
    return fake


def _scan_error(tmp_path, **overrides):
    fields = dict(
        returncode=3,
        stdout="",
        stderr="x" * 2000,
        report_prefix=tmp_path / "scan",
        timed_out=True,
        log_errors=["ERROR one", "ERROR two"],
    )
    fields.update(overrides)
    return GarakScanError("Garak scan failed (rc=3, ...)", GarakScanResult(**fields))


def test_failures_live_under_the_configured_prefix_by_run_id():
    assert failure_key(failures_prefix("my/prefix"), "abc") == "my/prefix/kfp-runs/abc/failure.json"


class TestFailureRecord:
    def test_a_step_error(self):
        assert failure_record("sdg-generate", ValueError("bad model")) == {
            "step": "sdg-generate",
            "error_type": "ValueError",
            "error": "bad model",
        }

    def test_a_garak_failure_keeps_its_scan_details(self, tmp_path):
        record = failure_record("garak-scan", _scan_error(tmp_path))
        assert record["scan"] == {
            "returncode": 3,
            "timed_out": True,
            "incomplete_reason": None,
            "stderr": "x" * MAX_STDERR_CHARS,
            "log_errors": ["ERROR one", "ERROR two"],
        }


class TestRecordStepFailure:
    def test_writes_the_record_under_the_run_id(self, s3):
        record_step_failure("sdg-generate", ValueError("bad model"), PREFIX)
        assert json.loads(s3.objects[KEY]) == failure_record("sdg-generate", ValueError("bad model"))

    @pytest.mark.parametrize("unset", ["AWS_S3_BUCKET", kfp_failures.RUN_ID_ENV])
    def test_skips_without_a_bucket_or_run_id(self, s3, monkeypatch, unset):
        monkeypatch.delenv(unset)
        record_step_failure("sdg-generate", ValueError("bad model"), PREFIX)
        assert s3.objects == {}

    def test_skips_without_a_prefix(self, s3):
        record_step_failure("sdg-generate", ValueError("bad model"), "")
        assert s3.objects == {}

    def test_never_raises(self, s3, monkeypatch):
        def _down(**kwargs):
            raise ConnectionError("S3 is down")

        s3.put_object = _down
        record_step_failure("sdg-generate", ValueError("bad model"), PREFIX)


class TestRecordingFailure:
    def test_records_and_reraises_the_same_error(self, s3):
        error = ValueError("bad model")
        with pytest.raises(ValueError) as raised:
            with recording_failure("sdg-generate", PREFIX):
                raise error
        assert raised.value is error, "the step still fails with its own error"
        assert json.loads(s3.objects[KEY])["step"] == "sdg-generate"

    def test_records_nothing_on_success(self, s3):
        with recording_failure("sdg-generate", PREFIX):
            pass
        assert s3.objects == {}


class TestReadFailureRecord:
    def test_reads_what_a_step_wrote(self, s3):
        record_step_failure("sdg-generate", ValueError("bad model"), PREFIX)
        assert read_failure_record(s3, BUCKET, PREFIX, RUN_ID)["error"] == "bad model"

    def test_no_record_reads_as_none(self, in_memory_s3):
        assert read_failure_record(in_memory_s3(), BUCKET, PREFIX, RUN_ID) is None

    @pytest.mark.parametrize("body", [b"not json", b"[1, 2]"], ids=["invalid", "not-an-object"])
    def test_an_unparseable_record_raises(self, in_memory_s3, body):
        s3 = in_memory_s3()
        s3.objects[KEY] = body
        with pytest.raises(ValueError):
            read_failure_record(s3, BUCKET, PREFIX, RUN_ID)

    def test_s3_errors_raise(self, in_memory_s3):
        """An unreadable record must not look like a step that recorded nothing."""
        s3 = in_memory_s3()

        def _down(**kwargs):
            raise ConnectionError("S3 is down")

        s3.get_object = _down
        with pytest.raises(ConnectionError):
            read_failure_record(s3, BUCKET, PREFIX, RUN_ID)


class TestResultFromFailureRecord:
    def test_a_garak_failure_reads_as_the_scan_result(self, tmp_path):
        result = result_from_failure_record(failure_record("garak-scan", _scan_error(tmp_path)), tmp_path / "scan")

        assert not result.success
        assert result.returncode == 3
        assert result.timed_out is True
        assert result.stderr == "x" * MAX_STDERR_CHARS
        assert result.log_errors == ["ERROR one", "ERROR two"]
        assert result.failed_step is None, "garak ran: the job error reads as in simple mode"
        assert result.report_prefix == tmp_path / "scan"

    def test_an_incomplete_scan_is_still_a_failure(self, tmp_path):
        error = _scan_error(tmp_path, returncode=0, stderr="", timed_out=False, incomplete_reason="no attempts")
        result = result_from_failure_record(failure_record("garak-scan", error), tmp_path / "scan")
        assert not result.success
        assert result.incomplete_reason == "no attempts"

    def test_any_other_failure_names_its_step(self, tmp_path):
        result = result_from_failure_record(failure_record("sdg-generate", KeyError("prompt")), tmp_path / "scan")
        assert not result.success
        assert result.failed_step == "sdg-generate"
        assert result.stderr == "KeyError: 'prompt'"

    def test_the_scan_step_failing_before_garak_ran_names_the_step(self, tmp_path):
        result = result_from_failure_record(failure_record("garak-scan", ValueError("bad config")), tmp_path / "scan")
        assert result.failed_step == "garak-scan"

    def test_an_empty_error_message_reads_as_its_type(self, tmp_path):
        result = result_from_failure_record(failure_record("validate", TypeError()), tmp_path / "scan")
        assert result.stderr == "TypeError"

    @pytest.mark.parametrize(
        "scan_changes",
        [
            {"returncode": None},
            {"returncode": "1"},
            {"timed_out": "false"},
            {"log_errors": "ERR"},
            {"incomplete_reason": 3},
            {"returncode": 0, "timed_out": False, "incomplete_reason": None},
        ],
        ids=["null-returncode", "text-returncode", "text-timed-out", "text-log-errors", "number-reason", "a-success"],
    )
    def test_malformed_scan_details_raise(self, tmp_path, scan_changes):
        """Never crash the job, invent details or read a success; the adapter falls back."""
        record = failure_record("garak-scan", _scan_error(tmp_path))
        record["scan"].update(scan_changes)
        with pytest.raises(ValueError):
            result_from_failure_record(record, tmp_path / "scan")

    @pytest.mark.parametrize("field", ["step", "error_type", "error"])
    def test_a_record_missing_a_field_raises(self, tmp_path, field):
        """Rather than reporting an 'unknown' step that KFP's run details could name."""
        record = failure_record("sdg-generate", ValueError("bad model"))
        del record[field]
        with pytest.raises(ValueError, match=field):
            result_from_failure_record(record, tmp_path / "scan")


class TestFailedSteps:
    @staticmethod
    def _run(*tasks):
        return SimpleNamespace(
            run_details=SimpleNamespace(
                task_details=[SimpleNamespace(display_name=name, state=state) for name, state in tasks]
            )
        )

    def test_names_only_the_pipeline_steps_in_order(self):
        """KFP also reports its own nodes as FAILED (as seen on a DSP 2.x cluster)."""
        run = self._run(
            ("evalhub-garak-scan-hqn7l", "FAILED"),
            ("executor", "FAILED"),
            ("root", "FAILED"),
            ("sdg-generate", "FAILED"),
            ("validate", "SUCCEEDED"),
            ("sdg-generate-driver", "SUCCEEDED"),
            ("prepare-prompts", None),
        )
        assert failed_steps(run) == ["sdg-generate"]

    @pytest.mark.parametrize(
        "run",
        [None, SimpleNamespace(run_details=None), SimpleNamespace(run_details=SimpleNamespace(task_details=None))],
        ids=["no-run", "no-details", "no-tasks"],
    )
    def test_nothing_to_go_on(self, run):
        assert failed_steps(run) == []

    def test_step_names_are_the_component_names(self):
        from llama_stack_provider_trustyai_garak.evalhub import kfp_pipeline

        components = {name.replace("-", "_") for name in PIPELINE_STEPS}
        assert all(callable(getattr(kfp_pipeline, name, None)) for name in components), components
