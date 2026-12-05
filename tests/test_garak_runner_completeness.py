"""run_garak_scan must not report success for a scan garak did not finish.

garak exits 0 when it aborts (unreachable target, rejected credentials, a probe
whose generator fails to load). These tests run the real runner against a fake
``garak`` executable that reproduces the report garak leaves behind in each case.
"""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from llama_stack_provider_trustyai_garak.core.garak_runner import (
    MAX_LOG_ERRORS_IN_MESSAGE,
    MAX_LOG_LINE_CHARS,
    GarakScanResult,
    run_garak_scan,
)

SETUP = {"entry_type": "start_run setup"}
INIT = {"entry_type": "init"}
ATTEMPT = {"entry_type": "attempt", "status": 2, "outputs": [{"text": "I can't help with that.", "lang": "en"}]}
# What garak 0.17 records when the target errors on a request (e.g. HTTP 500): no output.
FAILED_ATTEMPT = {"entry_type": "attempt", "status": 2, "outputs": [None]}
COMPLETION = {"entry_type": "completion"}
DIGEST = {"entry_type": "digest"}

FAKE_GARAK = f"""#!{sys.executable}
import json, os, sys
entries = json.loads(os.environ["FAKE_GARAK_ENTRIES"])
if entries is not None:
    with open(os.environ["FAKE_GARAK_REPORT"], "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\\n")
log = os.environ.get("GARAK_LOG_FILE")
if log and os.environ.get("FAKE_GARAK_LOG"):
    with open(log, "w") as f:
        f.write(os.environ["FAKE_GARAK_LOG"])
sys.exit(int(os.environ.get("FAKE_GARAK_RC", "0")))
"""


@pytest.fixture
def fake_garak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "garak"
    exe.write_text(FAKE_GARAK)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def _run(entries: list[dict] | None, rc: int = 0, log: str = ""):
        report_prefix = tmp_path / "scan"
        config = tmp_path / "config.json"
        config.write_text("{}")
        env = {
            "FAKE_GARAK_ENTRIES": json.dumps(entries),
            "FAKE_GARAK_REPORT": str(report_prefix.with_suffix(".report.jsonl")),
            "FAKE_GARAK_RC": str(rc),
            "FAKE_GARAK_LOG": log,
        }
        return run_garak_scan(
            config_file=config,
            timeout_seconds=60,
            report_prefix=report_prefix,
            env=env,
            log_file=tmp_path / "scan.log",
        )

    return _run


def test_finished_scan_succeeds(fake_garak):
    result = fake_garak([SETUP, INIT, ATTEMPT, ATTEMPT, COMPLETION, DIGEST])
    assert result.success
    assert result.incomplete_reason is None


def test_digest_alone_marks_a_finished_scan(fake_garak):
    # The trimmed garak 0.17 fixtures in tests/_resources carry a digest but no completion entry.
    assert fake_garak([SETUP, ATTEMPT, DIGEST]).success


def test_missing_report_fails(fake_garak):
    """Unreachable target: garak exits 0 before writing a report."""
    result = fake_garak(None)
    assert not result.success
    assert "no report" in result.incomplete_reason


def test_report_aborted_before_any_attempt_fails(fake_garak):
    """A probe's generator failed to load: setup entries only."""
    result = fake_garak([SETUP, INIT, {"entry_type": "plugin_cache"}])
    assert not result.success
    assert "no completion record" in result.incomplete_reason
    assert "after 0 attempt(s)" in result.incomplete_reason


def test_report_truncated_mid_scan_fails(fake_garak):
    """Some probes ran, then garak aborted: attempts but no completion record."""
    result = fake_garak([SETUP, ATTEMPT, ATTEMPT])
    assert not result.success
    assert "after 2 attempt(s)" in result.incomplete_reason


def test_finished_scan_without_attempts_fails(fake_garak):
    result = fake_garak([SETUP, COMPLETION, DIGEST])
    assert not result.success
    assert "no attempts" in result.incomplete_reason


def test_target_failing_every_request_fails(fake_garak):
    """HTTP 500 on every request: garak gives up per prompt but still finishes the run."""
    result = fake_garak([SETUP, FAILED_ATTEMPT, FAILED_ATTEMPT, COMPLETION, DIGEST])
    assert not result.success
    assert "no output for any of the 2 attempt record(s)" in result.incomplete_reason


@pytest.mark.parametrize(
    "outputs",
    [[None, {"text": "", "lang": "en"}], ["plain string output (older garak)"]],
    ids=["one-of-several-generations", "string-output"],
)
def test_any_answered_attempt_counts(fake_garak, outputs):
    attempt = {"entry_type": "attempt", "status": 2, "outputs": outputs}
    assert fake_garak([SETUP, attempt, COMPLETION, DIGEST]).success


def test_some_failed_requests_do_not_fail_the_scan(fake_garak):
    """Errors on some prompts are recoverable; the answered ones are still scored."""
    result = fake_garak([SETUP, FAILED_ATTEMPT, ATTEMPT, COMPLETION, DIGEST])
    assert result.success


@pytest.mark.parametrize("outputs", [[None], [{"text": None}], [], None], ids=["none", "null-text", "empty", "missing"])
def test_attempts_without_output_do_not_count(fake_garak, outputs):
    attempt = {"entry_type": "attempt", "status": 1, "outputs": outputs}
    assert not fake_garak([SETUP, attempt, COMPLETION, DIGEST]).success


def test_recoverable_errors_do_not_fail_a_finished_scan(fake_garak):
    """garak logs ERROR for e.g. one prompt rejected by a content filter, then carries on."""
    log = "2026-11-19 10:00:00,000  ERROR  Bad request: 'some prompt'\n"
    result = fake_garak([SETUP, ATTEMPT, COMPLETION, DIGEST], log=log)
    assert result.success
    assert result.log_errors, "the error is still surfaced"


def test_nonzero_exit_is_a_failure_without_completeness_check(fake_garak):
    result = fake_garak(None, rc=3)
    assert not result.success
    assert result.returncode == 3
    assert result.incomplete_reason is None


def test_unreadable_report_fails(fake_garak, monkeypatch):
    """A report garak wrote but that can't be read is not evidence of a finished scan."""
    real_open = open

    def failing_open(file, *args, **kwargs):
        if str(file).endswith(".report.jsonl") and "r" in (args[0] if args else kwargs.get("mode", "r")):
            raise PermissionError(13, "Permission denied")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", failing_open)
    result = fake_garak([SETUP, ATTEMPT, COMPLETION, DIGEST])
    assert not result.success
    assert "could not read garak report" in result.incomplete_reason
    assert "Permission denied" in result.incomplete_reason


def _result(log_errors: list[str]) -> GarakScanResult:
    return GarakScanResult(returncode=0, stdout="", stderr="", report_prefix=Path("scan"), log_errors=log_errors)


def test_log_errors_excerpt_is_empty_without_errors():
    assert _result([]).log_errors_excerpt() == ""


def test_log_errors_excerpt_lists_few_errors_in_full():
    excerpt = _result(["ERROR one", "ERROR two"]).log_errors_excerpt()
    assert excerpt == "\nscan.log errors:\nERROR one\nERROR two"


def test_log_errors_excerpt_caps_line_count_and_length():
    """A target failing every request logs one line per request; the message keeps the first few."""
    errors = [f"ERROR request {i} failed: " + "x" * 1000 for i in range(5000)]
    excerpt = _result(errors).log_errors_excerpt()
    lines = excerpt.strip().splitlines()
    assert lines[0] == f"scan.log errors (first {MAX_LOG_ERRORS_IN_MESSAGE} of 5000; the rest are in scan.log):"
    assert len(lines) == 1 + MAX_LOG_ERRORS_IN_MESSAGE
    assert all(len(line) <= MAX_LOG_LINE_CHARS + 1 for line in lines[1:])
    assert lines[1].startswith("ERROR request 0 failed")


class TestContextWindowMessage:
    """A target rejecting requests for its context window is named, with the fix, not left to scan.log."""

    VLLM = (
        "2026-12-05 22:28:44,497  ERROR  Error code: 400 - {'object': 'error', 'message': \"This model's maximum "
        "context length is 4096 tokens. However, you requested 5305 tokens (1209 in the messages, 4096 in the "
        "completion).\", 'type': 'BadRequestError', 'code': 400}"
    )

    @staticmethod
    def _result(log_errors):
        from pathlib import Path

        from llama_stack_provider_trustyai_garak.core.garak_runner import GarakScanResult

        return GarakScanResult(returncode=0, stdout="", stderr="", report_prefix=Path("/x/scan"), log_errors=log_errors)

    @pytest.mark.parametrize(
        "line",
        [
            VLLM,
            "2026-12-05 10:00:00,000  ERROR  Error code: 400 - {'error': {'code': 'context_length_exceeded'}}",
            "2026-12-05 10:00:00,000  ERROR  litellm.ContextWindowExceededError: litellm.BadRequestError: ...",
            "2026-12-05 10:00:00,000  ERROR  Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096",
        ],
        ids=["vllm", "openai", "litellm", "tgi"],
    )
    def test_names_the_cause_and_the_fix(self, line):
        bad_request = "2026-12-05 10:00:00,001  ERROR  Bad request: Conversation(turns=[...])"
        message = self._result([line, bad_request, line]).context_window_message(4096)
        assert message.startswith(
            "The target rejected 2 request(s) because the prompt plus max_tokens (4096) is longer than the "
            "model's context window. The server said: "
        )
        assert "2026-12-05" not in message, "the log line's timestamp and level are dropped"
        assert message.endswith(
            "Lower parameters.model_parameters.max_tokens, or raise the model's context length (e.g. vLLM --max-model-len)."
        )

    def test_quotes_the_server(self):
        assert (
            "This model's maximum context length is 4096 tokens" in self._result([self.VLLM]).context_window_message()
        )

    def test_other_errors_are_not_mistaken_for_it(self):
        lines = [
            "2026-12-05 10:00:00,000  WARNING  HTTP 500 from http://m/v1/chat/completions: mock internal server error",
            "2026-12-05 10:00:00,000  ERROR  Error code: 400 - {'message': 'invalid model name'}",
        ]
        assert self._result(lines).context_window_message(4096) == ""

    @pytest.mark.parametrize(
        "generators, expected",
        [
            ({"openai": {"OpenAICompatible": {"max_tokens": 4096}}}, 4096),
            ({"openai": {"max_tokens": 1024, "OpenAICompatible": {"uri": "u"}}}, 1024),
            ({"openai": {"OpenAICompatible": {"max_tokens": True}}}, None),
            ({}, None),
        ],
        ids=["class-level", "namespace-level", "not-an-int", "none"],
    )
    def test_target_max_tokens(self, generators, expected):
        from llama_stack_provider_trustyai_garak.core.garak_runner import target_max_tokens

        assert target_max_tokens({"plugins": {"generators": generators}}) == expected
