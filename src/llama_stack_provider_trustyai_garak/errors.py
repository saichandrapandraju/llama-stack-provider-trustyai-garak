class GarakError(Exception):
    """Base exception for Garak errors"""

    pass


class GarakConfigError(GarakError):
    """Configuration related errors"""

    pass


class GarakValidationError(GarakError):
    """Validation related errors"""

    pass


class BenchmarkNotFoundError(GarakValidationError):
    """Benchmark not found"""

    pass


class GarakScanError(GarakError):
    """A garak run that did not produce a complete scan.

    Carries the run's ``GarakScanResult`` (exit code, timeout, incomplete reason,
    scan.log errors) so callers that only see the exception, such as the KFP scan
    component, can pass the details on.
    """

    # ``result`` defaults to None so the exception can be pickled and copied
    # (both rebuild it from its message alone).
    def __init__(self, message: str, result=None):
        super().__init__(message)
        self.result = result
