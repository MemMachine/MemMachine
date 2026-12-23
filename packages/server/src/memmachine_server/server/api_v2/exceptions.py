"""REST API exception classes."""

import logging
import traceback

from fastapi.exceptions import HTTPException, RequestValidationError
from memmachine_common.api.spec import RestErrorModel

logger = logging.getLogger(__name__)


class RestError(HTTPException):
    """
    Exception with a structured RestErrorModel as the 'detail'.

    Inherits from HTTPException, which dynamically resolves to:
    - FastAPI's HTTPException in server environments (when FastAPI is available)
    - A lightweight fallback Exception in client-only environments (when FastAPI is not installed)

    This design allows RestError to work in both server and client contexts without
    requiring FastAPI as a dependency for client packages. In server environments,
    RestError behaves as a standard FastAPI HTTPException and can be raised in
    FastAPI route handlers. In client environments, it provides the same interface
    but without the FastAPI dependency overhead.
    """

    def __init__(
        self,
        code: int,
        message: str,
        ex: Exception | None = None,
    ) -> None:
        """
        Initialize RestError with structured error details.

        The traceback of `ex` is logged and left out of the details.
        """
        self.payload: RestErrorModel | None = None
        self._ex = ex
        if ex is not None:
            internal_error = str(ex)
            if isinstance(ex, RequestValidationError):
                message = self.format_validation_error_message(ex)
                # The exception's own text also gives the route's file and line.
                internal_error = "\n".join(str(error) for error in ex.errors())

            self.payload = RestErrorModel(
                code=code,
                message=message,
                exception=type(ex).__name__,
                internal_error=internal_error,
                trace="",
            )

        # Call HTTPException with structured detail
        if self.payload is not None:
            logger.warning(
                "exception handling request, code %d, message: %s, payload: %s",
                code,
                message,
                self.payload,
                exc_info=ex,
            )
            super().__init__(status_code=code, detail=self.payload.model_dump())
        else:
            logger.info("error handling request, code %d, message: %s", code, message)
            super().__init__(status_code=code, detail=message)

    def include_traceback(self) -> None:
        """Put the exception's traceback in the details, if there is an exception."""
        if self.payload is None or self._ex is None:
            return
        self.payload.trace = "".join(traceback.format_exception(self._ex)).strip()
        self.detail = self.payload.model_dump()

    @staticmethod
    def format_validation_error_message(exc: RequestValidationError) -> str:
        parts: list[str] = []

        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []) if p != "body")
            msg = err.get("msg", "Invalid value")

            if loc:
                parts.append(f"{loc}: {msg}")
            else:
                parts.append(msg)

        if not parts:
            return "Invalid request payload"

        if len(parts) == 1:
            return f"Invalid request payload: {parts[0]}"

        return "Invalid request payload:\n- " + "\n- ".join(parts)
