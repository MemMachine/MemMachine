"""Errors for providers whose libraries come from an optional extra.

A provider outside the default configuration imports its libraries only when
it is built. When one is missing, `requires_extra` replaces the bare
`ModuleNotFoundError` with an error naming the extra to install.

Each extra's libraries are read from the installed package's metadata
(`Requires-Dist: boto3>=1.40.40; extra == "bedrock"`), so `pyproject.toml`
is the only place they are listed.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from importlib import metadata

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_DISTRIBUTION = "memmachine-server"


class MissingExtraError(ImportError):
    """A provider's library is missing because its extra is not installed."""

    def __init__(self, *, extra: str, provider: str, module: str) -> None:
        """Name the missing module, the provider needing it, and its extra."""
        super().__init__(
            f"{module} is required for {provider}. "
            f'Install it with: pip install "memmachine-server[{extra}]"',
            name=module,
        )
        self.extra = extra
        self.provider = provider

    def __reduce__(self) -> tuple[object, ...]:
        """Rebuild from the keyword arguments, so copy and pickle work.

        ImportError's own reduce passes the message positionally, which the
        keyword-only `__init__` refuses.
        """
        rebuild = partial(
            type(self), extra=self.extra, provider=self.provider, module=self.name
        )
        return (rebuild, (), self.__dict__)


def _extra_requirements(extra: str) -> list[Requirement]:
    """The requirements memmachine-server declares for `extra`, nested extras included.

    Empty when the package's metadata is unavailable.
    """
    try:
        declared = [
            Requirement(line) for line in metadata.requires(_DISTRIBUTION) or []
        ]
    except metadata.PackageNotFoundError:
        return []

    own_name = canonicalize_name(_DISTRIBUTION)
    found: list[Requirement] = []
    visited: set[str] = set()
    pending = [extra]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        for requirement in declared:
            marker = requirement.marker
            # A requirement belongs to the extra when its marker holds with the
            # extra and fails without it, which leaves out required libraries
            # that carry only a platform marker.
            if marker is None or not marker.evaluate({"extra": current}):
                continue
            if marker.evaluate({"extra": ""}):
                continue
            if canonicalize_name(requirement.name) == own_name:
                pending.extend(requirement.extras)
            else:
                found.append(requirement)
    return found


def missing_distributions(extra: str) -> list[str]:
    """The distributions of `extra` that are not installed, by their declared name."""
    missing: list[str] = []
    for requirement in _extra_requirements(extra):
        try:
            metadata.distribution(requirement.name)
        except metadata.PackageNotFoundError:
            if requirement.name not in missing:
                missing.append(requirement.name)
    return missing


@contextmanager
def requires_extra(extra: str, provider: str) -> Iterator[None]:
    """Name `extra` when an import in the block fails because it is not installed.

    The error is replaced only when one of the extra's distributions is
    missing. Otherwise the missing module is something the extra does not
    install, and the error is re-raised unchanged, so a broken import
    elsewhere is not mistaken for a missing extra.
    """
    try:
        yield
    except ModuleNotFoundError as e:
        if not missing_distributions(extra):
            raise
        module = (e.name or "").partition(".")[0]
        raise MissingExtraError(extra=extra, provider=provider, module=module) from e
