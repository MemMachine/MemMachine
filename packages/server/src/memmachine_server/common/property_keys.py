"""
The MemMachine property key namespace and validation rules.

Keys beginning with `RESERVED_PROPERTY_KEY_PREFIX` belong to MemMachine and are
built by `reserved_property_key` as `<prefix><system>_<field>`, where `system`
names the component that writes the key; every other key belongs to the
user. The prefix is the distribution name, so its uniqueness is the package
registry's.

Property keys are validated independently of any backend helper so higher-level
components do not depend on backend packages; vector stores enforce their own
identifier contract separately.
"""

import re
from typing import Final

# Matched with fullmatch: `$` also matches before a trailing newline.
_PROPERTY_KEY_RE = re.compile(r"[a-z0-9_]+")
PROPERTY_KEY_MAX_BYTES: Final[int] = 32
"""Maximum length in UTF-8 bytes of a property key."""
RESERVED_PROPERTY_KEY_PREFIX: Final[str] = "memmachine_"


def is_valid_property_key(key: str) -> bool:
    """Return whether `key` satisfies the property key naming contract."""
    return (
        bool(_PROPERTY_KEY_RE.fullmatch(key))
        and len(key.encode()) <= PROPERTY_KEY_MAX_BYTES
    )


def validate_property_key(key: str) -> None:
    """
    Raise ValueError unless `key` satisfies the property key naming contract.

    A key is used exactly as given, never rewritten, so an illegal key is
    rejected rather than repaired.
    """
    if not is_valid_property_key(key):
        raise ValueError(
            f"Property key {key!r} must match [a-z0-9_] and be at most "
            f"{PROPERTY_KEY_MAX_BYTES} bytes."
        )


def is_reserved_property_key(key: str, *, system: str | None = None) -> bool:
    """
    Return whether `key` belongs to MemMachine rather than to the user.

    With `system`, return whether it belongs to that system: whether
    `reserved_property_key(system, ...)` builds it.
    """
    if system is None:
        return key.startswith(RESERVED_PROPERTY_KEY_PREFIX)
    return key.startswith(f"{RESERVED_PROPERTY_KEY_PREFIX}{system}_")


def reserved_property_key(system: str, field: str) -> str:
    """
    Build the reserved property key naming `field` of `system`.

    Raises ValueError if the key is not a valid property key.
    """
    key = f"{RESERVED_PROPERTY_KEY_PREFIX}{system}_{field}"
    if not is_valid_property_key(key):
        raise ValueError(
            f"Reserved property key {key!r} ({len(key.encode())} bytes) does not "
            f"satisfy the property key naming contract: [a-z0-9_], at most "
            f"{PROPERTY_KEY_MAX_BYTES} bytes."
        )
    return key


def validate_user_property_key(key: str) -> None:
    """
    Raise ValueError unless `key` is a legal user property key.

    A user key is a valid property key outside the reserved namespace. It is
    used exactly as given, never rewritten, so an illegal key is rejected
    rather than repaired.
    """
    if is_reserved_property_key(key):
        raise ValueError(
            f"Property key {key!r} is reserved: keys beginning with "
            f"{RESERVED_PROPERTY_KEY_PREFIX!r} belong to MemMachine."
        )
    validate_property_key(key)
