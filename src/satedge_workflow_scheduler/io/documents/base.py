"""Base of the documents, and the version of the format."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

SCHEMA_VERSION = "2.0.0"
"""Version of the document format; a file is read if its major number matches."""


class Document(BaseModel):
    """A part of a file: unknown keys are rejected, and the document cannot change."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FileDocument(Document):
    """A whole file: it carries the version of the format it is written in.

    Attributes:
        schema_version: Version of the format, ``major.minor.patch``; the current one if
            omitted.
    """

    schema_version: str = SCHEMA_VERSION

    @field_validator("schema_version")
    @classmethod
    def _same_major(cls, value: str) -> str:
        return check_schema_version(value)


def check_schema_version(value: str) -> str:
    """Return ``value`` if this reader understands its major version, otherwise raise."""
    if value.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(
            f"unsupported schema version {value!r}: this reader understands "
            f"{SCHEMA_VERSION!r} and its minor versions"
        )
    return value
