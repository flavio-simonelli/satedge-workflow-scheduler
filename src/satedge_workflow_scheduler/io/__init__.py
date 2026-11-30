"""Input and output files: the documents that mirror them, and their reading and writing.

This package knows only documents: it does not know the domain. The application translates
documents into domain objects and back.

- :mod:`.documents`: the shape of each file, checked on reading.
- :mod:`.codecs`: the text formats of the files, YAML and JSON.
- :mod:`.reading`, :mod:`.writing`: documents from and to files, in any of those formats.
- :mod:`.normalize`: the shorthands of the format (ring, contact plan, default deadlines)
  written out, from document to document.
"""

from satedge_workflow_scheduler.io.codecs import CODECS, JSON, YAML, Codec, codec_for
from satedge_workflow_scheduler.io.errors import DocumentAccessError, DocumentError
from satedge_workflow_scheduler.io.normalize import (
    apply_contact_plan,
    explicit_document,
    explicit_topology,
)
from satedge_workflow_scheduler.io.reading import read_document
from satedge_workflow_scheduler.io.writing import write_document

__all__ = [
    "CODECS",
    "JSON",
    "YAML",
    "Codec",
    "DocumentAccessError",
    "DocumentError",
    "apply_contact_plan",
    "codec_for",
    "explicit_document",
    "explicit_topology",
    "read_document",
    "write_document",
]
