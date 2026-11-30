"""Input and output files: the documents that mirror them, and their reading and writing.

This package knows only documents: it does not know the domain. The application translates
documents into domain objects and back.

- :mod:`.documents`: the shape of each file, checked on reading.
- :mod:`.reading`, :mod:`.writing`: documents from and to YAML and JSON files.
- :mod:`.normalize`: the shorthands of the format (ring, contact plan, default deadlines)
  written out, from document to document.
"""

from satedge_workflow_scheduler.io.errors import DocumentAccessError, DocumentError
from satedge_workflow_scheduler.io.normalize import (
    apply_contact_plan,
    explicit_document,
    explicit_topology,
)
from satedge_workflow_scheduler.io.reading import read_document, read_json_document
from satedge_workflow_scheduler.io.writing import (
    write_json_document,
    write_yaml_document,
)

__all__ = [
    "DocumentAccessError",
    "DocumentError",
    "apply_contact_plan",
    "explicit_document",
    "explicit_topology",
    "read_document",
    "read_json_document",
    "write_json_document",
    "write_yaml_document",
]
