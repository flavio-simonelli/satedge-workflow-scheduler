"""The text formats of the files: how plain data is parsed from text and written back.

A :class:`Codec` holds everything that depends on the format, so reading and writing a document
are written once, for every format. A new format is a new codec, added to :data:`CODECS`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Codec:
    """A text format of the files.

    Attributes:
        name: Name of the format, as it appears in the error messages.
        suffixes: File extensions of the format, lowercase and with the dot.
        loads: Parses a text into plain data: dictionaries, lists, strings, numbers.
        dumps: Writes plain data as a text, ending with a newline.
        syntax_error: Exception that ``loads`` raises on a text that is not of the format.
    """

    name: str
    suffixes: frozenset[str]
    loads: Callable[[str], object]
    dumps: Callable[[object], str]
    syntax_error: type[Exception]


YAML = Codec(
    name="YAML",
    suffixes=frozenset({".yaml", ".yml"}),
    loads=yaml.safe_load,
    dumps=lambda data: yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    syntax_error=yaml.YAMLError,
)
"""YAML, for the files written by hand: instances, contact plans, epoch states, solvers."""

JSON = Codec(
    name="JSON",
    suffixes=frozenset({".json"}),
    loads=json.loads,
    dumps=lambda data: json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    syntax_error=json.JSONDecodeError,
)
"""JSON, for the files written by the program: results."""

CODECS: tuple[Codec, ...] = (YAML, JSON)
"""Every format the files can be in."""


def codec_for(path: Path, default: Codec) -> Codec:
    """The format of the file at ``path``, from its extension; ``default`` if no format has it.

    The default keeps a file with an unusual name, such as ``result.out``, readable in the
    format its kind of file normally has.
    """
    suffix = path.suffix.lower()
    for codec in CODECS:
        if suffix in codec.suffixes:
            return codec
    return default
