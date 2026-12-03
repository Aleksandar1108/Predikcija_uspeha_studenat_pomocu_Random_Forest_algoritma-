"""Pokreće pripremu podataka, treniranje, evaluaciju i čuvanje rezultata."""

import sys

from src.pipeline import run


def _console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


if __name__ == "__main__":
    _console_utf8()
    run()
