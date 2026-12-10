"""Time resolution methods for the UVNS file handler (split from uvns.py)."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone

import numpy as np

logger = logging.getLogger("satpy.readers.uvns")  # same logger name as uvns.py

class TimeMixin:
    """Time resolution methods, extracted from UVNSFileHandler in uvns.py."""

    @property
    def start_time(self):
        """Return the product start time."""
        return self._resolve_file_time("start")

    @property
    def end_time(self):
        """Return the product end time."""
        return self._resolve_file_time("end")

    def _resolve_file_time(self, which):
        """Return the product start or end time.

        Resolution order:

        1. Filename pattern metadata (``start_time`` / ``end_time``).
        2. Global file attributes (``time_coverage_start`` and similar).
        3. Timestamps embedded in the filename.
        4. The file modification time, with a warning (start only).

        The reader's generic file patterns capture no timestamps, so
        the attribute and filename fallbacks are what most UVNS
        products actually use. ``end`` falls back to the resolved
        start time before the modification-time last resort.
        """
        for source in (
            self._time_from_filename_info,
            self._time_from_global_attrs,
            self._time_from_filename_text,
        ):
            value = source(which)
            if value is not None:
                logger.debug(
                    "Resolved %s time via %s: %s",
                    which,
                    source.__name__,
                    value,
                )
                return value

        if which == "end":
            return self._resolve_file_time("start")

        logger.warning(
            "No start time found in filename metadata, file attributes or "
            "filename text for %s; using file modification time",
            self.filename,
        )
        return datetime.fromtimestamp(os.path.getmtime(self.filename))

    def _time_from_filename_info(self, which):
        """Return a pattern-derived time from the filename metadata."""
        key = "start_time" if which == "start" else "end_time"
        value = self.filename_info.get(key)
        return value if isinstance(value, datetime) else None

    def _time_from_global_attrs(self, which):
        """Return a time parsed from a global file attribute."""
        for name in self._GLOBAL_TIME_ATTRS[which]:
            value = self.file_content.get(f"/attr/{name}")
            parsed = self._parse_time_value(value)
            if parsed is not None:
                return parsed
        return None

    def _time_from_filename_text(self, which):
        """Return a timestamp parsed from the filename text.

        The earliest timestamp in the filename is the product start;
        the second earliest is the product end. Later stamps in these
        filenames are processing or nominal times, so a plain
        first/last rule would report those as the product range.
        """
        filename = getattr(self, "filename", None)
        if not filename:
            return None
        basename = os.path.basename(filename)
        for pattern in (r"\d{8}T\d{6}", r"\d{14}"):
            parsed = sorted(
                stamp
                for stamp in (
                    self._parse_time_string(match)
                    for match in re.findall(pattern, basename)
                )
                if stamp is not None
            )
            if not parsed:
                continue
            if which == "start":
                return parsed[0]
            return parsed[1] if len(parsed) > 1 else parsed[0]
        return None

    @staticmethod
    def _parse_time_value(value):
        """Parse a global attribute value into a naive UTC datetime."""
        if isinstance(value, (bytes, np.bytes_)):
            value = bytes(value).decode("utf-8", errors="replace")
        if not isinstance(value, str):
            return None
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1]
        if text.endswith(" UTC"):
            text = text[:-4]
        for candidate in (text, text.replace(" ", "T", 1)):
            try:
                parsed = datetime.fromisoformat(candidate)
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        return None

    @staticmethod
    def _parse_time_string(raw):
        """Parse a compact filename timestamp into a datetime."""
        for time_format in ("%Y%m%dT%H%M%S", "%Y%m%d%H%M%S"):
            try:
                return datetime.strptime(raw, time_format)
            except ValueError:
                continue
        return None
