"""Offline regression tests for truncated HTTP downloads."""
from datetime import date
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pyarrow.parquet as pq

from dataset import download, path, MARKET


class DownloadTests(unittest.TestCase):
    def test_incomplete_read_is_retried_and_cache_reused(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            day = date(2026, 8, 16)
            source = directory / "source.parquet"
            pq.write_table(pa.table({"a": [1, 2]}), source)
            raw = source.read_bytes()
            response = MagicMock()
            response.__enter__.return_value = response
            response.headers = {"Content-Length": str(len(raw))}
            response.read.side_effect = [IncompleteRead(raw[:10], len(raw)-10), raw]
            with patch("dataset.urlopen", return_value=response) as request, patch("dataset.sleep"):
                download((directory, MARKET, day))
                self.assertEqual(request.call_count, 2)
                self.assertEqual(path(directory, MARKET, day).read_bytes(), raw)
                download((directory, MARKET, day))
                self.assertEqual(request.call_count, 2)

    def test_invalid_cached_file_is_replaced(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            day = date(2026, 8, 16)
            target = path(directory, MARKET, day)
            target.write_bytes(b"partial")
            source = directory / "source.parquet"
            pq.write_table(pa.table({"a": [1]}), source)
            raw = source.read_bytes()
            response = MagicMock()
            response.__enter__.return_value = response
            response.headers = {"Content-Length": str(len(raw))}
            response.read.return_value = raw
            with patch("dataset.urlopen", return_value=response):
                download((directory, MARKET, day))
            self.assertEqual(target.read_bytes(), raw)
            self.assertFalse(target.with_suffix(".part").exists())


if __name__ == "__main__":
    unittest.main()
