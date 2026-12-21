# SPDX-License-Identifier: GPL-2.0-only
"""Unit tests for terminal/serve/host_selfcheck.py (no GPU required)."""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.host_selfcheck import (
    _estimate_pinned_mib,
    run_startup_selfcheck,
    validate_rocblas_tuning,
)


class TestHostSelfcheck(unittest.TestCase):
    def test_estimate_pinned_mib_int8_128k(self) -> None:
        cfg = {"args": ["--kv", "int8", "--max-context", "131072"]}
        # 9612 + 128 + (10 * 1056 * 131072 / 1048576) = 9740 + 1320 = 11060.0 MiB
        self.assertAlmostEqual(_estimate_pinned_mib(cfg), 11060.0, places=1)

    def test_estimate_pinned_mib_q4_128k(self) -> None:
        cfg = {"args": ["--kv", "q4_0", "--max-context", "131072"]}
        # 9740 + 720 = 10460.0 MiB
        self.assertAlmostEqual(_estimate_pinned_mib(cfg), 10460.0, places=1)

    def test_rocblas_valid_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "gfx1034-rocblas-5.8.0.txt"
            f.write_text(
                "# comment\n"
                "STRATA_ROCBLAS_TUNING_V1 gfx1034 5.8.0.\n"
                "f16o 2048 2048 2048 256 12345\n"
                "f16o 2048 2048 2048 512 default\n",
                encoding="utf-8",
            )
            ok, errs = validate_rocblas_tuning(td, expected_version="5.8.0.", expected_arch="gfx1034")
            self.assertTrue(ok, errs)
            self.assertEqual(errs, [])

    def test_rocblas_duplicate_key_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "gfx1034-rocblas-5.8.0.txt"
            f.write_text(
                "STRATA_ROCBLAS_TUNING_V1 gfx1034 5.8.0.\n"
                "f16o 2048 2048 2048 256 12345\n"
                "f16o 2048 2048 2048 256 99999\n",
                encoding="utf-8",
            )
            ok, errs = validate_rocblas_tuning(f, expected_version="5.8.0.", expected_arch="gfx1034")
            self.assertFalse(ok)
            self.assertTrue(any("duplicate key" in e for e in errs), errs)

            buf = io.StringIO()
            ok_run, msgs = run_startup_selfcheck(
                {"env": {"STRATA_ROCBLAS_TUNING": str(f)}},
                stream=buf,
                rocblas_version="5.8.0.",
                gfx_arch="gfx1034",
            )
            self.assertFalse(ok_run)
            self.assertIn("ERROR:", buf.getvalue())
            self.assertIn("duplicate key", buf.getvalue())

    def test_rocblas_version_mismatch_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "gfx1034-rocblas-5.7.0.txt"
            f.write_text(
                "STRATA_ROCBLAS_TUNING_V1 gfx1034 5.7.0.\n"
                "f16o 2048 2048 2048 256 12345\n",
                encoding="utf-8",
            )
            ok, errs = validate_rocblas_tuning(f, expected_version="5.8.0.", expected_arch="gfx1034")
            self.assertFalse(ok)
            self.assertTrue(any("version mismatch" in e for e in errs), errs)

            # Directory lookup with mismatched version also fails loudly
            ok_dir, errs_dir = validate_rocblas_tuning(td, expected_version="5.8.0.", expected_arch="gfx1034")
            self.assertFalse(ok_dir)
            self.assertTrue(any("no rocBLAS tuning table matching" in e for e in errs_dir), errs_dir)

    def test_rocblas_allow_broken_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "gfx1034-rocblas-5.7.0.txt"
            f.write_text("STRATA_ROCBLAS_TUNING_V1 gfx1034 5.7.0.\nf16o 2048 2048 2048 256 1\n", encoding="utf-8")
            buf = io.StringIO()
            ok_run, _ = run_startup_selfcheck(
                {"env": {"STRATA_ROCBLAS_TUNING": str(f), "STRATA_ALLOW_BROKEN_ROCBLAS": "1"}},
                stream=buf,
                rocblas_version="5.8.0.",
                gfx_arch="gfx1034",
            )
            self.assertTrue(ok_run)
            self.assertIn("ERROR:", buf.getvalue())

    def test_repo_gfx1034_table_passes(self) -> None:
        hip_dir = Path(__file__).resolve().parent.parent / "tools" / "hip"
        ok, errs = validate_rocblas_tuning(hip_dir, expected_version="5.8.0.", expected_arch="gfx1034")
        self.assertTrue(ok, errs)


if __name__ == "__main__":
    unittest.main()
