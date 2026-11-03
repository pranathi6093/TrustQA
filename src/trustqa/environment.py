"""Environment diagnostics.

Reports what is actually installed — it never assumes. Used by
``scripts/check_environment.py`` and recorded in PROJECT_STATE.md so that
"tested" claims are tied to a concrete environment.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from importlib import metadata
from typing import Optional

from trustqa.exceptions import DependencyError

# distribution name -> import name
RUNTIME_PACKAGES: dict[str, str] = {
    "docling": "docling",
    "docling-core": "docling_core",
    "pymupdf": "pymupdf",
    "pillow": "PIL",
    "pytesseract": "pytesseract",
    "faiss-cpu": "faiss",
    "rank-bm25": "rank_bm25",
    "sentence-transformers": "sentence_transformers",
    "transformers": "transformers",
    "torch": "torch",
    "sentencepiece": "sentencepiece",
    "pydantic": "pydantic",
    "pyyaml": "yaml",
    "python-dotenv": "dotenv",
    "pandas": "pandas",
    "numpy": "numpy",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "streamlit": "streamlit",
}
DEV_PACKAGES: dict[str, str] = {"pytest": "pytest", "httpx": "httpx"}
MIN_PYTHON = (3, 11)


@dataclass
class PackageStatus:
    name: str
    installed: bool
    version: Optional[str] = None


@dataclass
class TesseractStatus:
    found: bool
    path: Optional[str] = None
    version: Optional[str] = None
    languages: list[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class EnvironmentReport:
    python_version: str
    python_ok: bool
    platform: str
    machine: str
    packages: list[PackageStatus]
    tesseract: TesseractStatus
    hf_reachable: Optional[bool] = None

    @property
    def missing_runtime(self) -> list[str]:
        return [p.name for p in self.packages if p.name in RUNTIME_PACKAGES and not p.installed]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["missing_runtime"] = self.missing_runtime
        return d


def package_status(dist_name: str) -> PackageStatus:
    try:
        return PackageStatus(dist_name, True, metadata.version(dist_name))
    except metadata.PackageNotFoundError:
        return PackageStatus(dist_name, False, None)


def check_tesseract(cmd: Optional[str] = None, timeout_s: int = 20) -> TesseractStatus:
    path = cmd or shutil.which("tesseract")
    if not path:
        return TesseractStatus(
            found=False,
            error="Tesseract executable not found on PATH. pytesseract is only a wrapper; install "
            "Tesseract via your OS package manager and/or set ocr.tesseract_cmd.",
        )
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=timeout_s, check=True)
        first = (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr) else ""
        langs = subprocess.run([path, "--list-langs"], capture_output=True, text=True, timeout=timeout_s, check=True)
        lang_lines = (langs.stdout or "").strip().splitlines()
        languages = [l.strip() for l in lang_lines[1:] if l.strip()]
        return TesseractStatus(True, path, first.replace("tesseract", "").strip() or None, languages)
    except (OSError, subprocess.SubprocessError) as e:
        return TesseractStatus(found=False, path=path, error=f"failed to run {path}: {e}")


def require_tesseract(cmd: Optional[str] = None, languages: str = "eng") -> TesseractStatus:
    """Raise a clear ``DependencyError`` if Tesseract or a required language is missing."""
    status = check_tesseract(cmd)
    if not status.found:
        raise DependencyError(status.error or "Tesseract not available", details={"path": status.path})
    missing = [l for l in languages.split("+") if l and l not in status.languages]
    if missing:
        raise DependencyError(
            f"Tesseract language data missing: {missing}", details={"installed": status.languages}
        )
    return status


def check_hf_reachable(timeout_s: int = 10) -> bool:
    """Network reachability of the Hugging Face Hub (no download)."""
    try:
        req = urllib.request.Request("https://huggingface.co/api/models?limit=1", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (fixed https URL)
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError):
        return False


def collect_report(tesseract_cmd: Optional[str] = None, check_network: bool = False) -> EnvironmentReport:
    pkgs = [package_status(n) for n in [*RUNTIME_PACKAGES, *DEV_PACKAGES]]
    return EnvironmentReport(
        python_version=platform.python_version(),
        python_ok=sys.version_info[:2] >= MIN_PYTHON,
        platform=platform.platform(),
        machine=platform.machine(),
        packages=pkgs,
        tesseract=check_tesseract(tesseract_cmd),
        hf_reachable=check_hf_reachable() if check_network else None,
    )
