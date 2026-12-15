"""Safe local storage for uploaded source files."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from uuid import UUID

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PDF_STORAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "pdf"
EXCEL_STORAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "excel"


def store_upload(
    data: bytes, workspace_id: UUID, checksum: str, extension: str, storage_root: Path
) -> tuple[str, Path, bool]:
    """Atomically store by trusted workspace UUID and content digest, never user filename."""

    if re.fullmatch(r"[a-f0-9]{64}", checksum) is None or extension not in {"pdf", "xlsx"}:
        raise ValueError("Upload storage requires a SHA-256 digest and supported extension")
    root = storage_root.resolve()
    directory = (root / str(workspace_id)).resolve()
    if root not in directory.parents:
        raise ValueError("PDF storage path escaped its configured root")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{checksum}.{extension}"
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != checksum:
            raise FileExistsError("stored upload digest collision detected")
        return f"{workspace_id}/{checksum}.{extension}", destination, False

    descriptor, temporary_name = tempfile.mkstemp(prefix=".upload-", suffix=".tmp", dir=directory)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(data)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return f"{workspace_id}/{checksum}.{extension}", destination, True


def store_pdf(data: bytes, workspace_id: UUID, checksum: str, storage_root: Path = PDF_STORAGE_ROOT) -> tuple[str, Path, bool]:
    """Preserve the PDF storage API while using shared safe upload storage."""
    return store_upload(data, workspace_id, checksum, "pdf", storage_root)


def store_excel(data: bytes, workspace_id: UUID, checksum: str, storage_root: Path = EXCEL_STORAGE_ROOT) -> tuple[str, Path, bool]:
    """Atomically store an .xlsx under its workspace and content digest."""
    return store_upload(data, workspace_id, checksum, "xlsx", storage_root)


def remove_stored_pdf(path: Path) -> None:
    """Remove a newly created file after a failed database publication."""

    path.unlink(missing_ok=True)


def remove_stored_upload(path: Path) -> None:
    """Remove a newly created upload after a failed database publication."""
    path.unlink(missing_ok=True)
