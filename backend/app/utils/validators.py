import hashlib
import os
import re
import uuid

from werkzeug.utils import secure_filename

from app.utils.errors import AppError

ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_MIME_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}
PDF_MAGIC_BYTES = b"%PDF-"
MAX_FILENAME_LENGTH = 150


def validate_uuid(value, field_name="id"):
    """Validate that a string is a properly formatted UUID."""
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise AppError(
            f"Invalid {field_name}: must be a valid UUID.",
            status_code=400,
            code="INVALID_UUID",
        ) from exc


def sanitize_pdf_filename(raw_filename):
    """Prevent path traversal and produce a clean, safe PDF filename."""
    if not raw_filename or not isinstance(raw_filename, str):
        raise AppError(
            "Uploaded file must include a valid filename.",
            status_code=400,
            code="INVALID_FILENAME",
        )

    # Reject explicit null bytes or suspicious path traversal sequences
    if "\x00" in raw_filename or ".." in raw_filename:
        raise AppError(
            "Unsafe filename detected.",
            status_code=400,
            code="UNSAFE_FILENAME",
        )

    # Take only the final filename segment (handles both Unix & Windows slashes)
    basename = raw_filename.replace("\\", "/").split("/")[-1].strip()
    cleaned = secure_filename(basename)

    if not cleaned:
        raise AppError(
            "Filename contains no valid characters.",
            status_code=400,
            code="INVALID_FILENAME",
        )

    root, ext = os.path.splitext(cleaned)
    ext = ext.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            "Only PDF files (.pdf) are accepted.",
            status_code=415,
            code="UNSUPPORTED_FILE_TYPE",
        )

    # Collapse repeated underscores and cap length while preserving .pdf
    root = re.sub(r"_+", "_", root).strip("._-") or "document"
    max_root = MAX_FILENAME_LENGTH - len(ext)
    if len(root) > max_root:
        root = root[:max_root]

    return f"{root}{ext}"


def build_storage_path(document_id, safe_filename, user_id=None):
    """Generate a unique, non-colliding storage object path."""
    owner_scope = str(user_id) if user_id else "shared"
    unique_prefix = uuid.uuid4().hex[:8]
    return f"{owner_scope}/{document_id}/{unique_prefix}_{safe_filename}"


def validate_pdf_upload(file_storage, max_size_bytes):
    """Validate uploaded PDF file type, size, magic header, and compute SHA-256."""
    if file_storage is None:
        raise AppError(
            "No file field named 'file' was provided in the request.",
            status_code=400,
            code="MISSING_FILE",
        )

    safe_filename = sanitize_pdf_filename(file_storage.filename)

    mimetype = (file_storage.mimetype or "").lower().strip()
    if mimetype not in ALLOWED_MIME_TYPES:
        raise AppError(
            f"Unsupported MIME type '{mimetype}'. Only PDF files are allowed.",
            status_code=415,
            code="UNSUPPORTED_MEDIA_TYPE",
        )

    # Read bytes once with a +1 byte guard to detect oversized payloads cleanly
    file_bytes = file_storage.read(max_size_bytes + 1)

    if not file_bytes:
        raise AppError(
            "The uploaded PDF file is empty (0 bytes).",
            status_code=400,
            code="EMPTY_FILE",
        )

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise AppError(
            f"File exceeds the {max_mb} MB upload limit.",
            status_code=413,
            code="PAYLOAD_TOO_LARGE",
        )

    # Verify PDF header signature (allow small leading whitespace per PDF spec)
    header = file_bytes[:1024].lstrip()
    if not header.startswith(PDF_MAGIC_BYTES):
        raise AppError(
            "Invalid PDF file content. File header does not match PDF format.",
            status_code=415,
            code="INVALID_PDF_CONTENT",
        )

    content_hash = hashlib.sha256(file_bytes).hexdigest()

    return {
        "filename": safe_filename,
        "file_bytes": file_bytes,
        "file_size": len(file_bytes),
        "file_type": "application/pdf",
        "content_hash": content_hash,
    }
