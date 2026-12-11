
"""
Outlook Tools — dedicated LCP toolset for Microsoft Outlook artifacts.

Doctrine (read before composing):
- Outlook items are standards-based TEXT documents, so this toolset is
  dependency-free and cross-platform (stdlib ``email`` + hand-built iCalendar):
    * ``.eml`` — RFC 5322 message (MIME multipart when HTML or attachments).
    * ``.ics`` — iCalendar VEVENT invitation (CRLF, folded at 75 octets).
    * ``.vcf`` — vCard 3.0 contact card.
- NEVER fabricate a rendered result: the file IS the deliverable. Compose the
  real message/event so Outlook, Exchange and Google Calendar open it natively.
- Every write is transactional: pre-existing files are snapshotted and restored
  when the produced item fails structural validation (re-parse), so a malformed
  item never reaches the workspace.
- Attachment references MUST be workspace-relative; absolute paths and ``..``
  are rejected (workspace escape).
"""
from __future__ import annotations

import mimetypes
import re
import uuid
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import format_datetime, make_msgid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "Outlook Tools"
TOOL_LIBRARY_DESC = (
    "Compose and read Microsoft Outlook items as standards-based text: ``.eml`` "
    "messages (RFC 5322/MIME with plain or HTML bodies and workspace "
    "attachments), ``.ics`` calendar invitations, and ``.vcf`` contact cards. "
    "Dependency-free and cross-platform (stdlib only). Every write is "
    "transactional: the produced item is re-parsed and structurally validated, "
    "and the pre-existing file is restored on failure so a malformed item never "
    "reaches the workspace. Attachment references are workspace-relative only."
)
TOOL_LIBRARY_ICON = "📧"
TOOL_LIBRARY_FILE_TYPES = [".eml", ".ics", ".vcf"]
# Admitted by the LCP OFFICE-FAMILY SESSION GATE, exactly like word_tools /
# excel_tools / powerpoint_tools: the stem is registered in
# _OFFICE_LIBRARY_STEMS + _PER_SOFTWARE_GATES ("enable_outlook") and
# _PER_SOFTWARE_FILE_TYPES (".eml/.ics/.vcf" auto-admission). Deliberately NO
# TOOL_LIBRARY_LOAD_FLAG here — that gate resolves against host_tool_configs /
# constructor kwargs only, which the chat layer does not populate, so declaring
# one would refuse every mount even when the session flag is live.

_OUTLOOK_SUFFIXES = (".eml", ".ics", ".vcf")
_DEFAULT_EMAIL_NAME = "draft.eml"
_DEFAULT_MEETING_NAME = "meeting.ics"
_MAX_BACKUP_BYTES = 32 * 1024 * 1024
_OUTLOOK_FAILURE_CODE = "outlook_item_failed_validation"
_ICS_LINE_LIMIT = 75

# Deliberately permissive on the domain: single-label hosts are legitimate in
# local/dev deployments and are the documented defaults ("no-reply@localhost").
# What is enforced is the SHAPE that MIME headers require — exactly one '@',
# with a non-empty local part and a non-empty host, and no characters that
# would break a comma-separated address header.
_EMAIL_PATTERN = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+$")
_DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y %H:%M")


def init_tools_library(config: dict = None) -> None:  # noqa: ANN001 - host contract
    """Never raises: this library has no third-party dependency."""
    try:
        _ = config
    except Exception as exc:  # noqa: BLE001 - init must never propagate
        ASCIIColors.warning(f"[outlook_tools] init warning: {exc}")


# ────────────────────────── workspace plumbing ──────────────────────────


def _resolve_working_dir(discussion_instance: Optional[Any]) -> Path:
    """Workspace the tool reads from / writes to (discussion workspace or CWD)."""
    if discussion_instance is not None:
        workspace = getattr(discussion_instance, "workspace_data_path", None)
        if workspace:
            return Path(workspace)
    return Path(".")


def _sanitize_file_name(file: str, default: str) -> str:
    """Strips path components from a file name and applies the default when empty."""
    name = (file or "").strip()
    if not name:
        return default
    name = Path(name.replace("\\", "/")).name
    if not name or name in (".", ".."):
        return default
    return name


def _resolve_existing_file(ref: Any, working_dir: Path) -> Path:
    """Resolves a user reference to an existing item on disk (workspace-anchored)."""
    raw = str(ref or "").strip().strip('"').strip("'")
    candidate = Path(raw)
    literal = candidate if candidate.is_absolute() else (working_dir / candidate)
    if literal.exists():
        return literal
    basename = Path(raw.replace("\\", "/")).name
    if basename:
        for root in (working_dir, working_dir.parent):
            try:
                probe = (root / basename).resolve()
            except (OSError, RuntimeError):
                continue
            if probe.exists():
                return probe
    return literal


def _resolve_workspace_file(ref: Any, working_dir: Path, label: str) -> Path:
    """Resolves a workspace-relative attachment reference (no absolute, no '..')."""
    raw = str(ref or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError(f"{label} reference is empty.")
    normalized = raw.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    candidate = Path(normalized)
    if candidate.is_absolute() or normalized.startswith("/"):
        raise ValueError(f"{label} '{ref}' must be workspace-relative, not absolute.")
    if ".." in candidate.parts:
        raise ValueError(f"{label} '{ref}' must not contain '..' (workspace escape).")
    resolved = (working_dir / candidate).resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} '{ref}' was not found in the workspace.")
    return resolved


def _require_suffix(file: str, allowed: Tuple[str, ...], tool_name: str) -> Optional[Dict[str, Any]]:
    """Returns a structured failure when the extension is outside the allowed set."""
    actual = Path(str(file or "")).suffix.lower()
    if actual not in allowed:
        return {
            "success": False,
            "error": (
                f"{tool_name} requires a {'/'.join(allowed)} file, got "
                f"'{actual or '(no extension)'}'."
            ),
            "code": "wrong_file_type_for_tool",
        }
    return None


def _as_list(value: Any) -> List[Any]:
    """Normalizes None / scalar / sequence into a list (never raises)."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [value]


def _as_dict(value: Any) -> Dict[str, Any]:
    """Normalizes a dict-or-scalar entry into a dict."""
    return dict(value) if isinstance(value, dict) else {}


class _WriteTransaction:
    """Snapshot → write → validate → rollback-on-failure for a single file."""

    def __init__(self) -> None:
        self._snapshots: List[Tuple[Path, Optional[bytes]]] = []

    def write_bytes(self, path: Path, payload: bytes) -> None:
        """Writes a file after snapshotting its previous bytes (if any)."""
        if path.is_file():
            size = path.stat().st_size
            if size > _MAX_BACKUP_BYTES:
                raise ValueError(
                    f"Refusing to overwrite '{path.name}' ({size} bytes): larger than "
                    f"the {_MAX_BACKUP_BYTES} byte backup budget."
                )
            self._snapshots.append((path, path.read_bytes()))
        else:
            self._snapshots.append((path, None))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def rollback(self) -> None:
        """Restores every snapshotted file (deleting files it created)."""
        for path, snapshot in reversed(self._snapshots):
            try:
                if snapshot is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(snapshot)
            except OSError:
                continue


def _success_result(path: Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds the standard success payload (workspace file + context files)."""
    resolved = path.resolve()
    result: Dict[str, Any] = {
        "success": True,
        "workspace_file": str(resolved),
        "context_files": [str(resolved)],
        "file_name": path.name,
        "output": f"Outlook item written and validated: {path.name}",
    }
    if extra:
        result.update(extra)
    return result


def _validation_failure(path: Path, reason: str) -> Dict[str, Any]:
    """Builds the standard rolled-back failure payload."""
    return {
        "success": False,
        "error": (
            f"Outlook Item Integrity Failure [{_OUTLOOK_FAILURE_CODE}]: "
            f"'{path.name}' failed structural validation and was rolled back.\n"
            f"Reason: {reason}\n"
            "The file was restored to its pre-write state. Fix the arguments and "
            "retry. Do NOT re-issue the identical call."
        ),
        "code": _OUTLOOK_FAILURE_CODE,
    }


# ────────────────────────── email validation ──────────────────────────


def _clean_address(value: Any, label: str) -> str:
    """Validates a single email address."""
    address = str(value or "").strip()
    if not address:
        raise ValueError(f"{label} address is empty.")
    if not _EMAIL_PATTERN.match(address):
        raise ValueError(f"{label} address '{address}' is not a valid email address.")
    return address


def _clean_address_list(values: Any, label: str) -> List[str]:
    """Validates a list (or comma-separated string) of email addresses."""
    addresses: List[str] = []
    for entry in _as_list(values):
        candidates = [part.strip() for part in str(entry).split(",") if part.strip()]
        for candidate in candidates or [str(entry)]:
            addresses.append(_clean_address(candidate, label))
    return addresses


def _validate_eml_file(path: Path) -> Tuple[bool, str]:
    """Re-parses a ``.eml`` file and checks it is a usable message."""
    try:
        payload = path.read_bytes()
    except OSError as exc:
        return False, f"cannot read file: {exc}"
    if not payload.strip():
        return False, "the message body is empty"
    try:
        message = BytesParser(policy=policy.default).parsebytes(payload)
    except Exception as exc:  # noqa: BLE001 - parser raises many types
        return False, f"cannot parse the message: {exc}"
    if not message.get("From"):
        return False, "missing 'From' header"
    if not (message.get("To") or message.get("Cc")):
        return False, "missing 'To'/'Cc' header"
    if message.is_multipart():
        parts = list(message.walk())
        if len(parts) < 2:
            return False, "multipart message has no parts"
    elif not (message.get_content() or "").strip() and not message.get("Subject"):
        return False, "message has neither a body nor a subject"
    return True, "ok"


# ────────────────────────── calendar helpers ──────────────────────────


def _parse_datetime(value: Any, label: str) -> datetime:
    """Parses an ISO-8601-ish datetime; naive values are treated as UTC."""
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} is required (ISO-8601, e.g. 2026-03-14T09:00:00).")
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    parsed: Optional[datetime] = None
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        for date_format in _DATE_FORMATS:
            try:
                parsed = datetime.strptime(text, date_format)
                break
            except ValueError:
                continue
    if parsed is None:
        raise ValueError(
            f"{label} '{value}' is not a recognised datetime. Use ISO-8601 "
            "(2026-03-14T09:00:00) or 'YYYY-MM-DD HH:MM'."
        )
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _ics_stamp(moment: datetime) -> str:
    """Formats a datetime as an iCalendar UTC timestamp."""
    return moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _ics_escape(text: Any) -> str:
    """Escapes iCalendar TEXT values (backslash, semicolon, comma, newline)."""
    raw = str(text or "")
    return (
        raw.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def _fold_ics_line(line: str) -> List[str]:
    """Folds an iCalendar content line at 75 octets (RFC 5545 §3.1)."""
    if len(line.encode("utf-8")) <= _ICS_LINE_LIMIT:
        return [line]
    chunks: List[str] = []
    current = bytearray()
    limit = _ICS_LINE_LIMIT
    for char in line:
        encoded = char.encode("utf-8")
        if len(current) + len(encoded) > limit:
            chunks.append(current.decode("utf-8"))
            current = bytearray(b" ")
            limit = _ICS_LINE_LIMIT
        current.extend(encoded)
    if current.strip():
        chunks.append(current.decode("utf-8"))
    return chunks


def _validate_ics_text(text: str) -> Tuple[bool, str]:
    """Structural iCalendar validation (CRLF, VCALENDAR/VEVENT skeleton)."""
    if not text.strip():
        return False, "the calendar document is empty"
    if "\n" in text.replace("\r\n", ""):
        return False, "line endings must be CRLF (found a bare LF)"
    lines = text.split("\r\n")
    if lines[0] != "BEGIN:VCALENDAR":
        return False, "the document must start with BEGIN:VCALENDAR"
    if "END:VCALENDAR" not in lines:
        return False, "missing END:VCALENDAR"
    if lines.count("BEGIN:VEVENT") != 1:
        return False, "the document must contain exactly one VEVENT"
    event_start = lines.index("BEGIN:VEVENT")
    event_end = lines.index("END:VEVENT") if "END:VEVENT" in lines else -1
    if event_end < event_start:
        return False, "missing END:VEVENT"
    event_lines = lines[event_start:event_end]
    for required in ("UID", "DTSTAMP", "DTSTART", "DTEND", "SUMMARY"):
        if not any(line.startswith(f"{required}") or line.startswith(f"{required};")
                   for line in event_lines):
            return False, f"VEVENT is missing the required '{required}' property"
    for line in lines:
        if len(line.encode("utf-8")) > _ICS_LINE_LIMIT:
            return False, f"content line exceeds {_ICS_LINE_LIMIT} octets: '{line[:40]}...'"
    return True, "ok"


def _read_text_raw(path: Path) -> str:
    """Reads text WITHOUT universal-newline translation.

    ``Path.read_text()`` opens in text mode with ``newline=None``, which
    silently rewrites CRLF to LF. iCalendar requires CRLF, so any validator
    that reads through ``read_text()`` rejects every file it just wrote.
    Decoding the raw bytes preserves the exact line endings.
    """
    return path.read_bytes().decode("utf-8", errors="replace")


def _validate_vcf_text(text: str) -> Tuple[bool, str]:
    """Structural vCard 3.0 validation."""
    if not text.strip():
        return False, "the contact card is empty"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "BEGIN:VCARD":
        return False, "the document must start with BEGIN:VCARD"
    if lines[-1] != "END:VCARD":
        return False, "the document must end with END:VCARD"
    if not any(line.startswith("VERSION:") for line in lines):
        return False, "missing VERSION property"
    if not any(line.startswith("FN:") for line in lines):
        return False, "missing FN (formatted name) property"
    return True, "ok"


def _validate_output(path: Path) -> Tuple[bool, str]:
    """Dispatches validation on the produced item's suffix."""
    suffix = path.suffix.lower()
    try:
        text = _read_text_raw(path)
    except OSError as exc:
        return False, f"cannot read file: {exc}"
    if suffix == ".eml":
        return _validate_eml_file(path)
    if suffix == ".ics":
        return _validate_ics_text(text)
    if suffix == ".vcf":
        return _validate_vcf_text(text)
    return False, f"unsupported item suffix '{suffix}'"


# ────────────────────────── tools ──────────────────────────


def tool_outlook_compose_email(
    file: str = _DEFAULT_EMAIL_NAME,
    to: Optional[Any] = None,
    subject: str = "",
    body: str = "",
    cc: Optional[Any] = None,
    bcc: Optional[Any] = None,
    from_address: str = "no-reply@localhost",
    body_format: str = "plain",
    attachments: Optional[Any] = None,
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Composes a real Outlook ``.eml`` message (plain or HTML, with attachments).

    The produced file is a standards-based RFC 5322/MIME message that Outlook,
    Thunderbird and mail gateways open natively — it is NOT a rendered preview.

    Args:
        file: Target ``.eml`` file name (default "draft.eml").
        to: Recipient address(es) — list or comma-separated string.
        subject: Message subject.
        body: Message body (plain text, or HTML when body_format="html").
        cc: Optional Cc recipient address(es).
        bcc: Optional Bcc recipient address(es).
        from_address: Sender address (default "no-reply@localhost").
        body_format: "plain" (default) or "html".
        attachments: Workspace-relative file references to attach.
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, (".eml",), "tool_outlook_compose_email")
        if suffix_failure is not None:
            return suffix_failure

        file_name = _sanitize_file_name(file, _DEFAULT_EMAIL_NAME)
        working_dir = _resolve_working_dir(discussion_instance)

        try:
            recipients = _clean_address_list(to, "to")
            if not recipients:
                return {
                    "success": False,
                    "error": "At least one 'to' recipient is required.",
                }
            cc_list = _clean_address_list(cc, "cc")
            bcc_list = _clean_address_list(bcc, "bcc")
            sender = _clean_address(from_address, "from")
            normalized_format = (body_format or "plain").strip().lower()
            if normalized_format not in ("plain", "html"):
                return {
                    "success": False,
                    "error": f"body_format '{body_format}' is invalid. Use 'plain' or 'html'.",
                }
            attachment_paths = [
                _resolve_workspace_file(ref, working_dir, "Attachment")
                for ref in _as_list(attachments)
            ]
            text_body = body or ""
            if not text_body.strip() and not attachment_paths:
                return {
                    "success": False,
                    "error": "Provide a message body or at least one attachment.",
                }
        except ValueError as spec_error:
            return {"success": False, "error": str(spec_error)}

        message = EmailMessage(policy=policy.SMTP)
        message["From"] = sender
        message["To"] = ", ".join(recipients)
        message["Subject"] = subject or ""
        message["Date"] = format_datetime(datetime.now(timezone.utc))
        message["Message-ID"] = make_msgid(domain=sender.split("@")[-1] or "localhost")
        if cc_list:
            message["Cc"] = ", ".join(cc_list)
        if bcc_list:
            message["Bcc"] = ", ".join(bcc_list)

        if normalized_format == "html":
            plain_fallback = re.sub(r"<[^>]+>", " ", text_body)
            plain_fallback = re.sub(r"\s+", " ", plain_fallback).strip()
            message.set_content(plain_fallback or "This message contains HTML content.")
            message.add_alternative(text_body, subtype="html")
        else:
            message.set_content(text_body)

        for attachment in attachment_paths:
            guessed = mimetypes.guess_type(attachment.name)[0] or "application/octet-stream"
            maintype, _, subtype = guessed.partition("/")
            try:
                payload = attachment.read_bytes()
            except OSError as read_error:
                return {
                    "success": False,
                    "error": f"Cannot read attachment '{attachment.name}': {read_error}",
                }
            message.add_attachment(
                payload,
                maintype=maintype or "application",
                subtype=subtype or "octet-stream",
                filename=attachment.name,
            )

        save_path = working_dir / file_name
        transaction = _WriteTransaction()
        try:
            transaction.write_bytes(save_path, message.as_bytes())
        except (OSError, ValueError) as write_error:
            transaction.rollback()
            return {"success": False, "error": f"Could not write the message: {write_error}"}

        ok, reason = _validate_eml_file(save_path)
        if not ok:
            transaction.rollback()
            return _validation_failure(save_path, reason)

        return _success_result(
            save_path,
            {
                "to": recipients,
                "cc": cc_list,
                "subject": subject,
                "attachment_count": len(attachment_paths),
            },
        )
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure composing the email: {unexpected_err}"}


def tool_outlook_create_meeting(
    file: str = _DEFAULT_MEETING_NAME,
    subject: str = "",
    start: str = "",
    end: str = "",
    organizer: str = "organizer@localhost",
    attendees: Optional[Any] = None,
    location: str = "",
    description: str = "",
    uid: str = "",
    sequence: int = 0,
    method: str = "REQUEST",
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Creates an Outlook calendar invitation as an ``.ics`` (VEVENT) file.

    Args:
        file: Target ``.ics`` file name (default "meeting.ics").
        subject: Meeting title (SUMMARY).
        start: Start datetime (ISO-8601, e.g. 2026-03-14T09:00:00).
        end: End datetime (ISO-8601). Defaults to start + 1 hour.
        organizer: Organizer email address.
        attendees: Attendee addresses, or dicts {"email","name","required"}.
        location: Meeting location.
        description: Agenda / description text.
        uid: Stable event UID (default: freshly generated).
        sequence: Revision number (increment when updating an invite).
        method: "REQUEST" (invite), "CANCEL" or "PUBLISH".
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, (".ics",), "tool_outlook_create_meeting")
        if suffix_failure is not None:
            return suffix_failure

        file_name = _sanitize_file_name(file, _DEFAULT_MEETING_NAME)
        working_dir = _resolve_working_dir(discussion_instance)
        normalized_method = (method or "REQUEST").strip().upper()
        if normalized_method not in ("REQUEST", "CANCEL", "PUBLISH"):
            return {
                "success": False,
                "error": f"method '{method}' is invalid. Use REQUEST, CANCEL or PUBLISH.",
            }

        try:
            if not str(subject or "").strip():
                return {"success": False, "error": "Meeting 'subject' is required."}
            start_dt = _parse_datetime(start, "start")
            end_dt = _parse_datetime(end, "end") if str(end or "").strip() else None
            if end_dt is None:
                from datetime import timedelta

                end_dt = start_dt + timedelta(hours=1)
            if end_dt <= start_dt:
                return {
                    "success": False,
                    "error": "Meeting 'end' must be later than 'start'.",
                }
            organizer_address = _clean_address(organizer, "organizer")
            attendee_lines: List[str] = []
            attendee_addresses: List[str] = []
            for entry in _as_list(attendees):
                spec = _as_dict(entry)
                address = _clean_address(
                    spec.get("email") if spec else entry, "attendee"
                )
                attendee_addresses.append(address)
                name = str(spec.get("name") or "").strip()
                required = spec.get("required", True)
                role = "REQ-PARTICIPANT" if required else "OPT-PARTICIPANT"
                params = f";ROLE={role}"
                if name:
                    params = f";CN={_ics_escape(name)}{params}"
                attendee_lines.append(f"ATTENDEE{params}:mailto:{address}")
        except ValueError as spec_error:
            return {"success": False, "error": str(spec_error)}

        event_uid = str(uid or "").strip() or f"{uuid.uuid4()}@lollms"
        lines: List[str] = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//lollms//Outlook Tools//EN",
            "CALSCALE:GREGORIAN",
            f"METHOD:{normalized_method}",
            "BEGIN:VEVENT",
            f"UID:{event_uid}",
            f"DTSTAMP:{_ics_stamp(datetime.now(timezone.utc))}",
            f"DTSTART:{_ics_stamp(start_dt)}",
            f"DTEND:{_ics_stamp(end_dt)}",
            f"SUMMARY:{_ics_escape(subject)}",
            f"ORGANIZER;CN={_ics_escape(organizer_address)}:mailto:{organizer_address}",
            f"SEQUENCE:{int(sequence)}",
            "STATUS:CONFIRMED",
            "TRANSP:OPAQUE",
        ]
        if str(location or "").strip():
            lines.append(f"LOCATION:{_ics_escape(location)}")
        if str(description or "").strip():
            lines.append(f"DESCRIPTION:{_ics_escape(description)}")
        lines.extend(attendee_lines)
        lines.extend(["END:VEVENT", "END:VCALENDAR"])

        folded: List[str] = []
        for line in lines:
            folded.extend(_fold_ics_line(line))
        document = "".join(f"{line}\r\n" for line in folded)

        ok, reason = _validate_ics_text(document)
        if not ok:
            return {"success": False, "error": f"Generated invitation is invalid: {reason}"}

        save_path = working_dir / file_name
        transaction = _WriteTransaction()
        try:
            transaction.write_bytes(save_path, document.encode("utf-8"))
        except (OSError, ValueError) as write_error:
            transaction.rollback()
            return {"success": False, "error": f"Could not write the invitation: {write_error}"}

        ok, reason = _validate_ics_text(_read_text_raw(save_path))
        if not ok:
            transaction.rollback()
            return _validation_failure(save_path, reason)

        return _success_result(
            save_path,
            {
                "uid": event_uid,
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
                "attendees": attendee_addresses,
                "method": normalized_method,
            },
        )
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure creating the invitation: {unexpected_err}"}


def tool_outlook_create_contact(
    file: str = "contact.vcf",
    full_name: str = "",
    email: str = "",
    phone: str = "",
    organization: str = "",
    title: str = "",
    notes: str = "",
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Creates an Outlook contact card as a vCard 3.0 ``.vcf`` file.

    Args:
        file: Target ``.vcf`` file name (default "contact.vcf").
        full_name: Contact display name (FN).
        email: Contact email address.
        phone: Optional phone number.
        organization: Optional company name.
        title: Optional job title.
        notes: Optional free-form note.
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, (".vcf",), "tool_outlook_create_contact")
        if suffix_failure is not None:
            return suffix_failure

        file_name = _sanitize_file_name(file, "contact.vcf")
        working_dir = _resolve_working_dir(discussion_instance)

        try:
            name = str(full_name or "").strip()
            if not name:
                return {"success": False, "error": "Contact 'full_name' is required."}
            address = _clean_address(email, "email") if str(email or "").strip() else ""
            family, _, given = name.rpartition(" ")
        except ValueError as spec_error:
            return {"success": False, "error": str(spec_error)}

        lines = [
            "BEGIN:VCARD",
            "VERSION:3.0",
            f"N:{_ics_escape(family)};{_ics_escape(given)};;;",
            f"FN:{_ics_escape(name)}",
        ]
        if address:
            lines.append(f"EMAIL;TYPE=INTERNET:{address}")
        if str(phone or "").strip():
            lines.append(f"TEL;TYPE=WORK,VOICE:{_ics_escape(phone)}")
        if str(organization or "").strip():
            lines.append(f"ORG:{_ics_escape(organization)}")
        if str(title or "").strip():
            lines.append(f"TITLE:{_ics_escape(title)}")
        if str(notes or "").strip():
            lines.append(f"NOTE:{_ics_escape(notes)}")
        lines.append("END:VCARD")
        document = "\r\n".join(lines) + "\r\n"

        ok, reason = _validate_vcf_text(document)
        if not ok:
            return {"success": False, "error": f"Generated contact card is invalid: {reason}"}

        save_path = working_dir / file_name
        transaction = _WriteTransaction()
        try:
            transaction.write_bytes(save_path, document.encode("utf-8"))
        except (OSError, ValueError) as write_error:
            transaction.rollback()
            return {"success": False, "error": f"Could not write the contact card: {write_error}"}

        ok, reason = _validate_vcf_text(_read_text_raw(save_path))
        if not ok:
            transaction.rollback()
            return _validation_failure(save_path, reason)

        return _success_result(save_path, {"full_name": name, "email": address})
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure creating the contact: {unexpected_err}"}


def tool_outlook_read_email(
    file: str,
    mode: str = "summary",
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Reads an ``.eml`` message and returns headers, bodies and attachment metadata.

    Args:
        file: Existing ``.eml`` file in the workspace.
        mode: ``summary`` (headers + attachment list), ``full`` (also bodies),
            or ``attachments`` (attachment metadata only).
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, (".eml",), "tool_outlook_read_email")
        if suffix_failure is not None:
            return suffix_failure

        working_dir = _resolve_working_dir(discussion_instance)
        target = _resolve_existing_file(file, working_dir)
        if not target.is_file():
            return {"success": False, "error": f"File not found: {target}"}

        ok, reason = _validate_eml_file(target)
        if not ok:
            return {
                "success": False,
                "error": (
                    f"Outlook Item Integrity Failure [{_OUTLOOK_FAILURE_CODE}]: "
                    f"'{target.name}' cannot be read safely.\nReason: {reason}"
                ),
            }

        normalized_mode = (mode or "summary").strip().lower()
        if normalized_mode not in ("summary", "full", "attachments"):
            return {
                "success": False,
                "error": f"Invalid mode '{mode}'. Use summary, full, or attachments.",
            }

        message = BytesParser(policy=policy.default).parsebytes(target.read_bytes())
        headers = {
            key: message.get(key)
            for key in ("From", "To", "Cc", "Bcc", "Subject", "Date", "Message-ID")
            if message.get(key)
        }
        attachments: List[Dict[str, Any]] = []
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            filename = part.get_filename()
            if not filename:
                continue
            payload = part.get_payload(decode=True) or b""
            attachments.append(
                {
                    "filename": filename,
                    "content_type": part.get_content_type(),
                    "size_bytes": len(payload),
                }
            )

        payload_result: Dict[str, Any] = {
            "success": True,
            "file_name": target.name,
            "workspace_file": str(target.resolve()),
            "mode": normalized_mode,
            "headers": headers,
            "attachment_count": len(attachments),
            "attachments": attachments,
            "output": (
                f"Message '{headers.get('Subject', '(no subject)')}' from "
                f"{headers.get('From', '(unknown)')} — {len(attachments)} attachment(s)."
            ),
        }
        if normalized_mode in ("summary", "full"):
            text_part = message.get_body(preferencelist=("plain",))
            html_part = message.get_body(preferencelist=("html",))
            payload_result["has_plain_body"] = text_part is not None
            payload_result["has_html_body"] = html_part is not None
            if normalized_mode == "full":
                payload_result["text_body"] = (
                    text_part.get_content() if text_part is not None else ""
                )
                payload_result["html_body"] = (
                    html_part.get_content() if html_part is not None else ""
                )
        return payload_result
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure reading the email: {unexpected_err}"}


def get_tools() -> List[Dict[str, Any]]:
    """Returns the tool specifications for the Outlook Tools toolset."""
    return [
        {
            "name": "tool_outlook_compose_email",
            "description": (
                "Composes a REAL Outlook .eml message (RFC 5322/MIME) — plain or HTML "
                "body, Cc/Bcc, and workspace attachments. The file opens natively in "
                "Outlook, Thunderbird and mail gateways; it is not a rendered preview. "
                "Writes are transactional and the message is re-parsed for structural "
                "validation before being committed (rolled back on failure). "
                "Attachment references must be workspace-relative."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": True,
                 "description": "Target .eml file name (default 'draft.eml')."},
                {"name": "to", "type": "list", "optional": False,
                 "description": "Recipient address(es) — list or comma-separated string."},
                {"name": "subject", "type": "str", "optional": True,
                 "description": "Message subject."},
                {"name": "body", "type": "str", "optional": True,
                 "description": "Message body (plain text, or HTML when body_format='html')."},
                {"name": "cc", "type": "list", "optional": True,
                 "description": "Optional Cc recipients."},
                {"name": "bcc", "type": "list", "optional": True,
                 "description": "Optional Bcc recipients."},
                {"name": "from_address", "type": "str", "optional": True,
                 "description": "Sender address (default 'no-reply@localhost')."},
                {"name": "body_format", "type": "str", "optional": True,
                 "description": "'plain' (default) or 'html'."},
                {"name": "attachments", "type": "list", "optional": True,
                 "description": "Workspace-relative file references to attach."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the message was written."},
                {"name": "workspace_file", "type": "str", "description": "Absolute path of the .eml file."},
                {"name": "context_files", "type": "list", "description": "Context files (the .eml)."},
                {"name": "attachment_count", "type": "int", "description": "Number of attached files."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_outlook_compose_email,
            "_source": "outlook_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
        {
            "name": "tool_outlook_create_meeting",
            "description": (
                "Creates an Outlook calendar invitation as an .ics (iCalendar VEVENT) "
                "file — organizer, attendees with CN/ROLE, location, description, "
                "METHOD REQUEST/CANCEL/PUBLISH and SEQUENCE for updates. Lines are "
                "CRLF and folded at 75 octets per RFC 5545, and the document is "
                "re-validated before commit (rolled back on failure)."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": True,
                 "description": "Target .ics file name (default 'meeting.ics')."},
                {"name": "subject", "type": "str", "optional": False,
                 "description": "Meeting title (SUMMARY)."},
                {"name": "start", "type": "str", "optional": False,
                 "description": "Start datetime, ISO-8601 (2026-03-14T09:00:00)."},
                {"name": "end", "type": "str", "optional": True,
                 "description": "End datetime; defaults to start + 1 hour."},
                {"name": "organizer", "type": "str", "optional": True,
                 "description": "Organizer email address."},
                {"name": "attendees", "type": "list", "optional": True,
                 "description": "Attendee addresses or {'email','name','required'} dicts."},
                {"name": "location", "type": "str", "optional": True,
                 "description": "Meeting location."},
                {"name": "description", "type": "str", "optional": True,
                 "description": "Agenda / description text."},
                {"name": "uid", "type": "str", "optional": True,
                 "description": "Stable event UID (reuse it when updating an invite)."},
                {"name": "sequence", "type": "int", "optional": True,
                 "description": "Revision number; increment on updates (default 0)."},
                {"name": "method", "type": "str", "optional": True,
                 "description": "REQUEST (default), CANCEL, or PUBLISH."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the invitation was written."},
                {"name": "workspace_file", "type": "str", "description": "Absolute path of the .ics file."},
                {"name": "uid", "type": "str", "description": "Event UID (reuse on updates)."},
                {"name": "start", "type": "str", "description": "Normalized UTC start timestamp."},
                {"name": "end", "type": "str", "description": "Normalized UTC end timestamp."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_outlook_create_meeting,
            "_source": "outlook_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
        {
            "name": "tool_outlook_create_contact",
            "description": (
                "Creates an Outlook contact card as a vCard 3.0 .vcf file (name, "
                "email, phone, organization, title, note). Validated before commit."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": True,
                 "description": "Target .vcf file name (default 'contact.vcf')."},
                {"name": "full_name", "type": "str", "optional": False,
                 "description": "Contact display name."},
                {"name": "email", "type": "str", "optional": True,
                 "description": "Contact email address."},
                {"name": "phone", "type": "str", "optional": True,
                 "description": "Optional phone number."},
                {"name": "organization", "type": "str", "optional": True,
                 "description": "Optional company name."},
                {"name": "title", "type": "str", "optional": True,
                 "description": "Optional job title."},
                {"name": "notes", "type": "str", "optional": True,
                 "description": "Optional free-form note."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the card was written."},
                {"name": "workspace_file", "type": "str", "description": "Absolute path of the .vcf file."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_outlook_create_contact,
            "_source": "outlook_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
        {
            "name": "tool_outlook_read_email",
            "description": (
                "Reads an .eml message after structural validation and returns the "
                "headers, attachment metadata and (in 'full' mode) the plain-text and "
                "HTML bodies. Use it to summarize or triage a mail file in the workspace."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": False,
                 "description": "Existing .eml file in the workspace."},
                {"name": "mode", "type": "str", "optional": True,
                 "description": "summary (default) | full | attachments."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the read succeeded."},
                {"name": "headers", "type": "object", "description": "From/To/Cc/Subject/Date/Message-ID."},
                {"name": "attachments", "type": "list", "description": "Attachment metadata (filename, content_type, size_bytes)."},
                {"name": "text_body", "type": "str", "description": "Plain-text body (full mode)."},
                {"name": "html_body", "type": "str", "description": "HTML body (full mode)."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_outlook_read_email,
            "_source": "outlook_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
    ]
