
# `enable_outlook: bool = False`

**Category**: Tools & Security

## What it does

Mounts the `outlook_tools` LCP toolset — compose and read Microsoft Outlook
items as real, standards-based files. Four tools:

- `tool_outlook_compose_email(file, to, subject, body, ...)` — a genuine
  `.eml` message (RFC 5322/MIME) with plain or HTML body, Cc/Bcc and
  workspace attachments.
- `tool_outlook_create_meeting(file, subject, start, end, attendees, ...)` — an
  `.ics` calendar invitation (iCalendar VEVENT).
- `tool_outlook_create_contact(file, full_name, ...)` — a `.vcf` contact card
  (vCard 3.0).
- `tool_outlook_read_email(file, mode)` — validate and read an existing
  `.eml` (headers, attachment metadata, plain-text and HTML bodies).

Supported artifacts: `.eml`, `.ics`, `.vcf`.

## What to expect — REAL ITEMS, NOT PREVIEWS (critical doctrine)

- The produced file **is** the deliverable. An `.eml` opens natively in
  Outlook, Thunderbird and mail gateways; an `.ics` imports into Outlook,
  Exchange and Google Calendar. The tools never emit a "rendered preview" or
  paste the message text into chat in place of the file.
- **Attachments are workspace-relative only**: absolute paths and `..` are
  rejected (workspace escape), and a missing attachment fails the call
  instead of silently producing a message without it.
- **Invitation updates**: reuse the same `uid` and increment `sequence` to
  update an existing meeting; `method="CANCEL"` cancels it. Datetimes are
  ISO-8601; `end` defaults to `start + 1 hour`; naive values are treated as
  UTC.

Other behavior:

- **NO vision gate and NO pip install**: dependency-free and cross-platform
  (stdlib `email` + hand-built iCalendar) — no COM, no Outlook install, no
  slow first call.
- **RFC-compliant output**: iCalendar lines use CRLF and are folded at 75
  octets (§3.1); `TEXT` values are escaped (`\`, `;`, `,`, newline); HTML
  bodies carry an auto-generated plain-text alternative.
- **Transactional saves**: the produced item is re-parsed and structurally
  validated (message headers/payload; the `VCALENDAR`/`VEVENT` skeleton with
  required `UID`/`DTSTAMP`/`DTSTART`/`DTEND`/`SUMMARY`; `BEGIN`/`END` +
  `VERSION`/`FN` for vCards) and rolled back to its pre-write bytes on
  failure, returning the code `outlook_item_failed_validation`.
- **Fail-closed LCP gate**: `outlook_tools` is office-family and never
  auto-discovers — it appears only when this flag is set **or** an
  `.eml`/`.ics`/`.vcf` file is present in the workspace or the discussion's
  artifacts (file-type auto-admission).

## Recovering generated stuff

- Tools write into the discussion working directory
  (`tool_context["working_dir"]`, i.e. the discussion's `workspace_data_path`).
- Tool result keys: `workspace_file`, `file_name` (sanitized), plus
  `attachment_count`/`to`/`subject` for emails and
  `uid`/`start`/`end`/`attendees` for meetings.
- Files are auto-registered as artifacts by `_sync_tool_artifacts` (workspace
  snapshot diffing) — recover via `discussion.artefacts.get("invite.ics")` or
  open `workspace_file` directly on disk.
- The turn result's `"artefacts"` array also lists them.

## Usage

```python
result = discussion.chat(
    "Draft an email to the client summarizing the Q3 numbers in report.pdf, "
    "then send a meeting invitation for Tuesday 9am with the same agenda",
    enable_outlook=True,
)
# The model calls tool_outlook_compose_email (attaching report.pdf) and
# tool_outlook_create_meeting — two real files, two artifacts.
# Recover: discussion.artefacts.get("draft.eml") / .get("meeting.ics")
```

Triage an existing message:

```python
result = discussion.chat(
    "Read inbox_message.eml and draft a reply that answers every question",
    enable_outlook=True,
)
# The model calls tool_outlook_read_email(mode="full") first, then
# tool_outlook_compose_email for the reply.
```

## Related flags

- [`enable_powerbi`](enable_powerbi.md) — the Power BI semantic-model sibling.
- [`enable_word`](enable_word.md) / [`enable_excel`](enable_excel.md) /
  [`enable_powerpoint`](enable_powerpoint.md) — the OOXML document toolsets.
- [`enable_office_files`](enable_office_files.md) — deprecated legacy umbrella.
  It does **not** admit `outlook_tools`: the legacy flag covers only the four
  OOXML/PDF toolsets.
