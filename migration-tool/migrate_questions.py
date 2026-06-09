"""
migrate_questions.py
====================

Production-ready question-bank migration tool.

Reads multiple JSON files matching a glob, validates every entry against the
schema defined in `config.json`, deduplicates, remaps IDs, and writes a single
clean `questions_master.json` plus a human-readable `migration_report.txt`.

Design goals
------------
- Zero external dependencies (stdlib only).
- Cross-platform (Windows / macOS / Linux) via `pathlib`.
- Idempotent: re-running produces the same final state.
- Atomic writes: never leaves a half-written file on disk.
- Defensive: skips malformed files, logs every rejection, never crashes the
  whole batch because of one bad entry.
- Auditable: every run produces a timestamped backup, a log file, and a
  migration report.

Usage
-----
    # Default (reads ./config.json)
    python migrate_questions.py

    # Custom config
    python migrate_questions.py --config path/to/config.json

    # Dry run — validates & reports, but does NOT touch the output file
    python migrate_questions.py --dry-run

    # Skip the backup step (e.g. for a clean dev environment)
    python migrate_questions.py --no-backup
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------
# Centralised here (and partially overridable via config.json) so the rest of
# the script has a single source of truth for "what is a valid question?".

#: Field-name -> expected JSON type. Anything missing or wrong-typed → reject.
FIELD_TYPES: dict[str, type] = {
    "id": int,
    "category": str,
    "cefr_level": str,
    "question_type": str,
    "question_text": str,
    "options": list,
    "correct_answer": str,
    "explanation": str,
    "tags": list,
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MigrationConfig:
    """Strongly-typed view over `config.json` with safe defaults."""

    input_dir: Path
    output_dir: Path
    backup_dir: Path
    log_dir: Path
    current_questions_file: Path
    glob_pattern: str

    required_fields: list[str]
    options_min: int
    options_max: int
    require_letter_prefix: bool
    valid_letter_prefixes: list[str]
    duplicate_detection: str
    cefr_levels_allowed: list[str] | None
    question_types_allowed: list[str] | None

    id_strategy: str
    id_start: int
    preserve_order_by: str

    master_filename: str
    report_filename: str
    indent: int
    ensure_ascii: bool

    create_backup: bool
    atomic_write: bool
    max_file_size_mb: int
    fail_on_no_input: bool

    @classmethod
    def from_dict(cls, raw: dict[str, Any], base_dir: Path) -> "MigrationConfig":
        """Build a config from a raw dict, resolving relative paths against base_dir."""
        paths = raw.get("paths", {})
        val = raw.get("validation", {})
        ids = raw.get("id_remap", {})
        out = raw.get("output", {})
        safety = raw.get("safety", {})

        def P(key: str, default: str) -> Path:
            return (base_dir / paths.get(key, default)).resolve()

        return cls(
            input_dir=P("input_dir", "data/input"),
            output_dir=P("output_dir", "data/output"),
            backup_dir=P("backup_dir", "data/backup"),
            log_dir=P("log_dir", "logs"),
            current_questions_file=P(
                "current_questions_file", "data/output/questions_master.json"
            ),
            glob_pattern=paths.get("glob_pattern", "questions_*.json"),
            required_fields=val.get(
                "required_fields",
                list(FIELD_TYPES.keys()),
            ),
            options_min=int(val.get("options_min", 2)),
            options_max=int(val.get("options_max", 6)),
            require_letter_prefix=bool(val.get("require_letter_prefix", True)),
            valid_letter_prefixes=val.get(
                "valid_letter_prefixes",
                ["A)", "B)", "C)", "D)", "E)", "F)"],
            ),
            duplicate_detection=val.get(
                "duplicate_detection", "question_text_normalized"
            ),
            cefr_levels_allowed=val.get("cefr_levels_allowed"),
            question_types_allowed=val.get("question_types_allowed"),
            id_strategy=ids.get("strategy", "sequential"),
            id_start=int(ids.get("start_id", 1)),
            preserve_order_by=ids.get(
                "preserve_order_by", "file_discovery_then_original_id"
            ),
            master_filename=out.get("master_filename", "questions_master.json"),
            report_filename=out.get("report_filename", "migration_report.txt"),
            indent=int(out.get("indent", 2)),
            ensure_ascii=bool(out.get("ensure_ascii", False)),
            create_backup=bool(safety.get("create_backup", True)),
            atomic_write=bool(safety.get("atomic_write", True)),
            max_file_size_mb=int(safety.get("max_file_size_mb", 100)),
            fail_on_no_input=bool(safety.get("fail_on_no_input", True)),
        )


@dataclass
class MigrationReport:
    """Accumulates counters & per-file stats. Serialised to `migration_report.txt` at the end."""

    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished_at: str = ""
    dry_run: bool = False

    files_total: int = 0
    files_succeeded: int = 0
    files_failed: int = 0
    files_skipped_empty: int = 0

    entries_read: int = 0
    entries_invalid: int = 0
    entries_duplicate: int = 0
    entries_kept: int = 0
    ids_remapped: int = 0

    invalid_reasons: Counter = field(default_factory=Counter)
    duplicate_examples: list[str] = field(default_factory=list)
    file_failures: list[str] = field(default_factory=list)
    cefr_distribution: Counter = field(default_factory=Counter)
    category_distribution: Counter = field(default_factory=Counter)
    backup_path: str = ""

    def add_invalid(self, reason: str) -> None:
        self.invalid_reasons[reason] += 1

    def render(self) -> str:
        """Render the human-readable report."""
        lines: list[str] = []
        lines.append("=" * 64)
        lines.append("  QUESTION BANK MIGRATION REPORT")
        lines.append("=" * 64)
        lines.append(f"Started:           {self.started_at}")
        lines.append(f"Finished:          {self.finished_at}")
        lines.append(f"Mode:              {'DRY RUN' if self.dry_run else 'LIVE'}")
        lines.append("")
        lines.append("─ Files ─")
        lines.append(f"  Total files matched:     {self.files_total}")
        lines.append(f"  Succeeded:               {self.files_succeeded}")
        lines.append(f"  Failed to parse:         {self.files_failed}")
        lines.append(f"  Empty / no entries:      {self.files_skipped_empty}")
        if self.file_failures:
            lines.append("  Failures:")
            for f in self.file_failures:
                lines.append(f"    • {f}")
        lines.append("")
        lines.append("─ Entries ─")
        lines.append(f"  Read from disk:          {self.entries_read}")
        lines.append(f"  Rejected (invalid):      {self.entries_invalid}")
        lines.append(f"  Rejected (duplicate):    {self.entries_duplicate}")
        lines.append(f"  Kept in master file:     {self.entries_kept}")
        lines.append(f"  IDs remapped:            {self.ids_remapped}")
        lines.append("")
        if self.invalid_reasons:
            lines.append("─ Invalid-entry reasons (top 10) ─")
            for reason, n in self.invalid_reasons.most_common(10):
                lines.append(f"  {n:>6}  {reason}")
            lines.append("")
        if self.duplicate_examples:
            lines.append("─ Duplicate examples (first 5) ─")
            for d in self.duplicate_examples[:5]:
                lines.append(f"  • {d}")
            lines.append("")
        lines.append("─ CEFR distribution ─")
        if self.cefr_distribution:
            for k, n in sorted(self.cefr_distribution.items()):
                lines.append(f"  {k:<8} {n}")
        else:
            lines.append("  (none)")
        lines.append("")
        lines.append("─ Category distribution ─")
        if self.category_distribution:
            for k, n in sorted(self.category_distribution.items()):
                lines.append(f"  {k:<32} {n}")
        else:
            lines.append("  (none)")
        lines.append("")
        if self.backup_path:
            lines.append(f"─ Backup ─\n  {self.backup_path}")
        lines.append("=" * 64)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class ValidationError(ValueError):
    """Raised when a single question entry fails schema validation."""


def validate_question(
    raw: Any,
    *,
    idx: int,
    source_file: str,
    cfg: MigrationConfig,
) -> dict[str, Any]:
    """
    Validate one parsed JSON entry against the schema. Returns the entry
    (possibly with the `id` field normalised) on success; raises
    `ValidationError` with a precise reason on failure.

    Validation order (cheapest → most expensive):
        1. Type is dict
        2. Required fields present
        3. Each field is of the expected JSON type
        4. Range checks (options length, etc.)
        5. Cross-field invariants (correct_answer ∈ options, letter prefix)
    """
    if not isinstance(raw, dict):
        raise ValidationError(f"entry #{idx} is not an object (got {type(raw).__name__})")

    # 2. Required fields
    missing = [f for f in cfg.required_fields if f not in raw]
    if missing:
        raise ValidationError(f"missing required field(s): {', '.join(missing)}")

    # 3. Type check
    for field_name, expected_type in FIELD_TYPES.items():
        if field_name not in raw:
            continue
        # bool is a subclass of int in Python — exclude it for the `id` field
        if expected_type is int and isinstance(raw[field_name], bool):
            raise ValidationError(f"`{field_name}` must be int, got bool")
        if not isinstance(raw[field_name], expected_type):
            actual = type(raw[field_name]).__name__
            want = expected_type.__name__
            raise ValidationError(f"`{field_name}` must be {want}, got {actual}")

    # 4. Range checks
    options = raw["options"]
    n_opts = len(options)
    if n_opts < cfg.options_min or n_opts > cfg.options_max:
        raise ValidationError(
            f"`options` length {n_opts} not in [{cfg.options_min},{cfg.options_max}]"
        )
    for i, opt in enumerate(options):
        if not isinstance(opt, str) or not opt.strip():
            raise ValidationError(f"`options[{i}]` is empty or not a string")

    # 5. Cross-field invariants
    correct = raw["correct_answer"]
    if not isinstance(correct, str) or not correct.strip():
        raise ValidationError("`correct_answer` is empty or not a string")
    if correct not in options:
        raise ValidationError(
            f"`correct_answer` {correct!r} is not present in `options`"
        )

    # Letter-prefix convention: every option and the correct answer must
    # start with one of the configured prefixes (e.g. "A) ").
    if cfg.require_letter_prefix:
        prefix_re = re.compile(r"^([A-Z])\)\s")
        for i, opt in enumerate(options):
            m = prefix_re.match(opt)
            if not m:
                raise ValidationError(
                    f"`options[{i}]` {opt!r} is missing 'X) ' letter prefix"
                )
            prefix = f"{m.group(1)})"
            if prefix not in cfg.valid_letter_prefixes:
                raise ValidationError(
                    f"`options[{i}]` has invalid prefix {prefix!r}"
                )
        if not prefix_re.match(correct):
            raise ValidationError(
                f"`correct_answer` {correct!r} is missing 'X) ' letter prefix"
            )

    # CEFR level / question_type allow-lists (if configured)
    if cfg.cefr_levels_allowed is not None and raw["cefr_level"] not in cfg.cefr_levels_allowed:
        raise ValidationError(
            f"`cefr_level` {raw['cefr_level']!r} not in allowed list"
        )
    if cfg.question_types_allowed is not None and raw["question_type"] not in cfg.question_types_allowed:
        raise ValidationError(
            f"`question_type` {raw['question_type']!r} not in allowed list"
        )

    # Light text sanity
    qtext = raw["question_text"].strip()
    if len(qtext) < 5:
        raise ValidationError("`question_text` is suspiciously short (<5 chars)")

    # tags must be a list of strings
    for i, tag in enumerate(raw["tags"]):
        if not isinstance(tag, str) or not tag.strip():
            raise ValidationError(f"`tags[{i}]` is empty or not a string")

    # `id` may be int or string-int — coerce to int for downstream.
    if not isinstance(raw["id"], int):
        try:
            raw["id"] = int(raw["id"])
        except (TypeError, ValueError):
            raise ValidationError(f"`id` {raw['id']!r} is not coercible to int")

    # Annotate provenance for debugging (not part of the schema, but harmless).
    raw["_source_file"] = source_file
    return raw


# ---------------------------------------------------------------------------
# Backup
# ---------------------------------------------------------------------------


def make_backup(src: Path, backup_dir: Path) -> Path | None:
    """
    Create a timestamped copy of `src` inside `backup_dir`. Returns the
    destination path, or `None` if `src` does not exist.
    """
    if not src.exists():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = src.suffix or ".json"
    dest = backup_dir / f"{src.stem}_backup_{ts}{suffix}"
    # Use copy2 to preserve mtime; the backup is read-only by intent.
    import shutil

    shutil.copy2(src, dest)
    return dest


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, content: str) -> None:
    """
    Write `content` to `path` atomically: write to a temp file in the same
    directory, fsync it, close it, then rename. The rename is atomic on POSIX
    and best-effort on Windows (still safe — we never truncate `path` directly).

    On Windows, the file descriptor returned by `mkstemp` must be closed
    *before* `Path.replace()` is called, or the rename will fail with
    `[WinError 32] The process cannot access the file…`.
    """
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        # 1. Write the content via the OS-level fd (no name conflict with
        #    the eventual rename target, and no double-open on Windows).
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # fsync is best-effort — some filesystems (e.g. Windows
                # network shares) don't support it.
                pass
        # 2. The fd is already closed by `os.fdopen` exiting its context.
        # 3. Atomic rename onto the target path.
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# ID remapping
# ---------------------------------------------------------------------------


def remap_ids_sequential(
    questions: list[dict[str, Any]],
    *,
    start_id: int = 1,
) -> tuple[list[dict[str, Any]], int]:
    """
    Rewrite every entry's `id` to a unique sequential value, preserving the
    order of the input list. Returns the new list and the count of IDs that
    were actually changed.
    """
    remapped: list[dict[str, Any]] = []
    changed = 0
    next_id = start_id
    for q in questions:
        new_q = dict(q)  # shallow copy
        if new_q.get("id") != next_id:
            changed += 1
        new_q["id"] = next_id
        next_id += 1
        remapped.append(new_q)
    return remapped, changed


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------


_NORMALISE_RE = re.compile(r"\s+")


def _normalise_text(s: str) -> str:
    return _NORMALISE_RE.sub(" ", s).strip().lower()


def dedupe_by_question_text(
    questions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, list[str]]:
    """
    Drop later occurrences of a normalised question_text. Returns the
    surviving list, the count of dropped entries, and up to 5 example
    duplicate texts (for the migration report).
    """
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    dropped = 0
    examples: list[str] = []
    for q in questions:
        key = _normalise_text(q["question_text"])
        if key in seen:
            dropped += 1
            if len(examples) < 5:
                examples.append(q["question_text"][:80])
            continue
        seen.add(key)
        out.append(q)
    return out, dropped, examples


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------


def process_file(
    path: Path,
    cfg: MigrationConfig,
    report: MigrationReport,
) -> list[dict[str, Any]]:
    """
    Read one input file, validate every entry, return the surviving entries.
    On unrecoverable parse errors the file is skipped and the failure is
    recorded in the report.
    """
    log = logging.getLogger("migrate")
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > cfg.max_file_size_mb:
            raise ValueError(
                f"file is {size_mb:.1f} MB, exceeds limit {cfg.max_file_size_mb} MB"
            )
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        # OSError = I/O problem, ValueError = JSON parse / size limit
        msg = f"{path.name}: {type(e).__name__}: {e}"
        log.error("✗ %s", msg)
        report.files_failed += 1
        report.file_failures.append(msg)
        return []

    if not isinstance(data, list):
        msg = f"{path.name}: top-level JSON is not an array (got {type(data).__name__})"
        log.error("✗ %s", msg)
        report.files_failed += 1
        report.file_failures.append(msg)
        return []

    if len(data) == 0:
        log.warning("• %s: empty file, skipping", path.name)
        report.files_skipped_empty += 1
        return []

    log.info("✓ %s: %d entries", path.name, len(data))
    report.files_succeeded += 1
    report.entries_read += len(data)

    valid: list[dict[str, Any]] = []
    for idx, entry in enumerate(data):
        try:
            valid.append(validate_question(entry, idx=idx, source_file=path.name, cfg=cfg))
        except ValidationError as ve:
            report.entries_invalid += 1
            report.add_invalid(str(ve))
            log.debug("  reject #%d in %s: %s", idx, path.name, ve)
    return valid


# ---------------------------------------------------------------------------
# Main migration pipeline
# ---------------------------------------------------------------------------


def run_migration(cfg: MigrationConfig, *, dry_run: bool = False, no_backup: bool = False) -> MigrationReport:
    log = logging.getLogger("migrate")
    report = MigrationReport(dry_run=dry_run)

    # ---- 1. Discover input files ----
    cfg.input_dir.mkdir(parents=True, exist_ok=True)
    input_files = sorted(cfg.input_dir.glob(cfg.glob_pattern))
    report.files_total = len(input_files)
    log.info("Discovered %d input file(s) matching %s in %s",
             len(input_files), cfg.glob_pattern, cfg.input_dir)
    if not input_files:
        msg = f"No input files found in {cfg.input_dir} (glob={cfg.glob_pattern})"
        if cfg.fail_on_no_input:
            log.error("✗ %s", msg)
            raise SystemExit(msg)
        log.warning("⚠ %s — continuing with empty result", msg)

    # ---- 2. Backup existing master file (if any) ----
    if cfg.create_backup and not no_backup and not dry_run:
        backup_path = make_backup(cfg.current_questions_file, cfg.backup_dir)
        if backup_path:
            report.backup_path = str(backup_path)
            log.info("Backup created: %s", backup_path)
        else:
            log.info("No existing file to back up at %s", cfg.current_questions_file)

    # ---- 3. Parse + validate every file ----
    all_valid: list[dict[str, Any]] = []
    for path in input_files:
        all_valid.extend(process_file(path, cfg, report))
    log.info(
        "Validation done. read=%d  invalid=%d  kept=%d",
        report.entries_read, report.entries_invalid, len(all_valid),
    )

    # ---- 4. Deduplicate ----
    if cfg.duplicate_detection == "question_text_normalized":
        all_valid, dropped, examples = dedupe_by_question_text(all_valid)
        report.entries_duplicate = dropped
        report.duplicate_examples = examples
        log.info("Dedupe: dropped %d duplicate(s)", dropped)
    else:
        log.info("Dedupe skipped (mode=%s)", cfg.duplicate_detection)

    # ---- 5. Remap IDs ----
    if cfg.id_strategy == "sequential":
        all_valid, changed = remap_ids_sequential(all_valid, start_id=cfg.id_start)
        report.ids_remapped = changed
        log.info("ID remap: rewrote %d id(s) (sequential, start=%d)", changed, cfg.id_start)
    else:
        log.warning("⚠ Unknown id_strategy %r — leaving IDs untouched", cfg.id_strategy)

    # ---- 6. Drop the provenance annotation before writing ----
    cleaned: list[dict[str, Any]] = []
    for q in all_valid:
        q.pop("_source_file", None)
        cleaned.append(q)
    report.entries_kept = len(cleaned)

    # ---- 7. Distribution histograms ----
    for q in cleaned:
        report.cefr_distribution[q.get("cefr_level", "(missing)")] += 1
        report.category_distribution[q.get("category", "(missing)")] += 1

    # ---- 8. Write master + report ----
    master_path = cfg.output_dir / cfg.master_filename
    report_path = cfg.output_dir / cfg.report_filename
    report.finished_at = datetime.now().isoformat(timespec="seconds")

    if dry_run:
        log.info("[DRY RUN] would write %d questions → %s", len(cleaned), master_path)
        log.info("[DRY RUN] would write report   → %s", report_path)
    else:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        master_text = json.dumps(
            cleaned, indent=cfg.indent, ensure_ascii=cfg.ensure_ascii
        )
        if cfg.atomic_write:
            atomic_write_text(master_path, master_text)
        else:
            master_path.write_text(master_text, encoding="utf-8")
        log.info("Wrote master file: %s (%d questions)", master_path, len(cleaned))

        report_text = report.render()
        if cfg.atomic_write:
            atomic_write_text(report_path, report_text)
        else:
            report_path.write_text(report_text, encoding="utf-8")
        log.info("Wrote report:      %s", report_path)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _setup_logging(log_dir: Path, level: int = logging.INFO) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"migration_{ts}.log"

    logger = logging.getLogger("migrate")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info("Log file: %s", log_file)
    return logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate, deduplicate, and remap question-bank JSON files.",
    )
    p.add_argument(
        "--config",
        default="config.json",
        help="Path to config.json (default: ./config.json)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate & report but do not write output files or touch backups.",
    )
    p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip the backup step (still writes the master file unless --dry-run).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Resolve config path first so log_dir exists before we configure logging.
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        return 2

    with config_path.open("r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    cfg = MigrationConfig.from_dict(raw_cfg, base_dir=config_path.parent)
    log = _setup_logging(cfg.log_dir, level=logging.DEBUG if args.verbose else logging.INFO)

    log.info("=" * 60)
    log.info("Question-bank migration starting")
    log.info("=" * 60)
    log.info("Config:        %s", config_path)
    log.info("Input dir:     %s", cfg.input_dir)
    log.info("Glob:          %s", cfg.glob_pattern)
    log.info("Output dir:    %s", cfg.output_dir)
    log.info("Backup dir:    %s", cfg.backup_dir)
    log.info("Master file:   %s", cfg.current_questions_file)
    log.info("Mode:          %s", "DRY RUN" if args.dry_run else "LIVE")

    try:
        run_migration(cfg, dry_run=args.dry_run, no_backup=args.no_backup)
    except SystemExit as e:
        log.error("Migration aborted: %s", e)
        return 1
    except Exception as e:  # noqa: BLE001 — top-level safety net
        log.exception("Unhandled exception: %s", e)
        return 1

    log.info("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
