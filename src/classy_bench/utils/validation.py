"""Dataset validation utilities."""

import ast
import logging
import os
from typing import List, Optional, Set, Tuple

import pandas as pd
from s3fs import S3FileSystem

from classy_bench.exceptions import DatasetValidationError

logger = logging.getLogger(__name__)

REQUIRED_FILES = ["train.csv", "dev.csv", "test.csv"]
REQUIRED_COLUMNS = ["id", "text", "labels"]
MAX_ERRORS_PER_FILE = 50
MAX_EXAMPLE_ERRORS_IN_MESSAGE = 20
DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_SAMPLE_ROWS = 1000


def _is_s3_path(path: str) -> bool:
    """Check if path is an S3 URI."""
    return path.startswith("s3://")


def _get_file_path(base_path: str, filename: str) -> str:
    """Construct file path for local or S3."""
    if _is_s3_path(base_path):
        return f"{base_path.rstrip('/')}/{filename}"
    return os.path.join(base_path, filename)


def _check_file_exists(path: str, s3_fs: Optional[S3FileSystem] = None) -> bool:
    """Check if file exists locally or on S3."""
    if _is_s3_path(path):
        if s3_fs is None:
            s3_fs = S3FileSystem(anon=False)
        return s3_fs.exists(path)
    return os.path.exists(path)


def _open_file(path: str, s3_fs: Optional[S3FileSystem] = None):
    """Open file from local or S3."""
    if _is_s3_path(path):
        if s3_fs is None:
            s3_fs = S3FileSystem(anon=False)
        return s3_fs.open(path, "r")
    return open(path, "r")


def _validate_file_structure(
    file_path: str,
    filename: str,
    s3_fs: Optional[S3FileSystem] = None,
) -> List[str]:
    """Validate that file has required columns and at least one data row.

    Returns list of error messages.
    """
    errors = []

    try:
        with _open_file(file_path, s3_fs) as f:
            df_sample = pd.read_csv(f, nrows=1, dtype=str, keep_default_na=False)

        missing_columns = set(REQUIRED_COLUMNS) - set(df_sample.columns)
        if missing_columns:
            errors.append(f"{filename}: Missing required columns: {sorted(missing_columns)}")
            return errors

        if len(df_sample) == 0:
            errors.append(f"{filename}: File has no data rows (only headers)")

    except Exception as e:
        errors.append(f"{filename}: Error reading file: {e!s}")

    return errors


def _validate_labels_parsing(
    file_path: str,
    filename: str,
    strict: bool = False,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    s3_fs: Optional[S3FileSystem] = None,
) -> Tuple[List[str], List[str]]:
    """Validate labels column can be parsed with ast.literal_eval.

    Returns tuple of (fatal_errors, warnings).
    """
    fatal_errors = []
    warnings = []

    try:
        with _open_file(file_path, s3_fs) as f:
            chunk_iterator = pd.read_csv(
                f,
                chunksize=DEFAULT_CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            )

            rows_processed = 0
            seen_ids: Set[str] = set()

            for chunk in chunk_iterator:
                if not strict and rows_processed >= sample_rows:
                    break

                for idx, row in chunk.iterrows():
                    if not strict and rows_processed >= sample_rows:
                        break

                    rows_processed += 1
                    row_num = idx + 2  # +2 because idx is 0-based and we have header

                    if "id" in row:
                        row_id = row["id"]
                        if row_id in seen_ids:
                            if len(warnings) < MAX_ERRORS_PER_FILE:
                                warnings.append(f"{filename}:row {row_num}: Duplicate id '{row_id}'")
                        seen_ids.add(row_id)

                    if "text" in row:
                        if not row["text"] or row["text"].strip() == "":
                            if len(warnings) < MAX_ERRORS_PER_FILE:
                                warnings.append(f"{filename}:row {row_num}: Empty text field")

                    if "labels" in row:
                        labels_str = row["labels"]

                        try:
                            parsed_labels = ast.literal_eval(labels_str)

                            if isinstance(parsed_labels, list):
                                for label in parsed_labels:
                                    if isinstance(label, str):
                                        if label != label.strip():
                                            if len(warnings) < MAX_ERRORS_PER_FILE:
                                                msg = (
                                                    f"{filename}:row {row_num}: "
                                                    f"Label has leading/trailing whitespace: '{label}'"
                                                )
                                                warnings.append(msg)
                                        if "\t" in label or "\n" in label:
                                            if len(warnings) < MAX_ERRORS_PER_FILE:
                                                msg = (
                                                    f"{filename}:row {row_num}: "
                                                    f"Label contains tabs or newlines: '{label}'"
                                                )
                                                warnings.append(msg)
                        except (ValueError, SyntaxError) as e:
                            if len(fatal_errors) < MAX_ERRORS_PER_FILE:
                                fatal_errors.append(
                                    f"{filename}:row {row_num}: Cannot parse labels '{labels_str[:50]}...': {e!s}"
                                )

                    if len(fatal_errors) >= MAX_ERRORS_PER_FILE:
                        break

                if len(fatal_errors) >= MAX_ERRORS_PER_FILE:
                    break

    except Exception as e:
        fatal_errors.append(f"{filename}: Error during validation: {e!s}")

    return fatal_errors, warnings


def validate_dataset(
    base_path_or_s3: str,
    strict: bool = False,
    sample_rows_per_file: int = DEFAULT_SAMPLE_ROWS,
) -> None:
    """Validate dataset format before pipeline execution.

    Args:
        base_path_or_s3: Local directory path or S3 URI containing the dataset
        strict: If True, scan all rows instead of sampling (default: False)
        sample_rows_per_file: Number of rows to sample per file in non-strict mode (default: 1000)

    Raises:
        DatasetValidationError: If validation fails with details of all errors found

    The function performs the following checks:

    Fatal checks (must pass):
    - All three CSV files exist (train.csv, dev.csv, test.csv)
    - Each file has required columns: id, text, labels
    - Each file has at least one data row
    - labels column is parseable by ast.literal_eval for sampled rows

    Warning checks (logged as warnings):
    - Duplicate id values
    - Empty text cells
    - Labels with suspicious whitespace (leading/trailing spaces, tabs, newlines)
    """
    logger.info("Starting dataset validation for: %s", base_path_or_s3)
    logger.info(
        "Validation mode: %s", "strict (all rows)" if strict else f"sampling ({sample_rows_per_file} rows per file)"
    )

    s3_fs = None
    if _is_s3_path(base_path_or_s3):
        s3_fs = S3FileSystem(anon=False)

    all_fatal_errors: List[str] = []
    all_warnings: List[str] = []

    for filename in REQUIRED_FILES:
        file_path = _get_file_path(base_path_or_s3, filename)
        if not _check_file_exists(file_path, s3_fs):
            all_fatal_errors.append(f"Missing required file: {filename}")

    if all_fatal_errors:
        error_msg = "Dataset validation failed:\n\nFatal errors:\n" + "\n".join(all_fatal_errors)
        logger.error(error_msg)
        raise DatasetValidationError(error_msg)

    for filename in REQUIRED_FILES:
        file_path = _get_file_path(base_path_or_s3, filename)

        structure_errors = _validate_file_structure(file_path, filename, s3_fs)
        all_fatal_errors.extend(structure_errors)

        if structure_errors:
            continue

        fatal_errors, warnings = _validate_labels_parsing(
            file_path,
            filename,
            strict=strict,
            sample_rows=sample_rows_per_file,
            s3_fs=s3_fs,
        )
        all_fatal_errors.extend(fatal_errors)
        all_warnings.extend(warnings)

    if all_warnings:
        logger.warning("Dataset validation warnings found:")
        for warning in all_warnings[:MAX_EXAMPLE_ERRORS_IN_MESSAGE]:
            logger.warning("  - %s", warning)
        if len(all_warnings) > MAX_EXAMPLE_ERRORS_IN_MESSAGE:
            logger.warning(
                "  ... and %d more warnings",
                len(all_warnings) - MAX_EXAMPLE_ERRORS_IN_MESSAGE,
            )

    if all_fatal_errors:
        error_msg = "Dataset validation failed:\n\nFatal errors:\n"
        for error in all_fatal_errors[:MAX_EXAMPLE_ERRORS_IN_MESSAGE]:
            error_msg += f"  - {error}\n"
        if len(all_fatal_errors) > MAX_EXAMPLE_ERRORS_IN_MESSAGE:
            error_msg += f"  ... and {len(all_fatal_errors) - MAX_EXAMPLE_ERRORS_IN_MESSAGE} more errors\n"

        logger.error(error_msg)
        raise DatasetValidationError(error_msg)

    logger.info("Dataset validation completed successfully")
    if not strict:
        logger.info("Note: Validation was performed on a sample of %d rows per file", sample_rows_per_file)
