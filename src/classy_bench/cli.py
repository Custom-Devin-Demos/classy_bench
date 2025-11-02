"""Command-line interface for classy_bench."""

import argparse
import sys

from classy_bench.utils.validation import validate_dataset


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="classy-bench",
        description="Command-line tools for classy_bench",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    validate_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate dataset format before running pipelines",
    )
    validate_parser.add_argument(
        "--data",
        required=True,
        help="Path or S3 URI to dataset directory containing train.csv, dev.csv, test.csv",
    )
    validate_parser.add_argument(
        "--strict",
        action="store_true",
        help="Scan all rows instead of sampling (default: sample 1000 rows per file)",
    )
    validate_parser.add_argument(
        "--sample-rows",
        type=int,
        default=1000,
        help="Number of rows to sample per file in non-strict mode (default: 1000)",
    )

    args = parser.parse_args()

    if args.command == "validate-dataset":
        try:
            validate_dataset(
                args.data,
                strict=args.strict,
                sample_rows_per_file=args.sample_rows,
            )
            print("✓ Dataset validation passed")  # noqa: T201
            sys.exit(0)
        except Exception as e:
            print(f"✗ Dataset validation failed:\n{e}", file=sys.stderr)  # noqa: T201
            sys.exit(1)
    elif args.command is None:
        parser.print_help()
        sys.exit(1)
    else:
        print(f"Unknown command: {args.command}", file=sys.stderr)  # noqa: T201
        sys.exit(1)


if __name__ == "__main__":
    main()
