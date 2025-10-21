import sys

from seeding.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    """Передаёт управление точке входа CLI."""

    cli_args = list(argv) if argv is not None else sys.argv[1:]
    if not cli_args:
        cli_args = ["gui"]
    return cli_main(cli_args)


if __name__ == "__main__":
    sys.exit(main())
