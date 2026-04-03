"""CLI entry point for code-index."""

import click

from code_index import __version__


@click.group()
@click.version_option(version=__version__, prog_name="code-index")
def main() -> None:
    """code-index: build and query a code knowledge graph."""


if __name__ == "__main__":
    main()
