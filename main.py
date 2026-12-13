"""Source-tree entry point: `uv run python main.py`.

The application lives in the `local_review_intelligence` package; the installed
command is `local-ai-agent`.
"""

from local_review_intelligence.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
