"""LLM-judge review of the knowledge base (SPEC R7.2); see support_query_router.retrieval.judge.

Usage: task kb-judge   (or: uv run python scripts/judge_kb.py [--max-requests N])
Reads GROQ_API_KEY from the environment or .env and never prints it.
"""

import sys

from support_query_router.retrieval.judge import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
