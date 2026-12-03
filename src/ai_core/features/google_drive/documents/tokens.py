"""Token counts for chunk sizes and context budgets: OpenAI's o200k encoding.

tiktoken downloads the encoding once; on servers without internet (the document parser has no
network at all) pre-fill `TIKTOKEN_CACHE_DIR` (see AGENTS.md, "Call a model").
"""

from __future__ import annotations

from functools import cache

import tiktoken


@cache
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(encoding().encode_ordinary(text))
