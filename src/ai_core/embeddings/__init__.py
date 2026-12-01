"""Embedding models: text in, vectors out (for search indexes). Separate from `llm/` (generating
models): another interface, other settings, and a model can never be switched on its own, since
stored vectors only match vectors of the same model. Features call `Embedder.embed`."""
