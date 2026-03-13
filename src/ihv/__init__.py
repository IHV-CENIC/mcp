"""IHV core library.

This package contains the reusable building blocks behind the repo's ingestion and
retrieval workflows:

- Extract content from source artifacts (PDFs, code, images).
- Chunk extracted content into retrieval-friendly records.
- Embed and index chunks into Qdrant.
- Serve retrieval over MCP (Model Context Protocol).

The top-level scripts in this repo typically call into these modules rather than
reimplementing logic.
"""

