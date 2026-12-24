from typing import Iterable, List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class FmjlSplitter:
    """Universal structure-aware splitter for FMJL documents.

    Works on any Document list produced by FmjlLoader:
    - Keeps short sections (like titles/headings) intact.
    - Splits oversized sections with RecursiveCharacterTextSplitter.
    - Preserves full document metadata (source, doc, title, authors, date, pages).
    - Optionally prepends a compact metadata header to each chunk so both
      embeddings and the LLM know which document and page each chunk came from.
    """

    def __init__(
        self,
        chunk_size: int = 1500,
        chunk_overlap: int = 225,
        include_metadata_header: bool = True,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.include_metadata_header = include_metadata_header
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    @staticmethod
    def build_metadata_header(meta: dict) -> str:
        """Builds a single universal header line from FMJL document metadata."""
        if not meta:
            return ""

        parts = []
        if meta.get("source"):
            parts.append(f"Source: {meta['source']}")
        if meta.get("doc"):
            parts.append(f"Doc: {meta['doc']}")
        if meta.get("title"):
            parts.append(f"Title: {meta['title']}")
        if meta.get("authors"):
            authors = meta["authors"]
            authors_str = ", ".join(authors) if isinstance(authors, list) else str(authors)
            parts.append(f"Authors: {authors_str}")
        if meta.get("date"):
            parts.append(f"Date: {meta['date']}")

        page = meta.get("page")
        page_end = meta.get("page_end")
        if page is not None and page_end is not None and page_end != page:
            parts.append(f"Pages: {page}-{page_end}")
        elif page is not None:
            parts.append(f"Page: {page}")

        return f"[{' | '.join(parts)}]" if parts else ""

    def split_documents(self, docs: Iterable[Document]) -> List[Document]:
        """Splits FMJL sections into retrieval-ready chunks with preserved metadata."""
        raw_chunks = self._splitter.split_documents(list(docs))
        chunks: List[Document] = []

        for idx, chunk in enumerate(raw_chunks):
            meta = dict(chunk.metadata or {})
            meta["chunk_index"] = idx

            content = chunk.page_content
            if self.include_metadata_header:
                header = self.build_metadata_header(meta)
                if header:
                    content = f"{header}\n{content}"

            chunks.append(Document(page_content=content, metadata=meta))

        return chunks
