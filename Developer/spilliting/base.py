import json
from typing import Iterator
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

class FmjlLoader(BaseLoader):
    def __init__(self, file_path):
        self.file_path = file_path

    def _extract_doc_meta(self, e: dict) -> dict:
        meta = {
            "doc": e.get("doc"),
            "source": e.get("source"),
            "title": e.get("title"),
            "authors": e.get("authors"),
            "date": e.get("date"),
            "lang": e.get("lang"),
            "total_pages": (e.get("meta") or {}).get("pages"),
        }
        return {k: v for k, v in meta.items() if v is not None}

    def lazy_load(self) -> Iterator[Document]:
        doc_meta = {}
        chapter, page, last_page, text = None, None, None, []
        heading_level, has_body = None, False

        def make_doc():
            metadata = {**doc_meta, "chapter": chapter, "page": page}
            if last_page is not None and last_page != page:
                metadata["page_end"] = last_page
            return Document(page_content="\n\n".join(text), metadata=metadata)

        with open(self.file_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                etype = e.get("type")

                if etype == "document":
                    doc_meta = self._extract_doc_meta(e)
                    continue

                if etype not in ("paragraph", "heading") or not e.get("md"):
                    continue

                key = e["id"] if etype == "heading" else e.get("parent")
                if key is None:                      # front matter (before Chapter I)
                    continue

                # Merge consecutive same-level headings on the same page with no body text between them
                # (e.g. stylized multi-line cover titles split across multiple lines).
                merge_heading = (
                    etype == "heading"
                    and bool(text)
                    and not has_body
                    and e.get("level") == heading_level
                    and e.get("page") == page
                )

                if key != chapter and text and not merge_heading:
                    yield make_doc()
                    text = []
                    has_body = False
                    heading_level = None

                if not text:
                    page = e.get("page")             # page where the section starts
                    last_page = page
                    chapter = key
                    heading_level = e.get("level") if etype == "heading" else None
                    has_body = False
                elif e.get("page") is not None:
                    last_page = e.get("page")

                if etype == "paragraph":
                    has_body = True

                if e.get("continues") and text:      # paragraph split by a page break
                    prev = text[-1]
                    text[-1] = prev[:-1] + e["md"] if prev.endswith("-") else prev + " " + e["md"]
                else:
                    text.append(e["md"])

        if text:
            yield make_doc()
