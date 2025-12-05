"""
core/rag_client.py

Agent / LangGraph 노드에서 사용하기 편한 RAG 클라이언트 래퍼.
내부적으로는 tools.rag_mcp 모듈을 호출한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Optional
import sys

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from tools import rag_mcp


class RagClient:
    """
    RAG 엔진에 대한 고수준 인터페이스.

    - add_text(...) : 임의의 텍스트를 인덱스에 추가
    - add_pdf(...)  : PDF 파일 인덱싱
    - add_image(...): 이미지 파일 인덱싱
    - search(...)   : 질의에 대해 문단 검색
    """

    def __init__(self):
        # 나중에 필요하면 초기화 파라미터 추가 (예: 컬렉션 이름, 모델 등)
        pass

    # ---------- 인덱싱 메서드 ----------

    def add_text(
        self,
        text: str,
        source: str = "",
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        임의의 텍스트를 RAG 인덱스에 추가.
        """
        return rag_mcp.index_document(
            text=text,
            source=source,
            doc_id=doc_id,
        )

    def add_pdf(
        self,
        file_path: str | Path,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        PDF 파일을 읽어서 인덱싱.
        """
        return rag_mcp.index_pdf(
            file_path=file_path,
            doc_id=doc_id,
        )

    def add_image(
        self,
        file_path: str | Path,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        이미지 파일을 OCR 후 인덱싱.
        """
        return rag_mcp.index_image(
            file_path=file_path,
            doc_id=doc_id,
        )

    # ---------- 검색 메서드 ----------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        질의(query)에 대해 상위 top_k 문단을 검색.
        Agent에서는 이 결과를 LLM 컨텍스트로 넘기면 된다.
        """
        return rag_mcp.search_docs(
            query=query,
            top_k=top_k,
        )

    def build_context_string(
        self,
        query: str,
        top_k: int = 5,
    ) -> str:
        """
        검색 결과를 LLM 프롬프트에 넣기 좋은 하나의 문자열로 합쳐준다.
        예:
        [Lecture-12-Function-Calling.pdf]
        ...문단...

        [Lecture-13-Function-Calling-2.pdf]
        ...문단...
        """
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""

        blocks = []
        for h in hits:
            header = f"[{h.get('source', '')} | doc_id={h.get('doc_id', '')} | chunk_id={h.get('chunk_id', '')}]"
            body = h.get("text", "")
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks)


# 간단 테스트용
if __name__ == "__main__":
    client = RagClient()

    # 예시: data/docs 폴더의 pdf 하나 인덱싱
    project_root = Path(__file__).resolve().parent.parent
    docs_dir = project_root / "data" / "docs"
    pdfs = list(docs_dir.glob("*.pdf"))
    if pdfs:
        print("Indexing first pdf:", pdfs[0])
        res = client.add_pdf(pdfs[0])
        print(res)

        q = "function calling이 뭐야?"
        print(f"\n=== Query: {q} ===")
        ctx = client.build_context_string(q, top_k=3)
        print(ctx)
    else:
        print("No PDFs found in data/docs. Put some lecture PDFs there and rerun.")
