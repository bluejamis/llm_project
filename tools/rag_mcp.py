"""
tools/rag_mcp.py

[상현(B) 담당: RAG 핵심 모듈]
- PDF/이미지/텍스트를 받아서 벡터 DB에 인덱싱
- 질의(query)를 받아서 관련 문단들을 검색
- OpenAI Tool Calling에서 쓸 수 있는 rag_search_tool + schema 포함

업그레이드 내역:
1. 임베딩 모델: paraphrase-multilingual-MiniLM-L12-v2 (한국어 지원 강화)
2. 청킹 전략: RecursiveCharacterTextSplitter (문맥 유지)
"""

from __future__ import annotations

import json
import uuid
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import pypdf
from PIL import Image
import pytesseract

# [필수] 텍스트를 의미 단위로 자르기 위한 라이브러리
# pip install langchain langchain-text-splitters 필요
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # 라이브러리가 없을 경우를 대비한 폴백(Fallback) 혹은 에러 메시지
    print("Warning: 'langchain_text_splitters' not found. Installing 'langchain' is recommended.")
    RecursiveCharacterTextSplitter = None


# =========================
# 경로 / 벡터 DB 설정
# =========================

# 프로젝트 루트 기준: .../data/rag_index
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DATA_DIR = PROJECT_ROOT / "data" / "rag_index"
RAG_DATA_DIR.mkdir(parents=True, exist_ok=True)

# [Persistent Client] 서버를 재시작해도 데이터가 유지되도록 설정
client = chromadb.PersistentClient(
    path=str(RAG_DATA_DIR),
    settings=Settings(
        anonymized_telemetry=False,
    ),
)

# 하나의 컬렉션만 사용 (원하면 용도별로 여러 개 만들어도 됨)
COLLECTION_NAME = "job_docs"
collection = client.get_or_create_collection(name=COLLECTION_NAME)

# [Upgrade 1] 더 가벼운 모델로 교체 (80MB)
EMBED_MODEL_NAME = "distiluse-base-multilingual-cased-v1"
_embed_model: Optional[SentenceTransformer] = None


def get_embed_model() -> SentenceTransformer:
    """Lazy load 임베딩 모델 (최초 호출 시에만 로드)."""
    global _embed_model
    if _embed_model is None:
        print(f"Loading Embedding Model: {EMBED_MODEL_NAME}...")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


# =========================
# 텍스트 추출 유틸 (PDF / 이미지)
# =========================

def extract_text_from_pdf(file_path: str | Path) -> str:
    """PDF 파일에서 텍스트를 추출."""
    file_path = Path(file_path)
    reader = pypdf.PdfReader(str(file_path))
    texts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        texts.append(page_text)
    return "\n".join(texts)


def extract_text_from_image(file_path: str | Path) -> str:
    """이미지 파일에서 OCR로 텍스트를 추출."""
    file_path = Path(file_path)
    img = Image.open(str(file_path))
    text = pytesseract.image_to_string(img, lang='kor+eng') # 한국어+영어 OCR 시도
    return text


# =========================
# [Upgrade 2] 텍스트 청크 분할 고도화
# =========================

def split_into_chunks(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> List[str]:
    """
    RecursiveCharacterTextSplitter를 사용하여 문맥을 유지하며 자른다.
    - chunk_size: 하나의 덩어리 크기
    - chunk_overlap: 앞뒤 내용을 겹치게 하여 문맥 단절 방지
    """
    if RecursiveCharacterTextSplitter:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""] # 문단 -> 줄바꿈 -> 공백 순으로 자름
        )
        return splitter.split_text(text)
    else:
        # LangChain이 설치 안 되어 있을 경우의 간단한 대체 로직
        return _simple_split(text, chunk_size)

def _simple_split(text: str, max_chars: int) -> List[str]:
    """LangChain 없을 때를 대비한 단순 분할 함수"""
    lines = text.splitlines()
    chunks = []
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > max_chars:
            chunks.append(current.strip())
            current = line + "\n"
        else:
            current += line + "\n"
    if current.strip():
        chunks.append(current.strip())
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """문자열 리스트를 임베딩 (list of list[float])으로 변환."""
    model = get_embed_model()
    embeddings = model.encode(texts)
    return embeddings.tolist()


# =========================
# 인덱싱 로직
# =========================

def index_document(
    text: str,
    source: str = "",
    doc_id: str | None = None,
    chunk_size: int = 600,
) -> Dict[str, Any]:
    """
    하나의 문서를 RAG 인덱스에 추가.
    """
    if doc_id is None:
        doc_id = str(uuid.uuid4())

    # 개선된 청킹 함수 사용
    chunks = split_into_chunks(text, chunk_size=chunk_size, chunk_overlap=100)

    if not chunks:
        return {"doc_id": doc_id, "chunks_indexed": 0}

    print(f"Indexing {len(chunks)} chunks for doc: {source}...")
    embeddings = embed_texts(chunks)

    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "source": source,
            "doc_id": doc_id,
            "chunk_id": i,
        }
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {"doc_id": doc_id, "chunks_indexed": len(chunks)}


def index_pdf(
    file_path: str | Path,
    doc_id: str | None = None,
    chunk_size: int = 600,
) -> Dict[str, Any]:
    """PDF 파일을 읽어서 전부 인덱싱."""
    file_path = Path(file_path)
    if not file_path.exists():
        return {"error": f"File not found: {file_path}"}
        
    text = extract_text_from_pdf(file_path)
    return index_document(
        text=text,
        source=file_path.name,
        doc_id=doc_id,
        chunk_size=chunk_size,
    )


def index_image(
    file_path: str | Path,
    doc_id: str | None = None,
    chunk_size: int = 600,
) -> Dict[str, Any]:
    """이미지 파일을 OCR 후 인덱싱."""
    file_path = Path(file_path)
    if not file_path.exists():
        return {"error": f"File not found: {file_path}"}

    text = extract_text_from_image(file_path)
    return index_document(
        text=text,
        source=file_path.name,
        doc_id=doc_id,
        chunk_size=chunk_size,
    )


# =========================
# 검색 로직
# =========================

def search_docs(
    query: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    질의(query)에 대해 RAG 인덱스에서 상위 top_k 청크 검색.
    """
    if not query.strip():
        return []

    # 쿼리 임베딩
    query_emb = embed_texts([query])

    results = collection.query(
        query_embeddings=query_emb,
        n_results=top_k,
    )

    if not results["documents"]:
        return []

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    hits: List[Dict[str, Any]] = []
    for doc, meta in zip(docs, metas):
        hits.append(
            {
                "text": doc,
                "source": meta.get("source", ""),
                "doc_id": meta.get("doc_id", ""),
                "chunk_id": meta.get("chunk_id", None),
            }
        )
    return hits


# =========================
# OpenAI Tool Calling용 래퍼 함수 + 스키마
# =========================

def rag_search_tool(query: str, top_k: int = 5) -> str:
    """
    미리 인덱싱된 RAG 컬렉션에서 query와 관련된 문단들을 검색하는 Tool 함수.
    """
    # [Lazy Indexing] 검색 요청 시 DB가 비어있으면 자동 인덱싱 수행
    if collection.count() == 0:
        print("⚠️ [RAG] DB is empty. Performing lazy indexing...")
        initialize_index()

    print(f"🔍 RAG Search Query: {query}")
    hits = search_docs(query=query, top_k=top_k)
    
    if not hits:
        return "관련된 문서를 찾을 수 없습니다."

    return json.dumps(
        {
            "query": query,
            "top_k": top_k,
            "results": hits, 
        },
        ensure_ascii=False,
        indent=2,
    )


rag_search_tool_schema = {
    "type": "function",
    "function": {
        "name": "rag_search_tool",
        "description": (
            "사용자가 질문한 주제에 대해, 미리 인덱싱된 문서들(PDF/이미지 OCR 등) "
            "중에서 관련된 문단들을 검색합니다. 이력서, 공고문, 강의 노트 등을 기반으로 "
            "정확한 답변을 하고 싶을 때 사용하세요."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "사용자의 자연어 질문. 예: 'RAG가 뭐야?'",
                },
                "top_k": {
                    "type": "integer",
                    "description": "가져올 최대 문단 수 (기본 3~5 권장).",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
}


# =========================
# 자동 초기화 로직
# =========================

def initialize_index():
    """
    앱 시작 시 호출.
    DB가 비어있다면 data/docs 폴더의 PDF를 자동으로 인덱싱한다.
    """
    count = collection.count()
    if count > 0:
        print(f"[RAG] DB already contains {count} chunks. Skipping auto-indexing.")
        return

    print("[RAG] DB is empty. Starting auto-indexing from 'data/docs'...")
    docs_dir = PROJECT_ROOT / "data" / "docs"
    if not docs_dir.exists():
        print(f"[RAG] Warning: {docs_dir} does not exist. Skipping.")
        return

    files = list(docs_dir.glob("*.pdf"))
    if not files:
        print("[RAG] No PDF files found to index.")
        return

    for pdf_file in files:
        print(f"[RAG] Indexing: {pdf_file.name}...")
        try:
            index_pdf(pdf_file)
        except Exception as e:
            print(f"[RAG] Failed to index {pdf_file.name}: {e}")
    
    print(f"[RAG] Auto-indexing completed. Total chunks: {collection.count()}")


# =========================
# CLI 테스트용
# =========================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python tools/rag_mcp.py pdf <path_to_pdf>")
        print("  python tools/rag_mcp.py search <query>")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "pdf" and len(sys.argv) >= 3:
        pdf_path = sys.argv[2]
        res = index_pdf(pdf_path)
        print(f"Indexed PDF: {pdf_path}")
        print(res)
        
    elif cmd == "search" and len(sys.argv) >= 3:
        query = " ".join(sys.argv[2:])
        hits = search_docs(query)
        print(f"Query: {query}")
        for i, h in enumerate(hits, start=1):
            print("-" * 40)
            print(f"[{i}] source={h['source']}")
            print(h["text"])

    elif cmd == "index_all":
        # data/docs 폴더 내의 모든 PDF 인덱싱
        docs_dir = PROJECT_ROOT / "data" / "docs"
        if not docs_dir.exists():
            print(f"Directory not found: {docs_dir}")
            sys.exit(0)
            
        files = list(docs_dir.glob("*.pdf"))
        print(f"Found {len(files)} PDF files in {docs_dir}")
        
        for pdf_file in files:
            print(f"Indexing: {pdf_file.name}...")
            try:
                res = index_pdf(pdf_file)
                print(f"Result: {res}")
            except Exception as e:
                print(f"Failed to index {pdf_file.name}: {e}")
                
    else:
        print("Invalid command.")
        print("Usage:")
        print("  python tools/rag_mcp.py pdf <path_to_pdf>")
        print("  python tools/rag_mcp.py search <query>")
        print("  python tools/rag_mcp.py index_all  (Index all PDFs in data/docs)")
