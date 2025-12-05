"""
core/memory.py

- 단기 메모리 (ChatMemory: 요약 + 현재 대화)
- 장기 메모리 (ProfileStore, EpisodicStore, MemoryManager)
- 메모리 관련 Tool 함수 (read_memory / write_memory / delete_memory)
- OpenAI tool-calling용 schema 정의
"""

from __future__ import annotations

import json
import uuid
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.rag_client import RagClient
from langchain_core.tools import tool





# =========================
# 1. 장기 메모리 경로 설정
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_DIR = PROJECT_ROOT / "data" / "memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. Profile 저장소 (장기 메모리 - 프로필)
# =========================

class ProfileStore:
    """
    장기 메모리 - 프로필 메모리
    사용자 선호 / 설정 / 고정 정보 저장 (JSON 파일 기반).
    """

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.path = MEMORY_DIR / f"profile_{user_id}.json"
        self.data: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {}
        else:
            self.data = {}

    def save(self) -> None:
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def get_profile(self) -> Dict[str, Any]:
        return self.data

    def update(self, updates: Dict[str, Any]) -> None:
        """
        예: {"language": "ko", "major": "AI 자율주행"}
        """
        self.data.update(updates)
        self.save()

    def clear(self) -> None:
        """프로필 메모리를 전부 삭제."""
        self.data = {}
        self.save()


# =========================
# 3. Episodic 저장소 (장기 메모리 - 에피소드, RAG + generation 기반)
# =========================

class EpisodicStore:
    """
    장기 메모리 - 에피소드 메모리

    - 한 세션(또는 기억할만한 내용)을 텍스트로 요약해서 RAG 인덱스에 저장
    - 검색은 RagClient.search 기반으로 구현
    - 'generation' 개념을 도입해서, delete 시점 이후의 에피소드만 유효하도록 만듦
      (벡터DB에서 실제로 문서를 지우지는 않고, 이전 generation은 검색에서 무시)
    """

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.rag = RagClient()

        # 에피소드 메타 정보 (generation 등) 저장용
        self.meta_path = MEMORY_DIR / f"episodic_meta_{user_id}.json"
        self.meta: Dict[str, Any] = {"generation": 0}
        self._load_meta()

    # ----- 메타 정보 관리 -----

    def _load_meta(self) -> None:
        if self.meta_path.exists():
            try:
                with self.meta_path.open("r", encoding="utf-8") as f:
                    self.meta = json.load(f)
            except Exception:
                self.meta = {"generation": 0}
        if "generation" not in self.meta:
            self.meta["generation"] = 0

    def _save_meta(self) -> None:
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    @property
    def generation(self) -> int:
        return int(self.meta.get("generation", 0))

    # ----- 인덱싱 / 검색 -----

    def add_episode(
        self,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        importance: int = 3,
    ) -> Dict[str, Any]:
        """
        한 세션 요약이나 기억할만한 내용을 하나의 텍스트로 묶어 인덱싱.
        """
        tags = tags or []
        now = datetime.datetime.now().isoformat(timespec="seconds")
        gen = self.generation

        text = (
            f"[EPISODE]\n"
            f"user_id={self.user_id}\n"
            f"generation={gen}\n"
            f"title={title}\n"
            f"created_at={now}\n"
            f"importance={importance}\n"
            f"tags={','.join(tags)}\n\n"
            f"{content}"
        )

        doc_id = f"episode-{self.user_id}-{uuid.uuid4().hex[:8]}"

        return self.rag.add_text(
            text=text,
            source="episodic",
            doc_id=doc_id,
        )

    def clear_all(self) -> None:
        """
        모든 기존 에피소드를 '무시'하도록 만드는 동작.

        - 벡터DB에서 실제 문서 삭제는 하지 않음
        - 대신 generation을 +1 올린 뒤,
          검색 시 현재 generation에 해당하는 에피소드만 사용하도록 필터링
        """
        self.meta["generation"] = self.generation + 1
        self._save_meta()

    def search(self, query: str, top_k: int = 5) -> str:
        """
        질의에 대해, 현재 generation에 해당하는 에피소드들만 검색해서
        하나의 문자열로 합쳐서 반환.
        """
        current_gen = self.generation
        marker = f"generation={current_gen}"

        # 조금 넉넉하게 가져와서 필터링 (top_k * 5)
        hits = self.rag.search(query=query, top_k=top_k * 5)
        if not hits:
            return ""

        filtered: List[Dict[str, Any]] = []
        for h in hits:
            text = h.get("text", "") or ""
            if marker in text:
                filtered.append(h)
            if len(filtered) >= top_k:
                break

        if not filtered:
            return ""

        blocks: List[str] = []
        for h in filtered:
            header = (
                f"[{h.get('source', '')} | "
                f"doc_id={h.get('doc_id', '')} | "
                f"chunk_id={h.get('chunk_id', '')}]"
            )
            body = h.get("text", "") or ""
            blocks.append(f"{header}\n{body}")

        return "\n\n".join(blocks)


# =========================
# 4. 장기 메모리 매니저
# =========================

class MemoryManager:
    """
    장기 메모리 전반을 관리하는 매니저.

    - 프로필 메모리 : ProfileStore
    - 에피소드 메모리 : EpisodicStore

    제공 기능:
    - read_memory(...)       : 프로필/에피소드 조회
    - write_memory(...)      : 프로필/에피소드 저장
    - clear_profile()        : 프로필 메모리 삭제
    - clear_episodic()       : 에피소드 메모리 삭제 (generation 전환)
    - clear_all_long_term()  : 장기 메모리 전체 삭제
    """

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.profile_store = ProfileStore(user_id=user_id)
        self.episodic_store = EpisodicStore(user_id=user_id)

    # ----- read / write -----

    def read_memory(self, query: str, top_k: int = 5) -> str:
        """
        - 프로필: 전체 JSON을 그대로 보여줌
        - 에피소드: query로 검색한 결과를 합쳐서 보여줌
        """
        parts: List[str] = []

        profile = self.profile_store.get_profile()
        if profile:
            profile_str = json.dumps(profile, ensure_ascii=False, indent=2)
            parts.append(f"[PROFILE MEMORY]\n{profile_str}")

        episodic_ctx = self.episodic_store.search(query=query, top_k=top_k)
        if episodic_ctx.strip():
            parts.append(f"[EPISODIC MEMORY]\n{episodic_ctx}")

        if not parts:
            return "메모리에서 관련 정보를 찾지 못했습니다."

        return "\n\n".join(parts)

    def write_memory(
        self,
        memory_type: str,
        content: str,
        title: Optional[str] = None,
        importance: int = 3,
        tags: Optional[List[str]] = None,
    ) -> str:
        """
        memory_type: "profile" 또는 "episodic"

        - profile:
            content가 JSON string이면 dict로 파싱 후 update
            아니면 {"note": content} 로 저장
        - episodic:
            content를 하나의 에피소드로 RAG 인덱싱
        """
        if memory_type == "profile":
            try:
                updates = json.loads(content)
                if not isinstance(updates, dict):
                    updates = {"note": content}
            except json.JSONDecodeError:
                updates = {"note": content}

            self.profile_store.update(updates)
            return "프로필 메모리를 업데이트했습니다."

        elif memory_type == "episodic":
            if not title:
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                title = f"episode@{now}"

            self.episodic_store.add_episode(
                title=title,
                content=content,
                tags=tags or [],
                importance=importance,
            )
            return "에피소드 메모리를 저장했습니다."

        else:
            return f"지원하지 않는 memory_type 입니다: {memory_type}"

    # ----- long-term delete -----

    def clear_profile(self) -> str:
        """프로필 메모리를 전부 삭제."""
        self.profile_store.clear()
        return "프로필 메모리를 모두 삭제했습니다."

    def clear_episodic(self) -> str:
        """에피소드 메모리를 전부 삭제 (새 generation으로 전환)."""
        self.episodic_store.clear_all()
        return "에피소드 메모리를 모두 삭제했습니다."

    def clear_all_long_term(self) -> str:
        """장기 메모리(Profile + Episodic)를 모두 삭제."""
        msg1 = self.clear_profile()
        msg2 = self.clear_episodic()
        return f"{msg1} {msg2}"


# =========================
# 5. 전역 객체 + Tool 함수들
# =========================

# 장기 메모리용 전역 매니저
_memory_manager = MemoryManager(user_id="default")


@tool
def read_memory(query: str, top_k: int = 5) -> str:
    """
    사용자의 장기 메모리(프로필 / 에피소드)에서 주어진 쿼리와 관련된 정보를 검색합니다.
    과거 세션 내용, 장기 프로젝트 맥락, 사용자 배경 정보가 필요할 때 사용하세요.
    """
    return _memory_manager.read_memory(query=query, top_k=top_k)


@tool
def write_memory(
    memory_type: str,
    content: str,
    title: Optional[str] = None,
    importance: int = 3,
    tags: Optional[List[str]] = None,
) -> str:
    """
    사용자에 대해 앞으로도 도움이 될 정보를 메모리에 저장합니다.
    예: 전공, 취업 선호, 장기 프로젝트 요약, 반복적으로 사용될 중요 정보 등.

    memory_type:
        - "profile" : 사용자 프로필/설정/선호 (JSON 형식 권장)
        - "episodic": 세션 요약, 중요한 대화 내용 등
    """
    return _memory_manager.write_memory(
        memory_type=memory_type,
        content=content,
        title=title,
        importance=importance,
        tags=tags,
    )


@tool
def delete_memory(memory_type: str) -> str:
    """
    사용자의 메모리를 삭제(초기화)하는 도구.

    memory_type:
        - "profile"      : 프로필 메모리만 삭제
        - "episodic"     : 에피소드 메모리만 삭제
        - "all_long_term": 프로필 + 에피소드 메모리 모두 삭제
    """
    if memory_type == "profile":
        return _memory_manager.clear_profile()

    if memory_type == "episodic":
        return _memory_manager.clear_episodic()

    if memory_type == "all_long_term":
        return _memory_manager.clear_all_long_term()

    return f"지원하지 않는 memory_type 입니다: {memory_type}"



