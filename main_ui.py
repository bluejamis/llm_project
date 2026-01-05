from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, ToolMessage
from core.agent_graph import build_agent_workflow
from langgraph.types import Command
import sys
from typing import Optional
import uuid
from core.ui import create_ui
from fastapi import FastAPI
import gradio as gr
import webbrowser
import socket
import uvicorn
import threading, time
import os

os.environ["HF_HUB_OFFLINE"] = "1" # 다운로드된 모델 다시 체크하지 않음

app = FastAPI(
    title="LangGraph Interrupt App",
    description="Project: LangGraph (with Interrupt) + Gradio",
    version="1.0.0"
)

try:
    memory = MemorySaver()
    workflow = build_agent_workflow()
    
    AGENT_APP = workflow.compile(
        checkpointer=memory,
        interrupt_before=["human_node"]
    )   # Checkpointer와 함께 LangGraph Workflow 컴파일
    
except Exception as e:
    print(f"Agent Workflow Compilation Error: {e}")
    sys.exit(1)


def is_port_in_use(host, port):
    """지정된 호스트와 포트가 이미 사용 중인지 확인합니다."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # 소켓을 논블로킹 모드로 설정하면 bind() 시 바로 오류를 반환합니다.
        try:
            s.bind((host, port))
            return False # bind 성공: 포트 사용 가능
        except socket.error as e:
            if e.errno == 98 or e.errno == 48: # EADDRINUSE (Mac/Linux: 48, Linux: 98)
                return True # bind 실패: 포트 사용 중
            else:
                # 다른 소켓 오류 (예: 권한 문제 등)
                raise e


if __name__ == "__main__":
    print("[Startup] Initializing RAG system...")
    from tools.rag_mcp import initialize_index, get_embed_model

    # DB 초기화
    initialize_index()  # 첫 로드를 처리

    # 임베딩 모델 로드
    print("[Startup] Loading embedding model...")
    get_embed_model() # 모델을 미리 메모리에 올림
    print("[Startup] Embedding model loaded.")

    print("[Startup] RAG initialization complete.")

    HOST = "127.0.0.1"
    PORT = 8000

    if is_port_in_use(HOST, PORT):
        print("=" * 60)
        print(f"ERROR: Port {PORT} on {HOST} is already in use!")
        print("다른 프로그램이 이 포트를 사용하고 있습니다. 다음 중 하나를 시도하세요:")
        print(" - 현재 포트 사용 중인 프로그램을 종료")
        print(" - 다른 포트(예: 8001, 8080)를 사용하도록, 코드 내 'PORT' 변수를 수정")
        print("=" * 60)
        sys.exit(1) # 프로그램 종료

    print("--- [Gradio UI 실행] ---")

    GRADIO_PATH = "/ui"

    print(f"Open this link if it doesn't open automatically: http://{HOST}:{PORT}{GRADIO_PATH}")
    
    demo = create_ui(AGENT_APP)

    app = gr.mount_gradio_app(app, demo, path=GRADIO_PATH)
    
    open_browser = lambda : (
        time.sleep(2),
        webbrowser.open(f"http://{HOST}:{PORT}{GRADIO_PATH}")
    )

    browser_thread = threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run(app, host=HOST, port=PORT)