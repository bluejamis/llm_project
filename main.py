from langchain_core.messages import HumanMessage, ToolMessage
from core.agent_graph import build_agent_workflow
from tools.rag_mcp import initialize_index
import sys
import os
import shutil
from typing import Optional
import tempfile 
import subprocess
import uuid
from langgraph.types import Command

# =========================================================
# Setting: Agent 실행 모드 설정

STREAM_MODE = True # Stream 출력 (True / False)

DRAW_GRAPH_ENABLED = True   # Graph 시각화 이미지 출력 (True / False)
GRAPH_DISPLAY_MODE = "TEMP" # Graph 시각화 이미지 저장 혹은 팝업 ('FILE' / 'TEMP')
GRAPH_FILE_PATH = "agent_workflow.png"  # Graph 시각화 파일 저장 경로

# =========================================================


try:    # LangGraph Workflow는 한 번만 컴파일
    AGENT_APP = build_agent_workflow()
except Exception as e:
    print(f"Agent Workflow Compilation Error: {e}")
    sys.exit(1)


def run_agent_stream(query: str, stream_mode: bool = True, config: Optional[dict] = None):
    """
    Agent를 실행하고 결과를 출력합니다.
    """
    
    if not query.strip():
        print("Please enter a query.")
        return

    print(f"\n--- [Agent is running...] ---")
    
    # 초기 입력
    inputs = {"messages": [HumanMessage(content=query)]}
    agent_final_answer = ""
    
    # [HITL] Loop for handling interruptions
    current_inputs = inputs
    resume_value = None # resume 값을 저장할 변수
    
    while True:
        try:
            # Stream 실행
            if resume_value is not None:
                input_to_stream = Command(resume=resume_value)
                resume_value = None 
            else:
                input_to_stream = current_inputs
            
            for output in AGENT_APP.stream(input_to_stream, config=config):
                for node_name, state_change in output.items():
                    if node_name == "__interrupt__":
                        continue
                    
                    if not isinstance(state_change, dict):
                        continue

                    print(f"  -> Finished Node: {node_name}")
                    
                    last_msg = state_change.get("messages")[-1]
                    
                    # Output based on message type
                    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
                         print(f"     Tool Call: {last_msg.tool_calls}")
                    elif last_msg.type == 'tool':
                         print(f"     Tool Result: {last_msg.content}")
                    else:
                         # Agent Response
                         print(f"     Agent Response (Partial): {last_msg.content}")
                         
                    # [Capture Final Answer] Agent 노드의 응답을 최종 답변으로 저장
                    if node_name == "agent" and not last_msg.tool_calls:
                        agent_final_answer = last_msg.content
            
            # Stream이 끝났는지, 아니면 Interrupt로 멈췄는지 확인
            snapshot = AGENT_APP.get_state(config)
            
            if not snapshot.next:
                break
            
            # ---------------------------------------------------------
            # [HITL] Interrupt Handling
            # ---------------------------------------------------------
            
            # 1. Check for interrupt_before at 'human_node'
            # (명시적 Human Node에서 멈춤)
            if snapshot.next[0] == "human_node":
                print("\n👤 [Human Node] Waiting for approval...")
                
                # Tool Call 내용 확인 (마지막 메시지)
                last_message = snapshot.values["messages"][-1]
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    print(f"   Tool Calls: {last_message.tool_calls}")
                
                user_decision = input("   Approve execution? (y/n): ").strip().lower()
                
                if user_decision in ['y', 'yes']:
                    print("   ✅ Approved. Proceeding to tools...")
                    current_inputs = None # Resume (enters human_node -> routes to tool)
                    resume_value = None
                    continue
                else:
                    print("   ❌ Rejected. Returning to Agent...")
                    
                    # 거절 시: ToolMessage에 "User rejected" 에러 주입
                    # as_node="human_node"로 업데이트하여 human_node가 이 메시지를 생성한 것처럼 처리
                    # 그러면 route_after_human이 이를 보고 agent로 보냄
                    
                    tool_calls = last_message.tool_calls
                    rejection_messages = []
                    for tc in tool_calls:
                        rejection_messages.append(
                            ToolMessage(
                                tool_call_id=tc["id"],
                                name=tc["name"],
                                content=f"SYSTEM: User rejected the tool execution for {tc['name']}. The tool was NOT executed. You must inform the user that the action was cancelled."
                            )
                        )
                    
                    AGENT_APP.update_state(
                        config,
                        {"messages": rejection_messages},
                        as_node="human_node" 
                    )
                    
                    current_inputs = None 
                    resume_value = None
                    continue
            
            # (참고: interrupt() 방식은 human_node 구조에서는 사용하지 않음, 
            #  모든 도구 실행 전 human_node를 거치므로 통일됨)
                
        except Exception as e:
            print(f"Error during execution: {e}")
            break


    print("\n--- [Final Answer] ---")
    print(agent_final_answer)
    print("-------------------------")

def draw_workflow_graph(app, display_mode: str, file_path: Optional[str] = None) -> None:
    """
    LangGraph Workflow를 시각화합니다.
    """
    if not shutil.which("dot"):
        print("\n WARNING: 'graphviz' is not installed or not in PATH.")
        return

    temp_file_path = None
    try:
        graph_obj = app.get_graph()
        
        print(f"\n--- [Workflow Graph] ---")

        if display_mode == "FILE" and file_path:
            graph_obj.draw_png(file_path)
            print(f"   - Workflow Graph saved to: {file_path}")
            
        elif display_mode == "TEMP":
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                temp_file_path = tmp.name
            graph_obj.draw_png(temp_file_path)
            print("   - Workflow Graph temporary display initiated.")
            
            try:
                if sys.platform == "win32":
                    subprocess.run(["cmd", "/c", "start", "/wait", "", temp_file_path], check=True)
                elif sys.platform == "darwin":
                    subprocess.run(["open", "-W", temp_file_path], check=True)
                elif sys.platform.startswith('linux'):
                    viewer_command = "eog" 
                    if shutil.which(viewer_command):
                        subprocess.run([viewer_command, temp_file_path], check=True)
                    else:
                        temp_file_path = None
            except Exception as e:
                print(f"   Could not open image viewer: {e}")
            
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)

    except Exception as e:
        print(f"\n Error drawing graph: {e}")

if __name__ == "__main__":
    
    mode_str = "stream" if STREAM_MODE else "invoke"
    
    print("--- [LangGraph Agent Interactive Session] ---")
    print(f"   - Current Execution Mode (STREAM / INVOKE): {mode_str.upper()}")
    print("   - Input Query to interact or 'exit'\n")
    
    if DRAW_GRAPH_ENABLED:
        draw_workflow_graph(AGENT_APP, GRAPH_DISPLAY_MODE, GRAPH_FILE_PATH)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"   - Session ID: {thread_id}")

    while True:
        user_input = input("\nYou: ")
        
        if user_input.lower() == 'exit':
            print("\n Exiting Agent session.")
            break
        
        run_agent_stream(user_input, stream_mode=STREAM_MODE, config=config)