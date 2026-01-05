from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, ToolMessage
from core.agent_graph import build_agent_workflow
from langgraph.types import Command
import sys
import os
import shutil
from typing import Optional
import tempfile 
import subprocess
import uuid

# =========================================================
# Setting: Agent 실행 모드 설정

STREAM_MODE = True # Stream 출력 (True / False)

DRAW_GRAPH_ENABLED = True   # Graph 시각화 이미지 출력 (True / False)
GRAPH_DISPLAY_MODE = "TEMP" # Graph 시각화 이미지 저장 혹은 팝업 ('FILE' / 'TEMP')
GRAPH_FILE_PATH = "agent_workflow.png"  # Graph 시각화 파일 저장 경로

# =========================================================

# LangGraph Workflow는 한 번만 컴파일
try:
    memory = MemorySaver()
    workflow = build_agent_workflow()
    
    AGENT_APP = workflow.compile(
        checkpointer=memory,            # Checkpointer와 함께 LangGraph Workflow 컴파일
        interrupt_before=["human_node"] # human_node 진입 직전에 워크플로우 멈춤
    )   

except Exception as e:
    print(f"Agent Workflow Compilation Error: {e}")
    sys.exit(1)


def run_agent_stream(query: str, config: Optional[dict] = None) -> None:
    """
    Agent를 Stream으로 실행하고, HITL Interrupt 처리.
    """
    print(f"\n--- [Agent is running in Stream Mode...] ---")
    
    # Query가 공백일 시 return
    if not query.strip():
        print("Please enter a query.")
        return

    print(f"\n--- [Agent is running...] ---")
    inputs = {"messages": [HumanMessage(content=query)]}
    final_message = ""
    
    # Loop for handling interruptions
    current_inputs = inputs
    resume_value = None
    
    while True:
        try:
            # Interrupt에서 재개 시 Command 객체 사용
            if resume_value is not None:
                input_to_stream = Command(resume=resume_value)
                resume_value = None 
            else:
                input_to_stream = current_inputs
            
            # ------------------------------------------------------------------
            # Stream Loop
            # ------------------------------------------------------------------
            for output in AGENT_APP.stream(input_to_stream, config=config):
                
                # output이 dict가 아닐 경우 (interrupt 등) continue
                if not isinstance(output, dict):
                    continue

                for node_name, state_change in output.items():
                    if node_name == "__interrupt__":
                        continue
                    
                    print(f"  -> Finished Node: {node_name}")
                    
                    # state_change가 dict가 아닐 경우 (Command 등) continue
                    if not isinstance(state_change, dict):
                        continue

                    # 메시지 출력 처리
                    if "messages" in state_change:
                        last_msg = state_change["messages"][-1]
                        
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

            # ------------------------------------------------------------------
            # [HITL] Interrupt Handling (Loop Exit or Continue)
            # ------------------------------------------------------------------
            
            # Stream이 끝났는지, 아니면 Interrupt로 멈췄는지 확인
            snapshot = AGENT_APP.get_state(config)
            
            if not snapshot.next:
                # 더 이상 실행할 노드가 없으면 종료
                break
            
            # 1. Check for interrupt_before at 'human_node'
            if snapshot.next[0] == "human_node":
                print("\n--- [Human Node] Waiting for approval... ---")
                
                # Tool Call 내용 확인 (마지막 메시지)
                last_message = snapshot.values["messages"][-1]
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    print(f"    Tool Calls: {last_message.tool_calls}")
                
                user_decision = input("    Approve execution? (y/n): ").strip().lower()
                
                if user_decision in ['y', 'yes', '']:
                    print("    Approved. Proceeding to tools...")
                    current_inputs = None # Resume (enters human_node -> action)
                    resume_value = None
                    continue
                else:
                    print("    Rejected. Returning to Agent...")
                    
                    # 거절 시 ToolMessage에 "User rejected"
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

            # 2. Check for in-node interrupt()
            elif snapshot.tasks and snapshot.tasks[0].interrupts:
                interrupt_value = snapshot.tasks[0].interrupts[0].value
                print(f"\n---- [Interrupt] {interrupt_value} ----")
                
                user_input = input("   >> Enter value to resume: ")
                
                print("    Resuming workflow...")
                resume_value = user_input
                current_inputs = None
                continue
            
            else:
                break
                
        except Exception as e:
            print(f"Error during execution: {e}")
            break

    print("\n--- [Final Answer] ---")
    print(agent_final_answer)
    print("-------------------------")


def run_agent_invoke(query: str, config: Optional[dict] = None) -> None:
    """
    Agent를 Invoke로 실행하고 최종 결과를 한 번에 반환.
    """
    print(f"\n--- [Agent is running in Invoke Mode...] ---")
    
    inputs = {"messages": [HumanMessage(content=query)]}
    agent_final_answer = ""
    
    try:
        # Invoke 실행 (전체 워크플로우를 한 번에 실행)
        final_result = AGENT_APP.invoke(inputs, config=config)
        
        # 마지막 메시지 (최종 답변)
        if final_result["messages"]:
            last_msg = final_result["messages"][-1]
            agent_final_answer = last_msg.content
            print("  -> Execution finished.")
            
        else:
            agent_final_answer = "Error: No final message found."
            
    except Exception as e:
        error_msg = str(e)
        
        if any(keyword in error_msg for keyword in ["tool_calls", "did not have response messages", "human_node", "action"]):
             agent_final_answer = (
                 f"   [Execution Error] Invoke Mode cannot process the full Tool/HITL loop ({error_msg.split(':')[0]}).\n"
                 f"   The agent attempted a complex operation (Tool Call/HITL) which failed in a single invoke step.\n"
                 f"   Try running the session with STREAM_MODE = True for complex queries involving tools or memory."
             )
        else:
            agent_final_answer = f"Error during invoke execution: {error_msg}"


    print("\n--- [Final Answer] ---")
    print(agent_final_answer)
    print("-------------------------")

def draw_workflow_graph(app, display_mode: str, file_path: Optional[str] = None) -> None:
    """
    LangGraph Workflow를 시각화합니다.
    Args:
        display_mode (str): 'TEMP' (팝업) 또는 'FILE' (파일 저장)
    """
    if not shutil.which("dot"):
        print("\n WARNING: 'graphviz' is not installed or not in PATH.")
        print("   Graph visualization requires the 'dot' executable (graphviz).")
        return

    temp_file_path = None
    try:
        graph_obj = app.get_graph()
        
        print(f"\n--- [Workflow Graph] ---")

        if display_mode == "FILE" and file_path:
            graph_obj.draw_png(file_path)
            print(f"   - Workflow Graph saved to: {file_path}")
            
        elif display_mode == "TEMP":

            # 임시 파일 경로 생성 및 저장
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                temp_file_path = tmp.name
            graph_obj.draw_png(temp_file_path)
            
            print("   - Workflow Graph temporary display initiated.")
            
            # 시스템 명령어로 이미지 뷰어 실행
            try:
                if sys.platform == "win32":
                    # Windows: 'start /wait'를 사용하여 뷰어 종료 대기
                    subprocess.run(["cmd", "/c", "start", "/wait", "", temp_file_path], check=True)
                elif sys.platform == "darwin":
                    # macOS: 'open -W'를 사용하여 뷰어 종료 대기
                    subprocess.run(["open", "-W", temp_file_path], check=True)
                elif sys.platform.startswith('linux'):
                    # Linux: eog 호출하여 뷰어 종료 대기
                    viewer_command = "eog" 
                    if shutil.which(viewer_command):
                        subprocess.run([viewer_command, temp_file_path], check=True)
                        print(f"   - Image viewer closed.")
                    else:
                        print("   * ERROR: 'eog' command not found. Please install it or change viewer_command.")
                        temp_file_path = None
            except Exception as e:
                print(f"   Could not open image viewer automatically or viewer closed with error: {e}")
            
            # 뷰어 닫히면 임시 파일 삭제
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)

        else:
            print(f"\n WARNING: Invalid GRAPH_DISPLAY_MODE or missing file_path.")

    except Exception as e:
        print(f"\n Error drawing graph: {e}")
        print("   Check if 'pydot' and 'graphviz' are correctly installed.")


def run_agent(query: str, stream_mode: bool = True, config: Optional[dict] = None) -> None:
    """
    stream_mode 설정에 따라 run_agent_stream 또는 run_agent_invoke를 실행합니다.
    """
    if not query.strip():
        print("Please enter a query.")
        return

    if stream_mode:
        run_agent_stream(query, config)
    else:
        run_agent_invoke(query, config)


if __name__ == "__main__":
    
    mode_str = "stream" if STREAM_MODE else "invoke"
    
    print("--- [LangGraph Agent Interactive Session] ---")
    print(f"    - Current Execution Mode (STREAM / INVOKE): {mode_str.upper()}")
    
    # session ID for short-term memory
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"    - Session ID initialized: {thread_id}")
    print("    - Input Query to interact, 'new' to reset, or 'exit' \n")

    if DRAW_GRAPH_ENABLED:
        draw_workflow_graph(AGENT_APP, GRAPH_DISPLAY_MODE, GRAPH_FILE_PATH)

    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ['exit', 'quit']:
                print("\n Exiting Agent session.")
                break
            
            if user_input.lower() == 'new':
                thread_id = str(uuid.uuid4())
                config = {"configurable": {"thread_id": thread_id}}
                print(f"   - New Session ID initialized: {thread_id}")
                continue
            
            run_agent(user_input, stream_mode=STREAM_MODE, config=config)
            
        except KeyboardInterrupt:
            print("\n\n Exiting Agent session (KeyboardInterrupt).")
            break