from tracemalloc import Snapshot
import uuid
import gradio as gr
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

def create_ui(agent):
    """
    Main에서 호출하여 Gradio UI 블록을 생성하는 함수
    """
    
    def handle_message(message: str, history: list, thread_id: str, waiting: bool):
        """
        채팅 메시지 처리 핸들러
        - waiting=False: 처음 시작
        - waiting=True: Interrupt 대기 중 (resume)
        """
        history = history or []

        # Thread ID 생성 (세션 관리)
        if not thread_id:
            thread_id = str(uuid.uuid4())

        config = {"configurable": {"thread_id": thread_id}}
        
        # LangGraph 호출
        input_to_stream = None # 초기화
        
        if not waiting:
            # 1. 일반 시작
            history.append({"role": "user", "content": message})
            yield history, thread_id, waiting, "" 

            input_to_stream = {"messages":[{"type": "human", "content": message}]}
        else:
            # 2. Interrupt 재개 (승인/거절 처리)
            # A. 사용자가 'y'/'yes'로 승인
            if message.lower() in ["y", "yes"]:
                history.append({"role": "user", "content": message}) # 승인 메시지 표시
                yield history, thread_id, waiting, ""  # 사용자 메시지 먼저 표시
                input_to_stream = Command(resume=message)
            # B. 사용자가 기타 답변으로 거절
            else:
                history.append({"role": "user", "content": message}) # 거절 메시지 표시
                yield history, thread_id, waiting, ""  # 사용자 메시지 먼저 표시
                
                # 거절 시 ToolMessage 생성하여 LangGraph에 주입
                # 해당 ToolMessage는 agent_graph.py의 check_approval 함수에서 거절로 인식함
                last_state = agent.get_state(config)
                if last_state.values.get("messages") and hasattr(last_state.values["messages"][-1], "tool_calls"):
                    tool_calls = last_state.values["messages"][-1].tool_calls
                    
                    # 도구 호출 각각에 대한 '거절' ToolMessage 생성
                    rejected_tool_messages = []
                    for tc in tool_calls:
                        rejected_tool_messages.append(
                            ToolMessage(
                                tool_call_id=tc["id"],
                                name=tc["name"],
                                content=f"SYSTEM: User rejected the tool execution for {tc['name']}. The tool was NOT executed. You must inform the user that the action was cancelled."
                            )
                        )
                    
                    # update_state 사용하여 human_node가 수행한 것처럼 처리
                    agent.update_state(
                        config,
                        {"messages": rejected_tool_messages},
                        as_node="human_node"
                    )
                    
                    input_to_stream = None # resume 없이 update_state만 수행하면 됨 (이후 stream 호출 시 state 반영됨)
                else:
                    input_to_stream = None

        # 로딩 메시지 추가
        history.append({"role": "assistant", "content": "생각 중..."})
        yield history, thread_id, waiting, ""  

        # 결과 처리
        bot_msg = ""
        waiting = False
        
        for output in agent.stream(input_to_stream, config=config):
            if not isinstance(output, dict):
                continue
            if "__interrupt__" in output and output["__interrupt__"]:
                interrupt_obj = output["__interrupt__"][0]
                question = interrupt_obj.value
                
                # 계획이 있다면 같이 보여줌
                plan_text = output.get("plan", "")
                if plan_text:
                    bot_msg = f"[계획]\n{plan_text}\n\n {question}"
                else:
                    bot_msg = f"? {question}"
                waiting = True  # 대기 상태로 전환
                break
            if "agent" in output and "messages" in output["agent"]:
                last = output["agent"]["messages"][-1]
                if getattr(last, "tool_calls", None):
                    bot_msg = "도구 실행 준비 중..."
                else:
                    bot_msg = last.content

        # human_node 승인 대기 확인
        snapshot = agent.get_state(config)

        if snapshot.next and snapshot.next[0] == "human_node":
            last_message = snapshot.values["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                tool_names = [tc["name"] for tc in last_message.tool_calls]
                bot_msg = f"다음 도구를 실행하려고 합니다:\n{', '.join(tool_names)}\n\n승인하려면 'y' 또는 'yes'를, 거절하려면 'n' 또는 'no'를 입력하세요."
                waiting = True

        # 로딩 메시지 제거 (마지막 메시지가 "생각 중..."이면)
        if history and history[-1]["role"] == "assistant" and history[-1]["content"] == "생각 중...":
            history.pop()

        # 봇 응답 업데이트
        history.append({"role": "assistant", "content": bot_msg})
        
        yield history, thread_id, waiting, ""

    # Gradio UI 레이아웃
    with gr.Blocks() as demo:
        gr.Markdown("LangGraph Interrupt")
        gr.Markdown("Memory와 RAG, Tool을 사용할 수 있는 Agent입니다.")

        chatbot = gr.Chatbot(label="대화창", height=400)
        user_input = gr.Textbox(label="입력", placeholder="사용자의 요청을 받습니다.")
        send_btn = gr.Button("전송")

        # 상태 관리 변수 (화면에 안 보임)
        thread_state = gr.State("")      # Thread ID
        waiting_state = gr.State(False)  # Interrupt 대기 여부

        # 이벤트 연결
        send_btn.click(
            fn=handle_message,
            inputs=[user_input, chatbot, thread_state, waiting_state],
            outputs=[chatbot, thread_state, waiting_state, user_input]
        )
        user_input.submit(
            fn=handle_message,
            inputs=[user_input, chatbot, thread_state, waiting_state],
            outputs=[chatbot, thread_state, waiting_state, user_input]
        )

    return demo