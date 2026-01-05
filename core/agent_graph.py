import os
import operator
from typing import Annotated, TypedDict, Literal
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from tools import TOOL_REGISTRY
from tools.memory import read_memory, write_memory, delete_memory
from .prompts import AGENT_SYSTEM_PROMPT, REFLECTION_PROMPT

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# =========================================================
MAX_REFLECT_CYCLES = 1  # Reflection 최대 반복 횟수
INTERRUPT_MODE = True
# =========================================================

# [State]
class AgentState(TypedDict):
    """LangGraph 워크플로우 전반에 걸쳐 공유되는 State."""
    messages: Annotated[list[BaseMessage], add_messages]
    reflection_count: int   # 현재 턴에서 Reflection 시도 횟수


# [Node] Agent (LLM 호출)
def call_model(state: AgentState):
    """
    LLM을 호출하여 응답을 생성하거나 Tool Call을 요청하는 노드.
    """
    # 현재 state에서 모든 메시지 가져오기
    messages = state["messages"]
    
    # 일반 도구 (TOOL_REGISTRY) + 메모리 관리 도구 -> 모델에 바인딩
    all_tools = TOOL_REGISTRY + [write_memory, delete_memory]
    model_with_tools = MODEL.bind_tools(all_tools)
    
    # 시스템 프롬프트
    system_prompt = AGENT_SYSTEM_PROMPT
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    # Prompt와 Model을 체인으로 연결
    chain = prompt | model_with_tools
    
    # LLM 호출 및 결과 반환
    response = chain.invoke({"messages": messages})
    return {"messages": [response]}

# [Node] Action (일반 도구 사용)
tool_node = ToolNode(TOOL_REGISTRY)

# [Node] Retrieve Memory (기억 조회)
def retrieve_memory(state: AgentState):
    """
    Agent 실행 전, 사용자 쿼리와 관련된 장기 기억을 조회하여 Context에 추가하고,
    reflection_count를 0으로 초기화하는 노드.
    """
    messages = state["messages"]
    # 가장 최근 사용자 메시지 찾기
    last_human_msg = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    
    if last_human_msg:
        query = last_human_msg.content
        # read_memory 도구 직접 호출
        memory_result = read_memory.invoke({"query": query})
        
        # 조회된 기억을 SystemMessage로 Context 주입
        system_msg = SystemMessage(
            content=f"[Long-term Memory Retrieved]\n{memory_result}"
        )

        return {
                "messages": [system_msg],
                "reflection_count": 0   # reflection_count 초기화
                }
    
    return {}

# [Node] Save Memory (기억 저장 및 삭제)
def save_memory(state: AgentState):
    """
    Agent가 write_memory 또는 delete_memory 도구를 호출했을 때 실행되는 노드.
    """
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    results = []
    
    for tc in tool_calls:
        if tc["name"] == "write_memory":
            # write_memory 실행
            output = write_memory.invoke(tc["args"])
            results.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    content=str(output)
                )
            )
        elif tc["name"] == "delete_memory":
            
            output = ""

            # Interrupt 분기: INTERRUPT_MODE가 True일 때만 사용자 확인
            if INTERRUPT_MODE:
                user_decision = interrupt(f"WARNING: '{tc['args'].get('memory_type', 'unknown')}' 메모리를 정말 삭제하시겠습니까? (yes/no)")
                
                if user_decision.lower() in ["y", "yes"]:
                    output = delete_memory.invoke(tc["args"])
                else:
                    output = "SYSTEM: The user actively cancelled the memory deletion. Do NOT try to delete it again. Just acknowledge that it was cancelled."
            else:
                # INTERRUPT_MODE가 False (Invoke mode)일 때는 바로 실행
                print(f"   [Invoke Mode] Deleting memory without confirmation: {tc['args'].get('memory_type', 'unknown')}")
                output = delete_memory.invoke(tc["args"])

            results.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    content=str(output)
                )
            )
            
    return {"messages": results}

# [Node] Reflection (자기 평가)
def reflection_node(state: AgentState):
    """
    LLM을 호출하여 마지막 Agent의 응답을 평가하고 비평을 생성하는 노드.
    비평은 다음 Agent 호출을 위한 '피드백' 역할을 하는 HumanMessage로 State에 추가됨.
    """
    messages = state["messages"]

    reflection_prompt = ChatPromptTemplate.from_messages([
        ("system", REFLECTION_PROMPT),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    reflection_chain = reflection_prompt | MODEL
    
    response = reflection_chain.invoke({"messages": messages})
    
    # Reflection 결과를 HumanMessage로 변환하여 다음 Agent 노드의 입력으로 사용 (피드백)
    critique_message = HumanMessage(content=response.content)

    # Reflection count 
    current_count = state.get("reflection_count", 0)
    return {
        "messages": [critique_message],
        "reflection_count": current_count + 1  # Reflection count 횟수 증가
    }

def reset_reflection_count(state: AgentState):
    """reflection_count를 0으로 초기화합니다."""
    return {"reflection_count": 0}

# [Node] Human Node (승인 대기)
def human_node(state: AgentState):
    """
    사용자 승인을 기다리는 노드 (Pass-through).
    main.py에서 interrupt_before=["human_node"]로 설정되어 실행 전 멈춤.
    """
    pass

# [Conditional Edge]
def should_continue(state: AgentState) -> Literal["continue", "save_memory", "end", "human_node"]:
    """
    다음 단계를 결정:
    - write_memory / delete_memory 호출 시 -> save_memory
    - 일반 tool 호출 시 -> human_node (승인 절차)
    - tool 호출 없음:
        - Reflection 횟수 초과 전 -> reflect
        - Reflection 횟수 초과 후 -> end
    - tool 호출 없음 -> end
    """
    last_message = state["messages"][-1]
    
    if last_message.tool_calls:

        # 메모리 관련 도구 호출이 포함되어 있는지 확인
        for tc in last_message.tool_calls:
            if tc["name"] in ["write_memory", "delete_memory"]:
                return "save_memory"
            
        if INTERRUPT_MODE:
            return "human_node"
        else:
            # INTERRUPT_MODE가 False면 (Invoke Mode), 승인 없이 바로 Tool 실행 노드로
            return "action"
    
    # 툴 호출이 없다면 (최종 응답을 생성했다면) Reflection 시도 횟수 검사
    reflection_count = state.get("reflection_count", 0)

    # 만약 이전 메시지가 "User rejected"(거절된 tool) 였다면 Reflection 하지 않고 바로 종료
    if len(state["messages"]) >= 2:
        prev_msg = state["messages"][-2]
        if isinstance(prev_msg, ToolMessage):
             # main.py에서 거절 메시지 형식이 "SYSTEM: User rejected..." 임을 참고
             if "User rejected" in str(prev_msg.content):
                 return "end"
    
    # Reflection 횟수가 허용 한도 내라면 'reflect' 노드로 이동
    if reflection_count < MAX_REFLECT_CYCLES:
        return "reflect"
    
    # 툴 호출도 없고, Reflection 횟수도 초과했다면 'end' (최종 답변)
    return "end"

# [Conditional Edge]
def check_approval(state: AgentState):
        """
        Human Node 이후 실행 여부 결정: 
        - main.py에서 거절(rejection) 처리하여 ToolMessage가 추가되었다면,
          Action 노드 건너뛰고 바로 Agent로 돌아감.
        """
        last_message = state["messages"][-1]
        
        # 마지막 메시지가 ToolMessage라면 거절 처리 된 것 -> Action 건너뛰기
        if isinstance(last_message, ToolMessage):
             return "agent"
        
        # 아니라면 (AIMessage라면) 승인된 것 -> Action 실행
        return "action"


# [Workflow]
def build_agent_workflow():
    workflow = StateGraph(AgentState)
    
    # -- 노드 추가 -- #
    workflow.add_node("retrieve_memory", retrieve_memory)
    workflow.add_node("agent", call_model)
    workflow.add_node("action", tool_node)
    workflow.add_node("reflect", reflection_node)
    workflow.add_node("save_memory", save_memory)
    workflow.add_node("human_node", human_node)

    # -- 노드 구성 -- #
    # entry point로 기억 조회
    workflow.set_entry_point("retrieve_memory")
    
    # retrieve -> agent
    workflow.add_edge("retrieve_memory", "agent")

    if INTERRUPT_MODE:
        # agent -> (condition)
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "human_node": "human_node",
                "reflect": "reflect",
                "save_memory": "save_memory",
                "end": END,                     # should_continue 함수가 "end"를 반환하면 워크플로우 종료
            },
        )
        
        # action -> agent (action 수행한 뒤 다시 agent로)
        # human_node -> (conditional based on approval)
        workflow.add_conditional_edges(
            "human_node",
            check_approval,
            {
                "action": "action",
                "agent": "agent"
            }
        )
    else: 
        # agent -> (condition)
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "action": "action",
                "reflect": "reflect",
                "save_memory": "save_memory",
                "end": END,                     # should_continue 함수가 "end"를 반환하면 워크플로우 종료
            },
        )

    # action -> agent
    workflow.add_edge("action", "agent")

    # reflect -> agent
    workflow.add_edge("reflect", "agent")
    
    # save_memory -> agent (저장 후 다시 Agent로)
    workflow.add_edge("save_memory", "agent")

    return workflow