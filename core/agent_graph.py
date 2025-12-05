import operator
from typing import Annotated, TypedDict, Literal
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from tools import TOOL_REGISTRY
from tools.memory import read_memory, write_memory, delete_memory
from .prompts import AGENT_SYSTEM_PROMPT

load_dotenv()
MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# [State]
class AgentState(TypedDict):
    """LangGraph 워크플로우 전반에 걸쳐 공유되는 State."""
    messages: Annotated[list[BaseMessage], add_messages]


# [Node] Retrieve Memory (기억 조회)
def retrieve_memory(state: AgentState):
    """
    Agent 실행 전, 사용자 쿼리와 관련된 장기 기억을 조회하여 Context에 추가하는 노드.
    """
    messages = state["messages"]
    # 가장 최근 사용자 메시지 찾기
    last_human_msg = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    
    if last_human_msg:
        query = last_human_msg.content
        # read_memory 도구 직접 호출
        memory_result = read_memory.invoke({"query": query})
        
        # 조회된 기억을 SystemMessage로 추가 (또는 별도 타입)
        # 여기서는 SystemMessage로 Context 주입
        system_msg = SystemMessage(
            content=f"[Long-term Memory Retrieved]\n{memory_result}"
        )
        return {"messages": [system_msg]}
    
    return {}


# [Node] Agent (LLM 호출)
def call_model(state: AgentState):
    """
    LLM을 호출하여 응답을 생성하거나 Tool Call을 요청하는 노드.
    """
    messages = state["messages"]
    
    # TOOL_REGISTRY + write_memory + delete_memory 도구를 모델에 바인딩
    # 메모리 관리 도구는 Agent가 능동적으로 호출할 수 있도록 함
    all_tools = TOOL_REGISTRY + [write_memory, delete_memory]
    model_with_tools = MODEL.bind_tools(all_tools)
    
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


# [Node] Human Node (명시적 승인 단계)
def human_node(state: AgentState):
    """
    도구 실행 전 사용자의 승인을 기다리는 노드.
    실제 로직은 없으며, interrupt_before를 위한 체크포인트 역할.
    """
    # 아무 작업도 하지 않고 상태 그대로 반환 (Pass-through)
    return {}


# [Node] Save Memory (기억 저장 및 삭제 - Agent가 직접 호출 시)
def save_memory(state: AgentState):
    """
    Agent가 write_memory 또는 delete_memory 도구를 호출했을 때 실행되는 노드.
    """
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    results = []
    
    for tc in tool_calls:
        if tc["name"] == "write_memory":
            output = write_memory.invoke(tc["args"])
        elif tc["name"] == "delete_memory":
            output = delete_memory.invoke(tc["args"])
        else:
            output = f"Unknown tool: {tc['name']}"
            
        results.append(
            ToolMessage(
                tool_call_id=tc["id"],
                name=tc["name"],
                content=str(output)
            )
        )
            
    return {"messages": results}


# [Node] Action (일반 도구 실행)
tool_node = ToolNode(TOOL_REGISTRY)


# [Conditional Edge] Agent -> ...
def should_continue(state: AgentState) -> Literal["human_node", "end"]:
    """
    Agent 다음 단계 결정:
    - Tool Call이 있으면 -> human_node (승인 절차)
    - 없으면 -> end
    """
    last_message = state["messages"][-1]
    
    if last_message.tool_calls:
        return "human_node"
    
    return "end"


# [Conditional Edge] Human Node -> ...
def route_after_human(state: AgentState) -> Literal["action", "save_memory", "agent"]:
    """
    Human Node 이후 단계 결정:
    - 사용자가 거절하여 ToolMessage(거절)가 주입된 경우 -> agent (다시 생성)
    - 승인되어 원래의 Tool Call이 유지된 경우 -> 해당 도구 노드 실행
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # 1. 사용자가 거절하여 ToolMessage가 추가된 경우 (Rejection)
    if isinstance(last_message, ToolMessage):
        return "agent"
    
    # 2. 승인되어 Tool Call을 실행해야 하는 경우
    # (Human Node는 pass-through이므로 마지막 메시지는 여전히 Agent의 AIMessage임)
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        # 도구 종류에 따라 분기
        for tc in last_message.tool_calls:
            if tc["name"] in ["write_memory", "delete_memory"]:
                return "save_memory"
        return "action"
    
    # 예외 상황 (이론상 오지 않음)
    return "agent"


# [Workflow]
def build_agent_workflow():
    workflow = StateGraph(AgentState)
    
    # -- 노드 추가 -- #
    workflow.add_node("retrieve_memory", retrieve_memory)
    workflow.add_node("agent", call_model)
    workflow.add_node("human_node", human_node) # [New] Human Node
    workflow.add_node("action", tool_node)
    workflow.add_node("save_memory", save_memory)

    # -- 노드 구성 -- #
    # 시작점: 기억 조회부터 시작
    workflow.set_entry_point("retrieve_memory")
    
    # retrieve -> agent
    workflow.add_edge("retrieve_memory", "agent")
    
    # agent -> (condition) -> human_node
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "human_node": "human_node",
            "end": END,
        },
    )
    
    # human_node -> (condition) -> action / save_memory / agent
    workflow.add_conditional_edges(
        "human_node",
        route_after_human,
        {
            "action": "action",
            "save_memory": "save_memory",
            "agent": "agent",
        },
    )
    
    # action -> agent
    workflow.add_edge("action", "agent")
    
    # save_memory -> agent
    workflow.add_edge("save_memory", "agent")
    
    # Checkpointer (단기 메모리)
    checkpointer = MemorySaver()
    
    # [HITL] human_node 실행 전 인터럽트
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_node"]
    )