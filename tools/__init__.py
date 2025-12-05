# import your tool
from .calculator import calculate
from .clock import get_current_time
from .rag_mcp import rag_search_tool

# tools to list
TOOL_REGISTRY = [
    calculate,
    get_current_time,
    rag_search_tool,
]