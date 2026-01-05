# import your tool
from .calculator import calculate
from .clock import get_current_time
from .google_search import get_search
from .rag_mcp import rag_search_tool


# tools to list
TOOL_REGISTRY = [
    calculate,
    get_current_time,
    get_search,
    rag_search_tool,


    # add your tool
]