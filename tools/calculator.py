import ast
import operator
from langchain_core.tools import tool

# AST 연산자 노드를 Python 연산 함수와 매핑
_OP_MAP = {
    ast.Add: operator.add,      # 덧셈 (+)
    ast.Sub: operator.sub,      # 뺄셈 (-)
    ast.Mult: operator.mul,     # 곱셈 (*)
    ast.Div: operator.truediv,  # 나눗셈 (/)
}

def _safe_eval(node):
    """
    기본 사칙연산만 허용하기 위해 AST 노드를 evalutate
    지원되지 않는 노드 발견시 ValueError
    """
    if isinstance(node, ast.Num):
        # Base case: a number literal
        return node.n
    
    elif isinstance(node, ast.BinOp):
        # Binary operation (e.g., 2 + 3)
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_func = _OP_MAP.get(type(node.op))
        
        if op_func is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        
        # Prevent division by zero
        if type(node.op) == ast.Div and right == 0:
            raise ZeroDivisionError("Division by zero")

        return op_func(left, right)
    
    elif isinstance(node, ast.UnaryOp):
        # Unary operation (e.g., -5)
        op_func = {
            ast.USub: operator.neg, # 음수 부호 (-)
            ast.UAdd: operator.pos, # 양수 부호 (+)
        }.get(type(node.op))
        
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            
        operand = _safe_eval(node.operand)
        return op_func(operand)
        
    elif isinstance(node, ast.Expression):
        # Top-level node: start the evaluation.
        return _safe_eval(node.body)
        
    else:
        # Block all other unsafe nodes (function calls, variables, imports, etc.).
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")

@tool
def calculate(expression: str) -> str:
    """
    Evaluates a simple Python mathematical expression string (e.g., '2 + 3 * 5') 
    that only supports basic arithmetic operations.
    expression: The mathematical expression to evaluate.
    """
    try:
        # 표현식 문자열을 AST(Abstract Syntax Tree)로 파싱
        parsed_expression = ast.parse(expression, mode='eval')
        
        # 파싱된 AST를 evaluate
        result = _safe_eval(parsed_expression)
        
        # 결과를 문자열로 반환
        return str(result)
        
    except (ValueError, ZeroDivisionError, SyntaxError) as e:
        return f"Calculation Error: {e}"
    except Exception as e:
        return f"An unexpected error occurred: {e}"