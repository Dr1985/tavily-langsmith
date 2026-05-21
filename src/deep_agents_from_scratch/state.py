from typing import Annotated, Literal, NotRequired
from typing_extensions import TypedDict

#这个 state.py 是deep agent 的状态模型定义文件，负责告诉系统：
#agent 要记住哪些数据
### TODO 怎么存
#文件系统怎么合并更新

from langchain.agents import AgentState  # updated in 1.0

class Todo(TypedDict):

    content: str
    status: Literal["pending", "in_progress", "completed"]

def file_reducer(left, right):

    if left is None:
        return right
    elif right is None:
        return left
    else:
        return {**left, **right}

class DeepAgentState(AgentState):

    todos: NotRequired[list[Todo]]
    files: Annotated[NotRequired[dict[str, str]], file_reducer]
