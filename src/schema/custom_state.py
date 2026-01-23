from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import AgentState

class CustomState(AgentState):
    context: str = Field(None, description = "The retrieved Data from database")
    user_question: str = Field(None, description = "The user Original Question")
    next_step: Literal["generate_answer", "rewrite_question", "respond_or_tool"]
    hallucination_status: str = Field("no", description = "This check tell whether the final answer is hallucinated or not")
    query_improvement_count: int = Field(0, description = "Max Tries before stopping")
    guardrail_check: Literal["safety_block", "respond_or_tool"]
    web_result: str = Field(None, description = "The retrieved Data from websearch")
    mode: str = Field(None, description = "if it is web_search then queries will be searched on web other wise rag")