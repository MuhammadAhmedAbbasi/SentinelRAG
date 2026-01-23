from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import RetryPolicy
from IPython.display import Image, display
from langgraph.prebuilt import ToolNode, tools_condition

from src.schema.custom_state import CustomState
from src.schema.grading import Grading
from src.schema.hallucination_format import HallucinateFormat
from src.config.settings import settings

from src.tools.retreival_tool import retrieval_data
from src.tools.web_search_tool import web_search_tool

from src.prompts.generate_prompt import GENERATE_PROMPT
from src.prompts.grade_prompt import GRADE_PROMPT
from src.prompts.hallucinate_check_prompt import HALLUCINATE_CHECK_PROMPT
from src.prompts.rewrite_prompt import REWRITE_PROMPT
from src.prompts.safety_prompt import SAFETY_PROMPT
from src.prompts.web_search_prompt import WEB_SEARCH_PROMPT
from src.prompts.main_prompt import MAIN_PROMPT

checkpointer = InMemorySaver()

class SentinelRAG:
    def __init__(self, checkpointer = checkpointer):
        self.model = ChatGoogleGenerativeAI(model=settings.generation_model)
        self.tool_model = self.model.bind_tools([retrieval_data])
        self.retry_policy = RetryPolicy(max_attempts=settings.retry_max_attempts, initial_interval = settings.retry_initial_interval)
        self.checkpointer = checkpointer
        self.builder = self.assemble_nodes()
    def invoke(self, query, user_id):
        config = {"configurable": {"thread_id": user_id}}
        ans = self.builder.invoke({"messages":[{"role":"user", "content":query}]}, config = config)
        return self._process_content(ans['messages'][-1].content)
    def _safety_guardrail_node(self, state: CustomState):
        user_input = state['messages'][-1].content
        # Use your existing model to classify
        check = self.model.invoke(SAFETY_PROMPT.format(user_input=user_input))
        decision = check.content.strip().lower()
        if "unsafe" in decision:
            return {"guardrail_check": "violation_detected"}
        return {"guardrail_check": "no_violation_detected"}

    def _guadraill_router(self, state: CustomState):
        guadrail_route = state.get("guardrail_check")
        return guadrail_route

    def _safety_block_node(self, state: CustomState):
        return {"messages": [AIMessage(content = settings.Guardrail_message)]}

    def _respond_or_tool(self, query: CustomState):
        "This Node is responsible for either direct giving answer or using the tool to give answer"
        question = MAIN_PROMPT.format(question = query['messages'])
        response = self.tool_model.invoke(question)
        user_question = query['messages'][-1].content
        return {"messages":[response], "user_question": user_question}

    def _grade_node(self, state: CustomState):
        messages = state['messages']
        question = [message for message in messages if message.type == "human"][-1]
        tool_messages = [m for m in messages if m.type == "tool"]
        context = tool_messages[-1] if tool_messages else None
        context_text = context.content if context else ""

        
        prompt = GRADE_PROMPT.format(question = question, context = context_text)
        result = self.model.with_structured_output(Grading).invoke([{"role":"user", "content":prompt}])
        if result.quality.lower() == "yes":
            return {"next_step": "generate_answer", "context": context_text}
        else:
            if state.get("query_improvement_count",0) <= 1:
                return {"next_step":"rewrite_question"}
            else:
                return {"next_step": "generate_answer", "context": context_text}

    def _grade_router(self, state: CustomState):
        decision = state.get("next_step")
        print(f"The Decision: {decision}")
        return decision
    
    # Question Rewriting Node
    def _rewrite_question_node(self, state: CustomState):
        question = state.get("user_question")
        query_improvement_count = state.get("query_improvement_count", 0)
        prompt = REWRITE_PROMPT.format(question = question)
        result = self.model.invoke([{"role": "user", "content": prompt}])
        print(f"rewrite Node: question: {question}, result: {result}")
        print(f"Query Improvement Count: {query_improvement_count}")
        return {'messages':[result], "user_question": result.content, "query_improvement_count": query_improvement_count + 1}

    # Final Result Generating Node
    def _generate_response_node(self, state: CustomState):
        question = state.get("user_question")
        context = state.get("context")
        prompt = GENERATE_PROMPT.format(question = question, context = context)
        result = self.model.invoke([{"role":"user", "content": prompt}])
        return {"messages": [result]}

        # Hallucination Check Node
    def _hallucination_check_node(self, state: CustomState):
        generated_response = state['messages'][-1].content
        user_question = state['user_question']
        context = state['context']
        if not context or context.strip() == "":
            print("Hallucination Check: No Context")
            return {"hallucination_status": "no_context"}

        prompt = HALLUCINATE_CHECK_PROMPT.format(question = user_question, context = context, generated_response = generated_response)

        response = self.model.with_structured_output(HallucinateFormat).invoke([{"role": "user", "content": prompt}])

        if response.result.lower() == "yes":
            print(f"Hallucination Check: {response.result.lower()}")
            return {"hallucination_status": "yes"}
        else:
            print(f"Hallucination Check: {response.result.lower()}")
            return {"hallucination_status":"no"}

    def _hallucination_router(self, state:CustomState):
        hallucination_result = state.get("hallucination_status")
        print(f"The Hallucination Router Result: {hallucination_result}")
        if hallucination_result == "no":
            return "no_hallucination"
        elif hallucination_result == "yes":
            improvement_count = state.get('query_improvement_count', 0)
            print(f"Query Improvement Count: {improvement_count}")
            if improvement_count<= 1:
                return "hallucination_detected"
            return "no_hallucination"
        elif hallucination_result == "no_context":
            return "web_search"
    # Web Search Node
    def _web_search_node(self, state: CustomState):
        print("---WEB SEARCHING---")

        question = state.get('user_question')

        prompt = WEB_SEARCH_PROMPT.format(question = question)
        web_suitable_question = self.model.invoke([{"role":"user", "content": prompt}])
        web_content = web_search_tool.invoke(web_suitable_question.content)

        return {
            "context": web_content,
            "next_step": "generate_answer" # Tell the router where to go next
        }
    def assemble_nodes(self):
        # Assembling the Graph
        graph = StateGraph(CustomState)
        graph.add_node("safety_guardrail_node", self._safety_guardrail_node)
        graph.add_node("safety_block_node", self._safety_block_node)
        graph.add_node("respond_or_tool",self._respond_or_tool)
        graph.add_node("retrieve", ToolNode([retrieval_data]), retry_policy = self.retry_policy)
        graph.add_node("rewrite_question_node", self._rewrite_question_node)
        graph.add_node("generate_response_node", self._generate_response_node)
        graph.add_node("grader", self._grade_node)
        graph.add_node("hallucination_check_node", self._hallucination_check_node)
        graph.add_node("web_search_node", self._web_search_node)

        graph.add_edge(START, "safety_guardrail_node")
        graph.add_conditional_edges("safety_guardrail_node", self._guadraill_router, {"violation_detected": "safety_block_node", "no_violation_detected": "respond_or_tool"})
        graph.add_edge("safety_block_node", END)
        graph.add_conditional_edges("respond_or_tool", tools_condition, {"tools":"retrieve", END: END})
        graph.add_edge("retrieve", "grader")
        graph.add_conditional_edges("grader", self._grade_router, {"generate_answer":"generate_response_node", "rewrite_question":"rewrite_question_node"})
        graph.add_edge("generate_response_node", "hallucination_check_node")
        graph.add_conditional_edges("hallucination_check_node", self._hallucination_router, {"no_hallucination": END, "hallucination_detected": "rewrite_question_node", "no_context":"web_search_node"})
        graph.add_edge("web_search_node","generate_response_node")
        graph.add_edge("rewrite_question_node", "respond_or_tool")
        builder = graph.compile(checkpointer = self.checkpointer)
        return builder
    
    def show_graph(self):
        display(Image(self.builder.get_graph().draw_mermaid_png()))


    def _process_content(self, ans):
        if isinstance(ans, str):
            return ans

        if isinstance(ans, list) and len(ans) > 0:
            return ans[-1].get('text', "")
