from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from typing import List, Any, Optional, Dict
from pydantic import BaseModel, Field
from sidekick_tools import playwright_tools, other_tools
import uuid
import asyncio
from datetime import datetime

from eval.judges import (
    SYSTEM_MESSAGE as JUDGE_SYSTEM_MESSAGE,
    build_evaluator_user_message,
    format_conversation_v1,
    format_conversation_v2,
    looks_like_tool_error,
)
from eval.trace import StepRecord, TimingCallback, TraceWriter, new_episode_id, truncate

load_dotenv(override=True)


class State(TypedDict):
    messages: Annotated[List[Any], add_messages]
    success_criteria: str
    feedback_on_work: Optional[str]
    success_criteria_met: bool
    user_input_needed: bool
    worker_steps: int
    terminal_reason: Optional[str]


class EvaluatorOutput(BaseModel):
    feedback: str = Field(description="Feedback on the assistant's response")
    success_criteria_met: bool = Field(description="Whether the success criteria have been met")
    user_input_needed: bool = Field(
        description="True if more input is needed from the user, or clarifications, or the assistant is stuck"
    )


class Sidekick:
    def __init__(
        self,
        *,
        headless: bool = False,
        max_steps: int = 25,
        judge_variant: str = "v1_blind_lenient",
        temperature: float = 0.7,
        disable_push: bool = False,
        tracer: Optional[TraceWriter] = None,
        episode_id: Optional[str] = None,
        task_id: str = "interactive",
        run_idx: int = 0,
        model: str = "gpt-4o-mini",
    ):
        self.worker_llm_with_tools = None
        self.evaluator_llm_with_output = None
        self.tools = None
        self.tool_node = None
        self.graph = None
        self.sidekick_id = str(uuid.uuid4())
        self.memory = MemorySaver()
        self.browser = None
        self.playwright = None

        self.headless = headless
        self.max_steps = max_steps
        self.judge_variant = judge_variant
        self.temperature = temperature
        self.disable_push = disable_push
        self.tracer = tracer
        self.episode_id = episode_id or new_episode_id()
        self.task_id = task_id
        self.run_idx = run_idx
        self.model = model
        self._step = 0

    async def setup(self):
        self.tools, self.browser, self.playwright = await playwright_tools(headless=self.headless)
        self.tools += await other_tools(disable_push=self.disable_push)
        self.tool_node = ToolNode(tools=self.tools)
        worker_llm = ChatOpenAI(model=self.model, temperature=self.temperature)
        self.worker_llm_with_tools = worker_llm.bind_tools(self.tools)
        evaluator_llm = ChatOpenAI(model=self.model, temperature=0)
        self.evaluator_llm_with_output = evaluator_llm.with_structured_output(EvaluatorOutput)
        await self.build_graph()

    def _emit(self, **kwargs) -> None:
        if not self.tracer:
            return
        record = StepRecord(
            episode_id=self.episode_id,
            task_id=self.task_id,
            run_idx=self.run_idx,
            temperature=self.temperature,
            step=self._step,
            judge_variant=self.judge_variant,
            **kwargs,
        )
        self.tracer.write(record)

    def worker(self, state: State) -> Dict[str, Any]:
        steps = int(state.get("worker_steps") or 0) + 1
        self._step += 1

        if steps > self.max_steps:
            msg = AIMessage(
                content=(
                    f"Stopping: reached max_steps={self.max_steps} without meeting success criteria."
                )
            )
            self._emit(
                node="worker",
                terminal_reason="max_steps",
                assistant_content=msg.content,
            )
            return {
                "messages": [msg],
                "worker_steps": steps,
                "terminal_reason": "max_steps",
                "success_criteria_met": False,
                "user_input_needed": True,
                "feedback_on_work": "Hit max_steps cap.",
            }

        system_message = f"""You are a helpful assistant that can use tools to complete tasks.
    You keep working on a task until either you have a question or clarification for the user, or the success criteria is met.
    You have many tools to help you, including tools to browse the internet, navigating and retrieving web pages.
    You have a tool to run python code, but note that you would need to include a print() statement if you wanted to receive output.
    The current date and time is {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    This is the success criteria:
    {state["success_criteria"]}
    You should reply either with a question for the user about this assignment, or with your final response.
    If you have a question for the user, you need to reply by clearly stating your question. An example might be:

    Question: please clarify whether you want a summary or a detailed answer

    If you've finished, reply with the final answer, and don't ask a question; simply reply with the answer.
    """

        if state.get("feedback_on_work"):
            system_message += f"""
    Previously you thought you completed the assignment, but your reply was rejected because the success criteria was not met.
    Here is the feedback on why this was rejected:
    {state["feedback_on_work"]}
    With this feedback, please continue the assignment, ensuring that you meet the success criteria or have a question for the user."""

        found_system_message = False
        messages = state["messages"]
        for message in messages:
            if isinstance(message, SystemMessage):
                message.content = system_message
                found_system_message = True

        if not found_system_message:
            messages = [SystemMessage(content=system_message)] + messages

        timer = TimingCallback()
        timer.start()
        response = self.worker_llm_with_tools.invoke(messages)
        timer.stop(response)

        tool_name = None
        tool_args = None
        if getattr(response, "tool_calls", None):
            first = response.tool_calls[0]
            tool_name = first.get("name")
            tool_args = first.get("args")

        self._emit(
            node="worker",
            tool_name=tool_name,
            tool_args=tool_args,
            prompt_tokens=timer.prompt_tokens,
            completion_tokens=timer.completion_tokens,
            latency_ms=timer.latency_ms,
            assistant_content=truncate(response.content) if response.content else None,
        )

        return {
            "messages": [response],
            "worker_steps": steps,
        }

    def worker_router(self, state: State) -> str:
        if state.get("terminal_reason") == "max_steps":
            return "END"
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "evaluator"

    def tools_node(self, state: State) -> Dict[str, Any]:
        """Run tools and emit per-tool trace rows."""
        self._step += 1
        result = self.tool_node.invoke(state)
        for message in result.get("messages", []):
            if isinstance(message, ToolMessage):
                content = message.content
                self._emit(
                    node="tools",
                    tool_name=getattr(message, "name", None),
                    tool_result=truncate(content),
                    tool_error=looks_like_tool_error(str(content) if content is not None else None),
                )
        return result
    def format_conversation(self, messages: List[Any]) -> str:
        """Default formatter used by the live evaluator (depends on judge_variant)."""
        if self.judge_variant == "v2_trajectory_strict":
            return format_conversation_v2(messages)
        return format_conversation_v1(messages)

    # Keep explicit aliases for experiments / imports
    format_conversation_v1 = staticmethod(format_conversation_v1)
    format_conversation_v2 = staticmethod(format_conversation_v2)

    def evaluator(self, state: State) -> State:
        self._step += 1
        last_response = state["messages"][-1].content
        conversation = self.format_conversation(state["messages"])
        user_message = build_evaluator_user_message(
            conversation=conversation,
            success_criteria=state["success_criteria"],
            last_response=last_response,
            prior_feedback=state.get("feedback_on_work"),
            variant=self.judge_variant,  # type: ignore[arg-type]
        )

        evaluator_messages = [
            SystemMessage(content=JUDGE_SYSTEM_MESSAGE),
            HumanMessage(content=user_message),
        ]

        timer = TimingCallback()
        timer.start()
        eval_result = self.evaluator_llm_with_output.invoke(evaluator_messages)
        timer.stop(eval_result)

        terminal_reason = None
        if eval_result.success_criteria_met:
            terminal_reason = "success"
        elif eval_result.user_input_needed:
            terminal_reason = "needs_user"

        self._emit(
            node="evaluator",
            prompt_tokens=timer.prompt_tokens,
            completion_tokens=timer.completion_tokens,
            latency_ms=timer.latency_ms,
            evaluator_feedback=truncate(eval_result.feedback),
            success_criteria_met=eval_result.success_criteria_met,
            user_input_needed=eval_result.user_input_needed,
            terminal_reason=terminal_reason,
            assistant_content=truncate(last_response) if last_response else None,
        )

        new_state = {
            "messages": [
                {
                    "role": "assistant",
                    "content": f"Evaluator Feedback on this answer: {eval_result.feedback}",
                }
            ],
            "feedback_on_work": eval_result.feedback,
            "success_criteria_met": eval_result.success_criteria_met,
            "user_input_needed": eval_result.user_input_needed,
            "terminal_reason": terminal_reason,
        }
        return new_state

    def route_based_on_evaluation(self, state: State) -> str:
        if state.get("terminal_reason") == "max_steps":
            return "END"
        if state["success_criteria_met"] or state["user_input_needed"]:
            return "END"
        steps = int(state.get("worker_steps") or 0)
        if steps >= self.max_steps:
            return "END"
        return "worker"

    async def build_graph(self):
        graph_builder = StateGraph(State)

        graph_builder.add_node("worker", self.worker)
        graph_builder.add_node("tools", self.tools_node)
        graph_builder.add_node("evaluator", self.evaluator)

        graph_builder.add_conditional_edges(
            "worker",
            self.worker_router,
            {"tools": "tools", "evaluator": "evaluator", "END": END},
        )
        graph_builder.add_edge("tools", "worker")
        graph_builder.add_conditional_edges(
            "evaluator", self.route_based_on_evaluation, {"worker": "worker", "END": END}
        )
        graph_builder.add_edge(START, "worker")

        self.graph = graph_builder.compile(checkpointer=self.memory)

    async def run_superstep(self, message, success_criteria, history):
        config = {"configurable": {"thread_id": self.sidekick_id}}

        state = {
            "messages": message,
            "success_criteria": success_criteria or "The answer should be clear and accurate",
            "feedback_on_work": None,
            "success_criteria_met": False,
            "user_input_needed": False,
            "worker_steps": 0,
            "terminal_reason": None,
        }
        result = await self.graph.ainvoke(state, config=config)
        user = {"role": "user", "content": message}
        reply = {"role": "assistant", "content": result["messages"][-2].content}
        feedback = {"role": "assistant", "content": result["messages"][-1].content}
        return history + [user, reply, feedback]

    async def run_episode(self, message: str, success_criteria: str) -> Dict[str, Any]:
        """Run a single eval episode and return final state fields."""
        config = {"configurable": {"thread_id": self.sidekick_id}}
        state = {
            "messages": message,
            "success_criteria": success_criteria,
            "feedback_on_work": None,
            "success_criteria_met": False,
            "user_input_needed": False,
            "worker_steps": 0,
            "terminal_reason": None,
        }
        try:
            result = await self.graph.ainvoke(state, config=config)
        except Exception as exc:  # noqa: BLE001 — batch runner must survive episode failures
            self._step += 1
            self._emit(node="worker", terminal_reason="error", error_message=truncate(exc))
            return {
                "success_criteria_met": False,
                "user_input_needed": False,
                "terminal_reason": "error",
                "error": str(exc),
                "messages": [],
            }

        terminal = result.get("terminal_reason")
        if not terminal:
            if result.get("success_criteria_met"):
                terminal = "success"
            elif result.get("user_input_needed"):
                terminal = "needs_user"
            elif int(result.get("worker_steps") or 0) >= self.max_steps:
                terminal = "max_steps"
                self._emit(node="evaluator", terminal_reason="max_steps")

        return {
            "success_criteria_met": result.get("success_criteria_met", False),
            "user_input_needed": result.get("user_input_needed", False),
            "terminal_reason": terminal,
            "worker_steps": result.get("worker_steps"),
            "messages": result.get("messages", []),
            "feedback_on_work": result.get("feedback_on_work"),
        }

    def cleanup(self):
        if self.browser:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.browser.close())
                if self.playwright:
                    loop.create_task(self.playwright.stop())
            except RuntimeError:
                asyncio.run(self.browser.close())
                if self.playwright:
                    asyncio.run(self.playwright.stop())
