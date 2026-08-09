"""Judge variants for offline and online evaluation.

v1: blind conversation formatting + lenient prompt (original Sidekick behaviour).
v2: trajectory-aware formatting + strict prompt (no benefit-of-the-doubt on file writes).
"""

from __future__ import annotations

import json
from typing import Any, List, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

JudgeVariant = Literal["v1_blind_lenient", "v2_trajectory_strict"]


class EvaluatorOutput(BaseModel):
    feedback: str = Field(description="Feedback on the assistant's response")
    success_criteria_met: bool = Field(description="Whether the success criteria have been met")
    user_input_needed: bool = Field(
        description="True if more input is needed from the user, or clarifications, or the assistant is stuck"
    )


LENIENT_EXTRA = """
The Assistant has access to a tool to write files. If the Assistant says they have written a file, then you can assume they have done so.
Overall you should give the Assistant the benefit of the doubt if they say they've done something. But you should reject if you feel that more work should go into this.
"""

STRICT_EXTRA = """
Do NOT give the Assistant the benefit of the doubt. Only mark success_criteria_met=true if the conversation evidence
(including tool results) clearly shows the criteria were satisfied. If the Assistant claims to have written a file
or fetched data but there is no supporting tool result, treat that claim as unmet.
Reject vague or incomplete answers.
"""


def _summarize_tool_result(content: Any, limit: int = 400) -> str:
    text = "" if content is None else str(content)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 12] + "...[trunc]"
    return text


def format_conversation_v1(messages: List[Any]) -> str:
    """Original blind formatter — tool turns collapse to '[Tools use]'."""
    conversation = "Conversation history:\n\n"
    for message in messages:
        if isinstance(message, HumanMessage):
            conversation += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            text = message.content or "[Tools use]"
            conversation += f"Assistant: {text}\n"
    return conversation


def format_conversation_v2(messages: List[Any]) -> str:
    """Trajectory-aware formatter — renders tool calls and results."""
    conversation = "Conversation history:\n\n"
    pending_calls: dict[str, dict] = {}

    for message in messages:
        if isinstance(message, HumanMessage):
            conversation += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            if getattr(message, "tool_calls", None):
                for call in message.tool_calls:
                    call_id = call.get("id") or call.get("name")
                    name = call.get("name", "unknown")
                    args = call.get("args") or {}
                    pending_calls[call_id] = {"name": name, "args": args}
                    conversation += f"TOOL_CALL: {name}({json.dumps(args, default=str)})\n"
                if message.content:
                    conversation += f"Assistant: {message.content}\n"
            else:
                text = message.content or ""
                conversation += f"Assistant: {text}\n"
        elif isinstance(message, ToolMessage):
            call_id = getattr(message, "tool_call_id", None)
            meta = pending_calls.pop(call_id, None) if call_id else None
            name = (meta or {}).get("name") or getattr(message, "name", None) or "tool"
            summary = _summarize_tool_result(message.content)
            conversation += f"TOOL_RESULT: {name} → {summary}\n"
            # Also emit the compact arrow form used in the build plan
            args = (meta or {}).get("args")
            if args is not None:
                conversation += (
                    f"TOOL_CALL: {name}({json.dumps(args, default=str)}) → {summary}\n"
                )
    return conversation


def build_evaluator_user_message(
    *,
    conversation: str,
    success_criteria: str,
    last_response: str,
    prior_feedback: Optional[str],
    variant: JudgeVariant,
) -> str:
    extra = LENIENT_EXTRA if variant == "v1_blind_lenient" else STRICT_EXTRA
    user_message = f"""You are evaluating a conversation between the User and Assistant. You decide what action to take based on the last response from the Assistant.

The entire conversation with the assistant, with the user's original request and all replies, is:
{conversation}

The success criteria for this assignment is:
{success_criteria}

And the final response from the Assistant that you are evaluating is:
{last_response}

Respond with your feedback, and decide if the success criteria is met by this response.
Also, decide if more user input is required, either because the assistant has a question, needs clarification, or seems to be stuck and unable to answer without help.
{extra}
"""
    if prior_feedback:
        user_message += (
            f"Also, note that in a prior attempt from the Assistant, you provided this feedback: {prior_feedback}\n"
        )
        user_message += (
            "If you're seeing the Assistant repeating the same mistakes, then consider responding that user input is required."
        )
    return user_message


SYSTEM_MESSAGE = """You are an evaluator that determines if a task has been completed successfully by an Assistant.
Assess the Assistant's last response based on the given criteria. Respond with your feedback, and with your decision on whether the success criteria has been met,
and whether more input is needed from the user."""


def make_evaluator_llm(model: str = "gpt-4o-mini", temperature: float = 0.0):
    llm = ChatOpenAI(model=model, temperature=temperature)
    return llm.with_structured_output(EvaluatorOutput)


def run_judge(
    *,
    messages: List[Any],
    success_criteria: str,
    last_response: str,
    prior_feedback: Optional[str] = None,
    variant: JudgeVariant = "v2_trajectory_strict",
    model: str = "gpt-4o-mini",
) -> EvaluatorOutput:
    """Run a judge variant over an in-memory message list."""
    if variant == "v1_blind_lenient":
        conversation = format_conversation_v1(messages)
    else:
        conversation = format_conversation_v2(messages)

    user_message = build_evaluator_user_message(
        conversation=conversation,
        success_criteria=success_criteria,
        last_response=last_response,
        prior_feedback=prior_feedback,
        variant=variant,
    )
    evaluator = make_evaluator_llm(model=model)
    return evaluator.invoke(
        [SystemMessage(content=SYSTEM_MESSAGE), HumanMessage(content=user_message)]
    )


def looks_like_tool_error(result: str | None) -> bool:
    if not result:
        return False
    lower = result.lower()
    needles = (
        "error",
        "exception",
        "timeout",
        "timed out",
        "net::err",
        "navigation failed",
        "page crashed",
        "target closed",
        "err_name_not_resolved",
        "err_connection",
        "404",
        "500",
        "failed to load",
    )
    return any(n in lower for n in needles)
