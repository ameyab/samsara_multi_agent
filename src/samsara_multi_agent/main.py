"""A tiny supervisor loop that routes a user request to specialist agents."""

import json
import os
import uuid
from functools import partial

from braintrust import BraintrustState, init_logger
from openai import OpenAI

from . import destination_research, itinerary


def _supervisor_logger():
    api_key = os.getenv("BRAINTRUST_PROJECT_A_API_KEY")
    if not api_key:
        raise RuntimeError("Set BRAINTRUST_PROJECT_A_API_KEY in your environment.")
    return init_logger(
        project=os.getenv("BRAINTRUST_PROJECT_A_NAME", "Project A"),
        api_key=api_key,
        # Each project-scoped key needs its own SDK login state in this process.
        state=BraintrustState(),
        set_current=False,
    )


def _run_session(client, supervisor_logger, sub_agents, session_id) -> None:
    session_requests = []
    session_responses = []
    delegation_actions = []

    messages = [
        {
            "role": "system",
            "content": (
                "You are a supervisor. Route each user request to exactly one specialist: "
                "destination_research for questions about a place, attractions, food, or "
                "local recommendations; itinerary_planner when the user asks to plan or "
                "organize a trip. Use earlier messages to resolve follow-up requests. "
                "Specialists only receive the query you send, so include the relevant "
                "destination, dates or duration, preferences, constraints, and prior "
                "recommendations in a self-contained query. After the specialist returns, "
                "give its answer to the user. Do not answer from your own knowledge."
            ),
        },
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "destination_research",
                "description": "Research a destination, attractions, food, or local recommendations.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "itinerary_planner",
                "description": "Plan or organize a trip into a day-by-day itinerary.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
    ]

    with supervisor_logger.start_span(
        name="Travel Agent", type="task", set_current=False
    ) as session_span:
        session_span.log(
            input={"requests": []},
            output={"responses": [], "delegations": []},
            metadata={"SessionId": session_id},
        )
        while True:
            query = input("\nYou: ").strip()
            if query.lower() in {"quit", "exit"}:
                break
            if not query:
                continue
            session_requests.append(query)
            session_span.log(input={"requests": session_requests})

            messages.append({"role": "user", "content": query})

            while True:
                with session_span.start_span(
                    name="supervisor_llm_call", type="llm", set_current=False
                ) as llm_span:
                    response = client.chat.completions.create(
                        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        messages=messages,
                        tools=tools,
                    )
                    message = response.choices[0].message
                    answer = message.content or ""
                    llm_output = (
                        {"tool_calls": [call.function.name for call in message.tool_calls]}
                        if message.tool_calls
                        else answer
                    )
                    llm_span.log(
                        input=query,
                        output=llm_output,
                        metadata={
                            "SessionId": session_id,
                            "model": response.model,
                            "usage": response.usage.model_dump() if response.usage else None,
                        },
                    )
                messages.append(message)
                if not message.tool_calls:
                    session_responses.append(answer)
                    session_span.log(
                        output={"responses": session_responses, "delegations": delegation_actions}
                    )
                    print(f"\nAssistant: {answer}")
                    break

                for tool_call in message.tool_calls:
                    specialist = tool_call.function.name
                    arguments = json.loads(tool_call.function.arguments)
                    if specialist in sub_agents:
                        specialist_query = arguments["query"]
                        label = (
                            "destination research agent"
                            if specialist == "destination_research"
                            else "itinerary planner agent"
                        )
                        print(f"\n[Supervisor] Delegating to {label}...")
                        with session_span.start_span(
                            name="supervisor_delegation", type="task", set_current=False
                        ) as span:
                            span.log(
                                input=specialist_query,
                                metadata={"SessionId": session_id, "delegated_to": specialist},
                            )
                            result = sub_agents[specialist](specialist_query, session_id)
                            span.log(output=result)
                        delegation_actions.append({"request": query, "delegated_to": specialist})
                    else:
                        result = "Unknown specialist."
                    messages.append(
                        {"role": "tool", "tool_call_id": tool_call.id, "content": result}
                    )


def main() -> None:
    client = OpenAI()
    supervisor_logger = _supervisor_logger()
    destination_logger = destination_research.create_logger()
    itinerary_logger = itinerary.create_logger()
    sub_agents = {
        "destination_research": partial(destination_research.run, logger=destination_logger),
        "itinerary_planner": partial(itinerary.run, logger=itinerary_logger),
    }
    print("Travel demo. Ask about a destination or request an itinerary. Type 'quit' to exit.")
    session_id = str(uuid.uuid4())
    _run_session(client, supervisor_logger, sub_agents, session_id)


if __name__ == "__main__":
    main()
