"""
The same multi-agent idea in CrewAI, for reading and for an instructor demo.

    pip install crewai                                  # in a separate virtual environment (see below)
    python -m frameworks.crew_demo TKT-128509

CrewAI pulls in compiled packages (numpy, pyarrow, grpcio, lancedb) that locked-down Windows laptops often block,
so it isn't in requirements.txt. Install it in its own virtual environment on a machine that allows it, or in
Google Colab, and point OLLAMA_URL at a running Ollama.

Compare with frameworks/multi_agent.py. The ideas are the same; the style is very different:

    LangGraph (multi_agent.py)                CrewAI (this file)
    -------------------------------------     ------------------------------------------------
    nodes, edges and state you define          Agents with a role, a goal and a backstory
    a supervisor node decides who goes next    Tasks in plain language, run in order (Process.sequential)
    you control every message                  CrewAI writes the prompts between agents for you
    tools are LangChain tools                  tools are CrewAI tools (here: wrappers around run_tool)

CrewAI is quicker to write and reads like a job description. LangGraph is more code, but you can see and test
exactly what happens at each step. The same guards apply in both, because every tool calls app/agent.py's run_tool.
"""

import sys

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool

from app import agent as hand_agent


# ---------------------------------------------------------------- tools: thin wrappers around the existing ones

@tool("get_ticket")
def get_ticket(ticket_id: str) -> str:
    """Get one support ticket (masked text) with its linked order and customer. IDs look like TKT-001234."""
    return hand_agent.run_tool("get_ticket", {"ticket_id": ticket_id})


@tool("get_order")
def get_order(order_id: str) -> str:
    """Get one order with its status, dates, amount, warehouse and customer. IDs look like 123456."""
    return hand_agent.run_tool("get_order", {"order_id": order_id})


@tool("search_sop")
def search_sop(query: str) -> str:
    """Search MediLogix's customer support procedures manual (SOP). Returns passages with page numbers."""
    return hand_agent.run_tool("search_sop", {"query": query})


# ---------------------------------------------------------------- the crew

def build_crew(llm=None) -> Crew:
    llm = llm or LLM(model=f"ollama/{hand_agent.MODEL}", base_url=f"{hand_agent.OLLAMA_URL}/v1", temperature=0)

    triage = Agent(
        role="Support triage specialist",
        goal="Find out what the customer needs and the facts about their order",
        backstory="You work in MediLogix's customer support team. You look facts up; you never guess.",
        tools=[get_ticket, get_order], llm=llm, allow_delegation=False, max_iter=4, verbose=True)

    policy = Agent(
        role="Support policy specialist",
        goal="Find the MediLogix procedure that applies, with its SOP page",
        backstory="You know MediLogix's procedures manual. Appendix C amendments override older sections.",
        tools=[search_sop], llm=llm, allow_delegation=False, max_iter=4, verbose=True)

    writer = Agent(
        role="Customer reply writer",
        goal="Write a short, polite reply for a human to review before it is sent",
        backstory="You write for MediLogix support. You never promise refunds or dates the policy doesn't allow.",
        tools=[], llm=llm, allow_delegation=False, max_iter=2, verbose=True)

    find_facts = Task(
        description="Read support ticket {ticket_id} and its order. Report: what the customer wants, the order "
                    "ID and its status, and the ticket category.",
        expected_output="Three short lines: customer need, order status, category.",
        agent=triage)
    find_policy = Task(
        description="Using the facts found, find the SOP rule that applies to this ticket. Quote the rule in one "
                    "sentence and give its page.",
        expected_output="One sentence with the rule and (SOP p. N).",
        agent=policy, context=[find_facts])
    write_reply = Task(
        description="Write a reply to the customer of ticket {ticket_id} using the facts and the policy. At most "
                    "four sentences. Sign off as MediLogix Customer Support.",
        expected_output="The reply text only.",
        agent=writer, context=[find_facts, find_policy])

    return Crew(agents=[triage, policy, writer], tasks=[find_facts, find_policy, write_reply],
                process=Process.sequential, verbose=True)


if __name__ == "__main__":
    from app import db
    ticket = sys.argv[1] if len(sys.argv) > 1 else "TKT-128509"
    db.open_pool()
    try:
        result = build_crew().kickoff(inputs={"ticket_id": ticket})
        print("\n--- Reply draft (for a human to review; nothing was sent) ---\n")
        print(result.raw)
    finally:
        db.close_pool()
