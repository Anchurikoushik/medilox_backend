"""
LangChain in three small steps, before the LangGraph agent. Run it and read it top to bottom.

    python -m frameworks.langchain_basics

LangChain gives every model the same interface (messages in, a message out), plus building blocks such as
prompt templates and tools. LangGraph, built by the same team, adds the loop: state, branching, memory and pauses.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app import agent as hand_agent

model = ChatOllama(model=hand_agent.MODEL, base_url=hand_agent.OLLAMA_URL, temperature=0)


def step1_one_call():
    """1. One model call. Compare with complete() in app/agent.py: the same thing in fewer lines."""
    reply = model.invoke([SystemMessage("You are MediLogix's support assistant. Answer in one sentence."),
                          HumanMessage("What does a pharmaceutical distributor do?")])
    print("1. One call:\n  ", reply.content, "\n")


def step2_prompt_template():
    """2. A prompt template piped into the model. The | joins steps into a chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You write short, polite replies for MediLogix customer support. Never promise refunds or dates."),
        ("human", "Customer message: {message}\nWrite a two-sentence reply."),
    ])
    chain = prompt | model
    reply = chain.invoke({"message": "My order ML-100002 hasn't arrived. Where is it?"})
    print("2. Template | model:\n  ", reply.content, "\n")


def step3_tools():
    """3. Tools. The model doesn't run them: it only says which tool to call and with what arguments.
    Running the tool and sending the result back is the loop, which is what LangGraph (or app/agent.py) does."""
    from frameworks.langgraph_agent import TOOLS
    reply = model.bind_tools(TOOLS).invoke([SystemMessage(hand_agent.SYSTEM_PROMPT),
                                            HumanMessage("What is the status of order ML-100002?")])
    print("3. The model asks for a tool:")
    for call in reply.tool_calls:
        print(f"   {call['name']}({call['args']})")
    if not reply.tool_calls:
        print("   (no tool call; small models sometimes answer directly)", reply.content)


if __name__ == "__main__":
    try:
        step1_one_call()
        step2_prompt_template()
        step3_tools()
    except Exception as e:
        if "connect" in str(e).lower():
            print(f"Can't reach Ollama at {hand_agent.OLLAMA_URL}. Is the Ollama app running?")
        else:
            raise
