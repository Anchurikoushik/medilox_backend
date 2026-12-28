# Changes: the agent in LangGraph

Purely additive: no existing code changes. The LangGraph agent reuses the hand-written agent's prompt, tools and guards from `app/agent.py`, and the comparison reuses the evals from `evals/`.

## 1. Install the packages

```
python -m pip install "langgraph>=1.0" "langchain-ollama>=1.0"
```

Add the same two lines to the end of `requirements.txt`:

```
langgraph>=1.0
langchain-ollama>=1.0
```

Check that they import before class:

```
python -c "import langgraph, langchain_ollama; print('ok')"
```

If this fails with `DLL load failed`, Windows is blocking one of LangGraph's compiled packages (`xxhash`, `ormsgpack`, `uuid-utils` or `zstandard`), the same way it blocked pandas. Use the fix that worked for pandas on that laptop. If nothing works before the session, that learner can follow along in a breakout room with someone whose laptop works.

## 2. Add the files

Unzip `langgraph_addon.zip` and copy into the backend folder:

```
medilogix-backend/
  frameworks/
    __init__.py
    langchain_basics.py   LangChain in three small steps (model call, template, tools)
    langgraph_agent.py    the agent as a LangGraph graph
    compare_agents.py     the same evals on both agents, side by side
  tests/
    test_langgraph.py     (new)
```

## 3. Check it works

1. `pytest`: all tests should pass (78 if you have every module so far). The new tests use a scripted fake model, so they don't need Ollama.
2. Draw the graph (no Ollama needed):
   ```
   python -m frameworks.langgraph_agent --draw
   ```
   It prints a Mermaid diagram and saves it to `frameworks/agent_graph.md`. Paste it into mermaid.live to see the picture: agent, tools and approval nodes.
3. LangChain basics, then a question to the LangGraph agent (Ollama running):
   ```
   python -m frameworks.langchain_basics
   ```
   ```
   python -m frameworks.langgraph_agent "What is the status of order ML-100002?"
   ```
4. Try memory and approval in interactive mode:
   ```
   python -m frameworks.langgraph_agent
   > What is the status of order 100002?
   > Who placed it?
   > Draft a reply to ticket TKT-128509
   ```
   The second question works because the conversation is remembered. The third one stops and asks `Allow? (yes/no)` before the draft is written.
5. Compare both agents on the same evals:
   ```
   python -m frameworks.compare_agents --per-area 2
   ```
   It runs 2 cases from every area on each agent and prints the scores side by side. Results are saved under `evals/results/hand_written/` and `evals/results/langgraph/`.

The scores should be close. Both agents use the same model, prompt and tools; only the loop around them is different. With `qwen2.5:0.5b` both will fail many cases. Try `--per-area 2` with `qwen2.5:1.5b` in `.env` if laptops can run it.
