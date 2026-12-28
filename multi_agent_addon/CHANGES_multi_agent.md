# Changes: multi-agent (a supervisor and three specialists)

Builds on the LangGraph session: you need `langgraph` and `langchain-ollama` installed and the `frameworks/` folder from that add-on. No existing code in `app/` changes.

## 1. Add and replace the files

Unzip `multi_agent_addon.zip` and copy into the backend folder:

```
medilogix-backend/
  frameworks/
    multi_agent.py        (new)      the supervisor and three specialists, in LangGraph
    crew_demo.py          (new)      the same idea in CrewAI, to read and for your demo
    compare_agents.py     (replace)  now compares any of: hand, langgraph, multi
  tests/
    test_multi_agent.py   (new)
```

`compare_agents.py` replaces the one from the LangGraph session. What changed: a new `--agents` option (`hand`, `langgraph`, `multi`), a "model calls per question" figure for each agent, and results saved under `evals/results/<agent>/`. The old command `python -m frameworks.compare_agents --per-area 2` still works and compares hand-written with LangGraph, as before.

No new packages for learners. CrewAI is not added to `requirements.txt` (see step 4).

## 2. Check it works

1. `pytest`: all tests should pass (85 if you have every module so far). The new tests use a scripted fake model, so they don't need Ollama.
2. Draw the team (no Ollama needed):
   ```
   python -m frameworks.multi_agent --draw
   ```
   Paste the output into mermaid.live: a supervisor connected to data, policy and drafting agents.
3. Ask a question that needs two specialists (Ollama running):
   ```
   python -m frameworks.multi_agent "Ticket TKT-128509 asks for a refund. What's the order status and our policy?"
   ```
   It prints each handoff (`supervisor -> data agent: ...`), the tools each specialist used, the answer, and the number of model calls.

## 3. Compare with the single agent

```
python -m frameworks.compare_agents --per-area 2 --agents hand multi
```

Look at two things: the scores, and the model calls per question. With the same model, expect the team to need about twice as many model calls as the single agent, so it's slower. It is often no more accurate with a small model, because every handoff is a chance to lose information.

## 4. CrewAI (instructor demo only)

CrewAI installs compiled packages (numpy, pyarrow, grpcio, lancedb) that the Windows security policy is likely to block, as it blocked pandas. Learners read `frameworks/crew_demo.py`; you run it on a machine that allows it, in its own virtual environment:

```
py install 3.12
python -3.12 -m venv crewenv
crewenv\Scripts\activate
pip install crewai "psycopg[binary]" psycopg-pool python-dotenv fastapi httpx pypdf
python -m frameworks.crew_demo TKT-128509
```

Run it from the backend folder with Postgres and Ollama running. CrewAI talks to Ollama through Ollama's OpenAI-compatible address (`http://localhost:11434/v1`), which recent Ollama versions provide. It prints each agent's work and ends with a reply draft. Nothing is saved or sent.

If you can't install it anywhere, the session works without it: show the code side by side with `multi_agent.py`.
