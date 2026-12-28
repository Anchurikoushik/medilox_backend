"""
A small command-line MCP client for the MediLogix server: an internal CLI for the support team.

    python -m mcp_server.cli tools                      # what the server offers
    python -m mcp_server.cli order ML-100002
    python -m mcp_server.cli ticket TKT-128509
    python -m mcp_server.cli sop "refund window"
    python -m mcp_server.cli tickets --category refund --status open
    python -m mcp_server.cli call get_customer '{"customer_id": "C00410"}'

It starts the server itself over stdio, exactly as Claude Desktop or VS Code would, then calls tools.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent
SERVER = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server" / "server.py")], cwd=str(ROOT))


def show(result):
    if result.is_error:
        print("ERROR:", " ".join(getattr(c, "text", "") for c in result.content))
        return
    data = result.structured_content
    if data is not None:
        data = data.get("result", data) if isinstance(data, dict) and set(data) == {"result"} else data
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        print("\n".join(getattr(c, "text", "") for c in result.content))


async def main(args):
    async with Client(SERVER) as client:
        if args.cmd == "tools":
            for t in (await client.list_tools()).tools:
                ro = " (read-only)" if t.annotations and t.annotations.read_only_hint else ""
                print(f"- {t.name}{ro}: {(t.description or '').splitlines()[0]}")
            print("\nResources:", [str(r.uri) for r in (await client.list_resources()).resources])
            print("Prompts:  ", [p.name for p in (await client.list_prompts()).prompts])
            return
        calls = {
            "order": ("get_order", lambda: {"order_id": args.id}),
            "ticket": ("get_ticket", lambda: {"ticket_id": args.id}),
            "customer": ("get_customer", lambda: {"customer_id": args.id}),
            "sop": ("search_sop", lambda: {"query": args.query, "k": 3}),
            "tickets": ("search_tickets", lambda: {k: v for k, v in
                        {"category": args.category, "status": args.status, "limit": args.limit}.items() if v}),
            "call": ("call", None),
        }
        name, make = calls[args.cmd]
        if args.cmd == "call":
            name, arguments = args.tool, json.loads(args.json or "{}")
        else:
            arguments = make()
        show(await client.call_tool(name, arguments))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MediLogix support CLI (an MCP client)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tools")
    for c in ("order", "ticket", "customer"):
        sub.add_parser(c).add_argument("id")
    sub.add_parser("sop").add_argument("query")
    t = sub.add_parser("tickets")
    t.add_argument("--category"); t.add_argument("--status"); t.add_argument("--limit", type=int, default=5)
    c = sub.add_parser("call")
    c.add_argument("tool"); c.add_argument("json", nargs="?")
    asyncio.run(main(ap.parse_args()))
