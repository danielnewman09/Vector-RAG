"""
UCI Schema MCP Server — exposes the hybrid RAG query engine as an MCP tool.

This allows any MCP-compatible client (Claude Desktop, etc.) to query the
UCI schema using natural language or structured graph queries.

Run with: python mcp_server.py
"""

import json
import os
import sys
from textwrap import dedent

from dotenv import load_dotenv

load_dotenv()

# MCP protocol implementation (stdio-based)
# This is a minimal MCP server — reads JSON-RPC from stdin, writes to stdout.


def read_message():
    """Read a JSON-RPC message from stdin."""
    headers = {}
    while True:
        line = sys.stdin.readline()
        if not line or line.strip() == "":
            break
        if ":" in line:
            key, val = line.split(":", 1)
            headers[key.strip().lower()] = val.strip()

    content_length = int(headers.get("content-length", 0))
    if content_length == 0:
        return None

    body = sys.stdin.read(content_length)
    return json.loads(body)


def send_message(msg: dict):
    """Send a JSON-RPC message to stdout."""
    body = json.dumps(msg)
    header = f"Content-Length: {len(body)}\r\n\r\n"
    sys.stdout.write(header)
    sys.stdout.write(body)
    sys.stdout.flush()


def send_result(id, result):
    send_message({"jsonrpc": "2.0", "id": id, "result": result})


def send_error(id, code, message):
    send_message({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})


# Tool definitions
TOOLS = [
    {
        "name": "uci_query",
        "description": dedent("""\
            Query the UCI (Universal Command and Control Interface) XML Schema.
            Uses hybrid Graph + Vector RAG to answer questions about UCI messages,
            types, fields, inheritance, and capabilities.

            Examples:
            - "What fields does ActionPlanMT have?"
            - "How does UCI handle target tracking?"
            - "What messages use the Command-2 primitive?"
            - "Show the type hierarchy for EntityType"
        """),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query about the UCI schema",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "uci_graph_expand",
        "description": "Get the full graph context for a specific UCI schema element or type by exact name.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact name of the element or type (e.g., 'ActionPlanMT', 'EntityType')",
                },
                "depth": {
                    "type": "integer",
                    "description": "How many levels of inheritance to traverse (default: 2)",
                    "default": 2,
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "uci_search",
        "description": "Full-text search across UCI schema element names and documentation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search terms to find in element names and documentation",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results to return (default: 10)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "uci_primitive_messages",
        "description": "List all UCI messages that use a specific primitive type (e.g., Data-1, Command-2, Status-1).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "primitive": {
                    "type": "string",
                    "description": "UCI primitive name (e.g., 'Data-1', 'Command-2', 'Status-1')",
                },
            },
            "required": ["primitive"],
        },
    },
    {
        "name": "uci_cypher",
        "description": "Run a raw Cypher query against the UCI schema graph in Neo4j. For advanced users.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cypher": {
                    "type": "string",
                    "description": "Cypher query to execute (read-only)",
                },
            },
            "required": ["cypher"],
        },
    },
]


def handle_tool_call(name: str, arguments: dict, driver, embedding_fn) -> str:
    """Execute a tool call and return the result as text."""
    from query_engine import (
        vector_search, fulltext_search, graph_expand,
        find_messages_by_primitive,
        format_graph_context, format_vector_context, format_primitive_context,
    )

    if name == "uci_query":
        query = arguments["query"]
        # Do vector search + graph expansion (no LLM routing in MCP mode —
        # the calling LLM IS the router)
        results = vector_search(driver, embedding_fn, query, top_k=10)
        parts = [format_vector_context(results)]

        # Expand top 3 results
        for r in results[:3]:
            details = graph_expand(driver, r["name"])
            if details["node"]:
                parts.append(format_graph_context(details))

        return "\n\n---\n\n".join(parts)

    elif name == "uci_graph_expand":
        details = graph_expand(driver, arguments["name"], arguments.get("depth", 2))
        if not details["node"]:
            return f"No element or type found with name: {arguments['name']}"
        return format_graph_context(details)

    elif name == "uci_search":
        results = fulltext_search(driver, arguments["query"], arguments.get("limit", 10))
        if not results:
            return "No results found."
        lines = [f"Found {len(results)} results:\n"]
        for r in results:
            doc = f"\n  {r['documentation'][:200]}" if r.get("documentation") else ""
            lines.append(f"- **{r['name']}** ({r['kind']}, score: {r.get('score', 0):.3f}){doc}")
        return "\n".join(lines)

    elif name == "uci_primitive_messages":
        messages = find_messages_by_primitive(driver, arguments["primitive"])
        return format_primitive_context(arguments["primitive"], messages)

    elif name == "uci_cypher":
        cypher = arguments["cypher"]
        # Safety: only allow read queries
        upper = cypher.strip().upper()
        if any(kw in upper for kw in ["DELETE", "REMOVE", "SET ", "CREATE", "MERGE", "DROP"]):
            return "Error: Only read-only Cypher queries are allowed."

        with driver.session() as session:
            result = session.run(cypher)
            records = [dict(r) for r in result]
            return json.dumps(records, indent=2, default=str)

    return f"Unknown tool: {name}"


def main():
    """Run the MCP server (stdio transport)."""
    from neo4j import GraphDatabase

    driver = get_driver_lazy()
    embedding_fn = get_embedding_fn_lazy()

    while True:
        msg = read_message()
        if msg is None:
            break

        method = msg.get("method")
        id = msg.get("id")

        if method == "initialize":
            send_result(id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "uci-schema-rag", "version": "1.0.0"},
            })

        elif method == "notifications/initialized":
            pass  # No response needed

        elif method == "tools/list":
            send_result(id, {"tools": TOOLS})

        elif method == "tools/call":
            params = msg.get("params", {})
            tool_name = params.get("name")
            arguments = params.get("arguments", {})

            try:
                result_text = handle_tool_call(tool_name, arguments, driver, embedding_fn)
                send_result(id, {
                    "content": [{"type": "text", "text": result_text}],
                })
            except Exception as e:
                send_result(id, {
                    "content": [{"type": "text", "text": f"Error: {str(e)}"}],
                    "isError": True,
                })

        elif method == "ping":
            send_result(id, {})

        else:
            if id is not None:
                send_error(id, -32601, f"Method not found: {method}")


# Lazy initialization to avoid import issues during MCP handshake

_driver = None
_embedding_fn = None


def get_driver_lazy():
    global _driver
    if _driver is None:
        from neo4j import GraphDatabase
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "password")
        _driver = GraphDatabase.driver(uri, auth=(user, password))
    return _driver


def get_embedding_fn_lazy():
    global _embedding_fn
    if _embedding_fn is None:
        from query_engine import get_embedding_fn
        _embedding_fn = get_embedding_fn()
    return _embedding_fn


if __name__ == "__main__":
    main()
