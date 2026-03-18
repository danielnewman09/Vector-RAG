"""
UCI Schema Query Engine — hybrid Graph + Vector RAG.

Routes queries to the appropriate retrieval strategy:
- Structural queries → Cypher graph traversal
- Semantic queries → vector similarity search
- Hybrid queries → vector search + graph expansion

Supports local LLMs (Ollama) and OpenAI for answer generation.
"""

import json
import os
import sys
from textwrap import dedent

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


# ── Neo4j connection ──

def get_driver():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    return GraphDatabase.driver(uri, auth=(user, password))


# ── Embedding ──

def get_embedding_fn():
    provider = os.getenv("EMBEDDING_PROVIDER", "local")
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    if provider == "local":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        def embed(text):
            return model.encode([text])[0].tolist()
        return embed
    elif provider == "ollama":
        import ollama as ollama_client
        def embed(text):
            resp = ollama_client.embeddings(model=model_name, prompt=text)
            return resp["embedding"]
        return embed
    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        def embed(text):
            resp = client.embeddings.create(input=[text], model=model_name)
            return resp.data[0].embedding
        return embed
    raise ValueError(f"Unknown embedding provider: {provider}")


# ── LLM ──

def get_llm_fn():
    provider = os.getenv("LLM_PROVIDER", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2")

    if provider == "ollama":
        import ollama as ollama_client
        def llm(system_prompt: str, user_prompt: str) -> str:
            resp = ollama_client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return resp["message"]["content"]
        return llm
    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        )
        def llm(system_prompt: str, user_prompt: str) -> str:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return resp.choices[0].message.content
        return llm
    raise ValueError(f"Unknown LLM provider: {provider}")


# ── Retrieval strategies ──

def vector_search(driver, embedding_fn, query: str, top_k: int = 10) -> list[dict]:
    """Semantic similarity search using vector embeddings."""
    query_embedding = embedding_fn(query)

    with driver.session() as session:
        result = session.run("""
            CALL db.index.vector.queryNodes('schemaEmbeddings', $k, $embedding)
            YIELD node, score
            RETURN node.name AS name, node.kind AS kind,
                   node.documentation AS documentation,
                   node.primitive AS primitive,
                   node.type_ref AS type_ref,
                   node.base_type AS base_type,
                   score
            ORDER BY score DESC
        """, k=top_k, embedding=query_embedding)

        return [dict(r) for r in result]


def fulltext_search(driver, query: str, top_k: int = 10) -> list[dict]:
    """Full-text search on names and documentation."""
    with driver.session() as session:
        # Escape special Lucene characters
        safe_query = query.replace('"', '\\"')
        result = session.run("""
            CALL db.index.fulltext.queryNodes('schemaSearch', $query)
            YIELD node, score
            RETURN node.name AS name, node.kind AS kind,
                   node.documentation AS documentation,
                   node.primitive AS primitive,
                   score
            LIMIT $limit
        """, query=safe_query, limit=top_k)

        return [dict(r) for r in result]


def graph_expand(driver, node_name: str, depth: int = 2) -> dict:
    """Expand a node's graph neighborhood — children, type hierarchy, etc."""
    with driver.session() as session:
        # Get the node itself
        node_result = session.run("""
            MATCH (n:SchemaNode {name: $name})
            RETURN n.name AS name, n.kind AS kind, n.documentation AS documentation,
                   n.primitive AS primitive, n.type_ref AS type_ref,
                   n.base_type AS base_type
        """, name=node_name)
        node = node_result.single()
        if not node:
            return {"node": None, "children": [], "parents": [], "type_hierarchy": []}

        # Children (HAS_CHILD edges)
        children_result = session.run("""
            MATCH (n:SchemaNode {name: $name})-[:HAS_CHILD]->(c)
            OPTIONAL MATCH (c)-[:OF_TYPE]->(t)
            RETURN c.name AS name, c.documentation AS doc,
                   c.min_occurs AS min_occurs, c.max_occurs AS max_occurs,
                   t.name AS type_name
            ORDER BY c.name
        """, name=node_name)
        children = [dict(r) for r in children_result]

        # Inheritance chain (walk EXTENDS upward)
        hierarchy_result = session.run("""
            MATCH path = (n:SchemaNode {name: $name})-[:EXTENDS*0..10]->(ancestor)
            WHERE NOT (ancestor)-[:EXTENDS]->()
            WITH path, nodes(path) AS steps
            UNWIND range(0, size(steps) - 1) AS idx
            WITH steps[idx] AS step, idx
            RETURN step.name AS name, step.kind AS kind,
                   step.documentation AS doc
            ORDER BY idx
        """, name=node_name)
        hierarchy = [dict(r) for r in hierarchy_result]

        # Inherited children (from base types)
        inherited_result = session.run("""
            MATCH (n:SchemaNode {name: $name})-[:EXTENDS*1..10]->(ancestor)
            MATCH (ancestor)-[:HAS_CHILD]->(c)
            OPTIONAL MATCH (c)-[:OF_TYPE]->(t)
            RETURN ancestor.name AS from_type, c.name AS name,
                   c.documentation AS doc, t.name AS type_name,
                   c.min_occurs AS min_occurs, c.max_occurs AS max_occurs
            ORDER BY ancestor.name, c.name
        """, name=node_name)
        inherited = [dict(r) for r in inherited_result]

        return {
            "node": dict(node),
            "children": children,
            "inherited_children": inherited,
            "type_hierarchy": hierarchy,
        }


def find_messages_by_primitive(driver, primitive: str) -> list[dict]:
    """Find all messages that use a given UCI primitive."""
    with driver.session() as session:
        result = session.run("""
            MATCH (n:Element)
            WHERE n.primitive CONTAINS $primitive
            RETURN n.name AS name, n.documentation AS documentation,
                   n.primitive AS primitive, n.type_ref AS type_ref
            ORDER BY n.name
        """, primitive=primitive)
        return [dict(r) for r in result]


def get_type_details(driver, type_name: str) -> dict:
    """Get full details of a type including all fields and inheritance."""
    return graph_expand(driver, type_name)


# ── Query routing ──

ROUTER_PROMPT = dedent("""\
    You are a query classifier for a UCI (Universal Command and Control Interface) XML Schema database.
    Classify the user's query into ONE of these categories:

    1. "structural" — asking about specific elements, types, fields, or structure
       (e.g., "What fields does ActionPlanMT have?", "Show me the ActionCommand type")
    2. "semantic" — asking about concepts, capabilities, or functionality
       (e.g., "How does UCI handle target tracking?", "What messages relate to sensors?")
    3. "hierarchy" — asking about type inheritance or relationships
       (e.g., "What does ActionPlanMT extend?", "Show the inheritance chain for CommandType")
    4. "primitive" — asking about UCI message primitives
       (e.g., "What messages use Data-1?", "Show all Command-2 messages")

    Respond with ONLY a JSON object: {"category": "<category>", "key_terms": ["term1", "term2"]}
""")


def classify_query(llm_fn, query: str) -> dict:
    """Use LLM to classify the query type."""
    response = llm_fn(ROUTER_PROMPT, query)

    # Parse JSON from response (handle markdown code blocks)
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback to semantic search
        return {"category": "semantic", "key_terms": query.split()}


ANSWER_PROMPT = dedent("""\
    You are a knowledgeable assistant for the UCI (Universal Command and Control Interface) standard,
    a U.S. Air Force XML schema for command and control interoperability.

    Answer the user's question using ONLY the provided context from the UCI schema database.
    Be specific and reference element/type names when relevant.
    If the context doesn't contain enough information, say so.
    Format your answer clearly with structure when appropriate.
""")


def retrieve(driver, embedding_fn, llm_fn, query: str) -> str:
    """Main retrieval pipeline — classify, retrieve, format context."""
    classification = classify_query(llm_fn, query)
    category = classification.get("category", "semantic")
    key_terms = classification.get("key_terms", [])

    context_parts = []

    if category == "structural":
        # Try exact name match first, then fulltext, then vector
        for term in key_terms:
            details = graph_expand(driver, term)
            if details["node"]:
                context_parts.append(format_graph_context(details))

        if not context_parts:
            results = fulltext_search(driver, " ".join(key_terms))
            if results:
                # Expand top results
                for r in results[:3]:
                    details = graph_expand(driver, r["name"])
                    if details["node"]:
                        context_parts.append(format_graph_context(details))

    elif category == "hierarchy":
        for term in key_terms:
            details = graph_expand(driver, term)
            if details["node"]:
                context_parts.append(format_hierarchy_context(details))

        if not context_parts:
            results = fulltext_search(driver, " ".join(key_terms))
            for r in results[:3]:
                details = graph_expand(driver, r["name"])
                if details["node"]:
                    context_parts.append(format_hierarchy_context(details))

    elif category == "primitive":
        # Extract primitive name from key terms
        primitive_names = ["Data-1", "Command-2", "Status-1", "ActionRequest-2",
                           "DataRequest-2", "Capability-3", "Capability-7",
                           "Capability-9", "SupportCapability-3", "SupportCapability-4"]
        matched = None
        for p in primitive_names:
            for term in key_terms:
                if term.lower() in p.lower() or p.lower() in term.lower():
                    matched = p
                    break
        if matched:
            messages = find_messages_by_primitive(driver, matched)
            context_parts.append(format_primitive_context(matched, messages))
        else:
            # Fall back to semantic
            results = vector_search(driver, embedding_fn, query)
            context_parts.append(format_vector_context(results))

    else:  # semantic
        results = vector_search(driver, embedding_fn, query)
        context_parts.append(format_vector_context(results))

        # Also expand top vector results via graph for richer context
        for r in results[:3]:
            details = graph_expand(driver, r["name"])
            if details["node"]:
                context_parts.append(format_graph_context(details))

    return "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."


def format_graph_context(details: dict) -> str:
    """Format graph expansion results as readable context."""
    node = details["node"]
    lines = [f"## {node['kind']}: {node['name']}"]
    if node.get("documentation"):
        lines.append(f"Documentation: {node['documentation'][:500]}")
    if node.get("primitive"):
        lines.append(f"UCI Primitive: {node['primitive']}")
    if node.get("base_type"):
        lines.append(f"Extends: {node['base_type']}")

    if details["children"]:
        lines.append("\nDirect fields:")
        for c in details["children"]:
            name = c["name"].split(".")[-1] if "." in c["name"] else c["name"]
            type_info = f" (type: {c['type_name']})" if c.get("type_name") else ""
            occurs = ""
            if c.get("min_occurs") or c.get("max_occurs"):
                occurs = f" [{c.get('min_occurs', '1')}..{c.get('max_occurs', '1')}]"
            doc = f" — {c['doc'][:100]}" if c.get("doc") else ""
            lines.append(f"  - {name}{type_info}{occurs}{doc}")

    if details.get("inherited_children"):
        lines.append("\nInherited fields:")
        for c in details["inherited_children"]:
            name = c["name"].split(".")[-1] if "." in c["name"] else c["name"]
            type_info = f" (type: {c['type_name']})" if c.get("type_name") else ""
            lines.append(f"  - {name}{type_info} (from {c['from_type']})")

    return "\n".join(lines)


def format_hierarchy_context(details: dict) -> str:
    """Format type hierarchy as readable context."""
    lines = [f"## Type hierarchy for: {details['node']['name']}"]
    for i, h in enumerate(details["type_hierarchy"]):
        indent = "  " * i
        lines.append(f"{indent}{'└─ ' if i > 0 else ''}{h['name']}")
        if h.get("doc"):
            lines.append(f"{indent}   {h['doc'][:200]}")
    return "\n".join(lines)


def format_primitive_context(primitive: str, messages: list[dict]) -> str:
    """Format primitive search results."""
    lines = [f"## Messages using UCI Primitive: {primitive}"]
    lines.append(f"Total: {len(messages)} messages\n")
    for msg in messages:
        doc = f" — {msg['documentation'][:150]}" if msg.get("documentation") else ""
        lines.append(f"- **{msg['name']}** (type: {msg.get('type_ref', 'N/A')}){doc}")
    return "\n".join(lines)


def format_vector_context(results: list[dict]) -> str:
    """Format vector search results."""
    lines = ["## Relevant schema elements (by semantic similarity):"]
    for r in results:
        doc = f"\n  {r['documentation'][:200]}" if r.get("documentation") else ""
        lines.append(f"- **{r['name']}** ({r['kind']}, score: {r.get('score', 0):.3f}){doc}")
    return "\n".join(lines)


# ── Interactive CLI ──

def main():
    print("UCI Schema Query Engine")
    print("=" * 50)
    print("Connecting to Neo4j...")

    driver = get_driver()
    embedding_fn = get_embedding_fn()
    llm_fn = get_llm_fn()

    print("Ready! Type your query (or 'quit' to exit).\n")

    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query or query.lower() in ("quit", "exit", "q"):
            break

        print("\nClassifying query...")
        classification = classify_query(llm_fn, query)
        print(f"  Category: {classification.get('category')}")
        print(f"  Key terms: {classification.get('key_terms')}")

        print("\nRetrieving context...")
        context = retrieve(driver, embedding_fn, llm_fn, query)

        print("\nGenerating answer...")
        answer = llm_fn(ANSWER_PROMPT, f"Context:\n{context}\n\nQuestion: {query}")

        print(f"\n{'─' * 50}")
        print(answer)
        print(f"{'─' * 50}\n")

    driver.close()
    print("Goodbye!")


if __name__ == "__main__":
    main()
