"""
title: UCI Schema RAG
author: Daniel Newman
description: Query the UCI (Universal Command and Control Interface) XML Schema using hybrid Graph + Vector RAG over Neo4j.
requirements: neo4j>=5.0, sentence-transformers>=3.0
version: 1.0.0
license: MIT
"""

from pydantic import BaseModel, Field
from typing import Callable, Any
import json


class Tools:
    class Valves(BaseModel):
        neo4j_uri: str = Field(
            default="bolt://10.0.0.31:7687",
            description="Neo4j connection URI",
        )
        neo4j_user: str = Field(
            default="neo4j",
            description="Neo4j username",
        )
        neo4j_password: str = Field(
            default="password",
            description="Neo4j password",
        )
        embedding_model: str = Field(
            default="all-MiniLM-L6-v2",
            description="Sentence-transformers model for vector search",
        )

    class UserValves(BaseModel):
        result_limit: int = Field(
            default=10,
            description="Maximum number of results to return",
        )

    def __init__(self):
        self.valves = self.Valves()
        self.user_valves = self.UserValves()
        self._driver = None
        self._embed_model = None

    def _get_driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.valves.neo4j_uri,
                auth=(self.valves.neo4j_user, self.valves.neo4j_password),
            )
        return self._driver

    def _get_embed_fn(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(self.valves.embedding_model)
        def embed(text: str) -> list[float]:
            return self._embed_model.encode([text])[0].tolist()
        return embed

    async def uci_query(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """Search the UCI XML Schema using semantic vector search, then expand results with graph context (fields, inheritance, types). Use this for natural language questions about UCI messages, types, and capabilities.

        :param query: Natural language question about the UCI schema (e.g. "What messages relate to target tracking?" or "How does UCI handle route planning?")
        :return: Relevant UCI schema elements with documentation, fields, and type hierarchy
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": "Running vector search...", "done": False}})

        try:
            driver = self._get_driver()
            embed_fn = self._get_embed_fn()
            query_embedding = embed_fn(query)
            limit = self.user_valves.result_limit

            with driver.session() as session:
                # Vector similarity search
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
                """, k=limit, embedding=query_embedding)
                vector_results = [dict(r) for r in result]

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Expanding top {min(3, len(vector_results))} results via graph...", "done": False}})

            # Graph-expand top results
            expanded = []
            for r in vector_results[:3]:
                details = self._graph_expand(driver, r["name"])
                if details:
                    expanded.append(details)

            output = self._format_results(vector_results, expanded)

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Found {len(vector_results)} results", "done": True}})

            return output

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    async def uci_lookup(
        self,
        name: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """Look up a specific UCI schema element or type by exact name and return its full details including fields, inheritance chain, and inherited fields.

        :param name: Exact name of the UCI element or type (e.g. "ActionPlanMT", "EntityType", "AccessAssessment")
        :return: Full details of the element/type including documentation, fields, type hierarchy, and inherited fields
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"Looking up {name}...", "done": False}})

        try:
            driver = self._get_driver()
            details = self._graph_expand(driver, name)

            if not details:
                # Try fulltext search as fallback
                with driver.session() as session:
                    result = session.run("""
                        CALL db.index.fulltext.queryNodes('schemaSearch', $query)
                        YIELD node, score
                        RETURN node.name AS name, node.kind AS kind,
                               node.documentation AS documentation
                        LIMIT 5
                    """, query=name)
                    suggestions = [dict(r) for r in result]

                if suggestions:
                    msg = f"No exact match for '{name}'. Did you mean:\n"
                    for s in suggestions:
                        msg += f"- {s['name']} ({s['kind']})\n"
                    return msg
                return f"No element or type found matching '{name}'."

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": "Done", "done": True}})

            return self._format_expanded(details)

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    async def uci_search(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """Full-text search across UCI schema element names and documentation text. Use this when you know part of an element name or want to search documentation content.

        :param query: Search terms to find in element names and documentation (e.g. "sensor", "route planning", "ActionPlan")
        :return: Matching UCI schema elements with names, types, and documentation excerpts
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": "Searching...", "done": False}})

        try:
            driver = self._get_driver()
            limit = self.user_valves.result_limit

            with driver.session() as session:
                result = session.run("""
                    CALL db.index.fulltext.queryNodes('schemaSearch', $query)
                    YIELD node, score
                    RETURN node.name AS name, node.kind AS kind,
                           node.documentation AS documentation,
                           node.primitive AS primitive,
                           score
                    LIMIT $limit
                """, query=query, limit=limit)
                results = [dict(r) for r in result]

            if not results:
                return f"No results found for '{query}'."

            lines = [f"Found {len(results)} results for '{query}':\n"]
            for r in results:
                doc = r.get("documentation", "")
                doc_preview = (doc[:200] + "...") if len(doc) > 200 else doc
                prim = f" | Primitive: {r['primitive']}" if r.get("primitive") else ""
                lines.append(f"**{r['name']}** ({r['kind']}, score: {r.get('score', 0):.2f}){prim}")
                if doc_preview:
                    lines.append(f"  {doc_preview}\n")

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Found {len(results)} results", "done": True}})

            return "\n".join(lines)

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    async def uci_primitive(
        self,
        primitive: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """List all UCI messages that use a specific primitive type. UCI primitives include Data-1, Command-2, Status-1, ActionRequest-2, DataRequest-2, Capability-3, Capability-7, Capability-9, SupportCapability-3, SupportCapability-4.

        :param primitive: UCI primitive name (e.g. "Data-1", "Command-2", "Status-1")
        :return: List of all UCI messages using the specified primitive
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"Finding {primitive} messages...", "done": False}})

        try:
            driver = self._get_driver()

            with driver.session() as session:
                result = session.run("""
                    MATCH (n:Element)
                    WHERE n.primitive CONTAINS $primitive
                    RETURN n.name AS name, n.documentation AS documentation,
                           n.primitive AS primitive, n.type_ref AS type_ref
                    ORDER BY n.name
                """, primitive=primitive)
                messages = [dict(r) for r in result]

            if not messages:
                return f"No messages found using primitive '{primitive}'."

            lines = [f"## UCI Messages using Primitive: {primitive}\n", f"Total: {len(messages)}\n"]
            for msg in messages:
                doc = msg.get("documentation", "")
                doc_preview = (doc[:150] + "...") if len(doc) > 150 else doc
                lines.append(f"- **{msg['name']}** (type: {msg.get('type_ref', 'N/A')})")
                if doc_preview:
                    lines.append(f"  {doc_preview}\n")

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Found {len(messages)} messages", "done": True}})

            return "\n".join(lines)

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    async def uci_cypher(
        self,
        cypher: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """Execute a read-only Cypher query against the UCI schema graph in Neo4j. The graph has nodes labeled Element, ComplexType, SimpleType, ChildElement, EnumValue (all also labeled SchemaNode) with relationships EXTENDS, HAS_CHILD, OF_TYPE, RESTRICTS, HAS_ENUM_VALUE. Node properties include name, documentation, kind, version, primitive, type_ref, base_type.

        :param cypher: Cypher query to execute (read-only, no CREATE/DELETE/SET/MERGE/DROP)
        :return: JSON array of query results
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": "Executing Cypher query...", "done": False}})

        try:
            upper = cypher.strip().upper()
            if any(kw in upper for kw in ["DELETE", "REMOVE", "SET ", "CREATE", "MERGE", "DROP"]):
                return "Error: Only read-only Cypher queries are allowed."

            driver = self._get_driver()

            with driver.session() as session:
                result = session.run(cypher)
                records = [dict(r) for r in result]

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Returned {len(records)} records", "done": True}})

            return json.dumps(records, indent=2, default=str)

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    async def uci_usage(
        self,
        type_name: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """Find all messages and types that use/consume a given type or enum. Traces the graph to find where a type appears as a field, which parent complex types contain it, and which top-level messages use those types. Essential for understanding where an enum or type is referenced across the schema.

        :param type_name: Name of the type or enum to find usages of (e.g. "ObjectStateEnum", "EntityType", "ID_Type")
        :return: List of messages and types that reference the given type, showing the full usage chain
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"Tracing usage of {type_name}...", "done": False}})

        try:
            driver = self._get_driver()

            with driver.session() as session:
                # Find direct consumers: child elements typed to this type,
                # their parent complex types, and the messages using those types
                result = session.run("""
                    MATCH (child:ChildElement)-[:OF_TYPE]->(t:SchemaNode {name: $name})
                    MATCH (parent)-[:HAS_CHILD]->(child)
                    OPTIONAL MATCH (msg:Element)-[:OF_TYPE]->(parent)
                    RETURN msg.name AS message, msg.primitive AS primitive,
                           parent.name AS parent_type,
                           child.name AS field
                    ORDER BY msg.name, parent.name
                """, name=type_name)
                direct = [dict(r) for r in result]

                # Also find types that extend or restrict this type
                result2 = session.run("""
                    MATCH (sub)-[:EXTENDS|RESTRICTS]->(t:SchemaNode {name: $name})
                    RETURN sub.name AS name, sub.kind AS kind,
                           CASE WHEN (sub)-[:EXTENDS]->(t) THEN 'extends' ELSE 'restricts' END AS relationship
                    ORDER BY sub.name
                """, name=type_name)
                subtypes = [dict(r) for r in result2]

            if not direct and not subtypes:
                return f"No usages found for '{type_name}'."

            lines = [f"## Usages of `{type_name}`\n"]

            if direct:
                # Group by message
                by_message = {}
                for d in direct:
                    msg = d["message"] or "(no top-level message)"
                    by_message.setdefault(msg, []).append(d)

                lines.append(f"### Referenced in {len(by_message)} messages/types:\n")
                for msg, usages in sorted(by_message.items()):
                    prim = f" | {usages[0]['primitive']}" if usages[0].get("primitive") else ""
                    lines.append(f"- **{msg}**{prim}")
                    for u in usages:
                        field = u["field"].split(".")[-1] if "." in u["field"] else u["field"]
                        lines.append(f"  - via `{u['parent_type']}.{field}`")

            if subtypes:
                lines.append(f"\n### {len(subtypes)} subtypes:\n")
                for s in subtypes:
                    lines.append(f"- `{s['name']}` ({s['relationship']})")

            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Found {len(direct)} usages, {len(subtypes)} subtypes", "done": True}})

            return "\n".join(lines)

        except Exception as e:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Error: {str(e)}", "done": True}})
            return json.dumps({"error": str(e)})

    # ── Internal helpers ──

    def _graph_expand(self, driver, node_name: str) -> dict | None:
        with driver.session() as session:
            node_result = session.run("""
                MATCH (n:SchemaNode {name: $name})
                RETURN n.name AS name, n.kind AS kind, n.documentation AS documentation,
                       n.primitive AS primitive, n.type_ref AS type_ref,
                       n.base_type AS base_type
            """, name=node_name)
            node = node_result.single()
            if not node:
                return None

            children_result = session.run("""
                MATCH (n:SchemaNode {name: $name})-[:HAS_CHILD]->(c)
                OPTIONAL MATCH (c)-[:OF_TYPE]->(t)
                RETURN c.name AS name, c.documentation AS doc,
                       c.min_occurs AS min_occurs, c.max_occurs AS max_occurs,
                       t.name AS type_name
                ORDER BY c.name
            """, name=node_name)
            children = [dict(r) for r in children_result]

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

            # Enum values (for simpleTypes with enumerations)
            enum_result = session.run("""
                MATCH (n:SchemaNode {name: $name})-[:HAS_ENUM_VALUE]->(e)
                RETURN e.name AS name, e.documentation AS doc
                ORDER BY e.name
            """, name=node_name)
            enum_values = [dict(r) for r in enum_result]

            # Also check if this type restricts another type that has enums
            if not enum_values:
                inherited_enum_result = session.run("""
                    MATCH (n:SchemaNode {name: $name})-[:RESTRICTS*1..5]->(base)
                    MATCH (base)-[:HAS_ENUM_VALUE]->(e)
                    RETURN base.name AS from_type, e.name AS name, e.documentation AS doc
                    ORDER BY e.name
                """, name=node_name)
                enum_values = [dict(r) for r in inherited_enum_result]

            return {
                "node": dict(node),
                "children": children,
                "inherited_children": inherited,
                "type_hierarchy": hierarchy,
                "enum_values": enum_values,
            }

    def _format_results(self, vector_results: list, expanded: list) -> str:
        lines = ["## UCI Schema Search Results\n"]
        lines.append("### Top matches (by semantic similarity):\n")
        for r in vector_results:
            doc = r.get("documentation", "")
            doc_preview = (doc[:200] + "...") if len(doc) > 200 else doc
            prim = f" | Primitive: {r['primitive']}" if r.get("primitive") else ""
            lines.append(f"- **{r['name']}** ({r['kind']}, score: {r.get('score', 0):.3f}){prim}")
            if doc_preview:
                lines.append(f"  {doc_preview}\n")

        if expanded:
            lines.append("\n### Expanded details:\n")
            for details in expanded:
                lines.append(self._format_expanded(details))
                lines.append("")

        return "\n".join(lines)

    def _format_expanded(self, details: dict) -> str:
        node = details["node"]
        lines = [f"### {node['kind']}: {node['name']}"]
        if node.get("documentation"):
            lines.append(f"\n{node['documentation'][:500]}\n")
        if node.get("primitive"):
            lines.append(f"**UCI Primitive:** {node['primitive']}")
        if node.get("base_type"):
            lines.append(f"**Extends:** {node['base_type']}")

        if details["children"]:
            lines.append("\n**Direct fields:**")
            for c in details["children"]:
                name = c["name"].split(".")[-1] if "." in c["name"] else c["name"]
                type_info = f" (type: {c['type_name']})" if c.get("type_name") else ""
                occurs = ""
                if c.get("min_occurs") or c.get("max_occurs"):
                    occurs = f" [{c.get('min_occurs', '1')}..{c.get('max_occurs', '1')}]"
                doc = f" — {c['doc'][:100]}" if c.get("doc") else ""
                lines.append(f"- `{name}`{type_info}{occurs}{doc}")

        if details.get("inherited_children"):
            lines.append("\n**Inherited fields:**")
            for c in details["inherited_children"]:
                name = c["name"].split(".")[-1] if "." in c["name"] else c["name"]
                type_info = f" (type: {c['type_name']})" if c.get("type_name") else ""
                lines.append(f"- `{name}`{type_info} *(from {c['from_type']})*")

        if details.get("enum_values"):
            lines.append(f"\n**Enumeration values ({len(details['enum_values'])}):**")
            for e in details["enum_values"]:
                val = e["name"].split(".")[-1] if "." in e["name"] else e["name"]
                from_type = f" *(from {e['from_type']})*" if e.get("from_type") else ""
                doc = f" — {e['doc'][:100]}" if e.get("doc") else ""
                lines.append(f"- `{val}`{from_type}{doc}")

        if len(details.get("type_hierarchy", [])) > 1:
            lines.append("\n**Type hierarchy:**")
            for i, h in enumerate(details["type_hierarchy"]):
                indent = "  " * i
                lines.append(f"{indent}{'└─ ' if i > 0 else ''}{h['name']}")

        return "\n".join(lines)
