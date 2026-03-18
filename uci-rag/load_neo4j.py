"""
Neo4j Loader — loads parsed UCI schema graph into Neo4j.

Creates nodes with labels matching their kind (Element, ComplexType, etc.)
and relationships matching edge types (EXTENDS, HAS_CHILD, OF_TYPE, etc.).
Also generates and stores vector embeddings for semantic search.
"""

import json
import sys
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


def get_driver():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    return GraphDatabase.driver(uri, auth=(user, password))


def create_constraints(driver):
    """Create uniqueness constraints and indexes."""
    with driver.session() as session:
        # Unique constraint on name per kind
        for label in ["Element", "ComplexType", "SimpleType", "ChildElement", "EnumValue"]:
            session.run(f"""
                CREATE CONSTRAINT IF NOT EXISTS
                FOR (n:{label}) REQUIRE n.name IS UNIQUE
            """)

        # Full-text index for text search
        session.run("""
            CREATE FULLTEXT INDEX schemaSearch IF NOT EXISTS
            FOR (n:Element|ComplexType|SimpleType|ChildElement)
            ON EACH [n.name, n.documentation]
        """)

        # Vector index for embedding search
        session.run("""
            CREATE VECTOR INDEX schemaEmbeddings IF NOT EXISTS
            FOR (n:SchemaNode)
            ON (n.embedding)
            OPTIONS {indexConfig: {
                `vector.dimensions`: 384,
                `vector.similarity_function`: 'cosine'
            }}
        """)
    print("Constraints and indexes created.")


KIND_TO_LABEL = {
    "element": "Element",
    "complexType": "ComplexType",
    "simpleType": "SimpleType",
    "childElement": "ChildElement",
    "enumValue": "EnumValue",
}


def load_nodes(driver, nodes: list):
    """Batch-load nodes into Neo4j."""
    with driver.session() as session:
        # Group by kind for efficient batch inserts
        by_kind = {}
        for node in nodes:
            kind = node["kind"]
            by_kind.setdefault(kind, []).append(node)

        for kind, kind_nodes in by_kind.items():
            label = KIND_TO_LABEL.get(kind, "SchemaNode")
            print(f"  Loading {len(kind_nodes)} {label} nodes...")

            # Batch in chunks of 1000
            for i in range(0, len(kind_nodes), 1000):
                batch = kind_nodes[i:i + 1000]
                session.run(f"""
                    UNWIND $nodes AS n
                    MERGE (node:{label}:SchemaNode {{name: n.name}})
                    SET node.documentation = n.documentation,
                        node.version = n.version,
                        node.source_file = n.source_file,
                        node.primitive = n.primitive,
                        node.type_ref = n.type_ref,
                        node.base_type = n.base_type,
                        node.min_occurs = n.min_occurs,
                        node.max_occurs = n.max_occurs,
                        node.kind = n.kind
                """, nodes=batch)


def load_edges(driver, edges: list):
    """Batch-load edges into Neo4j."""
    with driver.session() as session:
        # Group by edge type
        by_type = {}
        for edge in edges:
            by_type.setdefault(edge["edge_type"], []).append(edge)

        for edge_type, type_edges in by_type.items():
            print(f"  Loading {len(type_edges)} {edge_type} edges...")

            for i in range(0, len(type_edges), 1000):
                batch = type_edges[i:i + 1000]
                # Use dynamic relationship type via APOC-free approach
                session.run(f"""
                    UNWIND $edges AS e
                    MATCH (s:SchemaNode {{name: e.source}})
                    MATCH (t:SchemaNode {{name: e.target}})
                    MERGE (s)-[r:{edge_type}]->(t)
                """, edges=batch)


def generate_embeddings(driver, embedding_fn):
    """Generate and store embeddings for all SchemaNodes."""
    with driver.session() as session:
        # Get all nodes that need embeddings
        result = session.run("""
            MATCH (n:SchemaNode)
            WHERE n.embedding IS NULL
            RETURN n.name AS name, n.documentation AS doc, n.kind AS kind,
                   n.primitive AS primitive, n.type_ref AS type_ref,
                   n.base_type AS base_type
        """)

        records = list(result)
        print(f"  Generating embeddings for {len(records)} nodes...")

        # Build text representations for embedding
        texts = []
        names = []
        for record in records:
            parts = [f"{record['kind']}: {record['name']}"]
            if record.get("doc"):
                parts.append(record["doc"][:500])  # Truncate long docs
            if record.get("primitive"):
                parts.append(f"UCI Primitive: {record['primitive']}")
            if record.get("type_ref"):
                parts.append(f"Type: {record['type_ref']}")
            if record.get("base_type"):
                parts.append(f"Extends: {record['base_type']}")
            texts.append(" | ".join(parts))
            names.append(record["name"])

        # Batch embed
        batch_size = 256
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_names = names[i:i + batch_size]
            embeddings = embedding_fn(batch_texts)

            for name, emb in zip(batch_names, embeddings):
                session.run("""
                    MATCH (n:SchemaNode {name: $name})
                    SET n.embedding = $embedding
                """, name=name, embedding=emb)

            print(f"    Embedded {min(i + batch_size, len(texts))}/{len(texts)}")


def get_embedding_fn():
    """Return an embedding function based on config."""
    provider = os.getenv("EMBEDDING_PROVIDER", "local")
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    if provider == "local":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        def embed(texts):
            return model.encode(texts).tolist()
        return embed

    elif provider == "ollama":
        import ollama as ollama_client
        def embed(texts):
            results = []
            for text in texts:
                resp = ollama_client.embeddings(model=model_name, prompt=text)
                results.append(resp["embedding"])
            return results
        return embed

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        def embed(texts):
            resp = client.embeddings.create(input=texts, model=model_name)
            return [d.embedding for d in resp.data]
        return embed

    raise ValueError(f"Unknown embedding provider: {provider}")


def clear_database(driver):
    """Clear all nodes and relationships."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("Database cleared.")


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "parsed_schema.json"
    skip_embeddings = "--skip-embeddings" in sys.argv

    print(f"Loading {input_file}...")
    with open(input_file) as f:
        data = json.load(f)

    nodes = data["nodes"]
    edges = data["edges"]
    print(f"  {len(nodes)} nodes, {len(edges)} edges")

    driver = get_driver()

    try:
        print("\nClearing database...")
        clear_database(driver)

        print("Creating constraints and indexes...")
        create_constraints(driver)

        print("Loading nodes...")
        load_nodes(driver, nodes)

        print("Loading edges...")
        load_edges(driver, edges)

        if not skip_embeddings:
            print("Generating embeddings...")
            embedding_fn = get_embedding_fn()
            generate_embeddings(driver, embedding_fn)

        print("\nDone! Graph loaded into Neo4j.")

        # Print summary
        with driver.session() as session:
            for label in ["Element", "ComplexType", "SimpleType", "ChildElement", "EnumValue"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                count = result.single()["c"]
                print(f"  {label}: {count}")

            result = session.run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS c ORDER BY c DESC")
            print("  Relationships:")
            for record in result:
                print(f"    {record['t']}: {record['c']}")

    finally:
        driver.close()


if __name__ == "__main__":
    main()
