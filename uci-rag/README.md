# UCI Schema RAG — Hybrid Graph + Vector Search

Query the UCI (Universal Command and Control Interface) XML Schema using natural language, powered by Neo4j graph traversal and vector embeddings.

## Architecture

```
User Query → [Query Router] → Vector Search (semantic similarity)
                             → Graph Traversal (structural/hierarchy)
                             → Full-text Search (name/doc matching)
                             → [Merge & Re-rank] → LLM Answer
```

**Graph layer (Neo4j):** Captures XSD structure — elements, types, inheritance chains, child fields, enumerations, and UCI primitives.

**Vector layer (embeddings):** Enables semantic search — "how does UCI handle sensors?" maps to relevant elements even without knowing their exact names.

## Setup

### 1. Prerequisites

- Python 3.10+
- Neo4j 5.x (local or Docker)
- Ollama (for local LLM) or OpenAI API key

```bash
# Start Neo4j via Docker
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password_here \
  neo4j:5

# Install Ollama (macOS)
brew install ollama
ollama pull llama3.2
ollama pull nomic-embed-text  # optional: for Ollama embeddings
```

### 2. Install dependencies

```bash
cd uci-rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env with your Neo4j password and preferred LLM/embedding settings
```

### 4. Parse and load

```bash
# Step 1: Parse XSD files into JSON
python parse_xsd.py ../03_OAC-STD-002_RevE_UCI_Schema_v2_5

# Step 2: Load into Neo4j with embeddings
python load_neo4j.py parsed_schema.json

# Or skip embeddings for faster loading (add them later)
python load_neo4j.py parsed_schema.json --skip-embeddings
```

### 5. Query

```bash
# Interactive CLI
python query_engine.py

# Example queries:
#   "What fields does ActionPlanMT have?"
#   "How does UCI handle target tracking?"
#   "What messages use the Command-2 primitive?"
#   "Show the type hierarchy for EntityType"
```

## MCP Server

Use as an MCP tool in Claude Desktop or other MCP clients:

```json
{
  "mcpServers": {
    "uci-schema": {
      "command": "python",
      "args": ["/path/to/uci-rag/mcp_server.py"],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "your_password_here"
      }
    }
  }
}
```

### MCP Tools

| Tool | Description |
|---|---|
| `uci_query` | Natural language query with hybrid retrieval |
| `uci_graph_expand` | Expand a specific element/type by exact name |
| `uci_search` | Full-text search across names and docs |
| `uci_primitive_messages` | List messages by UCI primitive type |
| `uci_cypher` | Raw Cypher queries (read-only) |

## Local LLM Configuration

Default config uses Ollama with `llama3.2`. To change:

```bash
# In .env:
LLM_PROVIDER=ollama
LLM_MODEL=mistral          # or any Ollama model

# For local embeddings (default, no API needed):
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2

# For Ollama embeddings:
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
```

## Graph Schema

```
(:Element)        -[:OF_TYPE]->      (:ComplexType)
(:ComplexType)    -[:EXTENDS]->      (:ComplexType)      # inheritance
(:ComplexType)    -[:HAS_CHILD]->    (:ChildElement)     # fields
(:ChildElement)   -[:OF_TYPE]->      (:ComplexType|:SimpleType)
(:SimpleType)     -[:RESTRICTS]->    (:SimpleType)       # restriction
(:SimpleType)     -[:HAS_ENUM_VALUE]-> (:EnumValue)
```

All nodes also have a `:SchemaNode` label for unified vector search.
