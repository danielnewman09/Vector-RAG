"""
UCI XSD Parser — extracts graph structure from UCI XML Schema files.

Parses elements, complex types, simple types, annotations, and relationships
(inheritance, composition, type references) into a structured format for
Neo4j ingestion.
"""

import json
import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict
from lxml import etree

XS = "http://www.w3.org/2001/XMLSchema"
UCI = "https://www.vdl.afrl.af.mil/programs/oam"

NS = {"xs": XS, "uci": UCI}


@dataclass
class SchemaNode:
    name: str
    kind: str  # "element", "complexType", "simpleType", "enumValue"
    documentation: str = ""
    version: str = ""
    source_file: str = ""
    primitive: str = ""  # UCI primitive (e.g. "Data-1", "Command-2")
    type_ref: str = ""  # for elements: the type they reference
    base_type: str = ""  # for types: what they extend/restrict
    min_occurs: str = ""
    max_occurs: str = ""
    attributes: dict = field(default_factory=dict)


@dataclass
class SchemaEdge:
    source: str
    target: str
    edge_type: str  # HAS_ELEMENT, OF_TYPE, EXTENDS, RESTRICTS, HAS_ENUM_VALUE
    source_kind: str = ""
    target_kind: str = ""


def strip_ns(name: str) -> str:
    """Remove namespace prefix (uci:, xs:) from a name."""
    if not name:
        return ""
    if ":" in name:
        return name.split(":", 1)[1]
    return name


def get_documentation(elem) -> str:
    """Extract xs:annotation/xs:documentation text."""
    docs = elem.findall("xs:annotation/xs:documentation", NS)
    parts = [d.text.strip() for d in docs if d.text and d.text.strip()]
    return "\n".join(parts)


def get_primitive(elem) -> str:
    """Extract UCI_PRIMITIVE from documentation."""
    docs = elem.findall("xs:annotation/xs:documentation", NS)
    for d in docs:
        if d.text and "UCI_PRIMITIVE:" in d.text:
            return d.text.split("UCI_PRIMITIVE:")[1].strip().rstrip(".")
    return ""


def get_version(elem) -> str:
    """Extract uci:version attribute."""
    return elem.get(f"{{{UCI}}}version", "")


def parse_complex_type(ct_elem, source_file: str):
    """Parse a complexType and yield nodes and edges."""
    name = ct_elem.get("name", "")
    if not name:
        return

    node = SchemaNode(
        name=name,
        kind="complexType",
        documentation=get_documentation(ct_elem),
        version=get_version(ct_elem),
        source_file=source_file,
    )

    nodes = [node]
    edges = []

    # Check for extension (inheritance)
    for ext in ct_elem.iter(f"{{{XS}}}extension"):
        base = strip_ns(ext.get("base", ""))
        if base:
            node.base_type = base
            edges.append(SchemaEdge(
                source=name,
                target=base,
                edge_type="EXTENDS",
                source_kind="complexType",
                target_kind="complexType",
            ))

    # Check for restriction
    for rest in ct_elem.iter(f"{{{XS}}}restriction"):
        base = strip_ns(rest.get("base", ""))
        if base and not rest.getparent().tag.endswith("simpleType"):
            node.base_type = base
            edges.append(SchemaEdge(
                source=name,
                target=base,
                edge_type="RESTRICTS",
                source_kind="complexType",
                target_kind="complexType",
            ))

    # Child elements (direct and within sequences/choices/alls)
    for child_elem in ct_elem.iter(f"{{{XS}}}element"):
        child_name = child_elem.get("name")
        if not child_name:
            child_ref = strip_ns(child_elem.get("ref", ""))
            if child_ref:
                edges.append(SchemaEdge(
                    source=name,
                    target=child_ref,
                    edge_type="HAS_ELEMENT",
                    source_kind="complexType",
                    target_kind="element",
                ))
            continue

        child_type = strip_ns(child_elem.get("type", ""))
        child_doc = get_documentation(child_elem)

        child_node = SchemaNode(
            name=f"{name}.{child_name}",
            kind="childElement",
            documentation=child_doc,
            version=get_version(child_elem),
            source_file=source_file,
            type_ref=child_type,
            min_occurs=child_elem.get("minOccurs", ""),
            max_occurs=child_elem.get("maxOccurs", ""),
        )
        nodes.append(child_node)

        edges.append(SchemaEdge(
            source=name,
            target=f"{name}.{child_name}",
            edge_type="HAS_CHILD",
            source_kind="complexType",
            target_kind="childElement",
        ))

        if child_type:
            edges.append(SchemaEdge(
                source=f"{name}.{child_name}",
                target=child_type,
                edge_type="OF_TYPE",
                source_kind="childElement",
                target_kind="type",
            ))

    return nodes, edges


def parse_simple_type(st_elem, source_file: str):
    """Parse a simpleType and yield nodes and edges."""
    name = st_elem.get("name", "")
    if not name:
        return

    node = SchemaNode(
        name=name,
        kind="simpleType",
        documentation=get_documentation(st_elem),
        version=get_version(st_elem),
        source_file=source_file,
    )

    nodes = [node]
    edges = []

    # Check for restriction base
    for rest in st_elem.iter(f"{{{XS}}}restriction"):
        base = strip_ns(rest.get("base", ""))
        if base:
            node.base_type = base
            edges.append(SchemaEdge(
                source=name,
                target=base,
                edge_type="RESTRICTS",
                source_kind="simpleType",
                target_kind="type",
            ))

        # Enum values
        for enum in rest.findall(f"{{{XS}}}enumeration"):
            val = enum.get("value", "")
            if val:
                enum_doc = get_documentation(enum)
                enum_node = SchemaNode(
                    name=f"{name}.{val}",
                    kind="enumValue",
                    documentation=enum_doc,
                    source_file=source_file,
                )
                nodes.append(enum_node)
                edges.append(SchemaEdge(
                    source=name,
                    target=f"{name}.{val}",
                    edge_type="HAS_ENUM_VALUE",
                    source_kind="simpleType",
                    target_kind="enumValue",
                ))

    return nodes, edges


def parse_top_level_element(el_elem, source_file: str):
    """Parse a top-level element (message definition)."""
    name = el_elem.get("name", "")
    if not name:
        return

    type_ref = strip_ns(el_elem.get("type", ""))

    node = SchemaNode(
        name=name,
        kind="element",
        documentation=get_documentation(el_elem),
        version=get_version(el_elem),
        source_file=source_file,
        primitive=get_primitive(el_elem),
        type_ref=type_ref,
    )

    edges = []
    if type_ref:
        edges.append(SchemaEdge(
            source=name,
            target=type_ref,
            edge_type="OF_TYPE",
            source_kind="element",
            target_kind="complexType",
        ))

    return [node], edges


def parse_schema_file(filepath: Path):
    """Parse a single XSD file and return all nodes and edges."""
    tree = etree.parse(str(filepath))
    root = tree.getroot()
    source_file = filepath.name

    all_nodes = []
    all_edges = []

    # Top-level elements (messages)
    for elem in root.findall("xs:element", NS):
        result = parse_top_level_element(elem, source_file)
        if result:
            nodes, edges = result
            all_nodes.extend(nodes)
            all_edges.extend(edges)

    # Complex types
    for ct in root.findall("xs:complexType", NS):
        result = parse_complex_type(ct, source_file)
        if result:
            nodes, edges = result
            all_nodes.extend(nodes)
            all_edges.extend(edges)

    # Simple types
    for st in root.findall("xs:simpleType", NS):
        result = parse_simple_type(st, source_file)
        if result:
            nodes, edges = result
            all_nodes.extend(nodes)
            all_edges.extend(edges)

    return all_nodes, all_edges


def parse_all(schema_dir: str):
    """Parse all XSD files in the given directory."""
    schema_path = Path(schema_dir)
    xsd_files = sorted(schema_path.glob("*.xsd"))

    all_nodes = []
    all_edges = []

    for xsd_file in xsd_files:
        print(f"Parsing {xsd_file.name}...")
        nodes, edges = parse_schema_file(xsd_file)
        all_nodes.extend(nodes)
        all_edges.extend(edges)
        print(f"  -> {len(nodes)} nodes, {len(edges)} edges")

    print(f"\nTotal: {len(all_nodes)} nodes, {len(all_edges)} edges")
    return all_nodes, all_edges


def main():
    schema_dir = sys.argv[1] if len(sys.argv) > 1 else "../03_OAC-STD-002_RevE_UCI_Schema_v2_5"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "parsed_schema.json"

    nodes, edges = parse_all(schema_dir)

    data = {
        "nodes": [asdict(n) for n in nodes],
        "edges": [asdict(e) for e in edges],
    }

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Written to {output_file}")


if __name__ == "__main__":
    main()
