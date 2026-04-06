import os
import re
import json
import time
from typing import List, Dict, Optional, Tuple

import requests
import fitz  # PyMuPDF
import streamlit as st
from pyvis.network import Network
import streamlit.components.v1 as components
from pydantic import BaseModel

# ===========================
# Config
# ===========================
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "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"

AVAILABLE_MODELS = [
    "tngtech/deepseek-r1t2-chimera:free",
    "deepseek/deepseek-r1-0528:free"
]

PERSIST_FILE = "kg_store.json"            # persistent JSON store for nodes & edges
EXPORT_HTML = "knowledge_graph.html"      # the combined HTML visualization file

# Color palette for batches (cycles)
COLOR_PALETTE = [
    "red", "skyblue", "green", "gold", "purple", "cyan", "magenta", "lightgreen", "orange", "brown"
]

# ===========================
# Schema
# ===========================
class Edge(BaseModel):
    source: str
    target: str
    relationship: str

class Node(BaseModel):
    id: str
    type: str
    properties: Optional[Dict] = None
    # color & batch_id are stored in persistent JSON but not required by API input
    color: Optional[str] = None
    batch_id: Optional[str] = None

class KnowledgeGraph(BaseModel):
    nodes: List[Node]
    edges: List[Edge]

# ===========================
# Helpers: LLM Query with Failover
# ===========================
def query_openrouter(prompt: str, retries: int = 3, backoff: int = 5) -> Tuple[str, str]:
    """
    Query OpenRouter with model failover.
    Returns: (response_text, model_used) or ("", "none") on failure.
    """
    for model in AVAILABLE_MODELS:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2
        }

        for attempt in range(retries):
            try:
                r = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=60)
                if r.status_code == 429:
                    wait = backoff * (2 ** attempt)
                    st.warning(f"⚠️ {model} rate-limited. Retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                data = r.json()
                reply = data["choices"][0]["message"]["content"].strip()
                return reply, model
            except Exception as e:
                if attempt == retries - 1:
                    st.warning(f"❌ {model} failed: {e}. Trying next model...")
                    break
    st.error("❌ All models failed.")
    return "", "none"

# ===========================
# PDF reading + chunking + JSON extraction
# ===========================
def extract_pdf_text_from_uploads(uploaded_files: List) -> str:
    """Reads multiple uploaded PDF files and concatenates text."""
    text = ""
    for up in uploaded_files:
        tmpname = f"temp_upload_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9_.-]', '_', up.name)}"
        with open(tmpname, "wb") as f:
            f.write(up.read())
        try:
            doc = fitz.open(tmpname)
            for page in doc:
                text += page.get_text("text") + "\n\n"
            doc.close()
        except Exception as e:
            st.warning(f"Could not read {up.name}: {e}")
        finally:
            try:
                os.remove(tmpname)
            except:
                pass
    return text

def chunk_text(text: str, max_chars: int = 2000) -> List[str]:
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)] if text else []

def extract_json_from_text(text: str) -> Optional[dict]:
    # Find JSON-like substrings and try to parse them robustly
    try:
        matches = re.findall(r"\{[\s\S]*\}", text)
        if not matches:
            return None
        matches = sorted(matches, key=len, reverse=True)
        for m in matches:
            try:
                return json.loads(m)
            except:
                # try to clean trailing commas
                cleaned = re.sub(r",(\s*[}\]])", r"\1", m)
                try:
                    return json.loads(cleaned)
                except:
                    continue
    except Exception as e:
        st.warning(f"JSON extraction error: {e}")
    return None

# ===========================
# Knowledge Graph generation from text
# ===========================
def generate_knowledge_graph_from_text(text: str) -> KnowledgeGraph:
    chunks = chunk_text(text)
    collected_nodes = []
    collected_edges = []

    for idx, chunk in enumerate(chunks):
        prompt = f"""
You are an expert in knowledge graph extraction.
STRICT OUTPUT: Output ONLY valid JSON with schema:
{{
  "nodes": [{{"id": string, "type": string, "properties": object}}],
  "edges": [{{"source": string, "target": string, "relationship": string}}]
}}

Text Chunk {idx+1}:
{chunk}
"""
        resp_text, model = query_openrouter(prompt)
        if not resp_text:
            st.warning(f"Chunk {idx+1} produced no response, skipping.")
            continue

        data = extract_json_from_text(resp_text)
        if not data:
            st.warning(f"Chunk {idx+1} returned invalid JSON (model {model}). Skipping.")
            continue

        st.info(f"✅ Chunk {idx+1} processed by {model}")
        if "nodes" in data and isinstance(data["nodes"], list):
            collected_nodes.extend(data["nodes"])
        if "edges" in data and isinstance(data["edges"], list):
            collected_edges.extend(data["edges"])

    # validate and convert to pydantic models; invalid entries skipped
    nodes_final = []
    edges_final = []
    for n in collected_nodes:
        try:
            if not n.get("id"):
                continue
            n["id"] = str(n["id"]).strip()
            if n["id"] == "":
                continue
            # ensure type exists
            n["type"] = str(n.get("type", "Unknown"))
            nodes_final.append(Node(**n))
        except Exception as e:
            st.warning(f"Invalid node skipped: {n} ({e})")
    for e in collected_edges:
        try:
            if not e.get("source") or not e.get("target"):
                continue
            e["source"] = str(e["source"]).strip()
            e["target"] = str(e["target"]).strip()
            e["relationship"] = str(e.get("relationship", "")).strip()
            if e["source"] == "" or e["target"] == "":
                continue
            edges_final.append(Edge(**e))
        except Exception as ex:
            st.warning(f"Invalid edge skipped: {e} ({ex})")

    return KnowledgeGraph(nodes=nodes_final, edges=edges_final)

# ===========================
# Persistent storage operations
# ===========================
def load_persistent_store() -> Dict[str, List[dict]]:
    """Load the persistent KG store from disk; if missing, return empty structure."""
    if os.path.exists(PERSIST_FILE):
        try:
            with open(PERSIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                nodes = data.get("nodes", [])
                edges = data.get("edges", [])
                return {"nodes": nodes, "edges": edges}
        except Exception as e:
            st.warning(f"Failed to load persistent store: {e}")
            return {"nodes": [], "edges": []}
    else:
        return {"nodes": [], "edges": []}

def save_persistent_store(store: Dict[str, List[dict]]):
    """Save the persistent KG store to disk."""
    with open(PERSIST_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)

def determine_next_batch_color(store: Dict[str, List[dict]]) -> Tuple[str, str]:
    """
    Determine next batch_id and color based on existing batches in the store.
    Returns (batch_id, color)
    """
    existing_batch_ids = []
    for n in store.get("nodes", []):
        bid = n.get("batch_id")
        if bid:
            existing_batch_ids.append(bid)
    # count unique batches
    unique_batches = list(dict.fromkeys(existing_batch_ids))  # preserves insertion order
    next_index = len(unique_batches) % len(COLOR_PALETTE)
    color = COLOR_PALETTE[next_index]
    batch_id = f"batch_{int(time.time()*1000)}"
    return batch_id, color

def merge_into_store(store: Dict[str, List[dict]], kg: KnowledgeGraph, batch_id: str, color: str) -> Dict[str, List[dict]]:
    """
    Merge a new KG into the persistent store.
    Node uniqueness by 'id'. If a node is new, we attach color & batch_id to it.
    Edges appended with dedupe.
    """
    # Build node index
    node_index = {str(n["id"]): n for n in store.get("nodes", []) if n.get("id")}

    # Add/merge nodes from kg
    for n in kg.nodes:
        nid = str(n.id)
        if nid in node_index:
            # keep existing color/batch; merge properties only if missing
            existing = node_index[nid]
            if (not existing.get("properties")) and n.properties:
                existing["properties"] = n.properties
            # don't overwrite color/batch_id
        else:
            node_index[nid] = {
                "id": nid,
                "type": n.type,
                "properties": n.properties or {},
                "color": color,
                "batch_id": batch_id
            }

    merged_nodes = list(node_index.values())

    # merge edges with deduplication
    existing_edges = set()
    merged_edges = []
    for e in store.get("edges", []):
        key = (str(e.get("source")), str(e.get("target")), str(e.get("relationship")))
        existing_edges.add(key)
        merged_edges.append(e)

    for e in kg.edges:
        key = (str(e.source), str(e.target), str(e.relationship))
        if key not in existing_edges:
            merged_edges.append({"source": e.source, "target": e.target, "relationship": e.relationship})
            existing_edges.add(key)

    return {"nodes": merged_nodes, "edges": merged_edges}

# ===========================
# Render / Export combined graph (ensures nodes exist for edges)
# ===========================
def render_and_export_graph_from_store(store: Dict[str, List[dict]]):
    """
    Build a PyVis Network from the persistent store, ensure every edge endpoints exist,
    save to EXPORT_HTML and present in Streamlit.
    """
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black", notebook=False)
    net.barnes_hut()

    # Ensure node ids set for quick lookup
    node_ids = set()
    for n in store.get("nodes", []):
        nid = str(n.get("id"))
        if not nid:
            continue
        node_ids.add(nid)
        label = f"{nid}\n({n.get('type','')})"
        title = json.dumps(n.get("properties", {}), indent=2, ensure_ascii=False)
        color = n.get("color") or "red"
        net.add_node(nid, label=label, title=title, color=color)

    # When adding edges, add placeholder nodes if missing (placeholders get a neutral color)
    for e in store.get("edges", []):
        src = str(e.get("source")) if e.get("source") is not None else ""
        tgt = str(e.get("target")) if e.get("target") is not None else ""
        rel = str(e.get("relationship", ""))

        if src == "" or tgt == "":
            continue

        if src not in node_ids:
            net.add_node(src, label=f"{src}\n(Unknown)", title="Auto-created placeholder node", color="lightgray")
            node_ids.add(src)
        if tgt not in node_ids:
            net.add_node(tgt, label=f"{tgt}\n(Unknown)", title="Auto-created placeholder node", color="lightgray")
            node_ids.add(tgt)

        try:
            net.add_edge(src, tgt, label=rel, color="darkblue")
        except Exception as ex:
            st.warning(f"Skipping invalid edge ({src} -> {tgt}): {ex}")

    # Save HTML
    net.save_graph(EXPORT_HTML)

    # Download button
    try:
        with open(EXPORT_HTML, "rb") as f:
            st.download_button(
                label="⬇ Download combined Knowledge Graph (HTML)",
                data=f,
                file_name=EXPORT_HTML,
                mime="text/html"
            )
    except Exception as e:
        st.warning(f"Could not offer download: {e}")

    # embed html
    try:
        with open(EXPORT_HTML, "r", encoding="utf-8") as f:
            components.html(f.read(), height=760, scrolling=True)
    except Exception as e:
        st.warning(f"Could not render HTML preview: {e}")

# ===========================
# Query the graph using LLM (only uses the persistent store)
# ===========================
def query_graph_with_store(question: str, store: Dict[str, List[dict]]) -> Tuple[str, str]:
    """Ask the LLM to answer a question using only the JSON of the combined KG store."""
    kg_json = json.dumps(store, ensure_ascii=False)
    prompt = f"""
You are given a Knowledge Graph in JSON format (nodes + edges).
Answer the user question using ONLY the information from the graph. If the answer cannot be derived from the graph, say you cannot determine.

KG JSON:
{kg_json}

Question:
{question}
"""
    return query_openrouter(prompt)

# ===========================
# Streamlit App
# ===========================
def main():
    st.set_page_config(page_title="Persistent Knowledge Graph from PDFs", layout="wide")
    st.title("📚 Knowledge Graph Retrival Augmented Generation")

    # Load persistent store at startup
    store = load_persistent_store()

    # Upload area and top Generate button
    uploaded_files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)

    if st.button("Generate & Append Graph"):
        if not uploaded_files or len(uploaded_files) == 0:
            st.warning("Please upload one or more PDF files first.")
        else:
            with st.spinner("Reading PDFs..."):
                combined_text = extract_pdf_text_from_uploads(uploaded_files)
            if not combined_text.strip():
                st.error("No text could be extracted from the uploaded PDFs.")
            else:
                # Determine new batch id and color
                batch_id, color = determine_next_batch_color(store)
                with st.spinner("Generating Knowledge Graph from uploaded PDFs..."):
                    new_kg = generate_knowledge_graph_from_text(combined_text)
                # merge into persistent store with color & batch info
                store = merge_into_store(store, new_kg, batch_id=batch_id, color=color)
                save_persistent_store(store)
                st.success(f"✅ New graph merged into persistent store and saved. (batch color: {color})")

    st.markdown("---")

    # If there is any graph data, render & export the combined graph
    if store.get("nodes") or store.get("edges"):
        st.header("📊Knowledge Graph")
        render_and_export_graph_from_store(store)
    else:
        st.info("No knowledge graph yet. Upload PDFs and press 'Generate & Append Graph' to create one.")

    st.markdown("---")

    # Ask questions section
    st.header("💬 Ask questions about the combined graph")
    q = st.text_input("Enter a question (the LLM will use only the combined KG):")

    if st.button("Ask"):
        if not q or not q.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Querying LLM using the combined KG..."):
                answer, model = query_graph_with_store(q, store)
            st.markdown("**Answer:**")
            st.write(answer or "No answer from model.")
            st.caption(f"Answered by model: `{model}`")

if __name__ == "__main__":
    main()
