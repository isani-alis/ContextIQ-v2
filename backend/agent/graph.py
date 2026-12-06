from __future__ import annotations

from typing import AsyncIterator, List, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from backend.ingestion.parser import Chunk
from backend.retrieval.reranker import is_confident, rerank
from backend.retrieval.vector_store import VectorStore

# Approximate chars per token for budget estimation (conservative)
_CHARS_PER_TOKEN = 4
# Target context tokens — leaves room for history + answer in an 8K window
_CONTEXT_TOKEN_BUDGET = 2800


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------


class AgentState(TypedDict):
    query: str
    condensed_query: str       # rewritten query factoring in history
    expanded_queries: List[str]  # multi-query variants for better recall
    history: List[dict]        # [{role, content}]
    candidates: List[tuple]    # [(Chunk, float)]
    reranked: List[tuple]      # [(Chunk, float)]
    confident: bool
    answer: str
    citations: List[dict]      # [{source, page, chunk_type, score, text, rank}]
    context: str               # packed context string for the LLM


# ------------------------------------------------------------------
# Node: condense query using conversation history
# ------------------------------------------------------------------


def condense_node(state: AgentState, llm: ChatOllama) -> AgentState:
    history = state["history"]
    if not history:
        return {**state, "condensed_query": state["query"]}

    turns = []
    for msg in history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        turns.append(f"{role}: {msg['content'][:200]}")

    messages = [
        SystemMessage(content=(
            "Given the conversation history and a follow-up question, "
            "rewrite the follow-up to be fully self-contained without any pronouns "
            "or references that need prior context. "
            "Output ONLY the rewritten question."
        )),
        HumanMessage(content=(
            f"History:\n{chr(10).join(turns)}\n\n"
            f"Follow-up: {state['query']}\n\nRewritten:"
        )),
    ]
    condensed = llm.invoke(messages).content.strip().strip('"')
    return {**state, "condensed_query": condensed}


# ------------------------------------------------------------------
# Node: expand query into multiple variants (improves recall)
# ------------------------------------------------------------------


def expand_query_node(state: AgentState, llm: ChatOllama) -> AgentState:
    q = state["condensed_query"]
    words = q.split()
    # Only expand for sufficiently detailed queries; short ones stay as-is
    if len(words) < 5:
        return {**state, "expanded_queries": [q]}

    messages = [
        SystemMessage(content=(
            "Generate 2 alternative phrasings of the following question "
            "that would help retrieve relevant document passages. "
            "Each phrasing should be on its own line. "
            "Output ONLY the 2 phrasings, nothing else."
        )),
        HumanMessage(content=q),
    ]
    raw = llm.invoke(messages).content.strip()
    variants = [line.strip().lstrip("-• ") for line in raw.splitlines() if line.strip()][:2]
    expanded = [q] + variants
    return {**state, "expanded_queries": expanded}


# ------------------------------------------------------------------
# Node: multi-query retrieval (deduplicated)
# ------------------------------------------------------------------


def retrieve_node(state: AgentState, store: VectorStore) -> AgentState:
    seen: dict[int, tuple] = {}
    for q in state["expanded_queries"]:
        for chunk, score in store.hybrid_search(q, top_k=12):
            cid = chunk.chunk_id
            if cid not in seen or score > seen[cid][1]:
                seen[cid] = (chunk, score)
    # Return top-20 candidates by fused score
    candidates = sorted(seen.values(), key=lambda x: x[1], reverse=True)[:20]
    return {**state, "candidates": candidates}


# ------------------------------------------------------------------
# Node: rerank
# ------------------------------------------------------------------


def rerank_node(state: AgentState) -> AgentState:
    reranked = rerank(state["condensed_query"], state["candidates"], top_k=6)
    confident = is_confident(reranked)
    return {**state, "reranked": reranked, "confident": confident}


# ------------------------------------------------------------------
# Node: build context (token-budget-aware packing)
# ------------------------------------------------------------------


def prepare_context_node(state: AgentState) -> AgentState:
    if not state["confident"]:
        return {**state, "context": "", "citations": []}

    context_parts: List[str] = []
    citations: List[dict] = []
    budget = _CONTEXT_TOKEN_BUDGET * _CHARS_PER_TOKEN

    for rank, (chunk, score) in enumerate(state["reranked"]):
        page_label = f"page {chunk.page + 1}" if chunk.page >= 0 else "table"
        snippet = f"[{rank + 1}] ({chunk.source}, {page_label})\n{chunk.text}"

        if len("\n\n".join(context_parts + [snippet])) > budget:
            break  # stop packing once token budget is exhausted

        context_parts.append(snippet)
        citations.append({
            "source": chunk.source,
            "page": chunk.page + 1 if chunk.page >= 0 else None,
            "chunk_type": chunk.chunk_type,
            "score": round(score, 4),
            "text": chunk.text,
            "rank": rank + 1,
        })

    return {**state, "context": "\n\n".join(context_parts), "citations": citations}


# ------------------------------------------------------------------
# Node: synthesise (blocking — used by /query)
# ------------------------------------------------------------------


def synthesise_node(state: AgentState, llm: ChatOllama) -> AgentState:
    if not state["confident"]:
        return {
            **state,
            "answer": "I don't have enough context in the uploaded documents to answer this question confidently.",
        }
    response = llm.invoke(_build_messages(state))
    return {**state, "answer": response.content}


# ------------------------------------------------------------------
# Streaming synthesise — called directly from API, not a graph node
# ------------------------------------------------------------------


async def stream_answer(state: AgentState, llm: ChatOllama) -> AsyncIterator[str]:
    if not state["confident"]:
        yield "I don't have enough context in the uploaded documents to answer this question confidently."
        return
    async for chunk in llm.astream(_build_messages(state)):
        if chunk.content:
            yield chunk.content


# ------------------------------------------------------------------
# Shared: build LangChain message list
# ------------------------------------------------------------------


def _build_messages(state: AgentState) -> list:
    messages = [
        SystemMessage(content=(
            "You are ContextIQ, an enterprise document assistant. "
            "Answer the user's question using ONLY the provided context snippets. "
            "Cite sources by their bracketed number [1], [2], etc. "
            "If the context does not contain the answer, say so explicitly. "
            "Be concise, accurate, and do not speculate beyond what the documents say."
        ))
    ]
    for msg in state["history"][-6:]:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))

    messages.append(HumanMessage(content=(
        f"Context:\n{state['context']}\n\nQuestion: {state['query']}"
    )))
    return messages


# ------------------------------------------------------------------
# Graph builders
# ------------------------------------------------------------------


def _base_nodes(graph: StateGraph, store: VectorStore, llm: ChatOllama) -> None:
    graph.add_node("condense",         lambda s: condense_node(s, llm))
    graph.add_node("expand_query",     lambda s: expand_query_node(s, llm))
    graph.add_node("retrieve",         lambda s: retrieve_node(s, store))
    graph.add_node("rerank",           rerank_node)
    graph.add_node("prepare_context",  prepare_context_node)

    graph.set_entry_point("condense")
    graph.add_edge("condense",        "expand_query")
    graph.add_edge("expand_query",    "retrieve")
    graph.add_edge("retrieve",        "rerank")
    graph.add_edge("rerank",          "prepare_context")


def build_graph(store: VectorStore, llm: ChatOllama) -> StateGraph:
    graph = StateGraph(AgentState)
    _base_nodes(graph, store, llm)
    graph.add_node("synthesise", lambda s: synthesise_node(s, llm))
    graph.add_edge("prepare_context", "synthesise")
    graph.add_edge("synthesise", END)
    return graph.compile()


def build_retrieval_graph(store: VectorStore, llm: ChatOllama) -> StateGraph:
    """Runs condense → expand → retrieve → rerank → prepare_context, then stops.
    Used by the streaming endpoint to get citations before streaming tokens."""
    graph = StateGraph(AgentState)
    _base_nodes(graph, store, llm)
    graph.add_edge("prepare_context", END)
    return graph.compile()
