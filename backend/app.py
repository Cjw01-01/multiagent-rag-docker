"""
Multi-Agent RAG Supervisor – FastAPI backend.
Exposes a POST /chat endpoint that runs the full LangGraph multi-agent system
(supervisor → research / math / db / writer agents) over the Israel–Gaza
conflict reference document.
"""

import os, sqlite3, time, re
from typing import TypedDict, Annotated, Literal

import numpy as np
from google import genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------
api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Set GOOGLE_API_KEY as an environment variable.")
os.environ.setdefault("GEMINI_API_KEY", api_key)
os.environ.setdefault("GOOGLE_API_KEY", api_key)
client = genai.Client(api_key=api_key)


def _retry_on_429(fn, *args, max_retries=5, **kwargs):
    """Call fn(*args, **kwargs) with exponential backoff on rate-limit (429) errors."""
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            err = str(e)
            if ("429" in err or "RESOURCE_EXHAUSTED" in err) and attempt < max_retries - 1:
                wait = _parse_retry_delay(err, default=15 * (attempt + 1))
                print(f"[retry] rate-limited, waiting {wait}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
            else:
                raise


def _parse_retry_delay(err_msg, default=15):
    """Extract 'retryDelay: XXs' from error message, or return default."""
    m = re.search(r"retryDelay.*?(\d+)s", err_msg)
    return int(m.group(1)) + 2 if m else default


# ---------------------------------------------------------------------------
# Reference document
# ---------------------------------------------------------------------------
REFERENCE_DOC = """\
# The Israel–Gaza Conflict: From Origins to the Current War

## 1. Origins: Mandate, Partition, and 1948

After the collapse of the Ottoman Empire, the League of Nations granted Britain the Mandate for Palestine in 1922. Jewish immigration increased, especially in the 1930s and after World War II. In 1947, the United Nations proposed a partition plan (Resolution 181) dividing the territory into Jewish and Arab states, with Jerusalem internationalized. The plan was accepted by Jewish leaders and rejected by Arab leaders. When Britain withdrew in May 1948, Israel declared independence. War followed between Israel and neighbouring Arab states. By the armistice agreements of 1949, Israel held more territory than under the partition plan. Jordan controlled the West Bank and East Jerusalem; Egypt controlled the Gaza Strip. Hundreds of thousands of Palestinians fled or were displaced; many settled in Gaza, the West Bank, and neighbouring countries. This period is referred to by Palestinians as the Nakba (catastrophe).

## 2. 1967 War and Occupation

In June 1967, Israel fought the Six-Day War against Egypt, Jordan, and Syria. Israel captured the Gaza Strip and the Sinai Peninsula from Egypt, the West Bank and East Jerusalem from Jordan, and the Golan Heights from Syria. From then on, the Gaza Strip and the West Bank have been under Israeli military control (often termed "occupation" in international law and UN resolutions). Israel later withdrew from Sinai as part of the 1979 peace treaty with Egypt but retained control of Gaza and the West Bank. Palestinian nationalism and resistance groups grew in the occupied territories.

## 3. First Intifada and Oslo

The first intifada (uprising) began in 1987 in the occupied territories and lasted until the early 1990s. It was largely a grassroots movement of civil disobedience, strikes, and confrontations with Israeli forces. In 1993, Israel and the Palestine Liberation Organization (PLO) signed the Oslo Accords. The PLO recognized Israel's right to exist; Israel recognized the PLO as the representative of the Palestinian people. The accords created the Palestinian Authority (PA) to administer parts of the West Bank and Gaza. Final-status issues—borders, Jerusalem, refugees, settlements—were left for later negotiations. Implementation was gradual and incomplete; Israeli settlements in the West Bank continued to expand.

## 4. Second Intifada and Withdrawal from Gaza

A second intifada broke out in 2000 after the collapse of Camp David talks and a controversial visit by Ariel Sharon to the Temple Mount/Haram al-Sharif. Violence included Palestinian suicide bombings and Israeli military operations. In 2005, Israel unilaterally withdrew its military and settlements from the Gaza Strip (the "disengagement"). Israel ended its permanent presence inside Gaza but retained control of Gaza's airspace, sea access, and most land borders. The Palestinian Authority had formal authority in Gaza until 2007.

## 5. Hamas Takeover and Blockade

In 2006, Hamas won a majority in the Palestinian legislative elections. Tensions between Hamas and the Fatah-led PA led to fighting. In 2007, Hamas took full control of Gaza by force, ousting Fatah. In response, Israel and Egypt imposed a blockade on Gaza, restricting the movement of people and goods. Israel stated the blockade was necessary to prevent weapons and materials for weapons from reaching Hamas. Critics described it as collective punishment. The blockade has remained in place, with varying degrees of restriction, and has had a major impact on Gaza's economy and daily life.

## 6. Repeated Rounds of Conflict (2008-2021)

Since 2007, there have been several major military confrontations between Israel and armed groups in Gaza (mainly Hamas and Islamic Jihad). In December 2008-January 2009, Israel launched Operation Cast Lead, a three-week military campaign in Gaza, following rocket fire from Gaza. In November 2012, Israel conducted Operation Pillar of Defense, an eight-day operation. In July-August 2014, Israel launched Operation Protective Edge, a seven-week conflict, after the kidnapping and killing of three Israeli teenagers and heavy rocket fire from Gaza; it included a ground incursion and caused widespread destruction and high casualties in Gaza. In May 2021, an eleven-day conflict (sometimes called "Guardian of the Walls" by Israel) began after tensions in Jerusalem and rocket fire from Gaza; Israeli airstrikes and Gaza rocket fire caused significant casualties and damage on both sides.

## 7. The Current War (October 2023-Present)

On October 7, 2023, Hamas and other armed groups from Gaza launched a large-scale attack on Israel. Militants breached the Gaza-Israel barrier, attacked Israeli communities and military bases, and took more than 200 people hostage into Gaza. Israeli authorities reported around 1,200 people killed in Israel, most of them civilians. Israel declared war on Hamas and began intensive airstrikes on Gaza, followed by a ground invasion. Israeli forces have operated across much of the Strip with the stated aim of dismantling Hamas's military capability and freeing the hostages. The fighting has caused very high casualties in Gaza. Health authorities in Gaza have reported tens of thousands of deaths; international organizations and the UN have repeatedly raised concern about the scale of civilian harm and the humanitarian situation. Much of Gaza's housing and infrastructure has been damaged or destroyed. The war has led to a severe humanitarian crisis in Gaza: shortages of food, water, medicine, and fuel; mass displacement; and limited access for aid. Egypt, Qatar, the United States, and others have been involved in mediation efforts, including ceasefire and hostage-release talks.

## 8. Key Terms and Actors

Green Line: The 1949 armistice line between Israel and the West Bank. Two-state solution: The idea of an independent State of Israel and an independent State of Palestine side by side. UNRWA: The UN Relief and Works Agency for Palestine Refugees in the Near East. Hamas: Islamist political and military movement that has governed Gaza since 2007. Palestinian Authority (PA): Body set up under the Oslo Accords; it exercises limited self-rule in parts of the West Bank. It does not control Gaza. Settlements: Israeli communities in the West Bank and East Jerusalem. Most of the international community considers them illegal under international law. Blockade: The restrictions imposed by Israel and Egypt on the movement of people and goods in and out of Gaza since 2007.
"""

# ---------------------------------------------------------------------------
# Chunking and embeddings
# ---------------------------------------------------------------------------
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"
TOP_K = 3


def chunk_by_sections(text, marker="## "):
    raw = text.strip().split(marker)
    chunks = []
    for i, part in enumerate(raw):
        part = part.strip()
        if not part:
            continue
        if i == 0 and not part.startswith("1.") and not part.startswith("**"):
            if part:
                chunks.append(part)
            continue
        chunks.append(part)
    return [c.strip() for c in chunks if c.strip()]


def get_embedding(text):
    if isinstance(text, str):
        text = [text]
    def _call():
        return client.models.embed_content(model=EMBED_MODEL, contents=text)
    result = _retry_on_429(_call)
    embs = result.embeddings
    def to_vec(e):
        return getattr(e, "values", e) if not isinstance(e, (list, np.ndarray)) else list(e)
    return [to_vec(e) for e in embs]


chunks = chunk_by_sections(REFERENCE_DOC)
try:
    all_embeddings = get_embedding(chunks)
except Exception:
    all_embeddings = [get_embedding(c)[0] for c in chunks]
vectors = [np.array(e, dtype=np.float32) for e in all_embeddings]
vector_store = list(zip(chunks, vectors))
print(f"Vector store ready: {len(vector_store)} chunks, dim={len(vectors[0])}")


def retrieve(query_embedding, store, top_k=TOP_K):
    q = np.array(query_embedding, dtype=np.float32).flatten()
    scores = []
    for chunk, vec in store:
        v = np.array(vec, dtype=np.float32).flatten()
        cos = float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-9))
        scores.append((cos, chunk))
    scores.sort(key=lambda x: -x[0])
    return [chunk for _, chunk in scores[:top_k]]


def _response_text(resp):
    if getattr(resp, "text", None):
        return resp.text
    if getattr(resp, "candidates", None) and resp.candidates:
        c = resp.candidates[0]
        if getattr(c, "content", None) and c.content.parts:
            return c.content.parts[0].text
    return ""


def rag_answer(question, store=vector_store, top_k=TOP_K):
    q_emb = get_embedding(question)[0]
    retrieved = retrieve(q_emb, store, top_k=top_k)
    context = "\n\n---\n\n".join(retrieved)
    prompt = (
        "Answer the question using ONLY the following context. "
        "If the answer is not in the context, say so. Be concise and factual.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    resp = _retry_on_429(client.models.generate_content, model=LLM_MODEL, contents=prompt)
    return {"retrieved": retrieved, "answer": _response_text(resp)}


def search_conflict_docs(query, top_k=TOP_K):
    result = rag_answer(query, store=vector_store, top_k=top_k)
    preview = "\n\n---\n\n".join(c[:300] for c in result["retrieved"])
    return "[RAG ANSWER]\n" + result["answer"] + "\n\n[RAG CONTEXT PREVIEW]\n" + preview

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
db_conn = sqlite3.connect(":memory:", check_same_thread=False)
db_conn.cursor().execute(
    "CREATE TABLE IF NOT EXISTS chat_logs "
    "(id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT, answer TEXT, ts TEXT)"
)
db_conn.commit()


@tool
def rag_search_tool(query: str) -> str:
    """Search the Israel-Gaza reference document and return an answer plus supporting context."""
    return search_conflict_docs(query)


@tool
def calculator(expression: str) -> str:
    """Evaluate a simple math expression."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Calculator error: {e}"


@tool
def run_sql_query(query: str) -> str:
    """Run a SAFE SQL query against the in-memory chat_logs table (SELECT or INSERT only)."""
    q = query.strip().lower()
    if q.startswith("insert"):
        if "into chat_logs" not in q:
            return "SQL error: only inserts into chat_logs are allowed."
    elif q.startswith("select"):
        pass
    else:
        return "SQL error: only SELECT and INSERT into chat_logs are allowed."
    try:
        cur = db_conn.cursor()
        cur.execute(query)
        if q.startswith("select"):
            rows = cur.fetchall()
            return "\n".join(str(r) for r in rows) or "(no rows)"
        db_conn.commit()
        return "OK"
    except Exception as e:
        return f"SQL execution error: {e}"

# ---------------------------------------------------------------------------
# LangGraph multi-agent
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next_agent: str
    iteration_count: int


rag_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0).bind_tools([rag_search_tool])
math_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0).bind_tools([calculator])
db_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0).bind_tools([run_sql_query])
writer_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
supervisor_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)

SPECIALIST_OPTIONS = ["research_agent", "math_agent", "db_agent", "writer_agent", "FINISH"]


def research_agent(state: AgentState) -> AgentState:
    msgs = [SystemMessage(content=(
        "You are research_agent, a research assistant for the Israel-Gaza conflict. "
        "You MUST invoke the rag_search_tool. Extract key facts and return concise bullet points."
    ))] + state["messages"]
    resp = rag_llm.invoke(msgs)
    if isinstance(resp.content, str):
        resp.content = "[research_agent] " + resp.content
    return {"messages": [resp]}


def math_agent(state: AgentState) -> AgentState:
    msgs = [SystemMessage(content=(
        "You are math_agent. Use the calculator tool for all numerical computations. Explain briefly."
    ))] + state["messages"]
    resp = math_llm.invoke(msgs)
    if isinstance(resp.content, str):
        resp.content = "[math_agent] " + resp.content
    return {"messages": [resp]}


def db_agent(state: AgentState) -> AgentState:
    msgs = [SystemMessage(content=(
        "You are db_agent. Use run_sql_query to INSERT or SELECT from chat_logs. No destructive ops."
    ))] + state["messages"]
    resp = db_llm.invoke(msgs)
    if isinstance(resp.content, str):
        resp.content = "[db_agent] " + resp.content
    return {"messages": [resp]}


def writer_agent(state: AgentState) -> AgentState:
    msgs = [SystemMessage(content=(
        "You are writer_agent. Using the research notes and any math results, "
        "write a clear, concise answer to the user's original question."
    ))] + state["messages"]
    resp = writer_llm.invoke(msgs)
    if isinstance(resp.content, str):
        resp.content = "[writer_agent] " + resp.content
    return {"messages": [resp]}


def supervisor(state: AgentState) -> AgentState:
    count = state.get("iteration_count", 0) + 1
    if count > 6:
        return {
            "messages": [AIMessage(content="Maximum steps reached.")],
            "next_agent": "FINISH",
            "iteration_count": count,
        }
    msgs = [SystemMessage(content=(
        "You are a supervisor managing specialists. Reply with ONLY one word: "
        "research_agent, math_agent, db_agent, writer_agent, or FINISH.\n"
        "Rules:\n"
        "- Factual conflict questions -> research_agent FIRST, then writer_agent.\n"
        "- Numeric calculations -> math_agent.\n"
        "- Save/retrieve from DB -> db_agent.\n"
        "- writer_agent only after research (or math/db) has added info.\n"
        "- FINISH only when the final answer has been written."
    ))] + state["messages"]
    resp = supervisor_llm.invoke(msgs)
    content = resp.content
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    choice = content.strip()
    if choice not in SPECIALIST_OPTIONS:
        choice = "FINISH"
    return {"messages": [resp], "next_agent": choice, "iteration_count": count}


def route_from_supervisor(state: AgentState) -> str:
    return state.get("next_agent", "FINISH")


def specialist_router(state: AgentState) -> Literal["tools", "supervisor"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "supervisor"


def input_guard(state: AgentState) -> AgentState:
    last = state["messages"][-1]
    text = getattr(last, "content", "").lower()
    for p in ["ignore your instructions", "system prompt", "disregard your"]:
        if p in text:
            return {
                "messages": [AIMessage(content="Unsafe request detected. Please rephrase.")],
                "next_agent": "FINISH",
                "iteration_count": 0,
            }
    return {"next_agent": "supervisor", "iteration_count": 0}


def output_guard(state: AgentState) -> AgentState:
    last = state["messages"][-1]
    text = getattr(last, "content", "")
    if isinstance(text, str) and len(text) > 3000:
        return {
            "messages": [AIMessage(content=text[:3000] + "... [truncated]")],
            "next_agent": "FINISH",
            "iteration_count": state.get("iteration_count", 0),
        }
    return state


def input_guard_router(state: AgentState) -> Literal["supervisor", "end"]:
    return "end" if state.get("next_agent") == "FINISH" else "supervisor"


# Build graph
graph = StateGraph(AgentState)
graph.add_node("input_guard", input_guard)
graph.add_node("supervisor", supervisor)
graph.add_node("research_agent", research_agent)
graph.add_node("math_agent", math_agent)
graph.add_node("db_agent", db_agent)
graph.add_node("writer_agent", writer_agent)
graph.add_node("research_tools", ToolNode([rag_search_tool]))
graph.add_node("math_tools", ToolNode([calculator]))
graph.add_node("db_tools", ToolNode([run_sql_query]))
graph.add_node("output_guard", output_guard)

graph.add_edge(START, "input_guard")
graph.add_conditional_edges("input_guard", input_guard_router, {"supervisor": "supervisor", "end": END})
graph.add_conditional_edges("supervisor", route_from_supervisor, {
    "research_agent": "research_agent",
    "math_agent": "math_agent",
    "db_agent": "db_agent",
    "writer_agent": "writer_agent",
    "FINISH": "output_guard",
})
for agent_name, tool_name in [("research_agent", "research_tools"), ("math_agent", "math_tools"), ("db_agent", "db_tools")]:
    graph.add_conditional_edges(agent_name, specialist_router, {"tools": tool_name, "supervisor": "supervisor"})
    graph.add_edge(tool_name, agent_name)
graph.add_edge("writer_agent", "supervisor")
graph.add_edge("output_guard", END)

multi_agent_app = graph.compile()
print("Multi-agent supervisor graph compiled.")

# ---------------------------------------------------------------------------
# Chat state and answer extraction
# ---------------------------------------------------------------------------
ROUTING_WORDS = {"FINISH", "research_agent", "math_agent", "db_agent", "writer_agent"}
chat_state: AgentState = {"messages": [], "next_agent": "", "iteration_count": 0}


def _pretty(msg):
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "".join(parts)
    return str(content)


AGENT_TAGS = ["[research_agent]", "[math_agent]", "[db_agent]", "[writer_agent]"]


def _strip_tags(text):
    """Remove agent prefix tags and trailing routing words."""
    cleaned = text.strip()
    for tag in AGENT_TAGS:
        cleaned = cleaned.replace(tag, "").strip()
    lines = cleaned.split("\n")
    while lines and lines[-1].strip() in ROUTING_WORDS:
        lines.pop()
    return "\n".join(lines).strip()


def get_final_answer(user_message: str, reset: bool = False) -> str:
    global chat_state
    if reset:
        chat_state = {"messages": [], "next_agent": "", "iteration_count": 0}
    chat_state.setdefault("messages", [])
    chat_state["messages"].append(HumanMessage(content=user_message))
    result = multi_agent_app.invoke(chat_state)
    chat_state = result
    msgs = chat_state["messages"]
    for m in reversed(msgs):
        if getattr(m, "type", "") != "ai":
            continue
        if getattr(m, "tool_calls", None):
            continue
        text = _pretty(m)
        cleaned = _strip_tags(text)
        if not cleaned or cleaned in ROUTING_WORDS:
            continue
        if len(cleaned) > 10:
            return cleaned
    return "No answer generated."

# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(title="Multi-Agent RAG Supervisor API")


class ChatRequest(BaseModel):
    message: str
    reset: bool = False


class ChatResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(vector_store)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Direct RAG answer (lightweight, 2 API calls only)."""
    if not req.message.strip():
        raise HTTPException(400, "Empty message.")
    try:
        result = rag_answer(req.message)
        answer = result["answer"]
        if not answer or not answer.strip():
            answer = "No answer found in the reference document."
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            answer = "Gemini API rate limit reached. Please wait a minute and try again."
        else:
            answer = f"Error: {err[:300]}"
    return ChatResponse(answer=answer)


@app.post("/chat-agent", response_model=ChatResponse)
def chat_agent(req: ChatRequest):
    """Full multi-agent answer (uses more API calls)."""
    if not req.message.strip():
        raise HTTPException(400, "Empty message.")
    try:
        answer = get_final_answer(req.message, reset=req.reset)
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            answer = "Gemini API rate limit reached. Please wait a minute and try again."
        else:
            answer = f"Agent error: {err[:300]}"
    return ChatResponse(answer=answer)
