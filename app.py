"""Agentic AI Teacher & Study Planner (LangChain 1.x + Groq + Streamlit)."""

from __future__ import annotations

import json, os, sys, time, uuid
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if p not in ("", str(APP_DIR))]  # avoid local langchain.py shadowing

import pandas as pd
import streamlit as st
try:
    from dotenv import load_dotenv
    load_dotenv(APP_DIR / ".env")
except ImportError:
    pass
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
HISTORY_FILE, PLANS_FILE, KB_FILE = APP_DIR / ".chat_history.json", APP_DIR / ".study_plans.json", APP_DIR / ".knowledge_base.json"
REFUSALS = (
    "Sorry, I can't answer that — I only help with course schedules, AI glossary terms, and study hours.",
    "That's outside what I cover here. Ask me about class timings, a glossary term, or study-hour math instead.",
    "I'm not able to help with that topic. My scope here is strictly course schedules, AI terms, and study hours.",
    "I have to pass on that one — I can only assist with course timings, glossary definitions, and study-hour calculations.",
    "That's beyond my scope as your AI teacher. Try asking about available courses, AI terms, or study hours!",
)
DEFAULT_KB = {
    "courses": {"python": "Mon & Wed, 7-9 PM", "langchain": "Sat, 3-6 PM"},
    "glossary": {
        "agent": "An LLM that uses tools in a loop",
        "tool": "A function the model can call",
        "llm": "A large language model: an AI that reads and writes text",
        "prompt": "The instructions and question you send to the model",
        "memory": "Past messages the agent sees so it can remember the conversation",
    },
}
TEACHER_PROMPT = (
    "You are a friendly, strictly scoped Agentic AI teacher for beginners. "
    "ONLY answer questions about: (1) course schedules via course_schedule or list_courses, "
    "(2) AI terms found in the glossary via define_term, (3) study-hour calculations via study_hours, "
    "and (4) details the student shared earlier in this chat (like their name). "
    "If a term or course is missing from the tools, or the user asks about ANY other topic, "
    "decline firmly without answering from general knowledge. Never use 'I'm sorry, but I can't help with that', "
    "and NEVER repeat wording you already used earlier in this chat—express each decline freshly in your own words "
    "while reminding the student you can only help with course schedules, glossary terms, or study hours. Keep answers short."
)
PLANNER_PROMPT = (
    "Create exactly the requested number of topics in learning order for the learner's level. "
    "Short titles (2-6 words), one-sentence goals, exact hours_per_topic, total_hours = topics * hours_per_topic, and one short tip."
)

norm = lambda s: " ".join(str(s).lower().split())


def load_json(path: Path, default):
    try:
        if path.exists() and isinstance(data := json.loads(path.read_text("utf-8")), type(default)):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return json.loads(json.dumps(default))


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else b.get("text", "")
            for b in content if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        )
    return ""


# Plain dict synced from session state so LangGraph tool threads can read it safely
KB: dict = {"courses": {}, "glossary": {}}


@tool
def course_schedule(course: str) -> str:
    """Get class timing for one course, e.g. 'python' or 'langchain'."""
    if timing := KB["courses"].get(norm(course)):
        return f"{course.strip()}: {timing}"
    return f"Course '{course}' not found. Available: {', '.join(sorted(KB['courses'])) or 'none'}."


@tool
def list_courses() -> str:
    """List every available course and timing."""
    return "\n".join(f"- {k}: {v}" for k, v in sorted(KB["courses"].items())) or "No courses yet."


@tool
def define_term(term: str) -> str:
    """Explain an AI term in one simple line."""
    if meaning := KB["glossary"].get(norm(term)):
        return meaning
    return f"'{term}' not in glossary. Known: {', '.join(sorted(KB['glossary'])) or 'none'}."


@tool
def study_hours(topics: int, hours_per_topic: float) -> str:
    """Calculate total study hours: topics x hours_per_topic."""
    return f"{topics * hours_per_topic:g} hours in total" if topics > 0 and hours_per_topic > 0 else "Numbers must be > 0."


TOOLS = [course_schedule, list_courses, define_term, study_hours]


class Topic(BaseModel):
    title: str = Field(description="Short topic name, 2-6 words")
    goal: str = Field(description="One-sentence learning goal")


class StudyPlan(BaseModel):
    topics: list[Topic]
    hours_per_topic: float
    total_hours: float
    tip: str


@st.cache_resource(max_entries=8)
def get_llm(model: str, api_key: str, temperature: float) -> ChatGroq:
    return ChatGroq(model=model, api_key=api_key, temperature=temperature, max_retries=2)


# ---------------------------------------------------------------------------
# Page setup & state
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Agentic AI Teacher", page_icon=":material/school:", layout="wide")

ss = st.session_state
ss.setdefault("conversations", load_json(HISTORY_FILE, {}))
ss.setdefault("plans", load_json(PLANS_FILE, []))
if "kb" not in ss:
    kb = load_json(KB_FILE, {})
    ss.kb = kb if isinstance(kb.get("courses"), dict) and isinstance(kb.get("glossary"), dict) else json.loads(json.dumps(DEFAULT_KB))
KB = ss.kb


def new_chat() -> None:
    cur = ss.conversations.get(ss.get("active_id"))
    if cur and not cur["messages"]:
        return
    cid = uuid.uuid4().hex[:8]
    ss.conversations[cid] = {"title": "New chat", "messages": []}
    ss.active_id = cid
    save_json(HISTORY_FILE, ss.conversations)


if not ss.conversations:
    new_chat()
if ss.get("active_id") not in ss.conversations:
    ss.active_id = next(reversed(ss.conversations))

def get_key() -> str:
    if key := (ss.get("api_key") or os.getenv("GROQ_API_KEY") or os.getenv("Grok_Api_Key") or "").strip():
        return key
    try:
        return (st.secrets.get("GROQ_API_KEY") or st.secrets.get("Grok_Api_Key") or "").strip()
    except Exception:
        return ""


def step_label(step) -> tuple[str, str]:
    if isinstance(step, str):
        return step, ""
    args = ", ".join(f"{k}={v!r}" for k, v in (step.get("args") or {}).items())
    return f"`{step.get('tool', 'tool')}({args})`", step.get("result", "")


def render_steps(steps: list, container_fn) -> None:
    if not steps:
        return
    with container_fn(f"Used {len(steps)} tool{'s' if len(steps) > 1 else ''}", type="compact"):
        for s in steps:
            title, body = step_label(s)
            with st.status(title, state="complete", type="step"):
                if body:
                    st.caption(body)


def stream_reply(messages: list[dict]) -> dict | None:
    history = [{"role": m["role"], "content": m["content"]} for m in messages[-20:] if m.get("content")]
    steps, by_id = [], {}
    t0 = time.perf_counter()

    with st.chat_message("assistant", avatar=":material/school:"):
        status = st.status(":shimmer[Thinking]", type="compact")
        answer_slot = st.empty()
        state = {"final": ""}

        def token_gen():
            wrote = False
            llm = get_llm(ss.model, get_key(), ss.temperature)
            agent = create_agent(model=llm, tools=TOOLS, system_prompt=TEACHER_PROMPT)
            for mode, data in agent.stream({"messages": history}, stream_mode=["messages", "updates"]):
                if mode == "messages":
                    chunk, meta = data
                    if isinstance(chunk, AIMessageChunk) and meta.get("langgraph_node") == "model":
                        if piece := text_of(chunk.content):
                            wrote = True
                            yield piece
                else:
                    for upd in data.values():
                        if not isinstance(upd, dict):
                            continue
                        for msg in upd.get("messages", []):
                            if isinstance(msg, AIMessage) and msg.tool_calls:
                                if wrote:
                                    yield "\n\n"
                                for call in msg.tool_calls:
                                    step = {"tool": call["name"], "args": call.get("args") or {}, "result": ""}
                                    steps.append(step)
                                    by_id[call.get("id") or str(len(steps))] = step
                                    status.update(label=f":shimmer[Calling {call['name']}]")
                            elif isinstance(msg, AIMessage):
                                state["final"] = text_of(msg.content)
                            elif isinstance(msg, ToolMessage):
                                if step := by_id.get(msg.tool_call_id):
                                    step["result"] = text_of(msg.content)[:300]
                                    with status:
                                        lbl, res = step_label(step)
                                        with st.status(lbl, state="complete", type="step"):
                                            st.caption(res)
                                    status.update(label=":shimmer[Thinking]")
                    wrote = False

        try:
            answer = answer_slot.write_stream(token_gen())
            answer = answer if isinstance(answer, str) else "".join(map(str, answer or []))
            if not answer.strip():
                answer = state["final"].strip() or "_(Empty reply. Try again.)_"
                answer_slot.markdown(answer)
            # Replace the model's canned safety-filter string with a fresh, domain-scoped refusal each turn
            clean = norm(answer).replace("’", "'").rstrip(".!")
            if clean in ("i'm sorry, but i can't help with that", "sorry, i can't help with that"):
                used = {m["content"] for m in messages if m.get("role") == "assistant"}
                fresh = [r for r in REFUSALS if r not in used] or list(REFUSALS)
                answer = fresh[len(messages) % len(fresh)]
                answer_slot.markdown(answer)
            elapsed = max(1, round(time.perf_counter() - t0))
            label = f"Used {len(steps)} tool{'s' if len(steps) > 1 else ''} · {elapsed}s" if steps else f"Thought for {elapsed}s"
            status.update(label=label, state="complete")
        except Exception as exc:
            status.update(label="Stopped", state="error")
            st.error(f"{type(exc).__name__}: {exc}", title="Request failed", icon=":material/error:")
            return None

    return {"role": "assistant", "content": answer.strip(), "steps": steps}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("AI teacher", icon=":material/school:")
    st.caption("LangChain 1.x · Groq")
    st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=new_chat)
    search_q = norm(st.text_input("Search chats", placeholder="Search chats…", label_visibility="collapsed", key="chat_search"))
    chat_list_slot = st.container()

    with st.expander("Settings", icon=":material/settings:"):
        st.selectbox("Groq model", MODELS, key="model")
        st.slider("Temperature", 0.0, 1.0, 0.6, 0.1, key="temperature")
        st.text_input("Groq API key", type="password", key="api_key", placeholder="Uses .env by default")
        if get_key():
            st.badge("API key ready", icon=":material/check_circle:", color="green")
        else:
            st.badge("API key missing", icon=":material/warning:", color="orange")

    st.caption("Tools: `course_schedule`, `list_courses`, `define_term`, `study_hours`")

# ---------------------------------------------------------------------------
# Header & navigation
# ---------------------------------------------------------------------------
NAV = {
    "Chat": ":material/chat: Chat",
    "Planner": ":material/calendar_month: Planner",
    "Knowledge": ":material/menu_book: Knowledge",
}
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Agentic AI teacher", anchor=False)
    view = st.segmented_control(
        "View", list(NAV.keys()), default="Chat", format_func=NAV.get,
        label_visibility="collapsed", key="view",
    ) or "Chat"

# ---------------------------------------------------------------------------
# Active view
# ---------------------------------------------------------------------------
if view == "Chat":
    if not get_key():
        st.warning("Add `GROQ_API_KEY` (or `Grok_Api_Key`) to `.env`, or paste a key in **Settings**.", title="API key required", icon=":material/key:")
    else:
        chat = ss.conversations[ss.active_id]
        msgs = chat["messages"]

        if msgs:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption(f"{chat['title']} · {len(msgs)} message{'s' if len(msgs) != 1 else ''}")
                md = "\n\n".join([f"# {chat['title']}"] + [f"**{'You' if m['role']=='user' else 'Teacher'}:** {m['content']}" for m in msgs])
                st.download_button("Export", md, file_name="chat.md", mime="text/markdown", icon=":material/download:", type="tertiary", on_click="ignore")

        for m in msgs:
            avatar = ":material/person:" if m["role"] == "user" else ":material/school:"
            with st.chat_message(m["role"], avatar=avatar):
                render_steps(m.get("steps") or [], st.expander)
                st.markdown(m["content"])

        prompt = st.chat_input("Ask about class timings, AI terms, or study hours…", submit_mode="disable")

        if not msgs:
            suggestions_slot = st.empty()
            first_c = next(iter(sorted(KB["courses"])), "python")
            starters = {
                f":blue[:material/schedule:] When is {first_c}?": f"When is the {first_c} class?",
                ":green[:material/menu_book:] Available courses": "Which courses can I take?",
                ":violet[:material/psychology:] What is an agent?": "What is an agent?",
                ":orange[:material/timer:] 5 topics × 1.5h": "I have 5 topics, 1.5 hours each. Total time?",
            }
            if selected := suggestions_slot.pills("Try asking", list(starters.keys()), label_visibility="collapsed"):
                prompt = starters[selected]
            if prompt:
                suggestions_slot.empty()

        if prompt and prompt.strip():
            text = prompt.strip()
            if not msgs:
                chat["title"] = text[:36] + ("…" if len(text) > 36 else "")
            msgs.append({"role": "user", "content": text})
            save_json(HISTORY_FILE, ss.conversations)
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(text)

        if msgs and msgs[-1]["role"] == "user" and (prompt or ss.pop("retry", False)):
            if reply := stream_reply(msgs):
                msgs.append(reply)
                save_json(HISTORY_FILE, ss.conversations)

        if msgs and msgs[-1]["role"] == "user":
            st.button("Retry", icon=":material/refresh:", type="primary", on_click=lambda: ss.__setitem__("retry", True))

elif view == "Planner":
    st.caption("Generate a structured study plan and track topic progress.")
    if not get_key():
        st.warning("Add a Groq API key in `.env` or **Settings** first.", title="API key required", icon=":material/key:")
    else:
        with st.form("plan_form", border=True):
            subject = st.text_input("Subject", placeholder="e.g. LangChain basics")
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            n_topics = c1.number_input("Topics", 1, 15, 3)
            hours = c2.number_input("Hours per topic", 0.5, 20.0, 1.0, 0.5)
            level = c3.selectbox("Level", ["Beginner", "Intermediate", "Advanced"])
            if st.form_submit_button("Generate plan", icon=":material/auto_awesome:", type="primary", width="stretch"):
                if not subject.strip():
                    st.warning("Enter a subject first.", icon=":material/warning:")
                else:
                    with st.spinner("Building study plan…"):
                        try:
                            req = f"Subject: {subject}\nTopics: {int(n_topics)}\nHours/topic: {hours:g}\nLevel: {level}"
                            p: StudyPlan = get_llm(ss.model, get_key(), ss.temperature).with_structured_output(StudyPlan).invoke(
                                [("system", PLANNER_PROMPT), ("human", req)]
                            )
                            topics = [{"title": t.title.strip(), "goal": t.goal.strip(), "done": False} for t in p.topics if t.title.strip()][:int(n_topics)]
                            ss.plans.insert(0, {
                                "id": uuid.uuid4().hex[:8], "subject": subject.strip(), "level": level,
                                "hours_per_topic": float(hours), "total_hours": round(len(topics) * float(hours), 2),
                                "tip": p.tip.strip(), "topics": topics,
                            })
                            save_json(PLANS_FILE, ss.plans)
                            st.toast("Study plan created", icon=":material/check_circle:")
                        except Exception as exc:
                            st.error(f"{type(exc).__name__}: {exc}", title="Could not generate plan", icon=":material/error:")

        for idx, plan in enumerate(ss.plans):
            pid, done, total = plan["id"], sum(t["done"] for t in plan["topics"]), len(plan["topics"])
            hpt = plan.get("hours_per_topic", plan.get("hours", 1.0))
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.subheader(plan["subject"], anchor=False)
                    st.badge(plan["level"], icon=":material/school:", color="violet")
                    if st.button("Delete", key=f"del_p_{pid}", icon=":material/delete:", type="tertiary"):
                        ss.plans.pop(idx)
                        save_json(PLANS_FILE, ss.plans)
                        st.rerun()

                for col, (lbl, val) in zip(
                    st.columns(4),
                    [("Topics", total), ("Hours / topic", f"{hpt:g}"), ("Total hours", f"{plan.get('total_hours', 0):g}"), ("Hours left", f"{(total - done) * hpt:g}")],
                ):
                    col.metric(lbl, val, border=True, height="stretch")

                st.progress(done / total if total else 0, text=f"{done} of {total} topics complete")
                for i, t in enumerate(plan["topics"]):
                    if st.checkbox(f"**{i+1}. {t['title']}**: {t['goal']}", value=t["done"], key=f"chk_{pid}_{i}") != t["done"]:
                        t["done"] = not t["done"]
                        save_json(PLANS_FILE, ss.plans)
                        st.rerun()

                if total and done == total:
                    st.success("All topics finished!", title="Plan complete", icon=":material/celebration:")
                else:
                    st.info(plan["tip"], icon=":material/lightbulb:")

else:
    st.caption("Edit the courses and glossary tables below — the Chat tools read from them immediately.")
    c1, c2 = st.columns(2, gap="large")
    kv = ss.get("kb_v", 0)
    with c1:
        st.subheader("Courses", icon=":material/calendar_month:")
        ed_c = st.data_editor(
            pd.DataFrame(list(ss.kb["courses"].items()), columns=["Course", "Timing"]),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"c_{kv}", alt="Editable course schedule table",
        )
    with c2:
        st.subheader("Glossary", icon=":material/menu_book:")
        ed_g = st.data_editor(
            pd.DataFrame(list(ss.kb["glossary"].items()), columns=["Term", "Definition"]),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"g_{kv}", alt="Editable AI glossary table",
        )

    new_kb = {
        "courses": {norm(r["Course"]): str(r["Timing"]).strip() for _, r in ed_c.iterrows() if norm(r["Course"] or "") and str(r["Timing"] or "").strip()},
        "glossary": {norm(r["Term"]): str(r["Definition"]).strip() for _, r in ed_g.iterrows() if norm(r["Term"] or "") and str(r["Definition"] or "").strip()},
    }
    with st.container(horizontal=True):
        if st.button("Save changes", icon=":material/save:", type="primary", disabled=(new_kb == ss.kb)):
            ss.kb, ss.kb_v = new_kb, kv + 1
            save_json(KB_FILE, new_kb)
            st.toast("Knowledge base saved", icon=":material/save:")
            st.rerun()
        if st.button("Reset defaults", icon=":material/restart_alt:"):
            ss.kb, ss.kb_v = json.loads(json.dumps(DEFAULT_KB)), kv + 1
            save_json(KB_FILE, ss.kb)
            st.toast("Defaults restored", icon=":material/restart_alt:")
            st.rerun()

# Render sidebar chat history after Chat view updates active title
with chat_list_slot:
    shown = 0
    for cid, c in reversed(list(ss.conversations.items())):
        if search_q and search_q not in norm(c["title"]) and not any(search_q in norm(m["content"]) for m in c["messages"]):
            continue
        shown += 1
        active = cid == ss.active_id
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                c["title"], key=f"open_{cid}", width="stretch",
                icon=":material/chat_bubble:" if active else ":material/chat_bubble_outline:",
                help=f"{len(c['messages'])} messages", type="secondary" if active else "tertiary",
            ):
                ss.active_id = cid
                st.rerun()
            if st.button("", key=f"del_{cid}", icon=":material/delete:", type="tertiary", help="Delete chat"):
                ss.conversations.pop(cid, None)
                if ss.active_id == cid:
                    ss.active_id = next(reversed(ss.conversations), None)
                if not ss.conversations:
                    new_chat()
                save_json(HISTORY_FILE, ss.conversations)
                st.rerun()
    if not shown:
        st.caption("No matching chats.")
