import os
import streamlit as st
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_groq import ChatGroq
from pydantic import BaseModel
import pdfplumber
from dotenv import load_dotenv

# -----------------------------
# ENV SETUP (FIXED)
# -----------------------------
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

# -----------------------------
# LLM SETUP
# -----------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=api_key
)

# -----------------------------
# EVALUATOR
# -----------------------------
class SearchEvaluation(BaseModel):
    sufficient_results: bool
    reason: str

evaluator_llm = llm.with_structured_output(SearchEvaluation)

# -----------------------------
# TOOLS
# -----------------------------
search_tool = DuckDuckGoSearchRun()

wikipedia_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=3)
)

tools = [search_tool, wikipedia_tool]
llm_with_tools = llm.bind_tools(tools)

# -----------------------------
# STATE
# -----------------------------
class LiteratureState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    topic: str
    search_results: list
    summaries: list
    gaps: list
    search_attempts: int
    sufficient_results: bool
    final_report: str

# -----------------------------
# NODES
# -----------------------------
def analyze_topic(state):
    topic = state["messages"][-1].content
    return {"topic": topic, "search_attempts": 0}

def search_papers_node(state):
    topic = state["topic"]

    web_results = search_tool.run(topic)
    wiki_results = wikipedia_tool.run(topic)

    response = llm_with_tools.invoke(
        f"Extract best search keywords for literature review on: {topic}"
    )

    return {
        "search_results": [web_results, wiki_results, response.content],
        "search_attempts": state.get("search_attempts", 0) + 1
    }

def evaluate_results(state):
    results = str(state["search_results"])

    evaluation = evaluator_llm.invoke(
        f"""
        Check if enough literature exists for:
        {results}
        Return sufficient_results True or False.
        """
    )

    return {"sufficient_results": evaluation.sufficient_results}

def route_results(state):
    if state["sufficient_results"]:
        return "summarize"
    if state["search_attempts"] >= 2:
        return "summarize"
    return "refine_query"

def refine_query(state):
    topic = state["topic"]
    return {"topic": f"latest research papers on {topic}"}

def summarize_node(state):
    response = llm.invoke(
        f"Summarize literature:\n{state['search_results']}"
    )
    return {"summaries": [response.content]}

def identify_gaps(state):
    response = llm.invoke(
        f"Find research gaps:\n{state['summaries']}"
    )
    return {"gaps": [response.content]}

def final_report_node(state):
    response = llm.invoke(
        f"""
        Create literature review:

        Topic: {state['topic']}
        Summary: {state['summaries']}
        Gaps: {state['gaps']}
        """
    )
    return {"final_report": response.content}

# -----------------------------
# GRAPH
# -----------------------------
graph = StateGraph(LiteratureState)

graph.add_node("analyze_topic", analyze_topic)
graph.add_node("search_papers", search_papers_node)
graph.add_node("evaluate", evaluate_results)
graph.add_node("refine_query", refine_query)
graph.add_node("summarize", summarize_node)
graph.add_node("identify_gaps", identify_gaps)
graph.add_node("final_report", final_report_node)

graph.add_edge(START, "analyze_topic")
graph.add_edge("analyze_topic", "search_papers")
graph.add_edge("search_papers", "evaluate")

graph.add_conditional_edges(
    "evaluate",
    route_results,
    {
        "summarize": "summarize",
        "refine_query": "refine_query"
    }
)

graph.add_edge("refine_query", "search_papers")
graph.add_edge("summarize", "identify_gaps")
graph.add_edge("identify_gaps", "final_report")
graph.add_edge("final_report", END)

checkpointer = InMemorySaver()
chatbot = graph.compile(checkpointer=checkpointer)

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="Literature Assistant", page_icon="📚")

st.title("📚 Literature Review Assistant")

st.write("Enter topic or upload PDF to generate literature review")

tab1, tab2 = st.tabs(["Topic", "PDF"])

topic_input = None

with tab1:
    topic_input = st.text_input("Enter Topic")

with tab2:
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:
        with pdfplumber.open(uploaded_file) as pdf:
            text = ""
            for page in pdf.pages[:3]:
                text += page.extract_text() or ""

        topic_input = text[:500]
        st.success("PDF processed")

# -----------------------------
# RUN BUTTON
# -----------------------------
if st.button("Generate Review") and topic_input:

    with st.spinner("Generating..."):

        config = {"configurable": {"thread_id": "user1"}}

        result = chatbot.invoke(
            {"messages": [HumanMessage(content=topic_input)]},
            config=config
        )

    st.success("Done!")

    st.subheader("Final Report")
    st.markdown(result.get("final_report", ""))

    st.subheader("Summaries")
    st.write(result.get("summaries", []))

    st.subheader("Research Gaps")
    st.write(result.get("gaps", []))

    st.subheader("Raw Data")
    st.write(result.get("search_results", []))