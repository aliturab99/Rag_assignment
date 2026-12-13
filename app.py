from pathlib import Path

import streamlit as st

from Step_2_agentic_RAG import MAX_RETRIES, app as rag_app


DEMO_QUESTIONS = {
    "Normal answer": "How can I set a default timeout on an HTTPX client?",
    "Retry trace": (
        "What SQLAlchemy async connection pool settings should I use for FastAPI?"
    ),
    "Correct refusal": "How do I deploy a Django application to AWS EC2?",
}

st.set_page_config(
    page_title="HTTPX Documentation Assistant",
    layout="wide",
)

st.title("HTTPX Documentation Assistant")
st.caption(
    "Ask a question about HTTPX. Answers are grounded in the local documentation "
    "and include source citations."
)

with st.sidebar:
    st.header("About this demo")
    st.write("Framework: LangGraph")
    st.write(f"Maximum query rewrites: {MAX_RETRIES}")
    st.write("Retriever: local FAISS index from Step 1")
    if not Path("faiss_index/index.faiss").is_file():
        st.error("FAISS index not found. Run Step_1_baseline_RAG.py first.")
    st.markdown(
        """
        **Demo prompts**

        - Normal answer: HTTPX default timeout
        - Retry trace: SQLAlchemy/FastAPI (outside this corpus)
        - Correct refusal: Django deployment (outside this corpus)

        Select a prompt below, then submit it. The retry example is expected to
        rewrite its query and ultimately refuse because the corpus cannot answer it.
        """
    )

if "question_input" not in st.session_state:
    st.session_state.question_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""

button_columns = st.columns(len(DEMO_QUESTIONS))
for column, (label, question) in zip(button_columns, DEMO_QUESTIONS.items()):
    if column.button(f"Load: {label}", use_container_width=True):
        st.session_state.question_input = question

with st.form("question_form"):
    question = st.text_area(
        "Your question",
        key="question_input",
        height=100,
        placeholder="For example: How do I set a default timeout on an HTTPX client?",
    )
    submitted = st.form_submit_button("Ask the documentation", type="primary")

if submitted:
    st.session_state.last_result = None
    st.session_state.last_question = ""
    if not question.strip():
        st.error("Enter a question before submitting.")
    else:
        clean_question = question.strip()
        with st.spinner("Routing, retrieving, and checking the documentation..."):
            result = rag_app.invoke({
                "question": clean_question,
                "retry_count": 0,
            })
        st.session_state.last_question = clean_question
        st.session_state.last_result = result

result = st.session_state.last_result
if result is not None:
    st.divider()
    st.subheader("Answer")
    st.markdown(f"**Question:** {st.session_state.last_question}")
    st.markdown(result["answer"])

    retry_count = result.get("retry_count", 0)
    queries = result.get("query_history", [])
    grade = result.get("is_relevant")
    answer_columns = st.columns(3)

    if queries:
        answer_columns[0].metric("Searches", len(queries))
        answer_columns[1].metric("Query rewrites", retry_count, delta=None)
        answer_columns[2].metric(
            "Final relevance grade",
            grade.upper() if grade else "Not graded",
        )
    else:
        answer_columns[0].metric("Route", "Direct response")
        answer_columns[1].metric("Query rewrites", 0)
        answer_columns[2].metric("Retrieved chunks", 0)

    if retry_count:
        st.info(f"The agent rewrote the query {retry_count} time(s).")
    if grade == "no" and retry_count >= MAX_RETRIES:
        st.warning("The retry limit was reached; the agent refused to guess.")
    elif grade == "yes":
        st.success("The retrieved passages were graded relevant.")

    with st.expander("Search and rewrite trace", expanded=retry_count > 0):
        if queries:
            for index, query in enumerate(queries):
                label = "Initial search" if index == 0 else f"After rewrite {index}"
                st.markdown(f"**{label}:** `{query}`")
        else:
            st.write("This greeting or small-talk message was answered directly.")

    documents = result.get("documents", [])
    if documents:
        with st.expander(f"Retrieved passages ({len(documents)})"):
            for index, document in enumerate(documents, start=1):
                title = (
                    f"[{index}] {document['source']} | {document['section']} "
                    f"(distance: {document['score']:.4f})"
                )
                st.markdown(f"**{title}**")
                st.markdown(document["content"])
                if index < len(documents):
                    st.divider()
