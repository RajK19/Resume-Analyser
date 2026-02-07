import streamlit as st

from backend.analysis import llm

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableLambda


def render_chat_interface():
    st.header("Chat with the Resume")

    # ---------------- CSS ----------------
    st.markdown(
        """
        <style>
        .stChatInput {
            position: fixed;
            bottom: 0;
            padding: 1rem;
            background-color: white;
            z-index: 1000;
        }
        .stChatFloatingInputContainer {
            margin-bottom: 20px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # ---------------- Session state ----------------
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "chat_history_store" not in st.session_state:
        st.session_state.chat_history_store = {}

    # ---------------- Guard: vector store must exist ----------------
    if "vector_store" not in st.session_state:
        st.info("Upload a resume to start chatting.")
        return

    # ---------------- Retriever ----------------
    retriever = st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3},
    )

    # ---------------- Prompt ----------------
    system_prompt = (
        "You are an assistant for answering questions about a resume.\n"
        "Use ONLY the provided context to answer.\n"
        "If the answer is not present, say you don't know.\n"
        "Keep answers concise (max 3 sentences).\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    # ---------------- LCEL RAG chain ----------------
    rag_chain = (
        {
        "context": RunnableLambda(
            lambda x: retriever.invoke(x["question"])
        ),
        "question": RunnablePassthrough(),
        "chat_history": RunnablePassthrough(),
    }
    | prompt
    | llm
    )

    # ---------------- Chat history handler ----------------
    def get_session_history(session_id: str):
        if session_id not in st.session_state.chat_history_store:
            st.session_state.chat_history_store[session_id] = ChatMessageHistory()
        return st.session_state.chat_history_store[session_id]

    chat_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    # ---------------- Display messages ----------------
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    st.markdown("<div style='height: 100px;'></div>", unsafe_allow_html=True)

    user_input = st.chat_input("Ask about the resume")

    # ---------------- Handle user input ----------------
    if user_input:
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )

        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                response = chat_chain.invoke(
                    {"question": user_input},
                    config={"configurable": {"session_id": "default"}},
                )
                st.markdown(response)

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )
