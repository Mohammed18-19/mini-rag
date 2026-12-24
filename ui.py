
import streamlit as st

from src.retriever import retrieve_chunks
from src.generator import generate_answer


st.set_page_config(
    page_title="Morocco Legal RAG",
    page_icon="⚖️",
    layout="centered",
)

st.title("⚖️ Morocco Legal RAG")
st.caption("Ask questions about Moroccan legal documents.")

top_k = st.sidebar.slider(
    "Number of retrieved chunks",
    min_value=1,
    max_value=10,
    value=3,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.write(
                        f"**{source['source']}** — Page {source['page']}"
                    )

# Accept user question
if prompt := st.chat_input("Ask a question about Moroccan law..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):

            try:
                chunks = retrieve_chunks(prompt, top_k=top_k)

                if not chunks:
                    answer = (
                        "I couldn't find relevant information "
                        "in the available documents."
                    )
                else:
                    answer = generate_answer(prompt, chunks)

                sources = []

                for chunk in chunks:
                    metadata = chunk.get("metadata", {})

                    source_info = {
                        "source": metadata.get("source", "Unknown"),
                        "page": metadata.get("page", "Unknown"),
                    }

                    if source_info not in sources:
                        sources.append(source_info)

                st.markdown(answer)

                if sources:
                    with st.expander("Retrieved sources"):
                        for source in sources:
                            st.write(
                                f"**{source['source']}** "
                                f"— Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as error:
                st.error(f"An error occurred: {error}")

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()
