import streamlit as st
from src.rag_agent import get_rag_chain

# --- Page Configuration ---
st.set_page_config(
    page_title="Ironbark Athletics Concierge",
    page_icon="🏋️",
    layout="centered"
)

# --- Initialize the Backend (Cached for speed) ---
# @st.cache_resource prevents Streamlit from reconnecting to Pinecone on every single click
@st.cache_resource
def load_chain():
    return get_rag_chain()

try:
    chain = load_chain()
except Exception as e:
    st.error(f"Failed to load the backend: {e}")
    st.stop()

# --- App Header ---
st.title("🏋️ Ironbark Athletics")
st.caption("Your virtual boutique gym concierge. Ask me about memberships, trainers, or schedules!")

# --- Session State for Chat History ---
# This ensures the chat doesn't disappear when the page refreshes
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "G'day! I'm the Ironbark Concierge. How can I help you crush your fitness goals today?"}
    ]

# --- Display Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- Chat Input & AI Generation ---
if user_query := st.chat_input("Ask about prices, classes, or trainers..."):
    
    # 1. Display user message immediately
    with st.chat_message("user"):
        st.write(user_query)
    
    # Add to history
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # 2. Generate AI response
    with st.chat_message("assistant"):
        # Use a spinner so the user knows the AI is thinking/searching
        with st.spinner("Searching the gym archives..."):
            
            # Send the query to our LangChain RAG pipeline
            response = chain.invoke({"input": user_query})
            
            answer = response["answer"]
            source_documents = response.get("context", [])
            
            # Display the answer
            st.write(answer)
            
            # Bonus: Show the user which PDF chunks the AI used to answer!
            if source_documents:
                with st.expander("📚 View Sources"):
                    for i, doc in enumerate(source_documents):
                        st.markdown(f"**Source {i+1}:** `{doc.metadata.get('source', 'Unknown')}`")
                        st.caption(f'"{doc.page_content}"')
            
    # Add AI response to history
    st.session_state.messages.append({"role": "assistant", "content": answer})