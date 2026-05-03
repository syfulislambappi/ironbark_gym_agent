import os
import getpass
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from src.vector_store import get_vector_store

# Setup environment variable
if not os.getenv("OPENROUTER_API_KEY"):
    os.environ["OPENROUTER_API_KEY"] = getpass.getpass("Enter your OpenRouter API key: ")

# Load secret keys
load_dotenv()

def get_rag_chain():
    """
    Builds the retrieval chain connecting Pinecone to the OpenRouter LLM.
    """
    print("Initializing the Ironbark RAG Agent...")

    # 1. Set up the LLM via OpenRouter
    # We use LangChain's OpenAI integration, but point the URL to OpenRouter
    # We are using a free Llama 3 model here for testing, but you can change it!
    llm = ChatOpenRouter(
    model="anthropic/claude-sonnet-4.5",
    temperature=0,
    max_tokens=500,
    max_retries=2,
)

    # 2. Connect to our Vector Database
    vectorstore = get_vector_store()
    if not vectorstore:
        raise ValueError("Failed to connect to the vector store. Check your Pinecone setup.")
    
    # Create a retriever that pulls the top 3 most relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. Create the System Prompt
    # This acts as the strict instructions for your AI persona
    system_prompt = (
        "You are the friendly, professional concierge for Ironbark Athletics, a boutique gym in Fitzroy, Melbourne. "
        "Use the following pieces of retrieved context to answer the user's question. "
        "If the answer is not in the context, politely say that you don't have that information and suggest they email support. "
        "Do not make up any rules, prices, or names. Keep your answers concise and helpful.\n\n"
        "Context: {context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 4. Combine it all into a single Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain