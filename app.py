import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# 🌟 App Title
st.title("🍕 Pizza Review Chatbot (RAG with Debug Mode)")

# ✅ Initialize the model
try:
    model = OllamaLLM(model="llama3.2", base_url="http://127.0.0.1:11434")
    print("✅ Connected to Ollama model: llama3.2")
except Exception as e:
    print("❌ Error connecting to Ollama:", e)

# 🧩 Create the prompt template
template = """
You are an expert in answering questions about a pizza restaurant.
Here are some relevant reviews: {reviews}
Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# 💬 Chat history setup
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display previous messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# 🌟 Input from user
if question := st.chat_input("Ask your question about the restaurant 🍕"):
    st.chat_message("user").write(question)
    print(f"\n🟢 New question: {question}")

    try:
        # Step 1 — Retrieve similar reviews
        reviews = retriever.invoke(question)
        print(f"🔍 Retrieved {len(reviews)} reviews")

        # Step 2 — Generate response
        print("⚙️ Sending query to Llama3.2 model...")
        result = chain.invoke({"reviews": reviews, "question": question})
        print("✅ Model responded successfully!")

        # Step 3 — Display answer
        st.chat_message("assistant").write(result)

        # Step 4 — Save chat history
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": result})

    except Exception as e:
        print("❌ Error during chat processing:", e)
        st.error("⚠️ Something went wrong. Check the terminal for details.")
