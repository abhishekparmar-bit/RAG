from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

embeddings = OpenAIEmbeddings()

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

query = input("Ask a question: ")

results = db.similarity_search(
    query,
    k=5
)

context = "\n".join(
    [doc.page_content for doc in results]
)

prompt = f"""
Use the provided context to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

response = llm.invoke(prompt)

print("\nAnswer:")
print(response.content)