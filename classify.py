import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

INDEX_NAME = os.environ["PINECONE_INDEX_NAME"]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 1}
)

def classify_question(question: str):

    docs = retriever.invoke(question)

    if len(docs) == 0:
        return "Unknown Department"

    return docs[0].metadata["department"]


if __name__ == "__main__":
    while True:
        q = input("\nAsk your question: ")
        dept = classify_question(q)
        print("🏢 Department:", dept)