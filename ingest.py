import os
import pandas as pd
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore

load_dotenv()

INDEX_NAME = os.environ["PINECONE_INDEX_NAME"]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

def load_csv_and_create_docs(csv_path):
    df = pd.read_csv(csv_path)

    docs = []
    for _, row in df.iterrows():
        docs.append(
            Document(
                page_content=f"""
User Query: {row['question']}
Department: {row['department']}
""",
                metadata={"department": row["department"]}
            )
        )
    return docs


def ingest():
    print("Reading CSV...")
    docs = load_csv_and_create_docs("data.csv")

    print("Uploading to Pinecone...")
    PineconeVectorStore.from_documents(
        docs,
        embedding=embeddings,
        index_name=INDEX_NAME
    )

    print("✅ Ingestion completed!")


if __name__ == "__main__":
    ingest()