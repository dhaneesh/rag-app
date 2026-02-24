import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore

load_dotenv()

INDEX_NAME = os.environ["PINECONE_INDEX_NAME"]
VALID_DEPARTMENTS = ["HR", "Finance", "IT", "Admin", "Sales"]
DEFAULT_DEPT = "General"
THRESHOLD = 0.30

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def llm_fallback(question):

    dept_list = ", ".join(VALID_DEPARTMENTS)

    prompt = f"""
You are a STRICT department classifier.

User query:
{question}

You MUST choose ONLY ONE department from the list below:

{dept_list}

Rules:
- DO NOT create a new department
- DO NOT explain
- If unsure return: General

Return ONLY one word.
"""

    response = llm.invoke(prompt).content.strip()

    if response not in VALID_DEPARTMENTS:
        return DEFAULT_DEPT

    return response


def hybrid_classify(question):

    results = vectorstore.similarity_search_with_score(question, k=3)

    votes = {}

    for doc, score in results:
        if score <= THRESHOLD:
            dept = doc.metadata["department"]
            votes[dept] = votes.get(dept, 0) + 1

    if votes:
        return max(votes, key=votes.get), "Vector Voting"

    return llm_fallback(question), "LLM Fallback"