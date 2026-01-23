from langchain.tools import tool
from src.vector_database.get_vector_db import get_vector_db

vectorstore = get_vector_db()
# Initializing the tools
@tool
def retrieval_data(query: str):
    "This tool is used to extract all Medical Related Queries"
    docs = vectorstore.retrieve(query)
    return "\n\n".join([f"Main Tool Content: {doc.page_content}, Meta Data: {doc.metadata}" for doc in docs])
