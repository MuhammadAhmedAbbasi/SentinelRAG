from src.config.settings import settings
from src.vector_database.base_class import BaseVectorDB
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

class ChromaDB(BaseVectorDB):
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_url
        )

        # Load existing DB if present
        self.vector_store = Chroma(
            persist_directory=settings.chroma_persist_directory,
            embedding_function=self.embeddings
        )

        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 3}
        )

    def add_docs(self, docs):
        self.vector_store.add_documents(docs)
        self.vector_store.persist()

    def retrieve(self, query: str):
        return self.retriever.invoke(query)
