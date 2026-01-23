from src.vector_database.base_class import BaseVectorDB
from src.vector_database import milvus, chroma_db, pinecone
from src.config.settings import settings

def get_vector_db() -> BaseVectorDB:
    if settings.selected_vector_db == "milvus":
        return milvus.MilvusDB()
    if settings.selected_vector_db == "chroma":
        return chroma_db.ChromaDB()
    if settings.selected_vector_db == "pinecone":
        return pinecone.Pinecone()