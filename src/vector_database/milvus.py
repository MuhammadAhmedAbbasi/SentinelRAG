from langchain_milvus import Milvus, BM25BuiltInFunction
from src.config.settings import settings
from src.vector_database.base_class import BaseVectorDB
from langchain_ollama import OllamaEmbeddings

class MilvusDB(BaseVectorDB):
    def __init__(self):
        embedding_model = OllamaEmbeddings(model = settings.embedding_model, base_url = settings.ollama_url)
        
        self.vectorstore = Milvus(
        embedding_function=embedding_model,
        collection_name=settings.milvus_collection_name,
        builtin_function=BM25BuiltInFunction(),
        vector_field=settings.milvus_vector_field,
        connection_args={
            "uri": settings.milvus_uri,
            "token": settings.milvus_api,
            "secure": True
        },
        consistency_level = settings.milvus_consistency_level,
        drop_old=False,
        auto_id=True
        )
        
        self.retriever = self.vectorstore.as_retriever(search_kwargs = {"k": settings.milvus_search_kwargs}, ranker_type=settings.milvus_ranker_type, 
        ranker_params={"weights": settings.milvus_ranker_params})

    def add_docs(self, doc):
        try:
            self.vectorstore.add_documents(
            documents=doc
            )
        except Exception as e:
            print(f"The error in adding document: {e}")
    def retrieve(self, query):
        return self.retriever.invoke(query)


