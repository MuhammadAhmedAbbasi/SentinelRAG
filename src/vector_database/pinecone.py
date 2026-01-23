from langchain_community.retrievers import PineconeHybridSearchRetriever
from langchain_ollama import OllamaEmbeddings
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

from src.config.settings import settings
from src.vector_database.base_class import BaseVectorDB


class PineconeHybridDB(BaseVectorDB):
    def __init__(self):
        # Pinecone client
        self.pc = Pinecone(api_key=settings.pine_cone_api_key)
        self.index_name = settings.pincone_index_name

        # Create index if not exists
        if not self.pc.has_index(self.index_name):
            self.pc.create_index(
                name=self.index_name,
                dimension=settings.pinecone_embedding_dimension,
                metric="dotproduct",
                spec=ServerlessSpec(
                    cloud=settings.pinecone_cloud,
                    region=settings.pinecone_region
                ),
            )

        self.index = self.pc.Index(self.index_name)

        # Dense embeddings
        self.embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_url
        )

        # Sparse embeddings (BM25)
        self.sparse_encoder = BM25Encoder().default()

        # Hybrid retriever
        self.retriever = PineconeHybridSearchRetriever(
            embeddings=self.embeddings,
            sparse_encoder=self.sparse_encoder,
            index=self.index,
            top_k=settings.pinecone_top_k
        )

    def add_docs(self, docs):
        """
        docs: List[langchain.schema.Document]
        """
        texts = [doc.page_content for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        # Fit BM25 ONLY ONCE (important)
        if not self.sparse_encoder.fitted:
            self.sparse_encoder.fit(texts)

        self.retriever.add_texts(texts=texts, metadatas=metadatas)

    def retrieve(self, query: str):
        return self.retriever.invoke(query)
