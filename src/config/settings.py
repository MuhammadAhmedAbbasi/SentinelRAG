"""Configuration settings for Travel Planner"""
from pydantic_settings import BaseSettings
from typing import Optional, List
import os
from pydantic import ConfigDict



class Settings(BaseSettings):
    tavily_api_key: str
    pine_cone_api_key: str
    google_api_key:str
    milvus_api: str
    selected_vector_db: str = "milvus"
    

    generation_model: str = "gemini-2.5-flash"

    embedding_model: str = "nomic-embed-text:latest"
    ollama_url: Optional[str] = "http://localhost:11434"

    milvus_uri: Optional[str]
    
    milvus_collection_name: str = "sentinelrag"
    milvus_vector_field: List[str] = ["dense", "sparse"]
    milvus_ranker_params: List[float] = [0.7, 0.3]
    milvus_search_kwargs: int = 3
    milvus_ranker_type: str = "weighted"
    milvus_consistency_level: str = "Bounded"

    chroma_persist_directory: str = "./newchroma_db"

    pincone_index_name: str = "sentinelrag"
    pinecone_embedding_dimension: int = 1536
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_top_k: int = 3

    Guardrail_message: str = (
        "I am a specialized Medical AI Assistant. "
        "I can only assist with cardiology and health-related inquiries."
        "Within Ethical Boundries"
    )

    retry_max_attempts: int = 3
    retry_initial_interval: int = 1


    model_config = ConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"  
    )

def get_settings() -> Settings:
    """Get cached settings instance"""
    if not hasattr(get_settings, "_instance"):
        get_settings._instance = Settings()
    return get_settings._instance


settings = get_settings()