# TraviqueBackend/api/config.py
import os
from typing import Optional

class Config:
    """Configuration management for the Travique Llama3 API"""
    
    # Server configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    
    # Llama3 configuration
    LLAMA3_CLIENT_TYPE = os.getenv("LLAMA3_CLIENT_TYPE", "ollama")  # ollama, transformers, vllm, llamacpp, custom
    
    # Ollama configuration
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")  
    #OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "llama3:8b")
    OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "phi3:mini")       
    
    # Transformers configuration
    TRANSFORMERS_MODEL_PATH = os.getenv("TRANSFORMERS_MODEL_PATH", "meta-llama/Meta-Llama-3-8B-Instruct")
    
    # vLLM configuration
    VLLM_MODEL_PATH = os.getenv("VLLM_MODEL_PATH", "meta-llama/Meta-Llama-3-8B-Instruct")
    VLLM_TENSOR_PARALLEL_SIZE = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", 1))
    
    # llama.cpp configuration
    LLAMACPP_MODEL_PATH = os.getenv("LLAMACPP_MODEL_PATH", "./models/llama-3-8b-instruct.gguf")
    LLAMACPP_N_THREADS = int(os.getenv("LLAMACPP_N_THREADS", 8))
    
    # Custom API configuration
    CUSTOM_API_URL = os.getenv("CUSTOM_API_URL", "")
    CUSTOM_API_KEY = os.getenv("CUSTOM_API_KEY", "")
    
    # Generation defaults
    DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", 4000))
    DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", 0.7))
    
    @classmethod
    def get_llama3_client_config(cls) -> dict:
        """Get configuration for the selected Llama3 client"""
        
        configs = {
            "ollama": {
                "base_url": cls.OLLAMA_BASE_URL,
                "model_name": cls.OLLAMA_MODEL_NAME
            },
            "transformers": {
                "model_path": cls.TRANSFORMERS_MODEL_PATH
            },
            "vllm": {
                "model_path": cls.VLLM_MODEL_PATH,
                "tensor_parallel_size": cls.VLLM_TENSOR_PARALLEL_SIZE
            },
            "llamacpp": {
                "model_path": cls.LLAMACPP_MODEL_PATH,
                "n_threads": cls.LLAMACPP_N_THREADS
            },
            "custom": {
                "api_url": cls.CUSTOM_API_URL,
                "api_key": cls.CUSTOM_API_KEY if cls.CUSTOM_API_KEY else None
            }
        }
        
        return configs.get(cls.LLAMA3_CLIENT_TYPE, {})

# Environment-specific configurations
class DevelopmentConfig(Config):
    DEBUG = True
    LLAMA3_CLIENT_TYPE = "ollama"  # Easiest for development

class ProductionConfig(Config):
    DEBUG = False
    LLAMA3_CLIENT_TYPE = "vllm"  # Best performance for production

class TestingConfig(Config):
    DEBUG = True
    LLAMA3_CLIENT_TYPE = "mock"  # Use mock client for testing

# Configuration factory
def get_config() -> Config:
    """Get configuration based on environment"""
    env = os.getenv("ENVIRONMENT", "development").lower()
    
    configs = {
        "development": DevelopmentConfig,
        "production": ProductionConfig,
        "testing": TestingConfig
    }
    
    return configs.get(env, DevelopmentConfig)()