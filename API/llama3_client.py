"""
Generic model client for local inference
Supports Phi3, Llama3, and other models via Ollama
"""

import asyncio
import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

class ModelClient:
    """
    Generic client for local model inference via Ollama
    Model name and settings are configured via environment variables
    """
    
    def __init__(self):
        # Get configuration from environment variables
        self.model_name = os.getenv("MODEL_NAME", "phi3:mini")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.system_prompt = os.getenv("SYSTEM_PROMPT", 
            "You are a helpful travel planning assistant. Always respond with valid JSON only.")
        
        logger.info(f"Initialized ModelClient with model: {self.model_name}")
        
    async def generate_response(self, prompt: str, max_tokens: int = 4000, temperature: float = 0.7) -> str:
        """
        Generate response using the configured model
        
        Args:
            prompt: User input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            
        Returns:
            Generated response text
        """
        import aiohttp
        
        # Format messages for chat completion
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40,
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("message", {}).get("content", "")
                    else:
                        error_text = await response.text()
                        raise Exception(f"Ollama API error {response.status}: {error_text}")
                        
        except aiohttp.ClientError as e:
            logger.error(f"Network error connecting to Ollama: {e}")
            raise Exception(f"Failed to connect to Ollama server at {self.base_url}")
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise

    async def health_check(self) -> bool:
        """
        Check if the Ollama server and model are available
        
        Returns:
            True if healthy, False otherwise
        """
        import aiohttp
        
        try:
            async with aiohttp.ClientSession() as session:
                # Check if server is running
                async with session.get(f"{self.base_url}/api/tags") as response:
                    if response.status != 200:
                        return False
                    
                    # Check if our model is available
                    models = await response.json()
                    model_names = [model["name"] for model in models.get("models", [])]
                    
                    return self.model_name in model_names
                    
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
