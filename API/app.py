# TraviqueBackend/api/app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

# Import your existing routers (adjust names as needed)
from routers import trip_activities, packing_lists
# Add any other routers you have
# from routers import other_router

# Import configuration
from config import get_config

# Configure logging
config = get_config()
logging.basicConfig(
    level=logging.DEBUG if config.DEBUG else logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Travique Backend API",
    description="Travel planning backend with local Llama3 integration",
    version="1.0.0",
    debug=config.DEBUG
)

# CORS middleware (adjust origins as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your iOS app's origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(trip_activities.router)
app.include_router(packing_lists.router)
# Include any other routers you have
# app.include_router(other_router.router)

@app.get("/")
async def root():
    return {
        "message": "Travique Backend API",
        "version": "1.0.0",
        "llama3_provider": config.LLAMA3_CLIENT_TYPE,
        "status": "running"
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": "2025-06-19T00:00:00Z",
        "llama3_provider": config.LLAMA3_CLIENT_TYPE
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )