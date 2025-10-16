# TraviqueBackend/api/routers/trip_activities.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import logging
from datetime import datetime

# Import with correct relative paths for your structure
from llama3_client import create_llama3_client, BaseLlama3Client
from config import get_config

logger = logging.getLogger(__name__)

# Create router - adjust prefix based on your existing API structure
router = APIRouter(
    prefix="/api/trips",  # Adjust this if you have a different prefix
    tags=["trips"]
)

# Initialize Llama3 client
config = get_config()
try:
    llama_client: BaseLlama3Client = create_llama3_client(
        client_type=config.LLAMA3_CLIENT_TYPE,
        **config.get_llama3_client_config()
    )
    logger.info(f"Initialized {config.LLAMA3_CLIENT_TYPE} Llama3 client")
except Exception as e:
    logger.error(f"Failed to initialize Llama3 client: {e}")
    llama_client = None

# Pydantic models for the requests
class TripGenerationRequest(BaseModel):
    destination: str
    duration: int
    start_date: str
    end_date: str
    group_type: str
    group_size: int
    style: str
    interests: List[str]
    budget: str
    family_context: str
    budget_context: str
    user_id: str
    temperature: float = 0.7
    max_tokens: int = 4000
    prompt_details: Dict[str, Any]

class Activity(BaseModel):
    name: str
    description: str
    startTime: str
    endTime: str
    location: str
    estimatedCost: float
    category: str
    bookingRequired: bool
    notes: Optional[str] = None

class DayPlan(BaseModel):
    dayNumber: int
    date: str
    activities: List[Activity]
    estimatedDayCost: float
    notes: Optional[str] = None

class DayRegenerationRequest(BaseModel):
    day_plan: DayPlan
    preferences: List[str]
    temperature: float = 0.7
    max_tokens: int = 4000

class SuggestionsRequest(BaseModel):
    query: str
    destination: str
    temperature: float = 0.7
    max_tokens: int = 1000

# YOUR EXISTING ENDPOINTS CAN STAY HERE
# Keep all your current trip_activities.py endpoints

# NEW LLAMA3-POWERED ENDPOINTS
@router.post("/generate-llama3")
async def generate_trip_with_llama3(request: TripGenerationRequest):
    """Generate a trip itinerary using local Llama3 model"""
    
    if not llama_client:
        raise HTTPException(
            status_code=503, 
            detail="Llama3 service is not available. Please check server configuration."
        )
    
    try:
        logger.info(f"Generating trip for {request.destination} ({request.duration} days)")
        
        # Build the prompt for Llama3
        prompt = build_trip_prompt(request)
        
        # Generate response using Llama3
        response = await llama_client.generate_response(
            prompt=prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )
        
        # Parse the JSON response
        try:
            trip_data = json.loads(response)
            return {"status": "success", "data": trip_data}
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Llama3 response as JSON: {e}")
            # Try to extract JSON from the response if it's wrapped in other text
            cleaned_response = extract_json_from_response(response)
            trip_data = json.loads(cleaned_response)
            return {"status": "success", "data": trip_data}
            
    except Exception as e:
        logger.error(f"Error generating trip: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/regenerate-day-llama3")
async def regenerate_day_with_llama3(request: DayRegenerationRequest):
    """Regenerate a specific day using local Llama3 model"""
    
    if not llama_client:
        raise HTTPException(status_code=503, detail="Llama3 service is not available")
    
    try:
        logger.info(f"Regenerating day {request.day_plan.dayNumber}")
        
        # Build prompt for day regeneration
        prompt = build_day_regeneration_prompt(request)
        
        # Generate response using Llama3
        response = await llama_client.generate_response(
            prompt=prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )
        
        # Parse the JSON response
        try:
            day_data = json.loads(response)
            return {"status": "success", "data": day_data}
        except json.JSONDecodeError:
            cleaned_response = extract_json_from_response(response)
            day_data = json.loads(cleaned_response)
            return {"status": "success", "data": day_data}
            
    except Exception as e:
        logger.error(f"Error regenerating day: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/suggestions-llama3")
async def get_suggestions_with_llama3(request: SuggestionsRequest):
    """Get travel suggestions using local Llama3 model"""
    
    if not llama_client:
        raise HTTPException(status_code=503, detail="Llama3 service is not available")
    
    try:
        logger.info(f"Getting suggestions for '{request.query}' in {request.destination}")
        
        # Build prompt for suggestions
        prompt = build_suggestions_prompt(request)
        
        # Generate response using Llama3
        response = await llama_client.generate_response(
            prompt=prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )
        
        # Parse the JSON response
        try:
            suggestions_data = json.loads(response)
            return {"status": "success", "suggestions": suggestions_data.get("suggestions", [])}
        except json.JSONDecodeError:
            cleaned_response = extract_json_from_response(response)
            suggestions_data = json.loads(cleaned_response)
            return {"status": "success", "suggestions": suggestions_data.get("suggestions", [])}
            
    except Exception as e:
        logger.error(f"Error getting suggestions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/llama3-health")
async def check_llama3_health():
    """Check if Llama3 service is healthy"""
    
    if not llama_client:
        return {
            "status": "unhealthy",
            "message": "Llama3 client not initialized",
            "provider": config.LLAMA3_CLIENT_TYPE
        }
    
    try:
        # Test with a simple prompt
        test_response = await llama_client.generate_response(
            prompt="Respond with just the word 'healthy'",
            max_tokens=10,
            temperature=0.1
        )
        
        return {
            "status": "healthy",
            "message": "Llama3 service is responding",
            "provider": config.LLAMA3_CLIENT_TYPE,
            "test_response": test_response.strip()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": f"Llama3 service error: {str(e)}",
            "provider": config.LLAMA3_CLIENT_TYPE
        }

# Helper functions for prompt building
def build_trip_prompt(request: TripGenerationRequest) -> str:
    """Build the prompt for trip generation"""
    
    prompt = f"""You are an expert travel planner. Create a detailed, practical {request.duration}-day trip itinerary for {request.destination}.

Details:
- Style: {request.style} ({request.prompt_details.get('style_description', '')})
- Group: {request.group_type} ({request.group_size} people)
- Start: {request.prompt_details.get('formatted_start_date', request.start_date)}
- {request.family_context}
- {request.budget_context}
- Interests: {', '.join(request.interests)}

Return ONLY valid JSON in this exact format:
{{
  "destination": "{request.destination}",
  "startDate": "{request.start_date}",
  "endDate": "{request.end_date}",
  "dailyItinerary": [
    {{
      "dayNumber": 1,
      "date": "{request.start_date}",
      "activities": [
        {{
          "name": "Activity Name",
          "description": "Why this is perfect for your trip",
          "startTime": "09:00",
          "endTime": "11:00",
          "location": "Specific address or landmark",
          "estimatedCost": 25.0,
          "category": "sightseeing",
          "bookingRequired": false,
          "notes": "Helpful tips"
        }}
      ],
      "estimatedDayCost": 150.0,
      "notes": "Day summary or tips"
    }}
  ],
  "estimatedTotalCost": 800.0,
  "recommendations": [
    {{
      "type": "restaurant",
      "title": "Restaurant Name",
      "description": "Why recommended",
      "estimatedCost": 45.0,
      "bookingURL": null,
      "priority": 1
    }}
  ]
}}

Use these categories: sightseeing, dining, entertainment, shopping, outdoor, cultural, relaxation, transport
Use these recommendation types: restaurant, hotel, attraction, transport, shopping, general

Important: Return ONLY the JSON, no additional text or explanations."""

    return prompt

def build_day_regeneration_prompt(request: DayRegenerationRequest) -> str:
    """Build the prompt for day regeneration"""
    
    current_activities = [
        f"- {activity.name} ({activity.startTime}-{activity.endTime})"
        for activity in request.day_plan.activities
    ]
    
    prompt = f"""You are an expert travel planner. Regenerate day {request.day_plan.dayNumber} with the following preferences:

Current activities:
{chr(10).join(current_activities)}

User preferences for changes:
{', '.join(request.preferences)}

Return ONLY valid JSON in this exact format:
{{
  "dayNumber": {request.day_plan.dayNumber},
  "date": "{request.day_plan.date}",
  "activities": [
    {{
      "name": "Activity Name",
      "description": "Description",
      "startTime": "09:00",
      "endTime": "11:00",
      "location": "Location",
      "estimatedCost": 25.0,
      "category": "sightseeing",
      "bookingRequired": false,
      "notes": "Notes"
    }}
  ],
  "estimatedDayCost": 150.0,
  "notes": "Day notes"
}}

Important: Return ONLY the JSON, no additional text."""

    return prompt

def build_suggestions_prompt(request: SuggestionsRequest) -> str:
    """Build the prompt for suggestions"""
    
    prompt = f"""You are an expert travel advisor. Provide recommendations for "{request.query}" in {request.destination}.

Return ONLY valid JSON in this exact format:
{{
  "suggestions": [
    {{
      "type": "restaurant",
      "title": "Suggestion Title",
      "description": "Why this is recommended",
      "estimatedCost": 45.0,
      "bookingURL": null,
      "priority": 1
    }}
  ]
}}

Types: restaurant, hotel, attraction, transport, shopping, general
Priority: 1 (highest) to 3 (lowest)

Important: Return ONLY the JSON, no additional text."""

    return prompt

def extract_json_from_response(response: str) -> str:
    """Extract JSON from response that might contain additional text"""
    import re
    
    # Try to find JSON block in the response
    json_pattern = r'\{.*\}'
    matches = re.findall(json_pattern, response, re.DOTALL)
    
    if matches:
        return matches[0]
    
    # If no JSON block found, try to clean the response
    cleaned = response.strip()
    
    # Remove markdown code blocks if present
    if cleaned.startswith('```json'):
        cleaned = cleaned[7:]
    if cleaned.startswith('```'):
        cleaned = cleaned[3:]
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3]
    
    return cleaned.strip()