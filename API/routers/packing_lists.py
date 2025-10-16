# TraviqueBackend/api/routes/packing_lists.py
# FastAPI Packing List Generation Endpoints
# June 21, 2025

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import logging
from datetime import datetime
from llama3_client import create_llama3_client, BaseLlama3Client
from config import get_config

# Create router with clean prefix
router = APIRouter(prefix="/api/packing", tags=["packing"])

# Set up logging
logger = logging.getLogger(__name__)

config = get_config()
try:
    llama_client: BaseLlama3Client = create_llama3_client(
        client_type=config.LLAMA3_CLIENT_TYPE,
        **config.get_llama3_client_config()
    )
    logger.info(f"Initialized {config.LLAMA3_CLIENT_TYPE} Llama3 client for packing")
except Exception as e:
    logger.error(f"Failed to initialize Llama3 client for packing: {e}")
    llama_client = None


@router.post("/generate-llama3")
async def generate_packing_list(request: dict):
    """
    Generate AI-powered packing list using local Llama3
    
    Expected request format:
    {
        "destination": "Paris, France",
        "duration": 5,
        "start_date": "2025-06-25",
        "end_date": "2025-06-30",
        "season": "summer",
        "weather": {
            "high_temp": 25,
            "low_temp": 15,
            "precipitation": "moderate",
            "conditions": ["sunny", "partly cloudy"]
        },
        "group_type": "Solo",
        "style": "Moderate",
        "activities": ["sightseeing", "museums", "dining"],
        "special_requirements": ["business dinner"],
        "user_id": "user123"
    }
    """
    try:
        # Extract request data with defaults
        destination = request.get("destination", "")
        duration = request.get("duration", 3)
        season = request.get("season", "spring")
        weather = request.get("weather", {})
        group_type = request.get("group_type", "Solo")
        style = request.get("style", "Moderate")
        activities = request.get("activities", [])
        special_requirements = request.get("special_requirements", [])
        context = request.get("context", {})
        
        logger.info(f"Generating packing list for {destination}, {duration} days, {season}")
        
        # Build comprehensive prompt for Llama3
        prompt = build_packing_prompt(
            destination=destination,
            duration=duration,
            season=season,
            weather=weather,
            group_type=group_type,
            style=style,
            activities=activities,
            special_requirements=special_requirements,
            context=context
        )
        
        # Get generation parameters
        temperature = request.get("temperature", 0.7)
        max_tokens = request.get("max_tokens", 3000)
        
        # Generate with Llama3 (you'll need to implement this based on your existing setup)
        llama_response = await generate_with_llama3(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Parse and structure the response
        packing_data = parse_packing_response(llama_response, destination, season)
        
        logger.info(f"Successfully generated packing list with {len(packing_data.get('categories', []))} categories")
        
        return {
            "success": True,
            "data": packing_data,
            "metadata": {
                "model": "llama3:8b",
                "destination": destination,
                "duration": duration,
                "season": season,
                "generated_at": datetime.now().isoformat(),
                "total_categories": len(packing_data.get('categories', [])),
                "total_items": sum(len(cat.get('items', [])) for cat in packing_data.get('categories', []))
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating packing list: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Packing generation failed: {str(e)}")


@router.get("/health")
async def packing_health_check():
    """
    Health check endpoint for packing service
    """
    return {
        "status": "healthy",
        "service": "packing_lists",
        "timestamp": datetime.now().isoformat(),
        "features": ["llama3_generation", "weather_integration", "activity_analysis"]
    }


def build_packing_prompt(destination: str, duration: int, season: str, weather: dict, 
                        group_type: str, style: str, activities: List[str], 
                        special_requirements: List[str], context: dict) -> str:
    """
    Build a comprehensive prompt for packing list generation
    """
    
    # Weather context
    weather_desc = context.get("weather_description", f"{season} weather")
    high_temp = weather.get("high_temp", 20)
    low_temp = weather.get("low_temp", 10)
    precipitation = weather.get("precipitation", "moderate")
    conditions = weather.get("conditions", ["partly cloudy"])
    
    # Activities context
    activities_text = "general sightseeing and tourism"
    if activities:
        activities_text = ", ".join(activities)
    
    # Special requirements
    special_text = ""
    if special_requirements:
        special_text = f"\nSpecial requirements: {', '.join(special_requirements)}"
    
    # Style context
    style_guidance = {
        "Relax": "Focus on comfort and casual items, fewer formal pieces",
        "Moderate": "Balance of casual and smart-casual items",
        "Adventure": "Emphasize practical, durable items for active pursuits"
    }.get(style, "Balanced approach to packing")

    prompt = f"""Create a comprehensive packing list for a {duration}-day trip to {destination}.

TRIP DETAILS:
- Destination: {destination}
- Duration: {duration} days
- Season: {season}
- Weather: {weather_desc} (temperatures {low_temp}°C to {high_temp}°C, {precipitation} precipitation)
- Conditions: {', '.join(conditions)}
- Travel group: {group_type}
- Travel style: {style} ({style_guidance})
- Activities: {activities_text}{special_text}

PACKING REQUIREMENTS:
1. Organize items into logical categories (Clothing, Footwear, Toiletries, Electronics, Documents, Health & Safety, Weather Protection, Activity Gear, Comfort Items)
2. Consider weather conditions and temperatures carefully
3. Include activity-specific items based on planned activities
4. Suggest appropriate quantities based on trip duration and laundry availability
5. Prioritize items: 1=essential (must have), 2=recommended (should have), 3=optional (nice to have)
6. Provide clear reasons for recommendations
7. Include practical packing tips

Return ONLY valid JSON in this exact format:
{{
  "categories": [
    {{
      "name": "Clothing",
      "icon": "tshirt",
      "priority": 1,
      "items": [
        {{
          "name": "T-shirts",
          "reason": "Comfortable for daily wear in {season} weather, versatile for most activities",
          "quantity": 3,
          "priority": 1,
          "weather_dependent": true,
          "activity_dependent": false,
          "category": "Clothing"
        }},
        {{
          "name": "Jeans",
          "reason": "Durable pants suitable for walking and casual dining",
          "quantity": 2,
          "priority": 1,
          "weather_dependent": false,
          "activity_dependent": false,
          "category": "Clothing"
        }}
      ]
    }},
    {{
      "name": "Toiletries",
      "icon": "drop",
      "priority": 1,
      "items": [
        {{
          "name": "Toothbrush",
          "reason": "Essential daily hygiene item",
          "quantity": 1,
          "priority": 1,
          "weather_dependent": false,
          "activity_dependent": false,
          "category": "Toiletries"
        }}
      ]
    }}
  ],
  "metadata": {{
    "destination": "{destination}",
    "season": "{season}",
    "total_weight": "Moderate",
    "packing_tips": [
      "Roll clothes instead of folding to save 30% more space",
      "Pack one extra day of clothing for unexpected delays",
      "Use packing cubes for organization and easy access",
      "Keep important documents in carry-on luggage",
      "Pack heavy items at the bottom of your suitcase for better balance"
    ]
  }}
}}

CATEGORY GUIDELINES:
- Clothing: Base layers, outer layers, undergarments, sleepwear
- Footwear: Walking shoes, dress shoes, activity-specific footwear
- Toiletries: Hygiene items, skincare, medications, first aid
- Electronics: Chargers, adapters, entertainment devices, cables
- Documents: Passport, tickets, insurance, emergency contacts
- Health & Safety: Medications, sunscreen, insect repellent, masks
- Weather Protection: Rain gear, sun protection, warm layers
- Activity Gear: Sport equipment, special clothing, accessories
- Comfort Items: Travel pillow, entertainment, snacks

SPECIFIC CONSIDERATIONS:
- {season} season in {destination}
- Temperature range: {low_temp}°C to {high_temp}°C
- {precipitation} precipitation expected
- Activities: {activities_text}
- Trip length: {duration} days
- Travel style: {style}
- Weather conditions: {', '.join(conditions)}

Provide practical, destination-specific recommendations with clear reasoning for each item."""

    return prompt


async def generate_with_llama3(prompt: str, temperature: float, max_tokens: int) -> str:
    """
    Generate response using Llama3 - matches the implementation from trip_activities.py
    """
    if not llama_client:
        raise HTTPException(
            status_code=503, 
            detail="Llama3 service is not available. Please check server configuration."
        )
    
    try:
        response = await llama_client.generate_response(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return response
    except Exception as e:
        logger.error(f"Error calling Llama3: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Llama3 generation failed: {str(e)}")
    


    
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

def parse_packing_response(llama_response: str, destination: str, season: str) -> dict:
    """
    Parse and validate the Llama3 packing response
    """
    try:
        # Extract JSON from response
        json_start = llama_response.find('{')
        json_end = llama_response.rfind('}') + 1
        
        if json_start == -1 or json_end == 0:
            logger.warning("No JSON found in Llama3 response, using fallback")
            return get_fallback_packing_list(destination, season)
        
        json_str = llama_response[json_start:json_end]
        packing_data = json.loads(json_str)
        
        # Validate and enhance the structure
        if "categories" not in packing_data:
            logger.warning("No categories found in response, using fallback")
            return get_fallback_packing_list(destination, season)
        
        # Ensure metadata exists
        if "metadata" not in packing_data:
            packing_data["metadata"] = {}
        
        # Set default metadata values
        metadata = packing_data["metadata"]
        metadata.setdefault("destination", destination)
        metadata.setdefault("season", season)
        metadata.setdefault("total_weight", "Moderate")
        metadata.setdefault("packing_tips", get_default_packing_tips())
        
        # Validate and enhance categories structure
        for category in packing_data["categories"]:
            category.setdefault("icon", get_category_icon(category.get("name", "")))
            category.setdefault("priority", 2)
            
            for item in category.get("items", []):
                item.setdefault("priority", 2)
                item.setdefault("quantity", 1)
                item.setdefault("weather_dependent", False)
                item.setdefault("activity_dependent", False)
                item.setdefault("reason", "Recommended for your trip")
                item.setdefault("category", category.get("name", "General"))
        
        logger.info("Successfully parsed packing response")
        return packing_data
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        return get_fallback_packing_list(destination, season)
    except Exception as e:
        logger.error(f"Error parsing packing response: {e}")
        return get_fallback_packing_list(destination, season)


def get_category_icon(category_name: str) -> str:
    """
    Get appropriate SF Symbol icon for category
    """
    icons = {
        "clothing": "tshirt",
        "footwear": "shoe",
        "shoes": "shoe",
        "toiletries": "drop",
        "toiletry": "drop",
        "electronics": "iphone",
        "electronic": "iphone",
        "documents": "doc.text",
        "document": "doc.text",
        "health": "cross.case",
        "safety": "shield",
        "weather": "cloud.rain",
        "protection": "umbrella",
        "activity": "figure.walk",
        "gear": "backpack",
        "comfort": "bed.double",
        "sunscreen": "sun.max",
        "pillow": "bed.double",
        "passport": "doc.text"
    }
    
    category_lower = category_name.lower()
    for key, icon in icons.items():
        if key in category_lower:
            return icon
    
    return "cube.box"  # Default icon


def get_default_packing_tips() -> List[str]:
    """
    Get default packing tips if none provided by AI
    """
    return [
        "Roll clothes instead of folding to save 30% more space",
        "Pack one extra day of clothing for unexpected delays",
        "Use packing cubes for organization and easy access",
        "Keep important documents in your carry-on bag",
        "Pack heavy items at the bottom of your suitcase for better balance",
        "Leave some space in your luggage for souvenirs",
        "Pack a small first aid kit with basic medications"
    ]


def get_fallback_packing_list(destination: str, season: str) -> dict:
    """
    Fallback packing list if AI generation fails
    """
    logger.info(f"Using fallback packing list for {destination}, {season}")
    
    # Basic clothing based on season
    clothing_items = []
    
    if season.lower() in ["winter", "cold"]:
        clothing_items = [
            {"name": "Warm Jacket", "reason": "Essential for cold weather", "quantity": 1, "priority": 1},
            {"name": "Sweaters", "reason": "Layering for warmth", "quantity": 2, "priority": 1},
            {"name": "Long Pants", "reason": "Protection from cold", "quantity": 3, "priority": 1},
            {"name": "Thermal Underwear", "reason": "Base layer warmth", "quantity": 2, "priority": 2}
        ]
    elif season.lower() in ["summer", "hot"]:
        clothing_items = [
            {"name": "T-shirts", "reason": "Lightweight and breathable", "quantity": 4, "priority": 1},
            {"name": "Shorts", "reason": "Cool and comfortable", "quantity": 3, "priority": 1},
            {"name": "Light Jacket", "reason": "Air conditioning or cool evenings", "quantity": 1, "priority": 2},
            {"name": "Sundress", "reason": "Versatile and cool", "quantity": 2, "priority": 2}
        ]
    else:  # spring/fall
        clothing_items = [
            {"name": "T-shirts", "reason": "Versatile base layer", "quantity": 3, "priority": 1},
            {"name": "Light Jacket", "reason": "Perfect for mild temperatures", "quantity": 1, "priority": 1},
            {"name": "Jeans", "reason": "Durable and comfortable", "quantity": 2, "priority": 1},
            {"name": "Long Sleeve Shirts", "reason": "Layering option", "quantity": 2, "priority": 2}
        ]
    
    # Add common items
    common_items = [
        {"name": "Underwear", "reason": "Essential daily items", "quantity": 5, "priority": 1},
        {"name": "Socks", "reason": "Keep feet comfortable", "quantity": 5, "priority": 1},
        {"name": "Pajamas", "reason": "Comfortable sleepwear", "quantity": 2, "priority": 2}
    ]
    
    # Enhance items with default properties
    all_clothing = clothing_items + common_items
    for item in all_clothing:
        item.update({
            "weather_dependent": True,
            "activity_dependent": False,
            "category": "Clothing"
        })
    
    return {
        "categories": [
            {
                "name": "Clothing",
                "icon": "tshirt",
                "priority": 1,
                "items": all_clothing
            },
            {
                "name": "Toiletries",
                "icon": "drop",
                "priority": 1,
                "items": [
                    {
                        "name": "Toothbrush",
                        "reason": "Essential hygiene item",
                        "quantity": 1,
                        "priority": 1,
                        "weather_dependent": False,
                        "activity_dependent": False,
                        "category": "Toiletries"
                    },
                    {
                        "name": "Toothpaste",
                        "reason": "Essential hygiene item",
                        "quantity": 1,
                        "priority": 1,
                        "weather_dependent": False,
                        "activity_dependent": False,
                        "category": "Toiletries"
                    },
                    {
                        "name": "Shampoo",
                        "reason": "Hair care essential",
                        "quantity": 1,
                        "priority": 1,
                        "weather_dependent": False,
                        "activity_dependent": False,
                        "category": "Toiletries"
                    }
                ]
            },
            {
                "name": "Documents",
                "icon": "doc.text",
                "priority": 1,
                "items": [
                    {
                        "name": "Passport",
                        "reason": "Required for travel",
                        "quantity": 1,
                        "priority": 1,
                        "weather_dependent": False,
                        "activity_dependent": False,
                        "category": "Documents"
                    },
                    {
                        "name": "Travel Insurance",
                        "reason": "Protection for unexpected events",
                        "quantity": 1,
                        "priority": 1,
                        "weather_dependent": False,
                        "activity_dependent": False,
                        "category": "Documents"
                    }
                ]
            }
        ],
        "metadata": {
            "destination": destination,
            "season": season,
            "total_weight": "Light",
            "packing_tips": get_default_packing_tips()
        }
    }