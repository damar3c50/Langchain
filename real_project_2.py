import os 
from dotenv import load_dotenv
import requests
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
weather_api_key = os.getenv("WEATHER_API_KEY")
location_api_key = os.getenv("LOCATIONINFO_API_KEY")

llm = ChatOpenAI(temperature=0.0, model="gpt-4o-mini")

@tool
def get_current_date():
    """Return the current date in Western Indonesia Time (Asia/Jakarta)"""
    current_time = datetime.now(ZoneInfo("Asia/Jakarta"))
    return current_time.date().isoformat()

@tool
def get_next_date():
    """Get tomorrow's date in Western Indonesian Time (Asia/Jakarta)"""
    now = datetime.now(ZoneInfo("Asia/Jakarta"))
    tomorrow = now + timedelta(days=1)
    tomorrow_date = tomorrow.date()
    return tomorrow_date


@tool
def get_location_from_ip():
    """Get an approximate city, region, country, and coordinates from the public IP address"""
    try:
        response = requests.get("https://ipinfo.io/json",
                                params={
                                    "token": location_api_key
                                },
                                  timeout=15)
        data = response.json()

        return json.dumps({
            "city": data.get("city"),
            "region": data.get("region"),
            "country": data.get("country"),
            "location": data.get("loc")
        })
    except ValueError:
        return "ERROR: Failed to connect to Location API"
    except requests.exceptions.Timeout:
        return "Error: Location API request timed out"


@tool
def get_data_weather():
    """Get current weather data based on user's IP location"""
    try:
        # Get location from IP
        location = json.loads(get_location_from_ip.invoke({}))

        # Extract latitude and longitude
        latitude, longitude = location["location"].split(",")
        
        response = requests.get(f"https://api.weatherapi.com/v1/current.json",
                                params={
                                    "key": weather_api_key,
                                    "q": f"{latitude}, {longitude}"
                                },
                                timeout=15
                            )
        response.raise_for_status()
        data = response.json()

        return json.dumps({
            "last_updated": data["current"]["last_updated"],
            "temp_c": data["current"]["temp_c"],
            "temp_f": data["current"]["temp_f"],
            "wind_speed": data["current"]["wind_kph"],
            "humidity": data["current"]["humidity"],
            "feelslike_c": data["current"]["feelslike_c"],
            "feelslike_f": data["current"]["feelslike_f"],
            "will_it_rain": data['current']["will_it_rain"]       
            }, indent=4)

    except ValueError:
        return"ERROR: Failed to connect to Weather API"
    except requests.exceptions.RequestException as exc:
        return f"ERROR: Weather API request failed: {exc}"

@tool
def get_hourly_forecast_today_weather_data():
    """Get hourly weather forecasts for today based on the user's IP location."""
    try:
        # Get location from IP
        location = json.loads(get_location_from_ip.invoke({}))

        # Extract latitude and longitude
        latitude, longitude = location["location"].split(",")

        response = requests.get("https://api.weatherapi.com/v1/forecast.json",
                                params={
                                    "key":weather_api_key,
                                    "q": f"{latitude}, {longitude}",
                                    "dt": get_current_date.invoke({})
                                }, timeout=5)

        response.raise_for_status()
        data = response.json()
        
        hourly_data = data['forecast']['forecastday'][0]['hour']

        return json.dumps([{
            "time": hour["time"],
            "temp_c": hour["temp_c"], 
            "temp_f": hour["temp_f"],
            "wind_speed": hour["wind_kph"],
            "humidity": hour["humidity"],
            "feelslike_c": hour["feelslike_c"], 
            "feelslike_f": hour["feelslike_f"],
            "will_it_rain": hour["will_it_rain"]
        } for hour in hourly_data], indent = 4)
    
    except ValueError:
        return "ERROR: Failed to connect to Weather API"
    except requests.exceptions.RequestException as exc:
        return f"ERROR: Weather API request failed: {exc}"


@tool
def get_hourly_forecast_next_day_weather_data():
    """Get hourly weather forecasts for tomorrow based on the user's IP location."""
    try:
        # Get location from IP
        location = json.loads(get_location_from_ip.invoke({}))

        # Extract latitude and longitude
        latitude, longitude = location["location"].split(",")

        response = requests.get("https://api.weatherapi.com/v1/forecast.json",
                                params={
                                    "key":weather_api_key,
                                    "q": f"{latitude}, {longitude}",
                                    "dt": get_next_date.invoke({})
                                }, timeout=5)

        response.raise_for_status()
        data = response.json()

        hourly_data_next_date = data['forecast']['forecastday'][0]['hour']

        return json.dumps([{
            "time": hour["time"],
            "temp_c": hour["temp_c"], 
            "temp_f": hour["temp_f"],
            "wind_speed": hour["wind_kph"],
            "humidity": hour["humidity"],
            "feelslike_c": hour["feelslike_c"], 
            "feelslike_f": hour["feelslike_f"],
            "will_it_rain": hour["will_it_rain"]
        } for hour in hourly_data_next_date], indent = 4)
    
    except ValueError:
        return "ERROR: Failed to connect to Weather API"
    except requests.exceptions.RequestException as exc:
        return f"ERROR: Weather API request failed: {exc}"

tools = [
    get_data_weather,
    get_hourly_forecast_today_weather_data,
    get_hourly_forecast_next_day_weather_data
]

with open("/Users/admin/Desktop/AI Engineer/Langchain/system_prompt.txt", "r", encoding="utf-8") as file:
    system_prompt = file.read()

checkpointer = InMemorySaver()

agent_weather = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "agent_executor_lesson"
    }
}

while True:
    question = str(input('Question: '))
    agent_response = agent_weather.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    },
    config=config
    )
    print(agent_response["messages"][-1].content)