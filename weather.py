from mcp.server.fastmcp import FastMCP
import httpx

mcp = FastMCP("Weather")

@mcp.tool()
async def get_weather(city: str) -> str:
    """Get the current weather for a given city using Open-Meteo (free, no API key needed)"""
    # First get latitude/longitude for the city
    geocode_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
    async with httpx.AsyncClient() as client:
        geo_response = await client.get(geocode_url)
        geo_data = geo_response.json()

    if not geo_data.get("results"):
        return f"Could not find city: {city}"

    result = geo_data["results"][0]
    lat = result["latitude"]
    lon = result["longitude"]
    name = result["name"]
    country = result.get("country", "")

    # Now get weather
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,windspeed_10m,weathercode"
        f"&temperature_unit=celsius"
    )
    async with httpx.AsyncClient() as client:
        weather_response = await client.get(weather_url)
        weather_data = weather_response.json()

    current = weather_data["current"]
    temp = current["temperature_2m"]
    wind = current["windspeed_10m"]

    return (
        f"Weather in {name}, {country}:\n"
        f"  Temperature: {temp}°C\n"
        f"  Wind Speed: {wind} km/h"
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")
