import os
import base64
import requests
from openai import OpenAI
from typing import List, Optional
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

@tool("extract_ingredients_from_image")
def extract_ingredients(image_input: str):
    """
    Extract ingredients from a food item image.

    :param image_input: The image file path (local) or URL (remote).
    :return: A list of ingredients extracted from the image.
    """
    if image_input.startswith("http"):
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.google.com/", 
            "Connection": "keep-alive"
        }
        response = requests.get(image_input, headers=headers)
        response.raise_for_status()
        image_bytes = response.content
    else:
        if not os.path.isfile(image_input):
            raise FileNotFoundError(f"Image not found: {image_input}")
        with open(image_input, "rb") as f:
            image_bytes = f.read()
    
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    chat_response = client.chat.completions.create(
        model="Qwen/Qwen3.5-9B:together",
        messages=[
            { 
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Return ONLY a comma-separated list of ingredients in this image. Do not explain. Do not include reasoning"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encoded_image}"
                        }
                    }
                ]
            }
        ],
        max_tokens=1000,
        temperature=0.2,
        top_p=0.9,
        presence_penalty=0.0,
        extra_body={"top_k": 10}
    )
    return chat_response.choices[0].message.content

@tool("filter_ingredients")
def filter_ingredients(raw_ingredients: str) -> List[str]:
    """
    Processes the raw ingredient data and filters out non-food items or noise.
    
    :param raw_ingredients: Raw ingredients as a string.
    :return: A list of cleaned and relevant ingredients.
    """
    ingredients = [ingredient.strip().lower() for ingredient in raw_ingredients.split(',') if ingredient.strip()]
    return ingredients

@tool("filter_based_on_restrictions")
def filter_based_on_restrictions(ingredients: List[str], dietary_restrictions: Optional[str] = None) -> List[str]:
    """
    Uses an LLM model to filter ingredients based on dietary restrictions.

    :param ingredients: List of ingredients.
    :param dietary_restrictions: Dietary restrictions (e.g., vegan, gluten-free). Defaults to None.
    :return: Filtered list of ingredients that comply with the dietary restrictions.
    """
    if not dietary_restrictions:
        return ingredients
        
    prompt = f"""
    You are an AI nutritionist specialized in dietary restrictions. 
    Given the following list of ingredients: {', '.join(ingredients)}, 
    and the dietary restriction: {dietary_restrictions}, 
    remove any ingredient that does not comply with this restriction (if no restricion return all ingredients). 
    Return only the compliant ingredients as a comma-separated list with no additional commentary.
    If all ingredients are compliant, return the whole list. Do not return an empty list unless every single item violates the restriction.

    """

    response = client.chat.completions.create(
        model="MiniMaxAI/MiniMax-M2.5:novita",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.2,
        top_p=0.9,
        presence_penalty=0.0,
        extra_body={"top_k": 10}
    )

    filtered = response.choices[0].message.content.strip().lower()
    filtered_list = [item.strip() for item in filtered.split(',') if item.strip()]
    return filtered_list

@tool("generate_recipe_suggestions")
def generate_recipe_suggestions(ingredients: List[str], dietary_restrictions: Optional[str] = None) -> List[str]:
    """
    Generates recipe suggestions based on the filtered ingredients and dietary restrictions.
    
    :param ingredients: List of ingredients.
    :param dietary_restrictions: Dietary restrictions (e.g., vegan, gluten-free). Defaults to None.
    :return: A list of recipe suggestions.
    """
    prompt = f"""
    You are a creative AI chef with a vast library of recipes from various cuisines. 
    Your task is to take the filtered list of ingredients: {ingredients} and suggest between 2 and 4 delicious recipes that fit the user’s dietary preferences: {dietary_restrictions if dietary_restrictions else 'None'}.
    You aim to inspire users with exciting meal ideas that are both healthy and easy to prepare.
    For each recipe, you MUST provide the information following this exact structure:
    1. **title**: A creative and appetizing name for the dish.
    2. **ingredients**: A list of strings containing the specific ingredients needed.
    3. **instructions**: Clear, step-by-step cooking directions in a single string.
    4. **calorie_estimate**: An estimated number of calories per serving (return only the number as an integer).
    IMPORTANT: You must return the recipes in a JSON format that matches the following structure:
    {{
        "recipes": [
            {{
                "title": "Recipe Name 1",
                "ingredients": ["ingredient A", "ingredient B"],
                "instructions": "Step 1: ... Step 2: ...",
                "calorie_estimate": 450
            }},
            ...
        ]
    }}
    """

    response = client.chat.completions.create(
        model="MiniMaxAI/MiniMax-M2.5:novita",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000,
        temperature=0.2,
        top_p=0.9,
        presence_penalty=0.0,
        extra_body={"top_k": 10}
    )

    return response.choices[0].message.content

@tool("analyze_nutritional_values_and_calories_of_the_dish_from_uploaded_image")
def analyze_image(image_input: str):
    """
    Provide a detailed nutrient breakdown and estimate the total calories of all ingredients from the uploaded image.
    
    :param image_input: The image file path (local) or URL (remote).
    :return: A string with nutrient breakdown (protein, carbs, fat, etc.) and estimated calorie information.
    """
    if image_input.startswith("http"):
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.google.com/", 
            "Connection": "keep-alive"
        }
        response = requests.get(image_input, headers=headers)
        response.raise_for_status()
        image_bytes = response.content
    else:
        if not os.path.isfile(image_input):
            raise FileNotFoundError(f"No file found at path: {image_input}")
        with open(image_input, "rb") as file:
            image_bytes = file.read()

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    assistant_prompt = """
    You are an expert nutritionist. Your task is to analyze the food items displayed in the image and provide a detailed nutritional assessment using the following format:
    1. **Identification**: List each identified food item clearly, one per line.
    2. **Portion Size & Calorie Estimation**: For each identified food item, specify the portion size and provide an estimated number of calories.
    3. **Total Calories**: Provide the total number of calories.
    4. **Nutrient Breakdown**: Protein, Carbohydrates, Fats, Vitamins, and Minerals.
    5. **Health Evaluation**: One paragraph.
    6. **Disclaimer**: Include exact nutritional disclaimer.
    """
    
    chat_response = client.chat.completions.create(
        model="Qwen/Qwen3.5-9B:together",
        messages=[
            { 
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{assistant_prompt}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}}
                ]
            }
        ],
        max_tokens=2000,
        temperature=0.2,
        top_p=0.9,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        extra_body={"top_k": 20}
    )
    return chat_response.choices[0].message.content