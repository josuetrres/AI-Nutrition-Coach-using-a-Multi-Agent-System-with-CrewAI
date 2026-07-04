import os
from openai import OpenAI
import yaml
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from src.tools import (
    extract_ingredients, 
    filter_ingredients, 
    filter_based_on_restrictions,
    analyze_image,   
    generate_recipe_suggestions
)
from src.models import RecipeSuggestionOutput, NutrientAnalysisOutput 
from dotenv import load_dotenv

load_dotenv()

llm = LLM(
    model=f"openai/{os.getenv('MODEL_NAME', 'Qwen/Qwen3.5-9B:together')}",
    api_key= os.getenv("OPENAI_API_KEY"),
    base_url= os.getenv("OPENAI_API_BASE"),
)


# Get the absolute path to the config directory
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "config")

@CrewBase
class BaseNourishBotCrew:
    agents_config_path = os.path.join(CONFIG_DIR, 'agents.yaml')
    tasks_config_path = os.path.join(CONFIG_DIR, 'tasks.yaml')
    
    def __init__(self, image_data, dietary_restrictions: str = None):
        self.image_data = image_data
        self.dietary_restrictions = dietary_restrictions

        with open(self.agents_config_path, 'r') as f:
            self.agents_config = yaml.safe_load(f)
        
        with open(self.tasks_config_path, 'r') as f:
            self.tasks_config = yaml.safe_load(f)

    @agent
    def ingredient_detection_agent(self) -> Agent:
        tools = [
            extract_ingredients,
            filter_ingredients
        ]
        return Agent(
            config=self.agents_config['ingredient_detection_agent'],
            tools=tools,
            allow_delegation=False,
            max_iter=5,
            verbose=True,
            llm=llm
        )

    @agent
    def dietary_filtering_agent(self) -> Agent:
        tools = [
            filter_based_on_restrictions
        ]
        return Agent(
            config=self.agents_config['dietary_filtering_agent'],
            tools=tools,
            allow_delegation=False,
            max_iter=6,
            verbose=True,
            llm=llm 
        )

    @agent
    def nutrient_analysis_agent(self) -> Agent:
        tools = [
            analyze_image
        ]
        return Agent(
            config=self.agents_config['nutrient_analysis_agent'],
            tools=tools,
            allow_delegation=False,
            max_iter=4,
            verbose=True,
            llm=llm 
        )

    @agent
    def recipe_suggestion_agent(self) -> Agent:
        tools = [
            generate_recipe_suggestions
        ]
        return Agent(
            config=self.agents_config['recipe_suggestion_agent'],
            tools=tools,
            allow_delegation=False,
            verbose=True,
            llm=llm     
        )

    @task
    def ingredient_detection_task(self) -> Task:
        task_config = self.tasks_config['ingredient_detection_task']

        return Task(
            description=task_config['description'],
            agent=self.ingredient_detection_agent(),
            expected_output=task_config['expected_output']
        )

    @task
    def dietary_filtering_task(self) -> Task:
        task_config = self.tasks_config['dietary_filtering_task']

        return Task(
            description=task_config['description'],
            agent=self.dietary_filtering_agent(),
            depends_on=['ingredient_detection_task'],
            input_data=lambda outputs: {
                'ingredients': outputs['ingredient_detection_task'],
                'dietary_restrictions': self.dietary_restrictions
            },
            expected_output=task_config['expected_output']
        )

    @task
    def nutrient_analysis_task(self) -> Task:
        task_config = self.tasks_config['nutrient_analysis_task']

        return Task(
            description=task_config['description'],
            agent=self.nutrient_analysis_agent(),
            expected_output=task_config['expected_output'],
            output_json=NutrientAnalysisOutput
        )

    @task
    def recipe_suggestion_task(self) -> Task:
        task_config = self.tasks_config['recipe_suggestion_task']

        return Task(
            description=task_config['description'],
            agent=self.recipe_suggestion_agent(),
            depends_on=['dietary_filtering_task'],
            input_data=lambda outputs: {
                'filtered_ingredients': outputs['dietary_filtering_task']
            },
            expected_output=task_config['expected_output'],
            output_json=RecipeSuggestionOutput
        )


@CrewBase
class NourishBotRecipeCrew(BaseNourishBotCrew):

    @crew
    def crew(self) -> Crew:
        tasks = [
            self.ingredient_detection_task(),
            self.dietary_filtering_task(),
            self.recipe_suggestion_task()
        ]

        agents = [
            self.ingredient_detection_agent(),
            self.dietary_filtering_agent(),
            self.recipe_suggestion_agent()
        ]

        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True
        )


@CrewBase
class NourishBotAnalysisCrew(BaseNourishBotCrew):

    @crew
    def crew(self) -> Crew:
        tasks = [
            self.nutrient_analysis_task(),
        ]

        agents = [
            self.nutrient_analysis_agent(),
        ]

        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True
        )
