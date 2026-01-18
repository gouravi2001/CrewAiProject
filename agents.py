from crewai import Agent
from tools import yt_tool
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv
load_dotenv()
GROQ_API_KEY=os.getenv("GROQ_API_KEY")
llm=ChatGroq(groq_api_key=GROQ_API_KEY,model="llama-3.1-8b-instant")

# researcher from youtube video
blog_researcher=Agent(
    role="Blog Researcher from Youtube Videos",
    goal="Get the relevant video content for the topic{topic} from Yt channel",
    verbose=True,
    memory=True,
    backstory=(
        "Expert in understanding videos in AI data science, Machine learning and GEN AI and providing suggestion"
    ),
    llm=llm,
    tools=[],
    allow_delegation=True
)

## blog writer agent with YT tool
blog_writer=Agent(
    role='Blog writer',
    goal='Narrate compelling tech stories about the video {topic} from YT channel',
    verbose=True,
    memory=True,
    backstory=(
        "With a flair for simplifying complex topics, you craft"
        "engaging narratives that captivate and educate, bringing new"
        "discoveries to light in an accessible manner."
    ),
    llm=llm,
    tools=[yt_tool],
    allow_delegation=False
) 