import os
from fileinput import filename
from pathlib import Path

import path
import pytest
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference, context_precision, LLMContextRecall, Faithfulness

#user input--> query
#response --> response
#reference---> ground truth
#retrived content--> Top k retrieved docs

response = requests.post(url='https://rahulshettyacademy.com/rag-llm/ask',
                         json={"question":"How many articles are there in the Selenium webdriver python course?",
                               "chat_history":[] }).json()
print(response)


@pytest.mark.asyncio
async def  test_context_precision():
    os.environ["OPENAI_API_KEY"] = 'use openai api key here'
    llm = ChatOpenAI(model='gpt-oss-120b',temperature=0)
    langchain_llm = LangchainLLMWrapper(llm)
    context_precision = LLMContextPrecisionWithoutReference(llm =langchain_llm)
# feed data
    sample = SingleTurnSample(
        user_input="How many articles are there in python selenium webdriver",
        response="There are 23 articles in the course",
        retrieved_contexts=["Complete Understanding on Selenium Python API Methods with real time Scenarios on LIVE Websites\n\"Last but not least\" you can clear any Interview and can Lead Entire Selenium Python Projects from Design Stage\nThis course includes: \n17.5 hours on-demand video\nAssignments\n23 articles\n9 downloadable resources\nAccess on mobile and TV\nCertificate of completion\nRequirements",
                            "What you'll learn\n*By the end of this course, You will be Mastered on Selenium Webdriver with strong Core JAVA basics\n**You will gain the ability to design PAGEOBJECT, DATADRIVEN&HYBRID Automation FRAMEWORKS from scratch\n* InDepth understanding of real time Selenium CHALLENGES with 100+ examples\n*Complete knowledge on TestNG, MAVEN, ANT, JENKINS, LOG4J, CUCUMBER, HTML REPORTS, EXCEL API, GRID PARALLEL TESTING"]
    )


#score
    score = await context_precision.single_turn_ascore(sample)
    print(score)


LLMContextRecall
Faithfulness

def test_json_data(filename):
    project_directory = Path(__file__).parent.resolve()
    test_data = project_directory / 'test_data.csv'/filename()

#create object of class for that specific metric
#power of llm + method metric--> score
#feed data
#score

