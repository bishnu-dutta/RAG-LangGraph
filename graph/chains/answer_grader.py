from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

rate_limiter = InMemoryRateLimiter(
    requests_per_second=4 / 60,  # 4 RPM (1 req every 15s, safely under 5 RPM)
    check_every_n_seconds=0.5,
    max_bucket_size=1,  # prevents bursting all requests at once
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite", thinking_level="minimal", rate_limiter=rate_limiter
)


class GradeAnswer(BaseModel):
    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeAnswer)

system = """You are a grader assessing whether an answer addresses / resolves a question \n 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structured_llm_grader
