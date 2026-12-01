from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from numba import LiteralTypingError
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


class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        description="Given a user question choose to route it to web search or a vectorstore"
    )


structured_llm_router = llm.with_structured_output(RouteQuery)

system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

question_router = route_prompt | structured_llm_router
