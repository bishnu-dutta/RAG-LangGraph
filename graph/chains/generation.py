from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

rate_limiter = InMemoryRateLimiter(
    requests_per_second=4 / 60,  # 4 RPM (1 req every 15s, safely under 5 RPM)
    check_every_n_seconds=0.5,
    max_bucket_size=1,  # prevents bursting all requests at once
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite", thinking_level="minimal", rate_limiter=rate_limiter
)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "You are an assistant for question-answering tasks. "  # noqa: ISC004
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, just say that you don't know. "
            "Use three sentences maximum and keep the answer concise.\n"
            "Question: {question} \nContext: {context} \nAnswer:",
        )
    ]
)

generation_chain = prompt | llm | StrOutputParser()
