from typing import TypedDict


class GraphState(TypedDict):
    """
    Represenst the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list fo documents

    """

    question: str
    generation: str
    web_search: str
    documents: list[str]
