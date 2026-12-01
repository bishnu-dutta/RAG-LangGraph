from typing import Any
from graph.chains.generation import generation_chain
from graph.state import GraphState
from dotenv import load_dotenv

load_dotenv()


def generate(state: GraphState) -> dict[str, Any]:
    print("-----GENERATE-----")
    question = state["questions"]
    documents = state["documents"]

    generation = generation_chain.invoke({"context": documents, "question": question})
    return {"documents": documents, "questions": question, "generation": generation}
