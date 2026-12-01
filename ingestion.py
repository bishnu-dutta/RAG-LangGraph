import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

"""
It assesses 4 documents because grade_documents simply loops over whatever list is in state["documents"], 
and our retriever is using LangChain's default limit of 4.
.as_retriever(search_kwargs={"k": 6}) ---> To change the default value of k
"""

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma_db",
    embedding_function=embeddings,
).as_retriever()


if __name__ == "__main__":
    urls = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
    ]

    docs = [
        UnstructuredLoader(
            web_url=url,
            chunking_strategy="basic",
            max_characters=1000,
        ).load()
        for url in urls
    ]
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250,
        chunk_overlap=0,
    )
    doc_splits = text_splitter.split_documents(docs_list)

    vectorstore = Chroma(
        collection_name="rag-chroma",
        embedding_function=embeddings,
        persist_directory="./.chroma_db",
    )

    batch_size = 80
    for i in range(0, len(doc_splits), batch_size):
        batch = doc_splits[i : i + batch_size]
        vectorstore.add_documents(batch)
        if i + batch_size < len(doc_splits):
            time.sleep(62)

    print("Done! Total in Chroma:", vectorstore._collection.count())
