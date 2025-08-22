from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
# for user retrieval
# to test this, I have to comment out the vector db store part

load_dotenv()

# embedding
apikey = os.getenv("OPENAI_API_KEY")
embedder = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=apikey
)

retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning langchain",
    embedding=embedder
)

search_result = retriever.similarity_search(
    query="what is star topology?"
)

print(search_result)


# now I can feed this context to the LLM to chat with the pdf