from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import os
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv

load_dotenv()

pdf_path = Path(__file__).parent / "12100122051_AmitMondalCN.pdf"

# load the pdf
loader = PyPDFLoader(file_path=pdf_path)

# gives access of the document and give page wise break down of the pdf
docs = loader.load()
print(docs[0])

# using text-splitter for chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200 #we are using overlapping to maintain the context of the previous page
)

split_docs = text_splitter.split_documents(documents=docs)

# embedding
apikey = os.getenv("OPENAI_API_KEY")
embedder = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=apikey
)

# creating the connection of vector database to store the embeddings
# to run docker service : docker compose -y docker-compose.db.yml up

vector_store = QdrantVectorStore.from_documents(
    documents=[],
    url="http://localhost:6333",
    collection_name="learning langchain",
    embedding=embedder
)

# putting the data into the vector store
vector_store.add_documents(
    documents=split_docs
)
print("Injection done")



