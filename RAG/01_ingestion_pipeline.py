import os
import shutil
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    """Load documents from the specified directory."""

    ## Check if the directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist.")
    
    loader = DirectoryLoader(docs_path, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()

    if len(documents) == 0:
        raise ValueError(f"No documents found in the directory {docs_path}.")
    
    for i, doc in enumerate(documents): # Print first 2 documents for verification
        print(f"Document {i+1}: {doc.metadata['source']} (Length: {len(doc.page_content)} characters)")

    return documents

def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    """Split documents into smaller chunks."""
    print("Splitting documents into chunks of size", chunk_size, "with overlap", chunk_overlap)

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    docs = text_splitter.split_documents(documents)
    
    if len(docs) == 0:
        raise ValueError("No document chunks were created after splitting.")
    
    for i, doc in enumerate(docs[:2]): # Print first 2 chunks for verification
        print(f"\n ---  Chunk {i+1} --- ")
        print(f"Chunk {i+1}: (Length: {len(doc.page_content)} characters)")
        print(doc.page_content[:200] + "...")  # Print first 200 characters of the chunk

    return docs

def create_vector_embedings(docs, directory_to_persist="db/chroma_db"):
    """Create vector embeddings and persist them."""
    print("Creating vector embeddings and persisting to", directory_to_persist)

    embedding_llm_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("Creating Chroma vector database...")
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding_llm_model,
        persist_directory=directory_to_persist,
        collection_metadata={"hnsw:space":"cosine"}
    )
    print("Finished creating Chroma vector database.")

    print("Vector embeddings created and persisted successfully.")

    return vectordb

def main():
    print ("---- RAG Document Ingestion Pipeline ----")
    persisted_directory = "db/chroma_db"

    if os.path.exists(persisted_directory):
        print(f"Removing existing persisted directory at {persisted_directory}...")
        shutil.rmtree(persisted_directory)
        print("Existing persisted directory removed.")

    ##Step 1: Load Documents
    document = load_documents(docs_path="docs")

    ##Step 2: Split Documents
    docs = split_documents(document, chunk_size=1000, chunk_overlap=0)

    ##Step 3: Create Vector Embeddings
    vectordb = create_vector_embedings(docs, directory_to_persist=persisted_directory)

    return vectordb

if __name__ == "__main__":
    main()

