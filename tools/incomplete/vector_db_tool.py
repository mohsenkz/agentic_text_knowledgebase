# In a new file, e.g., vector_db_tool.py
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, List

# Assuming you have these other modules
from vector_db_client import VectorDBClient
from knowledge_base_agentic.utils.embedding_generator_util import EmbeddingGenerator


class VectorDBToolInput(BaseModel):
    text_chunks: List[str] = Field(
        ..., description="The list of clean text chunks to be embedded and stored."
    )
    metadata: List[dict] = Field(
        ..., description="A list of metadata dictionaries, one for each text chunk."
    )


class VectorDBTool(BaseTool):
    name: str = "Knowledge Base Storage Tool"
    description: str = (
        "Embeds and saves text chunks and their metadata into the permanent vector database."
    )
    args_schema: Type[BaseModel] = VectorDBToolInput
    db_client: VectorDBClient = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Initialize the client when the tool is created
        embedder = EmbeddingGenerator()
        self.db_client = VectorDBClient(
            collection_name="medical_knowledge_base", embedder=embedder
        )

    def _run(self, text_chunks: List[str], metadata: List[dict]) -> str:
        if not text_chunks:
            return "Error: No text chunks provided to save."
        try:
            # Generate embeddings
            embeddings = self.db_client.embedder.create(text_chunks)

            # Create unique IDs
            ids = [
                f"{meta.get('doi', 'unknown')}_chunk_{meta.get('chunk_num', i)}"
                for i, meta in enumerate(metadata)
            ]

            # Add to the database
            self.db_client.add_documents(
                docs=text_chunks, embeddings=embeddings, metadatas=metadata, ids=ids
            )
            return (
                f"Successfully saved {len(text_chunks)} chunks to the knowledge base."
            )
        except Exception as e:
            return f"Error: Failed to save chunks to the database. Reason: {e}"


# vector_db_tool.py

import chromadb
from pydantic import BaseModel, Field
from crewai_tools import BaseTool
from typing import Type, List, Dict, Any

# We assume you have your EmbeddingGenerator in a separate file as we designed before.
# This tool depends on it to create the vectors.
from knowledge_base_agentic.utils.embedding_generator_util import EmbeddingGenerator


class VectorDBToolInput(BaseModel):
    """Input model for the VectorDBTool. The agent will need to provide these arguments."""

    text_chunks: List[str] = Field(
        ..., description="The list of clean text chunks to be embedded and stored."
    )
    metadatas: List[Dict[str, Any]] = Field(
        ...,
        description="A list of metadata dictionaries, one for each text chunk. Must include a 'doi' key.",
    )


class VectorDBTool(BaseTool):
    name: str = "Knowledge Base Storage Tool"
    description: str = (
        "Takes a list of text chunks and their corresponding metadata, generates embeddings for them, and saves everything into the permanent ChromaDB vector store."
    )
    args_schema: Type[BaseModel] = VectorDBToolInput

    # --- These are initialized once when the tool is created, not on every run ---
    db_client: chromadb.Collection = None
    embedder: EmbeddingGenerator = None

    def __init__(
        self,
        db_path: str = "./chroma_db",
        collection_name: str = "medical_knowledge_base",
        **kwargs,
    ):
        super().__init__(**kwargs)
        print("Initializing VectorDBTool...")
        # Initialize the embedding model
        self.embedder = EmbeddingGenerator()
        # Initialize the persistent ChromaDB client
        client = chromadb.PersistentClient(path=db_path)
        # Get or create the collection to store the data
        self.db_client = client.get_or_create_collection(name=collection_name)
        print("✅ VectorDBTool initialized and connected to ChromaDB.")

    def _run(self, text_chunks: List[str], metadatas: List[Dict[str, Any]]) -> str:
        """The core logic of the tool."""
        if not text_chunks:
            return "Error: No text chunks were provided to save."

        print(f"VectorDB Tool: Received {len(text_chunks)} chunks to process.")

        try:
            # 1. Generate embeddings for the provided text chunks
            print("   - Generating embeddings...")
            embeddings = self.embedder.create(text_chunks)

            # 2. Create unique IDs for each chunk to prevent duplicates
            ids = [
                f"{meta.get('doi', 'unknown_doi')}_chunk_{i}"
                for i, meta in enumerate(metadatas)
            ]

            # 3. Add the documents, embeddings, metadata, and IDs to the database
            print("   - Adding documents to ChromaDB collection...")
            self.db_client.add(
                embeddings=embeddings,
                documents=text_chunks,
                metadatas=metadatas,
                ids=ids,
            )

            success_message = f"Successfully embedded and saved {len(text_chunks)} text chunks to the knowledge base."
            print(f"   - {success_message}")
            return success_message

        except Exception as e:
            error_message = (
                f"Error: Failed to save chunks to the vector database. Reason: {e}"
            )
            print(f"   - {error_message}")
            return error_message
