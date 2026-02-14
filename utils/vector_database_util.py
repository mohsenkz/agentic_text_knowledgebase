import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Optional

# We import our EmbeddingGenerator to convert search queries into vectors
from knowledge_base.data.embedding_generator import EmbeddingGenerator


class VectorDBClient:
    # A client to interact with a ChromaDB vector database.
    # It handles storing text chunks and their embeddings, and performing similarity searches.

    def __init__(
        self,
        collection_name: str,
        embedder: EmbeddingGenerator,
        path: str = "./chroma_db",
    ):
        """
        Args:
            collection_name (str): The name of the collection to use within ChromaDB.
            embedder (EmbeddingGenerator): An instance of our EmbeddingGenerator class.
            path (str): The directory to persist the database to.
        """
        # Initialize a persistent client. Data will be saved to the specified path.
        self.client = chromadb.PersistentClient(path=path)

        # Get or create the collection. A collection is like a table in a SQL database.
        self.collection = self.client.get_or_create_collection(name=collection_name)

        # Store the embedding generator instance to use for search queries.
        self.embedder = embedder

        print(f"✅ VectorDB Client initialized. Using collection '{collection_name}'.")
        print(f"   Database is persisted at: {path}")

    def add_documents(
        self,
        docs: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
    ):
        """
        Adds documents and their embeddings to the collection.
        Args:
            docs (List[str]): The list of text chunks.
            embeddings (List[List[float]]): The list of corresponding embedding vectors.
            metadatas (List[Dict[str, Any]]): A list of dictionaries with metadata (e.g., {'doi': '...', 'chunk_num': 1}).
            ids (List[str]): A list of unique string IDs for each document.
        """
        if not docs:
            print("⚠️ No documents to add. Skipping.")
            return

        print(f"Adding {len(docs)} documents to the vector database...")
        try:
            # ChromaDB's `add` is optimized for batch operations.
            self.collection.add(
                embeddings=embeddings, documents=docs, metadatas=metadatas, ids=ids
            )
            print("✅ Documents added successfully.")
        except Exception as e:
            print(f"❌ An error occurred while adding documents: {e}")

    def search(
        self, query_text: str, n_results: int = 5
    ) -> Optional[Dict[str, List[Any]]]:
        """
        Performs a similarity search in the vector database.
        Args:
            query_text (str): The natural language text to search for.
            n_results (int): The number of top results to return.
        Returns:
            Optional[Dict[str, List[Any]]]: A dictionary containing the search results
                                            (documents, metadatas, distances), or None.
        """
        if not query_text:
            return None

        print(f"\n🔍 Searching for: '{query_text}'...")

        # 1. Convert the query text into an embedding using our generator.
        #    Note: The `create` method expects a list, so we wrap the query.
        query_embedding = self.embedder.create([query_text])[0]

        # 2. Perform the query on the collection.
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding], n_results=n_results
            )
            print("✅ Search complete.")
            return results
        except Exception as e:
            print(f"❌ An error occurred during search: {e}")
            return None


if __name__ == "__main__":
    # 1. Initialize the EmbeddingGenerator first. It's needed by the DB client.
    embedder = EmbeddingGenerator()

    # 2. Initialize the VectorDBClient, passing the embedder to it.
    db_client = VectorDBClient(collection_name="medical_papers", embedder=embedder)

    # 3. Define some sample data (as if it came from our TextProcessor)
    paper_doi = "10.1000/j.dummy.2024"
    chunks = [
        "A variational autoencoder (VAE) can be used to generate synthetic patient data.",
        "The study focused on the genetic markers associated with Type II diabetes.",
        "We analyzed the efficacy of a new monoclonal antibody treatment.",
        "Patient privacy was a primary concern in the development of the EHR system.",
        "Generative models help augment small datasets for machine learning.",
    ]

    # 4. Create embeddings, metadata, and unique IDs
    chunk_embeddings = embedder.create(chunks)
    chunk_metadatas = [{"doi": paper_doi, "chunk_num": i} for i in range(len(chunks))]
    chunk_ids = [f"{paper_doi}_chunk_{i}" for i in range(len(chunks))]

    # 5. Add the documents to the database
    #    (ChromaDB handles duplicates, so running this multiple times is safe)
    db_client.add_documents(
        docs=chunks,
        embeddings=chunk_embeddings,
        metadatas=chunk_metadatas,
        ids=chunk_ids,
    )

    # 6. Perform a search with a natural language query
    query = "How can I create artificial medical records safely?"
    search_results = db_client.search(query, n_results=3)

    # 7. Display the results
    if search_results:
        print("\n--- Top 3 Search Results ---")
        docs = search_results["documents"][0]
        metadatas = search_results["metadatas"][0]
        distances = search_results["distances"][0]

        for doc, meta, dist in zip(docs, metadatas, distances):
            print(f"\n  📄 Document: '{doc}'")
            print(f"     Source DOI: {meta.get('doi')}")
            print(f"     Chunk Num: {meta.get('chunk_num')}")
            print(
                f"     Similarity Score (Distance): {dist:.4f}"
            )  # Lower distance is better
