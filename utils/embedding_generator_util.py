from sentence_transformers import SentenceTransformer
import torch
from typing import List


class EmbeddingGenerator:
    # A class to generate sentence/paragraph embeddings using a pre-trained transformer
    # model from the sentence-transformers library.

    def __init__(self, model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO"):
        # 'S-PubMedBert-MS-MARCO' is a great choice for medical text.

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"EmbeddingGenerator will use device: {self.device.upper()}")

        # Load the pre-trained model. This might take a moment and will download
        # the model on the first run. The model is then cached for future use.
        print(f"Loading sentence transformer model: '{model_name}'...")
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            # TODO: Save model locally for future use. Check if it is avalabla locally or not
            print("✅ Model loaded successfully.")
        except Exception as e:
            print(f"❌ Failed to load model. Error: {e}")
            raise

    def create(self, text_chunks: List[str]) -> List[List[float]]:
        if not text_chunks:
            return []

        print(f"Generating embeddings for {len(text_chunks)} text chunks...")

        # Generate embeddings. The model.encode() method is highly optimized
        # for processing batches of text. We show a progress bar for long lists.
        embeddings = self.model.encode(
            text_chunks,
            show_progress_bar=True,
            convert_to_numpy=True,  # Output as numpy array for easy conversion
        )

        print("✅ Embeddings generated.")

        #  Convert the numpy array to a standard list of lists for compatibility
        return embeddings.tolist()


# %% Example Usage
if __name__ == "__main__":
    try:
        # Initialize the generator. This will download the model the first time.
        embedder = EmbeddingGenerator()

        sample_chunks = [
            "A variational autoencoder (VAE) can be used to generate synthetic patient data.",
            "The study focused on the genetic markers associated with Type II diabetes.",
            "We analyzed the efficacy of a new monoclonal antibody treatment.",
            "Patient privacy was a primary concern in the development of the EHR system.",
            "Generative models help augment small datasets for machine learning.",
        ]

        # Generate the embeddings
        generated_embeddings = embedder.create(sample_chunks)

        print("\n Embedding Generation Complete ...")
        print(f"Successfully created {len(generated_embeddings)} embeddings.")

        # Print the details of the first embedding
        first_embedding = generated_embeddings[0]
        print(f"Dimension of each embedding vector: {len(first_embedding)}")
        print(f"First 5 values of the first embedding: {first_embedding[:5]}")

    except Exception as e:
        print(f"\nAn error occurred during the example run: {e}")
