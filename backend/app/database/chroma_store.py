
import chromadb

from app.config import settings


class ChromaStore:

    def __init__(self):

        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIRECTORY
        )

        self.collection = (
            self.client.get_or_create_collection(

                name=settings.CHROMA_COLLECTION,

                metadata={
                    "hnsw:space": "cosine"
                }
            )
        )

        print("ChromaDB connected successfully!")
        print(
            "Collection:",
            settings.CHROMA_COLLECTION
        )

    # --------------------------------
    # INSERT / UPDATE DOCUMENTS
    # --------------------------------

    def upsert_documents(
        self,
        ids,
        embeddings,
        documents,
        metadatas
    ):

        self.collection.upsert(

            ids=ids,

            embeddings=embeddings,

            documents=documents,

            metadatas=metadatas
        )

    # --------------------------------
    # SEMANTIC SEARCH
    # --------------------------------

    def search(
        self,
        query_embedding,
        top_k=5
    ):

        results = self.collection.query(

            query_embeddings=[
                query_embedding
            ],

            n_results=top_k,

            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        return results

    # --------------------------------
    # COLLECTION STATISTICS
    # --------------------------------

    def get_count(self):

        return self.collection.count()


# Shared database instance
chroma_store = ChromaStore()
