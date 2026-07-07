"""
Brique 1 — Base vectorielle persistante.

VectorDB se comporte différemment selon la situation :
- si une base existe déjà sur disque -> elle la recharge ;
- sinon, si on lui fournit des chunks -> elle la crée ;
- sinon -> elle refuse de démarrer avec une erreur explicite.

Ce simple aiguillage évite de réindexer à chaque lancement.
"""

import os
from typing import List, Optional

import chromadb
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, EMBEDDING_MODEL_NAME, VECTOR_DB_PATH


class VectorDB:
    def __init__(self, path: str = VECTOR_DB_PATH, chunks: Optional[List[str]] = None):
        self.path = path
        self.client = chromadb.PersistentClient(path=self.path)

        db_already_exists = self._collection_exists()

        if db_already_exists:
            self._load_existing_collection()
        elif chunks:
            self._create_collection(chunks)
        else:
            raise ValueError(
                "Aucune base vectorielle trouvée à l'emplacement "
                f"'{self.path}', et aucun chunk fourni pour en créer une. "
                "Fournis une liste de chunks pour initialiser la base."
            )

    def _collection_exists(self) -> bool:
        existing_names = [c.name for c in self.client.list_collections()]
        return COLLECTION_NAME in existing_names

    def _create_collection(self, chunks: List[str]) -> None:
        # Le nom du modèle d'embedding est enregistré dans les métadonnées
        # de la collection elle-même. Au rechargement, on relira CETTE
        # métadonnée plutôt que la config du jour : si on changeait
        # EMBEDDING_MODEL_NAME dans config.py entre deux lancements, une
        # base créée avec l'ancien modèle continuerait d'être interrogée
        # avec l'ancien modèle (celui qui a produit ses vecteurs), au lieu
        # d'être rechargée avec le nouveau -- ce qui produirait sinon des
        # similarités incohérentes, sans aucune erreur explicite : un bug
        # silencieux, difficile à diagnostiquer.
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"embedding_model": EMBEDDING_MODEL_NAME},
        )

        embeddings = self._encode(chunks)

        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": "corpus_demo"} for _ in chunks],
        )

    def _load_existing_collection(self) -> None:
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        model_name = self.collection.metadata["embedding_model"]
        self.embedding_model = SentenceTransformer(model_name)

    def _encode(self, texts: List[str]):
        return self.embedding_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,  # cohérent avec une similarité cosinus
            show_progress_bar=False,
        ).tolist()

    def retrieve(self, question: str, n: int = 3):
        query_embedding = self._encode([question])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        return list(zip(documents, metadatas))


if __name__ == "__main__":
    # Petit script de test manuel : construit la base si besoin, puis
    # affiche les résultats de recherche pour quelques questions.
    from data.corpus import CHUNKS

    if os.path.exists(VECTOR_DB_PATH):
        db = VectorDB()
        print("Base rechargée depuis le disque.")
    else:
        db = VectorDB(chunks=CHUNKS)
        print("Base créée et indexée.")

    test_questions = [
        "Quelle est la couleur du chat de Bob ?",
        "Comment s'appelle le chien de Marc ?",
        "Quelle est la capitale du Japon ?",
    ]
    for q in test_questions:
        print(f"\nQ: {q}")
        for doc, meta in db.retrieve(q, n=3):
            print(f"  - {doc}")
