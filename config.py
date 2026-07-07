"""
Configuration centrale du projet.

Tous les noms de modèles vivent ici, et nulle part ailleurs dans le code.
Si Groq déprécie un modèle ou si on veut tester un autre embedder,
c'est le seul fichier à modifier.
"""

# Modèle d'embedding (sentence-transformers) : multilingue, léger.
EMBEDDING_MODEL_NAME = "distiluse-base-multilingual-cased-v2"

# Modèle de génération (Groq).
# NB : llama-3.3-70b-versatile est en cours de dépréciation chez Groq.
# Si l'appel échoue avec une erreur de modèle indisponible, remplacer par
# "openai/gpt-oss-120b" (cf. https://console.groq.com/docs/deprecations).
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# Modèle de modération (famille "Guard" chez Groq), utilisé par l'agent
# modérateur pour détecter les tentatives de prompt injection.
MODERATOR_MODEL_NAME = "meta-llama/llama-guard-4-12b"

# Emplacement de la base vectorielle persistée sur disque.
VECTOR_DB_PATH = "chroma_db"
COLLECTION_NAME = "faits_absurdes"

# Nombre de chunks remontés par le retriever pour chaque question.
N_RESULTS = 3
