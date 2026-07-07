# Mon premier RAG

Mini-RAG minimal mais complet, construit pour le mini-TP guidé du M2 MD5 —
Data & IA. Trois briques :

- **`vector_db.py`** — base vectorielle persistée (ChromaDB +
  sentence-transformers). Crée la base au premier lancement, la recharge
  ensuite sans réindexer.
- **`moderator.py`** — agent modérateur qui détecte les tentatives de
  prompt injection avant tout appel au LLM principal.
- **`rag.py`** — orchestration : modération -> retrieval -> prompt à
  trous -> appel au LLM Groq.

Le corpus de test (`data/corpus.py`) est une liste de phrases absurdes
qui n'existent nulle part sur Internet : si le système répond juste,
c'est forcément grâce au retrieval.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# puis colle ta clé API Groq (console.groq.com) dans .env
```

## Utilisation

```bash
python main.py
```

Ou pour tester juste le retrieval :

```bash
python vector_db.py
```

Ou pour lancer les questions de test de la mise à l'épreuve du TP :

```bash
python rag.py
```

## Configuration

Tous les noms de modèles (embedding, génération, modération) sont centralisés
dans `config.py`.

## Notes

- `llama-3.3-70b-versatile` est en cours de dépréciation chez Groq ; si
  l'appel échoue, remplacer par un modèle actif dans `config.py`
  (voir https://console.groq.com/docs/deprecations).
- La base ChromaDB est persistée dans `chroma_db/` (ignoré par git,
  régénérée automatiquement au premier lancement).
