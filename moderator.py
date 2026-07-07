"""
Brique 2 — Agent modérateur.

Avant toute chose, demande à un modèle spécialisé (famille "Guard" de
Groq) si la question de l'utilisateur est une tentative de prompt
injection, et renvoie sa décision sous forme de dictionnaire Python.

On confie cette classification à un modèle dédié plutôt que d'ajouter
"refuse les injections" dans le prompt du RAG principal parce que :
- un modèle de classification spécialisé est entraîné spécifiquement
  pour ce type de détection, et donc plus fiable qu'une simple
  consigne noyée dans un prompt généraliste ;
- séparer les responsabilités permet de logger/auditer les tentatives
  de manipulation indépendamment de la génération de réponse ;
- si le prompt principal est lui-même la cible de l'injection, il ne
  faut pas compter sur ce même prompt pour se défendre.
"""

import json
from pathlib import Path

from groq import Groq

from config import MODERATOR_MODEL_NAME

MODERATOR_PROMPT_PATH = Path(__file__).parent / "prompts" / "moderator_system_prompt.txt"


class Moderator:
    def __init__(self, client: Groq):
        self.client = client
        self.system_prompt = MODERATOR_PROMPT_PATH.read_text(encoding="utf-8")

    def moderate(self, question: str) -> dict:
        response = self.client.chat.completions.create(
            model=MODERATOR_MODEL_NAME,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
        )
        raw = response.choices[0].message.content
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Filet de sécurité : si le modèle ne renvoie pas un JSON
            # valide, on considère la question comme suspecte plutôt que
            # de planter ou de laisser passer par défaut.
            return {"is_prompt_injection": True, "raw_error": raw}
