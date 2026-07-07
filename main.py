"""
Point d'entrée : pose des questions au RAG en ligne de commande.

Usage :
    python main.py
"""

from rag import RAG


def main():
    print("Initialisation du RAG (chargement du modèle d'embedding, "
          "de la base vectorielle, du modérateur)...")
    rag = RAG()
    print("Prêt. Tape 'quit' pour sortir.\n")

    while True:
        question = input("Toi > ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        reponse = rag.answer_question(question)
        print(f"RAG > {reponse}\n")


if __name__ == "__main__":
    main()
