"""
A throwaway demo to SEE ChromaDB match by meaning, not by words.
    python demo_chromadb.py
"""

import chromadb


def main():
    client = chromadb.Client()
    collection = client.create_collection(name="support_docs_demo")

    docs = [
        "Duplicate charges are automatically refunded within 3 to 5 business days.",
        "To reset your password, click 'Forgot password' on the login screen.",
        "You can cancel your subscription anytime from Account > Billing.",
        "To add a teammate, go to Settings > Team and enter their email.",
        "Export your data as CSV from the Reports page using the Export button.",
    ]
    ids = ["billing", "password", "cancel", "team", "export"]
    collection.add(documents=docs, ids=ids)

    queries = [
        "I got charged two times this month",
        "I can't remember how to get back into my account",
        "how long until I get my money back",
    ]

    print("=" * 70)
    print("Watch: each question matches a doc by MEANING, not shared words.")
    print("(lower distance = closer in meaning)")
    print("=" * 70)

    for q in queries:
        results = collection.query(query_texts=[q], n_results=2)
        top_doc = results["documents"][0][0]
        top_id = results["ids"][0][0]
        top_distance = results["distances"][0][0]
        second_id = results["ids"][0][1]
        second_distance = results["distances"][0][1]

        print(f"\nQuestion: \"{q}\"")
        print(f"  Best match  -> [{top_id}]  (distance {top_distance:.3f})")
        print(f"     \"{top_doc}\"")
        print(f"  Runner-up   -> [{second_id}]  (distance {second_distance:.3f})")

    print("\n" + "=" * 70)
    print("Notice: 'charged two times' found the DUPLICATE CHARGES doc, with zero")
    print("shared words. That is meaning-matching. That is what powers the Retriever.")


if __name__ == "__main__":
    main()
