"""
A throwaway demo to SEE ChromaDB match by meaning, not by words.

This is not part of the real system -- it's a 5-minute experiment so the concept
becomes concrete before we build the Retriever on top of it. Run it, read the
output, then you can delete it.

    python demo_chromadb.py

NOTE: the first run downloads a small embedding model (under ~100MB) that
ChromaDB uses to turn text into numbers. That happens once, then it's cached and
works offline forever. So the first run is slow; later runs are instant.
"""

import chromadb


def main():
    # 1. Create an in-memory ChromaDB. (No file saved -- perfect for a demo.)
    client = chromadb.Client()
    collection = client.create_collection(name="support_docs_demo")

    # 2. Put some "help docs" into it. ChromaDB automatically turns each one into
    #    an embedding (a point in meaning-space) using its built-in model.
    #    We give each a short id so we can tell them apart.
    docs = [
        "Duplicate charges are automatically refunded within 3 to 5 business days.",
        "To reset your password, click 'Forgot password' on the login screen.",
        "You can cancel your subscription anytime from Account > Billing.",
        "To add a teammate, go to Settings > Team and enter their email.",
        "Export your data as CSV from the Reports page using the Export button.",
    ]
    ids = ["billing", "password", "cancel", "team", "export"]
    collection.add(documents=docs, ids=ids)

    # 3. Ask questions worded COMPLETELY differently from the docs.
    #    Watch ChromaDB match them by meaning anyway.
    queries = [
        "I got charged two times this month",       # no word overlap with "duplicate charges"
        "I can't remember how to get back into my account",  # never says "password"
        "how long until I get my money back",       # never says "refund"
    ]

    print("=" * 70)
    print("Watch: each question matches a doc by MEANING, not shared words.")
    print("(lower distance = closer in meaning)")
    print("=" * 70)

    for q in queries:
        # Ask ChromaDB for the 2 closest docs to this question.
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
