from app.rag import retrieve_context
import pprint
chunks = retrieve_context('What are the warning signs after discharge?', top_k=3)
for c in chunks:
    print(f"SCORE: {c['score']}")
    print(f"TEXT: {c['text']}")
    print('-'*40)
