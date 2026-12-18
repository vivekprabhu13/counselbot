import sys
sys.path.insert(0, "backend")            # so "app" can be imported from here

from app.retrieval import MIN_SCORE, retrieve_and_rerank

# username, role, matters, question
cases = [
    ("adv.rao", "corporate_counsel", ["MTR-017"], "Summarise the Falcon due diligence findings"),
    ("adv.nair", "corporate_counsel", ["MTR-031"], "Summarise the Falcon due diligence findings"),
    ("para.sneha", "paralegal", ["MTR-017"], "What are the settlement approval limits?"),
    ("para.sneha", "paralegal", ["MTR-017"], "How quickly must a vendor tell us about a data leak?"),
    ("adv.rao", "corporate_counsel", ["MTR-017"], "How long do we keep things secret after an NDA ends?"),
    ("comp.bose", "compliance_officer", [], "When do I need approval before buying company shares?")
]

for user, role, matters, question in cases:
    results = retrieve_and_rerank(question, role, matters)     # [(doc, score), ...]
    relevant = [(d, s) for d, s in results if s >= MIN_SCORE]

    print(f"\n=== {user} | {question}")
    for d, s in results:
        keep = "KEEP" if s >= MIN_SCORE else "drop"
        print(f"  {keep}  {s:7.3f}  {d.metadata['source_document']} | {d.metadata['section_title']}")
    print(f"  -> {len(relevant)} relevant chunk(s)")