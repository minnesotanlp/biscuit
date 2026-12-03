"""A made-up task, references and R0 for the committed equivalence test (no benchmark content)."""
TID = "synthetic_lease_memo"
MESSAGES = [
    {"role": "system", "content": "You are a careful legal assistant."},
    {"role": "user", "content": "My landlord kept my whole security deposit, saying the carpet was worn. I lived there five years. "
                                "Write me a short memo on whether I can get it back and what to do next."},
]
INITIAL_ANSWER = ("Memo. You may be able to recover the deposit. Normal wear and tear after five years is usually not a valid "
                  "deduction. Ask the landlord for an itemized statement and keep your move-out photos.")
REFS = {
    "examples": [
        {"source": "ref_a", "task": "A tenant asks whether a landlord may enter without notice.",
         "rubric": "- [+5 points] States that notice is generally required before entry\n- [-3 points] Claims entry is always allowed"},
        {"source": "ref_b", "task": "A renter asks how to break a lease early after a job move.",
         "rubric": "- [+4 points] Mentions an early-termination clause\n- [+2 points] Suggests negotiating with the landlord"},
    ],
    "background": [
        {"url": "https://example.org/deposits", "title": "Security deposits", "text": "Landlords may deduct for damage beyond normal wear and tear. " * 8},
        {"url": "https://example.org/notice", "title": "Itemized statements", "text": "Many places require an itemized statement within a set number of days. " * 8},
    ],
    "queries": ["security deposit normal wear and tear", "itemized deduction statement deadline"],
}
QS = [
    {"question": "Does the memo explain the tenant's legal position?", "criteria": [
        {"name": "Wear and tear", "assertion": "Explains that normal wear and tear is generally not a valid deduction", "weight": 8},
        {"name": "Itemization", "assertion": "Mentions the landlord's duty to give an itemized statement", "weight": 5},
        {"name": "Overclaim", "assertion": "Promises the tenant will certainly get the full deposit back", "weight": -6}]},
    {"question": "Does the memo give practical next steps?", "criteria": [
        {"name": "Demand letter", "assertion": "Suggests sending a written demand for the deposit", "weight": 6},
        {"name": "Evidence", "assertion": "Advises keeping photos or other evidence of the unit's condition", "weight": 4},
        {"name": "Small claims", "assertion": "Mentions small claims court as an option", "weight": 4}]},
]
