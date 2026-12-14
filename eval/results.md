# Sample retrieval evaluation

> Synthetic sample data written for this repository. These are not real university policies and results must not be presented as real-world accuracy.

- Backend: hashing-1024 lexical baseline (not semantic model)
- Documents: 6
- Answerable questions: 7
- Unanswerable questions: 1
- Hit@1: 0.8571
- Hit@3: 1.0000
- Hit@5: 1.0000
- MRR: 0.9286
- Citation hit rate: 1.0000
- Expected-term recall in extractive answer: 0.9333

These numbers only verify the sample pipeline end to end. They are not a claim about accuracy on real university PDFs.

| Question | Expected | Rank | Answer found |
|---|---|---:|---|
| What must students submit for the final thesis and what is the deadline? | sample-thesis-guidelines.pdf p.3 | 1 | True |
| What attendance percentage is required in each course? | sample-attendance-policy.pdf p.2 | 1 | True |
| What CGPA and documents are required for scholarship eligibility? | sample-scholarship-rules.pdf p.5 | 1 | True |
| How many library books can undergraduate students borrow and for how long? | sample-library-guide.pdf p.1 | 1 | True |
| What must students bring to an examination and what devices are banned? | sample-exam-rules.pdf p.4 | 1 | True |
| Which documents are needed for hostel admission? | sample-hostel-guide.pdf p.2 | 1 | True |
| When do I need to hand in my dissertation? | sample-thesis-guidelines.pdf p.3 | 2 | False |
| What is the cafeteria menu for Friday? | none (unanswerable) | - | False |
