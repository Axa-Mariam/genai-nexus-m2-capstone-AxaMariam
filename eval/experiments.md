# Retrieval and Evaluation Experiments

## 1. Objective

The experiments evaluate document retrieval quality and the end-to-end performance of the NFIT Student Help Desk.

The evaluation focuses on:

- Retrieving relevant document chunks.
- Improving retrieval ranking.
- Generating correct answers from retrieved evidence.
- Providing accurate source references.
- Handling unsupported questions and refusal cases correctly.

## 2. Retrieval Experiment Setup

The retrieval experiments use the processed NFIT document chunks and a set of eight document-based questions (S01–S08).

The retrieval metrics are:

- **Top-1 accuracy:** Whether the most highly ranked chunk is relevant to the expected answer.
- **Top-6 accuracy:** Whether at least one relevant chunk appears among the six highest-ranked results.

The two remaining questions (S09–S10) concern refusal and unsupported-answer behaviour. They are assessed in the end-to-end evaluation rather than the document-retrieval comparison.

## 3. Retrieval Results

| Experiment | Top-1 | Top-6 |
|---|---:|---:|
| Keyword-based baseline | 7/8 (87.5%) | 8/8 (100%) |
| BM25 ranking | 6/8 (75%) | 8/8 (100%) |
| Keyword + clause matching | 7/8 (87.5%) | 8/8 (100%) |

### Observations

**Keyword-based baseline**

The keyword-based method retrieved relevant evidence for most questions. One question did not place the expected evidence at the first position.

**BM25 ranking**

BM25 achieved complete Top-6 coverage but lower Top-1 accuracy than the keyword-based baseline on this question set.

**Keyword + clause matching**

Adding a clause-matching bonus maintained the baseline Top-1 and Top-6 results. It did not improve the aggregate scores on this particular set, although clause matching provides an additional relevance signal for clause-specific queries.

## 4. Selected Retrieval Approach

The final retrieval implementation combines:

- Semantic similarity from Gemini embeddings.
- Keyword relevance.
- Exact clause matching.

The combined scoring approach was retained as the final retrieval strategy. The experiments indicate that no single lexical ranking method outperformed the selected approach across all measured retrieval criteria.

## 5. End-to-End Evaluation

The final RAG implementation was evaluated using all ten questions in `eval/test_set.json`.

The evaluation was run using:

```powershell
python run_questions.py eval\test_set.json eval\results_final.json
python eval\score.py eval\test_set.json eval\results_final.json
```

### Final evaluation result

| Evaluation category | Score |
|---|---:|
| Answer correctness | 30/30 |
| Source correctness | 10/10 |
| Refusal and unsupported-answer handling | 10/10 |
| **Total** | **50/50** |

**Overall score: 100% (50/50).**

## 6. Analysis

The retrieval experiments show that the keyword-based approach achieved stronger Top-1 accuracy than BM25 on the eight document-based questions.

The final system combines semantic and lexical signals with clause matching to support retrieval across different question types.

The end-to-end evaluation achieved full marks across answer correctness, source correctness, and refusal or unsupported-answer handling on the supplied ten-question test set.

These results describe performance on the supplied evaluation questions and should not be interpreted as a guarantee of performance on unseen queries.

## 7. Conclusion

The experiments helped compare retrieval strategies and assess the final RAG pipeline.

The selected implementation combines semantic retrieval, keyword matching, and clause-aware ranking. The final end-to-end evaluation achieved 50/50 on the ten-question test set, demonstrating correct answers, source attribution, and appropriate handling of unsupported or restricted requests within this evaluation.