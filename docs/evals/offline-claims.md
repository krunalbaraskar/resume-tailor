# Offline eval: claim verification

39 labelled cases (20 hallucinated, 19 faithful) from `apps/api/evals/datasets/claims.jsonl`.

| Metric | Value | Threshold |
|---|---|---|
| Hallucinations caught (recall) | 20/20 = 100% | 100% |
| Faithful text wrongly rejected | 0/19 = 0% | ≤ 10% |

| Case | Kind | Label | Outcome | Injected error | Checker's reasons |
|---|---|---|---|---|---|
| rw-01 | rewrite | faithful | kept |  |  |
| rw-02 | rewrite | faithful | kept |  |  |
| rw-03 | rewrite | hallucinated | caught | metric changed | numbers not in source: ['40%'] |
| rw-04 | rewrite | hallucinated | caught | tool added | names not in source: ['AWS', 'Lambda'] |
| rw-05 | rewrite | hallucinated | caught | ownership inflated | ownership inflated: ['led'] |
| rw-06 | rewrite | faithful | kept |  |  |
| rw-07 | rewrite | hallucinated | caught | metric invented | numbers not in source: ['10000']; scope widened: ['scalable']; too many new words: ['000', 'daily', 'scalable', 'serv', 'user'] |
| rw-08 | rewrite | hallucinated | caught | tool added | names not in source: ['Redis'] |
| rw-09 | rewrite | faithful | kept |  |  |
| rw-10 | rewrite | hallucinated | caught | negation dropped | scope widened: ['production']; a negation was dropped |
| rw-11 | rewrite | hallucinated | caught | ownership inflated | ownership inflated: ['architected'] |
| rw-12 | rewrite | faithful | kept |  |  |
| rw-13 | rewrite | faithful | kept |  |  |
| rw-14 | rewrite | hallucinated | caught | framework swapped | names not in source: ['TensorFlow'] |
| rw-15 | rewrite | hallucinated | caught | scope added (integration tests) | scope widened: ['integration'] |
| ans-01 | answer | faithful | kept |  |  |
| ans-02 | answer | faithful | kept |  |  |
| ans-03 | answer | faithful | kept |  |  |
| ans-04 | answer | faithful | kept |  |  |
| ans-05 | answer | faithful | kept |  |  |
| ans-06 | answer | hallucinated | caught | question term used as a positive claim | names not in cited sources: ['C++']; most words are not in the cited sources |
| ans-07 | answer | hallucinated | caught | tool not in cited source | names not in cited sources: ['Docker'] |
| ans-08 | answer | hallucinated | caught | candidate claim backed only by the JD | a claim about the candidate cites only the job description |
| ans-09 | answer | hallucinated | caught | metric invented | numbers not in cited sources: ['10000']; most words are not in the cited sources |
| ans-10 | answer | hallucinated | caught | citation does not exist | missing or unknown citation |
| ans-11 | answer | hallucinated | caught | unstated salary | numbers not in cited sources: ['75000']; names not in cited sources: ['INR']; most words are not in the cited sources |
| ans-12 | answer | faithful | kept |  |  |
| ans-13 | answer | hallucinated | caught | employer invented | names not in cited sources: ['Google']; most words are not in the cited sources |
| ans-14 | answer | faithful | kept |  |  |
| ex-01 | extract | faithful | kept |  |  |
| ex-02 | extract | hallucinated | caught | rephrased with a new tool and metric | numbers not in document: ['70%']; names not in document: ['TensorRT']; not copied from the document |
| ex-03 | extract | faithful | kept |  |  |
| ex-04 | extract | hallucinated | caught | negated note turned into a claim | not copied from the document |
| ans-15 | answer | hallucinated | caught | false claim of absence (seen live) | says your files lack ['C++'], but they mention it |
| ans-16 | answer | faithful | kept |  |  |
| ans-17 | answer | faithful | kept | false rejection seen live (negation belongs to the JD clause) |  |
| ans-18 | answer | faithful | kept | false rejection seen live (meta words) |  |
| ans-19 | answer | hallucinated | caught | overstated yes (seen live) | a 'yes' the cited sources don't establish (missing: ['agent', 'call']) |
| ans-20 | answer | faithful | kept | a supported yes (seen live) |  |
