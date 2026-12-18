# RobustHunter | Supplementary Material for the Author Response (Submission 3087)

| Section | Reviewer questions |
| --- | --- |
| S1. The upper bound on MRR | 31eA Q1 |
| S2. Dataset splits and overlap checks | 31eA Q2 · 31Eh Q2 · uVwD Q1 · ETh1 Q1–Q2 |
| S3. Learned NULL logit and sensitivity analysis | 31eA Q3 · uVwD Q3 |
| S4. Recovering missing evidence with a behavioral anchor | 31Eh Q1 |
| S5. Mapping a T1105 attack instance to paths | 31Eh Q3 |
| S6. Retention of true candidates in the top 16 regions | uVwD Q2 |
| S7. Region size, NULL probability, and ranking | uVwD Q3 · 31eA Q3 |
| S8. Cross-dataset transfer | ETh1 Q3 |
| S9. Maximum, mean, and top-3 path scores | ETh1 Q5 |
| S10. Evidence for the four types of query perturbation | ETh1 Q1 |
| S11. Publication status and bibliographic corrections | ETh1 Q6 |

## S1. The upper bound on MRR

To evaluate the graph matching module, we compute MRR over queries for which sampling retrieves at least one true candidate subgraph. We record the reciprocal rank of the first true subgraph for each such query and average these values. We compute Hit@5 over all queries. Because the two metrics use different query sets, conditional MRR can exceed the bound derived from Hit@5 over all queries.

### Denominators in the evaluation code

The following excerpt from the matching script `run_matching_experiment.py` shows both versions of MRR. The fields `MRR` and `MRR_when_available` share the same sum of reciprocal ranks, `mrr`. The former divides this sum by the number of query groups read by the script. The latter divides it by the number of groups containing at least one true candidate.

```py
denom = max(1, len(groups))
avail_denom = max(1, available)
summary = {
    "R@5": r5 / denom,
    "MRR": mrr / denom,
    "MRR_when_available": mrr / avail_denom,
}
```

### Worked example with 40 simulated queries

Suppose each of 40 queries returns seven candidate subgraphs. The table groups queries by the rank of the first true subgraph. A label of 1 denotes a true subgraph and 0 denotes any other candidate.

| Queries | Labels at ranks 1–7 | First positive rank | Top-5 hits | Queries with a positive | Sum of reciprocal ranks |
| --- | --- | --- | --- | --- | --- |
| Q01–Q27 | 1 0 0 0 0 0 0 | 1 | 27 | 27 | 27 |
| Q28–Q31 | 0 0 1 0 0 0 0 | 3 | 4 | 4 | 4/3 |
| Q32–Q35 | 0 0 0 0 0 0 1 | 7 | 0 | 4 | 4/7 |
| Q36–Q40 | 0 0 0 0 0 0 0 | $\infty$ | 0 | 0 | 0 |

A total of $27+4=31$ queries have a true candidate in the top five. Across all 40 queries, Hit@5 is $31/40=0.7750$, giving an MRR upper bound of $0.7750+(1-0.7750)/6=0.8125$. For Q32–Q35, the first true candidate ranks seventh, so each query contributes $1/7$ despite missing the top five. Q36–Q40 retrieve no true candidate, leaving 35 queries for conditional MRR.

$$
\mathrm{MRR}_{\mathrm{cond}}=\frac{27\times 1+4\times(1/3)+4\times(1/7)}{27+4+4}\approx 0.8259 > 0.8125.
$$

Conditional MRR exceeds the bound derived from all 40 queries by 0.0134. Assigning zero to Q36–Q40 leaves the sum of reciprocal ranks unchanged and increases the denominator from 35 to 40. MRR then falls to 0.7226, below the bound of 0.8125 for the same set of queries. This simulated example illustrates how the denominator affects MRR.

## S2. Dataset splits and overlap checks

### Grouping before query generation

We first assign each campaign, technique ID, or scenario to a split. All reports in that group, their original and perturbed queries, and all positive and negative candidates inherit the assignment. Overlapping regions from variants of the same scenario therefore stay together. Training pairs draw both candidates from the same query.

| Dataset | Grouping unit | Train / validation / test | Unseen test units |
| --- | --- | --- | --- |
| DARPA TC E3 | Campaign | 1 / 1 / 1 per fold, with one campaign excluded | 1 per fold, 4 across four folds |
| Kellect4APT | ATT&CK technique ID | 26 / 9 / 8 before filtering | 8 technique IDs before filtering |
| NLQ-CTI | Attack scenario | 6 / 2 / 2 per fold | 2 per fold, 10 across five folds |

### Why we hold out scenarios and techniques

Randomly splitting query variants can expose the model to another version of a test attack during training. Two studies illustrate how to evaluate generalization at different levels.

- [CLIProv, dataset construction and Table 1](https://arxiv.org/pdf/2507.09133#page=10) separated training and test attacks by scenario. It used two CADETS scenarios for training and two for testing. On THEIA it used two for training and one for testing. We apply the same principle to DARPA campaigns and NLQ-CTI scenarios.
- [KGAgent4CTI, attack technique identification](https://link.springer.com/article/10.1186/s42400-025-00458-2) evaluated 11 sub-techniques introduced after ATT&CK v11 that were absent from the competing systems’ training data or templates. This zero-shot evaluation motivates holding out entire technique IDs on Kellect4APT.

### DARPA TC E3

BE denotes the browser extension campaign and FB the Firefox backdoor campaign. Each fold excludes the same attack family on the other host. The validation campaign determines the decision threshold for F1. Training runs for a fixed number of epochs without early stopping.

| DARPA test campaign | Training | Validation | Excluded |
| --- | --- | --- | --- |
| THEIA BE | THEIA FB | TRACE FB | TRACE BE |
| TRACE BE | TRACE FB | THEIA FB | THEIA BE |
| THEIA FB | THEIA BE | TRACE BE | TRACE FB |
| TRACE FB | TRACE BE | THEIA BE | THEIA FB |

Each campaign contributes one original query and 72 variants. The 292 query groups yield 1,531 distinct query–candidate pairs. In all six pairwise comparisons of the four campaigns, we found no shared query IDs.

### Kellect4APT

We divided the 43 ATT&CK technique IDs among the training, validation, and test sets in an approximately 60%/20%/20% split before filtering samples. The eight held-out IDs in the table count distinct techniques before filtering. A single technique can have multiple executions. We used validation MRR for early stopping.

### NLQ-CTI

For each of the 10 Windows attack scenarios, we collected one complete report and three lower-quality reports, each written independently from a different set of limited observations. We kept all four reports and the underlying system log in the same split. To assess the effect of report quality, we extracted a query graph directly from each report and searched the same provenance graph without adding artificial perturbations. Each scenario served as a test case once. We used validation MRR for early stopping.

We compared the training, validation, and test sets pairwise within each fold, for 15 comparisons in total. Across 130 queries and 10 logs, we found no exact matches across splits in scenario IDs, query IDs, report text after case and whitespace normalization, log paths, event IDs, or event records after removing IDs.

## S3. Learned NULL logit and sensitivity analysis

### Sensitivity to same-type candidates

On fold 1 of NLQ-CTI, the full model achieved its best validation result at epoch 10. The shared parameter `null_baseline` at that checkpoint was **−1.06**. The first probability column uses the learned value. The other three columns use fixed logits for comparison.

We start with one compatible node of similarity 0.9 and add $m$ background nodes of the same type, each with similarity 0.2. With NULL logit $b$ and all other inputs fixed, the NULL probability is

$$
p_{\mathrm{NULL}}(m)=\frac{e^b}{e^b+e^{0.9}+m e^{0.2}}.
$$

| Added nodes of the same type ($m$) | $b=-1.062096$ (learned, fold 1) | $b=-1$ | $b=0$ | $b=1$ |
| --- | --- | --- | --- | --- |
| 0 | 0.1232 | 0.1301 | 0.2891 | 0.5250 |
| 1 | 0.0859 | 0.0909 | 0.2136 | 0.4248 |
| 4 | 0.0450 | 0.0477 | 0.1198 | 0.2701 |
| 16 | 0.0155 | 0.0164 | 0.0435 | 0.1100 |
| 64 | 0.0043 | 0.0045 | 0.0123 | 0.0326 |

Each additional compatible node increases the denominator by $e^{0.2}$ while the numerator remains unchanged. The type mask excludes incompatible nodes.

Consequently, increasing the number of compatible alternatives reduces the probability assigned to NULL even when the best match is unchanged. Adding only incompatible nodes leaves this probability unchanged.

NULL allows a query node to remain unmatched when the candidate region lacks a corresponding entity. It affects the score in two ways. Soft matching assigns part of the probability mass to NULL, and Eq. (16) applies an explicit penalty based on the mean NULL probability.

In an additional experiment, we retained soft matching and removed only the explicit NULL penalty. The table summarizes the results reported in the response for Kellect4APT under medium perturbation.

| Setting | Hit@5 | MRR |
| --- | --- | --- |
| Full model | 0.7750 | 0.7961 |
| w/o NULL penalty | 0.7359 | 0.7693 |

The paper’s w/o Partial Matching ablation also changes how entities are matched. S7 separates the penalty from the effect of including NULL in the normalization on three fixed regions.

## S4. Recovering missing evidence with a behavioral anchor

In this simulated T1105 example, the target process P connects to socket S, receives data from S, and writes to file F. We add an unrelated process B that also connects to S, along with a process–socket pair completely disconnected from the target.

Suppose B is the only IoC match. Within a 300-second window, a two-hop expansion from B reaches S on the first hop and P via S on the second. The initial neighborhood contains the target `connect` and `recv` edges, while F lies outside it. These two edges meet the template coverage threshold of 2/3. Expanding again from the matched P and S brings P → F into the candidate region, retaining all three target edges.

| IoC match | Target edges in the initial search | Target edges retained |
| --- | --- | --- |
| Target socket | 3 | 3 |
| No match, global search | 3 | 3 |
| Unrelated process sharing the socket | 2 | 3 |

The shared socket makes the target reachable. If the only IoC match lies in the disconnected component, local expansion cannot reach P or S, and the behavioral anchor cannot recover these events. With no IoC matches, the algorithm searches globally.

## S5. Mapping a T1105 attack instance to paths

The T1105 template in Table 1 contains three edges. Process P connects to socket S, receives data from S, and writes to file F. For each edge, we select the highest-scoring path independently. The mean of the three maxima gives the instance support score.

For a template edge $e=(u,r,v)$ and a candidate path $\pi$ from $a$ to $b$, the endpoint term is $E=(s(u,a)+s(v,b))/2$. The remaining terms check whether the path contains relation $r$, whether its timestamps are nondecreasing, and whether its structure satisfies Eq. (37). All four terms have equal weight in this example.

$$
s(e,\pi)=\frac{E+\mathbf{1}[r\in R(\pi)]+\mathbf{1}[\text{time ordered}]+\mathbf{1}[\text{valid structure}]}{4}.
$$

### Six log events from the case study in Appendix G

Figure 5 represents the T1105 instance with Firefox, the domain `www.gatech.edu`, and the file `/tmp/memtrace.so`. The log behind Figure 6 records a remote socket and three process creation events before the write. We treat each recorded event as one candidate path.

| Event | Operation | Source → destination | Role in the example |
| --- | --- | --- | --- |
| 1 | connect | Firefox (13747) → 141.43.176.203:80 | Connection |
| 2 | recv | 141.43.176.203:80 → Firefox (13747) | Reception |
| 3 | clone | Firefox (13747) → pass\_mgr (13748) | Process creation |
| 4 | clone | pass\_mgr (13748) → dash (13749) | Process creation |
| 5 | clone | dash (13749) → gtcache (13907) | Process creation |
| 6 | write | gtcache (13907) → `/tmp/memtrace.so` | File write |

We assign a similarity of 1 to identical entities, 0.2 to distinct entities of the same type, and 0 to entities of incompatible types. We score the query domain and the logged socket as distinct entities of the same type (0.2), without assuming a verified DNS mapping. The three clone events link Firefox to the process that wrote the file. Event 6 is the only write event.

| Template edge | Selected event | Endpoint similarities | Endpoint mean | Path score |
| --- | --- | --- | --- | --- |
| connect | 1 | 1.0, 0.2 | 0.6 | 0.90 |
| recv | 2 | 0.2, 1.0 | 0.6 | 0.90 |
| write | 6 | 0.2, 1.0 | 0.6 | 0.90 |

For write, the process differs but the file matches exactly. The relation, time, and structure terms are all 1, giving $(0.6+1+1+1)/4=0.90$. Each path with a different operation scores at most 0.75. The mean of the three maxima is $(0.90+0.90+0.90)/3=0.90$. This illustrates the scoring rule with fixed similarities on recorded events.

### Simulated example with competing paths

We construct a single candidate subgraph containing groups A, B, and C. Each group contributes three single-edge paths in the order connect, recv, write.

| Group | connect path | recv path | write path | Similarities to P, S, and F, respectively |
| --- | --- | --- | --- | --- |
| A | P₁ → S₁ | S₁ → P₁ | P₁ → F₁ | 0.90, 0.86, 0.94 |
| B | P₂ → S₂ | S₂ → P₂ | P₂ → F₂ | 0.86, 0.78, 0.70 |
| C | P₃ → S₃ | S₃ → P₃ | P₃ → F₃ | 0.70, 0.80, 0.52 |

For the `write` edge, the endpoint term for group A is $(0.90+0.94)/2=0.92$. The path contains `write`, and both the temporal and structural checks return 1 for this single-edge path. Its score is $(0.92+1+1+1)/4=0.9800$. For each template edge, the six paths with a different operation receive 0 for the relation term. Even if all three other terms equal 1, these paths score at most 0.7500. The table reports the three paths with the matching relation in each row.

| Template edge | A | B | C | Highest-scoring path |
| --- | --- | --- | --- | --- |
| P → S (connect) | **0.9700** | 0.9550 | 0.9375 | P₁ → S₁ |
| S → P (recv) | **0.9700** | 0.9550 | 0.9375 | S₁ → P₁ |
| P → F (write) | **0.9800** | 0.9450 | 0.9025 | P₁ → F₁ |

The selected paths are P₁ → S₁, S₁ → P₁, and P₁ → F₁. Their mean score is $(0.9700+0.9700+0.9800)/3\approx 0.9733$. All three selected paths come from group A. In the implementation of Eq. (12), each edge selects its path independently. Equation (37) checks structure within a path.

## S6. Retention of true candidates in the top 16 regions

We evaluated the 288 perturbed queries from DARPA TC E3 after Algorithm 2 selected up to 16 regions and before the graph matching module ranked them. A query counts as one success if at least one retained region is labeled positive, regardless of how many positives it contains. A query with no returned candidates counts as a failure.

### Paired results by query ID

Adding behavioral anchors increased retention from 205/288 (71.18%) to 252/288 (87.50%), a gain of 16.32 percentage points. All 205 previous successes were retained. Of the 81 queries that originally returned no candidates, 47 now retained a positive.

| IoC-only output | Queries | Positive with both anchors | Negatives only with both | Empty with both | Retention with both |
| --- | --- | --- | --- | --- | --- |
| At least one positive | 205 | 205 | 0 | 0 | 100.00% |
| No candidates | 81 | 47 | 6 | 28 | 58.02% |
| Negatives only | 2 | 0 | 2 | 0 | 0.00% |
| Total | 288 | 252 | 8 | 28 | 87.50% |

### Results by campaign

| Campaign | IoC only | Both anchors | Additional successes | Empty with both | Retention with both |
| --- | --- | --- | --- | --- | --- |
| THEIA browser extension | 65/72 | 65/72 | 0 | 3 | 90.28% |
| THEIA Firefox backdoor | 72/72 | 72/72 | 0 | 0 | 100.00% |
| TRACE browser extension | 0/72 | 47/72 | 47 | 21 | 65.28% |
| TRACE Firefox backdoor | 68/72 | 68/72 | 0 | 4 | 94.44% |
| Total | 205/288 | 252/288 | 47 | 28 | 87.50% |

All 47 additional successes came from the TRACE browser extension campaign. The other three campaigns retained the same positive-query counts under both settings.

## S7. Region size, NULL probability, and ranking

All three regions contained the same three T1105 events. As region size increased from 3 to 46 nodes, the mean NULL probability fell from 0.2689 to 0.0531. Removing both the NULL option and the explicit penalty reversed the ranking of 0 out of 3 region pairs.

### Holding attack evidence fixed

We kept the same process (P), socket (S), file (F), and three target events from THEIA. For the larger regions we read 15 or 150 consecutive log entries starting at the first target event. We added a background event only if neither endpoint was a target entity. Each event contributed one single-edge path.

We fixed the NULL logit at 0 and weighted the three query nodes equally. We assigned a similarity of 1 to the target entity and 0.2 to each alternative of the same type. We excluded incompatible nodes from normalization.

| Nodes | Added P/S/F | Paths | NULL for P | NULL for S | NULL for F | Mean NULL |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 0/0/0 | 3 | 0.2689 | 0.2689 | 0.2689 | 0.2689 |
| 9 | 3/1/2 | 14 | 0.1355 | 0.2024 | 0.1623 | 0.1667 |
| 46 | 18/7/18 | 141 | 0.0389 | 0.0815 | 0.0389 | 0.0531 |

### Comparing the three rankings

The behavior score is 1 in all three regions under maximum aggregation (S9). Hence the behavior term contributes 0.5 to every score in Eq. (16). The table includes this common term. The baseline score is $0.4S_E+0.5-0.1P_{\mathrm{NULL}}$. In the first control we remove only the explicit penalty. In the second we also remove NULL from the softmax and renormalize over compatible entities.

| Nodes | Entity and NULL terms only | Baseline score | Score without penalty | Score without penalty or NULL option |
| --- | --- | --- | --- | --- |
| 3 | 0.2655 | 0.7655 | 0.7924 | 0.9000 |
| 9 | 0.1950 | 0.6950 | 0.7117 | 0.7552 |
| 46 | 0.1166 | 0.6166 | 0.6219 | 0.6292 |

All three settings rank the 3-node region first, followed by the 9-node and 46-node regions. Neither control reverses any pair (3 vs. 9, 3 vs. 46, or 9 vs. 46). More compatible nodes reduce the NULL penalty but also divert probability from the correct entity to weaker matches.

## S8. Cross-dataset transfer

The first four rows reproduce Table 6. The last two add Kellect4APT as the training dataset. All three datasets share the entity and relation vocabularies, the behavioral template library, and the mappings from templates to ATT&CK techniques and attack stages.

| Training dataset | Test dataset | Hit@5 | MRR |
| --- | --- | --- | --- |
| DARPA TC E3 | Kellect4APT | 0.7567 | 0.7732 |
| DARPA TC E3 | NLQ-CTI | 0.7942 | 0.8116 |
| NLQ-CTI | DARPA TC E3 | 0.8326 | 0.7801 |
| NLQ-CTI | Kellect4APT | 0.7435 | 0.7608 |
| Kellect4APT | NLQ-CTI | 0.7392 | 0.7594 |
| Kellect4APT | DARPA TC E3 | 0.7851 | 0.8023 |

## S9. Maximum, mean, and top-3 path scores

We used the same three target paths from THEIA and the similarity settings in S7. For each member edge, we computed the maximum path score, the mean over all paths, or the mean of the three highest scores. For each method, we then averaged the three edge scores to obtain the instance support score. For maximum aggregation, this is the procedure described in S5.

Each pool initially contains 3 target paths plus 0, 11, or 138 background paths. The removal rows omit only the target recv path, leaving 2, 13, or 140 paths. When fewer than three paths remain, the top-3 mean uses all available paths.

| Initial path count | Target recv path | Max | Mean | Top-3 mean |
| --- | --- | --- | --- | --- |
| 3 | Retained | 1.0000 | 0.6944 | 0.6944 |
| 3 | Removed | 0.8333 | 0.7083 | 0.7083 |
| 14 | Retained | 1.0000 | 0.5696 | 0.7861 |
| 14 | Removed | 0.8417 | 0.5622 | 0.7333 |
| 141 | Retained | 1.0000 | 0.5366 | 0.8667 |
| 141 | Removed | 0.9333 | 0.5357 | 0.8444 |

After removing the target receive path, the largest pool still contains ten other receive events. A substitute path can score $(0.2+1+1+1)/4=0.8$, yielding an instance score of $(1+0.8+1)/3\approx 0.9333$ under maximum aggregation. With all three target paths present, the maximum is the most stable of the three methods as background paths are added. It prevents unrelated paths from diluting strong evidence, but can also assign high support when a specific event is missing.

## S10. Evidence for the four types of query perturbation

| Reference | Observed issue | Corresponding perturbation |
| --- | --- | --- |
| \[12\] [AttacKG: Constructing Technique Knowledge Graph from Cyber Threat Intelligence Reports](https://arxiv.org/pdf/2111.07093#page=8), [ESORICS 2022, pp. 589–609](https://doi.org/10.1007/978-3-031-17140-6_29) | In the reported examples, attack summaries yielded graphs with coarse, incomplete dependencies between entities. | Delete nodes or edges to simulate missing evidence. |
| [Wang et al., Exploiting Cyber Threat Intelligence for Indirect Attacks Against Serverless Infrastructures](https://doi.org/10.1109/TIFS.2025.3644790), IEEE TIFS, vol. 21, pp. 373–387 | In controlled experiments, manipulated intelligence associated benign IP addresses with malicious activity and spread through trusted CTI channels. | Insert an unrelated entity and its incident edges to simulate spurious evidence. |
| \[20\] [Expert Insights into Advanced Persistent Threats: Analysis, Attribution, and Challenges](https://www.usenix.org/system/files/usenixsecurity25-saha.pdf#page=13), [USENIX Security 2025, pp. 2185–2204](https://www.usenix.org/conference/usenixsecurity25/presentation/saha) | Interviewees described cases in which IP addresses and domain names were already obsolete when the intelligence arrived. | Replace addresses to simulate incorrect attributes. |
| \[22\] [Extractor, Table IV and Fig. 10(d)](https://arxiv.org/pdf/2104.08618#page=11) | The reported extraction errors included missing entities, spurious execution edges, and reversed dependencies. | Change an edge endpoint or reverse its direction to simulate an incorrect dependency. |

Bracketed numbers follow the paper’s reference list. Our response to ETh1 Q1 also cites the study by Wang et al. These studies informed our choice of four error types.

## S11. Publication status and bibliographic corrections

The NDSS 2026 version of KnowHow \[15\] and the IEEE EuroS&P 2021 version of Extractor \[22\] supersede the preprints cited in the submission. The table also lists the updated publication details for \[3\], \[13\], and \[18\].

| Reference | Verified publication details |
| --- | --- |
| \[3\] | Yongxin Cai, Jing Qiu, Qingming Li, Du Cheng, Lei Chen. *From Texts to Rules: Generating Sigma Rules with Large Language Models from Cyber Threat Reports*. [35th USENIX Security Symposium, 2026, pp. 2365–2384](https://www.usenix.org/conference/usenixsecurity26/presentation/cai). |
| \[13\] | Yijie Lin, Mouxing Yang, Peng Hu, Jiancheng Lv, Hao Chen, Xi Peng. *Learning With Partial and Noisy Correspondence in Graph Matching*. [IEEE TPAMI, vol. 48, no. 7, 2026, pp. 8234–8249](https://researchportal.hkust.edu.hk/en/publications/learning-with-partial-and-noisy-correspondence-in-graph-matching/). DOI [10.1109/TPAMI.2026.3670236](https://doi.org/10.1109/TPAMI.2026.3670236). |
| \[15\] | Yuhan Meng, Shaofei Li, Jiaping Gui, Peng Jiang, Ding Li. *KnowHow: Automatically Applying High-Level CTI Knowledge for Interpretable and Accurate Provenance Analysis*. [NDSS 2026](https://www.ndss-symposium.org/wp-content/uploads/2026-s199-paper.pdf). DOI [10.14722/ndss.2026.230199](https://doi.org/10.14722/ndss.2026.230199). |
| \[18\] | Xuebo Qiu, Mingqi Lv, Tiantian Zhu, Yimei Zhang, Tieming Chen. *ProHunter: A Comprehensive APT Hunting System Based on Whole-System Provenance*. [Computers & Security, vol. 167, 2026, article 104907](https://dblp.dagstuhl.de/rec/journals/compsec/QiuLZZC26.html). DOI [10.1016/j.cose.2026.104907](https://doi.org/10.1016/j.cose.2026.104907). |
| \[22\] | Kiavash Satvat, Rigel Gjomemo, V. N. Venkatakrishnan. *Extractor: Extracting Attack Behavior from Threat Reports*. [IEEE EuroS&P 2021, pp. 598–615](https://dblp.org/rec/conf/eurosp/SatvatGV21). DOI [10.1109/EuroSP51992.2021.00046](https://doi.org/10.1109/EuroSP51992.2021.00046). |
