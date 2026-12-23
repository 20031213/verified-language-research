# Locating Errors in Lean Proofs under a Verification Budget

## Abstract

Lean diagnostics can point outside the smallest proof region whose replacement allows the remaining declaration to check. We tested 1,571 eligible single regions in 194 parsed failures drawn from 603 generation requests. Of 115 scripts with an isolating region, a policy requiring coverage of every diagnostic line found 92 in 106 queries. Twenty-one attainable scripts had no region covering all diagnostic lines. At a budget of eight queries per script, diagnostic-ordered depth-first search with an initial coverage pass and a post hoc flat ranking isolated the same 114 scripts, using 586 and 577 queries respectively. For this corpus, retaining spans outside the reported lines recovered cases excluded by the coverage rule. The flat ranking matched the traversal's observed coverage. In the single-region analysis, each logical query masks one eligible span with `sorry` and checks the edited declaration in Lean. A successful mask establishes local checkability under a placeholder assumption. It does not identify a causal fault or demonstrate that a replacement proof can be synthesized.

Keywords: Lean, proof diagnostics, fault localization, abstract syntax trees, verification budgets

## 1  Introduction

In one generated proof, Lean reported a failure on line 8, where the theorem statement ended. None of the eligible proof regions included that line. Yet replacing the tactic `linarith` on line 25 with `sorry` allowed the remaining declaration to check. A procedure that confined its search to the reported line could never have returned this location.

This example raises a practical question for an interactive proof assistant. Given a failed declaration and a small budget of additional checks, which region should a tool show the user first? A report spanning most of the proof preserves little information. Testing every tactic in source order can also be expensive, especially when no single tactic or block suffices. Our objective is to return a small, independently checkable candidate for inspection. We stop before generating a replacement proof.

We distinguish three uses of diagnostic information. A structural rule can use a reported position to select a parent or sibling group. A coverage constraint can require a candidate to contain all reported lines. A ranking can prefer regions containing more reported lines while retaining other regions for later inspection. These choices differ most sharply when the evidence from Lean is incomplete or points outside the relevant proof block.

We define isolation by rechecking a declaration after masking one supported region. We analyze when diagnostic coverage permits a minimum-cost return and when a complete traversal finds an isolating region. We then compare these policies with size-only and diagnostic-ranked searches over the same 1,571 native spans.

## 2  Related work and scope

Chen et al. [1, Sect. 4.2] use structural backtracking in MathEye's optimistic checker. Check masks an enclosing block and ascends when the error persists. Our comparison uses a common set of spans to measure the checks needed to isolate a failure; it excludes MathEye's parser recovery and subsequent proof synthesis.

Masking program fragments and minimizing the cost of an error source also have a history in type-error localization. Pavlinović, King and Wies [4] use constraint solving to locate low-cost error sources. We treat Lean as an external checker and count the edited declarations submitted to it. This lets us compare ordering rules without encoding elaboration or tactic execution as constraints. Minimum cost in our study is relative to an explicit list of spans and a fixed set of observations.

Lean 4 combines a theorem prover with a programming language [5]. We use its parser to identify tactic spans and its diagnostics to order checks. We fix Lean and Mathlib at their respective 4.36.0 releases [6, 7], since the available tactics and the interpretation of a declaration depend on the environment. LeanDojo [8] provides infrastructure for extracting proof data and interacting with Lean during theorem proving. Our unit of observation is a rechecked declaration with specified spans masked. We use archived Lean runs directly.

The benchmarks supply formal declarations alongside mathematical problems [2, 3]. We study errors in generated proof bodies with the declaration fixed. Our observations cannot determine whether a formal statement captures the intent of a natural-language problem.

## 3  What counts as a location?

### 3.1  Candidate regions and observations

For a declaration s, let V be the finite set of supported proof regions. Each region v has a half-open character range, an inclusive line interval I(v), and a cost c(v) equal to the number of non-whitespace characters removed. The masking fraction is c(v)/N, where N is the number of non-whitespace characters in the original proof body. For a fixed script with N > 0, these measures induce the same ordering.

For a single-region query, replace exactly v with `sorry` in a fresh copy of s. We record a hit if the declaration produces no Lean error and the expected placeholder warning is present. We also check the placeholder dependency in the successful native probes. The result is evidence that the surrounding code checks under the assumption introduced by the placeholder. A masked tactic may have been valid in isolation. In particular, an earlier choice of tactic may have created an inappropriate goal.

Let W be the set of successful single regions. A script is attainable when W is nonempty. A minimum hit returns a member of W with the least c(v), allowing ties. A hit at budget b must occur within the first b queries on that script. We report the total number of such hits and the sum of queries actually used, including failed checks. An abstention uses zero queries. A logical query counts one requested declaration check, including a cache hit. The cost model excludes batch startup, parsing, cache management and elapsed time. In the combined policies of Section 6.4, identical masks are requested only once.

### 3.2  Why a complete audit helps

Once a successful region has been observed, it suffices to check every strictly cheaper candidate to certify its minimum cost. Under arbitrary fixed checker outcomes this condition is also necessary. If a cheaper candidate is untested and no cheaper success is known, two assignments of outcomes agree on every observation yet give opposite answers about minimality. The same argument requires testing every candidate to certify that W is empty.

We extended an earlier audit of cheaper candidates to every supported single region. The audit supplies a common reference for comparing policies. During replay the policy sees a candidate outcome only when it requests that candidate. The investigators had access to earlier results when designing the later policies, so these comparisons are exploratory.

## 4  Search policies

Figure 1 shows how DirectDFS shares a query budget between its initial coverage test and the subsequent traversal.

![DirectDFS selection and verification loop](figures/fig1.png)

**Fig. 1** DirectDFS uses a single budget. A miss returns control to the active phase. Once DFS starts, it never returns to Direct. Exhausting the budget alone cannot establish that no isolating span exists

### 4.1  Direct selection

Let L be the nonempty set of original diagnostic lines. Direct starts with these lines as constraints and a pool containing all candidates. It selects the cheapest untested interval containing all constraints. For native candidates we break cost ties by source start and then end. If there is no feasible candidate, Direct abstains or stops. Otherwise it probes the selected region and returns immediately on success. We allow at most two probes.

After a failed replacement collapsing lines a through b onto line a, we keep residual positions before a, drop positions on the ambiguous replacement line, and map a later line j back to j + b − a. We add these lines to the original constraints before selecting again. The next edit always starts from the original declaration. This line-based rule deliberately discards column information.

**Proposition 1.** Direct visits distinct candidates in nondecreasing cost order. A hit on the first probe has minimum cost among regions covering L. A successful search returns a minimum over V if some cheapest successful region remains feasible until selection or termination.

**Proof.** Each failure removes the selected candidate and can only add constraints. The feasible set therefore shrinks. Removing its cheapest element and possibly others cannot decrease the next selected cost. While a cheapest successful region remains feasible, the selected cost is at most its cost. A successful selection must then attain the minimum. The first-attempt statement follows by applying the same argument to the initial feasible set. The survival assumption need not hold for Lean diagnostics.

A closed interval contains a nonempty set of lines exactly when it contains both extreme lines. With n candidates, m original positions, q probes and r residual positions, repeated scans with these two endpoints require O(m + (q + 1)n + r) selection time and O(n) storage including the pool. This excludes editing and Lean execution. The endpoint implementation reproduced the recorded paths of the original line-set implementation on all 194 parsed scripts.

### 4.2  Traversal and ranking

We form a forest by assigning each span to its smallest strict enclosing span. ErrorDFS orders siblings by decreasing number of distinct original diagnostic lines in their intervals, breaking ties in source order. It visits children before their parent. DirectDFS first runs Direct and then continues with ErrorDFS, skipping every previously tested region. Both phases draw on the same per-script budget.

**Algorithm 1. DirectDFS for a parsed declaration**

```
seen ← empty set
run Direct for at most min(2, budget) probes
record its queried spans in seen and return any hit
for v in diagnostic-ordered postorder of the forest
    if v belongs to seen then continue
    if size(seen) = budget then return budget exhausted
    add v to seen
    if masking v in the original declaration succeeds then return v
return no isolating single region
```

**Proposition 2.** With at least n queries available, DirectDFS returns a hit exactly when W is nonempty. The same holds for any complete ordering that skips only previously tested regions.

**Proof.** Postorder visits every vertex of the finite forest once. Every skipped vertex was already checked by Direct. Thus a run without an earlier hit tests all n regions. Conversely, a returned region has passed the isolation check. Completeness says nothing about the cost of the first hit.

Figure 2 traces the first three probes on DeepSeek W19. After the only span covering both diagnostic lines fails, the traversal explores a smaller subtree.

![A recorded search through the W19 span forest](figures/fig2.png)

**Fig. 2** Direct tests v9, the only span covering both diagnostics. ErrorDFS then visits v6 before its parent v7. Masking v6 leaves an error. Masking the entire local lemma v7 in the original proof isolates the failure. The span tree is shown for context. The proof body cannot be queried. This run uses seed 303 and is separate from the seed-101 example discussed in Section 7

We compare source-order preorder and postorder, increasing cost alone (Size), and a post hoc baseline (Flat) introduced after inspecting the traversal results. Flat sorts all spans by decreasing diagnostic-line count and then increasing cost and source offsets. It uses the same native spans without traversing parent-child links. Size returns a minimum whenever it succeeds because every cheaper candidate precedes the returned one. Flat tests the same first region as Direct when a covering region exists. If none exists, Flat can still query a region.

### 4.3  Structural backtracking

FirstAST starts at the innermost supported span containing the first diagnostic position and tries its ancestors. MultiAST may keep a replacement if subsequent diagnostics map outside it, then continue from a mappable diagnostic. It can return a set of disjoint spans. We count each tested declaration as one query regardless of its number of placeholders. We report multi-region results separately because the search space and the meaning of a minimum change.

## 5  Study design

### 5.1  From generation requests to parsed failures

Table 1 reports generation outcomes and parser acceptance by model. We used 22 Lean Workbook tasks [2] and 45 PutnamBench tasks [3]. DeepSeek-Prover-V2-7B, Goedel-Prover-V2-8B and Qwen2.5-Coder-3B-Instruct received the same user messages at seeds 101, 202 and 303. We used the embedded chat templates, temperature 0.7, top-p 1 and a limit of 1,024 generated tokens. Lean and Mathlib were at version 4.36.0 [6, 7]. We report a repeated run on the same tasks and seeds as an earlier run. After device renumbering, the resumption script selected the NVIDIA GeForce RTX 4050 by name. The resumption log (progress_1223.log) records Vulkan1 for 18 Goedel requests (P40–P45) and all 201 Qwen requests. Exact device allocation per request was not archived. This limits reproducibility.

**Table 1. Generation outcomes and entry into the native analysis.** Parsed is a subset of located failures. Each model received 201 requests.

| Model | Truncated | Rejected | Verified | Located failures | Parsed |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 0 | 4 | 44 | 153 | 153 |
| Goedel | 144 | 4 | 34 | 19 | 15 |
| Qwen | 96 | 49 | 1 | 55 | 26 |
| Total | 240 | 57 | 79 | 227 | 194 |

Rejections include declaration and filtering failures. Of the 227 failed declarations with diagnostic positions, 33 failed the Lean command parser. The 194 parsed declarations represent 58 tasks. We extracted members and blocks of tactic sequences, merged identical spans and excluded spans removing the whole proof body. Sixteen scripts with no eligible span remain in all native denominators.

The 1,024-token cap truncated 144/201 Goedel outputs and 96/201 Qwen outputs. Of the 115 scripts admitting a single isolating region, DeepSeek contributed 102/115, Goedel 11/115 and Qwen 2/115. These fractions describe the composition of the attainable set. They do not estimate a generator's success probability. The decoding cap and the compatibility of generated syntax with the parser and span extractor confound comparisons across generators.

**Denominators and zero coding.** Figure 3 shows how each selection step changes the denominator. The generation ledger contains 603 requests. The frozen analysis scores each model separately over its 201 requests. A request earns zero unless it yields a minimum hit within the cap. Truncations, rejections and already verified proofs therefore contribute zero localization yield. The conditional source-tree analysis retains all 227 failures with located diagnostics. For its hit indicators, a script with no supported target, an abstention or a failed search contributes zero. The native AST analysis excludes the 33 parse failures and retains 194 parsed scripts. All 16 without candidates contribute zero hits, as do abstentions and unsuccessful searches. A failed probe consumes a query even when its hit indicator is zero. Conditioning on the 115 attainable scripts answers the separate question of how many available solutions a policy found.

![Cohorts and scoring rules](figures/fig3.png)

**Fig. 3** The analysis populations are nested. The frozen comparison scores requests separately by model. The final group conditions on the existence of an isolating single span

The analysis follows four nested counts: 603 generation requests, 227 failures with located diagnostics, 194 scripts accepted by the native parser, and 115 scripts with at least one isolating single span. The native policy comparisons use all 194 parsed scripts; conditioning on the 115 attainable scripts answers a separate question about search coverage. The 1,024-token limit and parser compatibility affect entry into these groups. We do not use the resulting model counts to rank generator capability.

### 5.2  Earlier structural study and frozen contrast

Our earlier source tree, V2, attached the first diagnostic in emission order to its deepest enclosing node. Rule A chose its parent at depths of at least two. Rule B selected direct explicit branches when the mapped node had two or more such children. Consecutive local lemmas did not count as branches. The union of the two rules fired in 23 of 227 scripts at the first diagnostic, in 24 across all diagnostics and in 44 on scanning the tree. Of the 18 scripts with an isolating V2 candidate, 11 also activated a rule at some diagnostic. This intersection concerns scripts and does not imply that the rule selected the successful region.

Before generation, the local v1.7 protocol fixed the V2 comparison, its endpoint and its decision rule. The comparison concerned DirectE, which spends unused Direct budget on untested all-diagnostic rule targets in node order, against preorder DFS on V2. The outcome was a minimum hit per generation request at cap one. We averaged paired differences within tasks and resampled the 67 tasks 10,000 times (seed 1601) for this frozen V2 contrast only. Estimated differences in percentage points were 3.98 for DeepSeek (95% percentile interval 0.50 to 8.46), 1.99 for Goedel (0.50 to 3.98) and zero for Qwen. The protocol required a positive lower interval bound, at least ten tasks with a discordant trial and a positive difference after excluding requests with a recorded timeout. These criteria applied separately to each model. Only four, four and zero tasks, respectively, showed a difference. The 95% intervals apply only to this V2 contrast. Later native AST comparisons are exploratory. The primary comparison did not meet its decision rule.

DirectE spent 29 queries for 18 isolations. Direct alone spent 18 for the same count. This motivated examining selection separately from fallback. The native analysis below changes the candidate set and the policies. It cannot reverse the frozen result.

## 6  Results

### 6.1  Which failures admit a single isolating region?

The complete audit combines 1,491 archived single-region observations and 80 additional checks. Among 1,571 candidates across 194 scripts, 115 scripts admitted at least one isolating region. The attainable counts were 102 of 153 for DeepSeek, 11 of 15 for Goedel and 2 of 26 for Qwen. Of the other 79 scripts, 16 had no candidates and 63 failed every eligible single replacement.

Direct isolated 92 scripts in 106 queries. It attained a minimum on 89 of its 92 successes (96.7%) and on 89 of the 115 attainable scripts (77.4%). Of the 23 missed attainable cases, 21 had no span covering all diagnostic lines. The remaining two were queried unsuccessfully. The opening example is DeepSeek P04, seed 101. Its successful eight-character mask lay entirely outside the reported line.

Coverage also failed in the other direction. Fourteen of the 103 first probes failed despite covering every diagnostic line. Three recovered on a second probe. In DeepSeek P01, seed 101, the diagnostic pointed to a local lemma header on line 7. Direct's second attempt isolated the failure by removing 79 of 136 non-whitespace characters. Masking only lines 8–9 succeeded at a cost of 22 characters. The coverage constraint had excluded the cheaper region before the first query.

### 6.2  How much does diagnostic ordering buy?

Table 2 compares single-region policies at three query caps and at their respective stopping points. Sections 6.2–6.4 report descriptive paired counts on the 194 parsed scripts. No task-cluster bootstrap intervals or significance tests were computed for these native AST comparisons. The intervals in Section 5.2 apply only to the frozen V2 contrast.

**Table 2. Single-region policies on the same 194 scripts.** Each entry gives queries / isolated scripts / minimum hits, in that order. All 194 parsed scripts are included. Stop allows each policy to reach its own stopping condition.

| Policy | Cap 1 | Cap 4 | Cap 8 | Stop |
|---|---:|---:|---:|---:|
| FirstAST | 155 / 86 / 83 | 202 / 91 / 87 | 210 / 94 / 90 | 210 / 94 / 90 |
| Direct | 103 / 89 / 88 | 106 / 92 / 89 | 106 / 92 / 89 | 106 / 92 / 89 |
| Preorder | 178 / 6 / 3 | 607 / 65 / 51 | 894 / 104 / 84 | 1265 / 115 / 93 |
| Postorder | 178 / 8 / 8 | 619 / 56 / 56 | 942 / 97 / 95 | 1452 / 115 / 113 |
| Size | 178 / 10 / 10 | 613 / 59 / 59 | 930 / 98 / 98 | 1441 / 115 / 115 |
| ErrorDFS | 178 / 89 / 89 | 415 / 101 / 101 | 622 / 110 / 108 | 1007 / 115 / 113 |
| DirectDFS | 178 / 93 / 92 | 400 / 107 / 104 | 586 / 114 / 109 | 878 / 115 / 110 |
| Flat | 178 / 94 / 93 | 394 / 109 / 106 | 577 / 114 / 111 | 869 / 115 / 112 |

At one query per script, Direct used 103 queries and isolated 89 scripts; FirstAST used 155 and isolated 86. Direct abstained on 91 scripts. Of the minimum hits, 79 were shared, nine were unique to Direct and four were unique to FirstAST. Goedel accounted for four of the five net additional minimum hits. At cap one, DirectDFS isolated 93 scripts in 178 queries.

Figure 4 shows how isolation rates change as the per-script budget increases. Changing only the order of siblings in postorder raised first-query hits from 8 to 89. In the flat comparison, adding diagnostic priority to Size raised the count from 10 to 94. Both comparisons preserve the 178 first queries. Thus the observed gain from prioritizing diagnostics does not depend on allowing a policy to abstain.

![Isolation rate by query cap](figures/fig4.png)

**Fig. 4** Isolation rate at each per-script query cap. The denominator is 194 parsed scripts, including 16 without eligible spans. Flat was designed after inspection of traversal results

### 6.3  Does the tree traversal add value beyond ranking?

Flat is a post hoc control for the contribution of traversal beyond diagnostic ranking. At cap four, Flat found two cases missed by DirectDFS and lost none. At cap eight, Flat used 577 queries and DirectDFS used 586 to isolate the same 114 scripts. Both first reached all 115 at cap 13 in this sample. This observed cap gives no guarantee for unseen declarations.

Table 3 breaks down the uncapped query totals and minimum hits by generator.

**Table 3. Uncapped search by generator.** All three complete policies recovered the attainable count in each row. Entries give queries / minimum hits.

| Model | Attainable | ErrorDFS | DirectDFS | Flat |
|---|---:|---:|---:|---:|
| DeepSeek | 102 | 549 / 100 | 487 / 97 | 477 / 99 |
| Goedel | 11 | 149 / 11 | 106 / 11 | 107 / 11 |
| Qwen | 2 | 309 / 2 | 285 / 2 | 285 / 2 |
| Total | 115 | 1007 / 113 | 878 / 110 | 869 / 112 |

On the 115 attainable scripts, Flat reached the first hit earlier in three cases and DirectDFS did so in one. The other 111 required equal query counts. Uncapped, Flat used 869 queries against 878 for DirectDFS and returned two more minima. DirectDFS used 30.6% fewer logical queries than preorder. Flat, the post hoc control, reached the same coverage with fewer queries. The comparison with preorder cannot separate the effects of diagnostic priority and tree traversal.

Certifying absence requires checking every eligible span when outcomes of untested spans remain unrestricted. The 79 unattainable scripts contained 700 spans, so every complete ordering used 700 queries on them. These checks accounted for 80.6% of Flat's total. On attainable scripts alone, Flat required 169 queries and DirectDFS 178.

### 6.4  When more than one region can be returned

MultiAST isolated 115 scripts in 270 queries, including 26 successful masks with several holes. Figure 5 shows that 93 of these scripts also admitted a single isolating region. MultiAST isolated 22 scripts with no successful single region and missed 22 with a single-region solution.

![Overlap between the single-region audit and MultiAST](figures/fig5.png)

**Fig. 5** Each approach identifies 115 scripts, but only 93 are common to both. The two middle rows show scripts reached by only one approach. The last row includes scripts without an eligible span

Replaying MultiAST first and then DirectDFS on failures, with identical masks reused, isolated 137 of 194 scripts in 724 logical queries. Reversing these policies gave the same union in 962 queries. Among the remaining 57 scripts, 16 had no candidate and 41 had candidates but no observed success. We did not enumerate arbitrary combinations. The union is an observed lower bound on attainable coverage when several regions are allowed. The single-region audit cannot certify joint minimality across multiple holes or substitute for evaluating actual patch synthesis.

## 7  Discussion and limitations

The coverage rule offers a short first pass: Direct used 106 queries to isolate 92 scripts and stopped without a hit on the remaining 102. Of the 23 attainable scripts it missed, 21 had no span covering all diagnostic lines. A tool that needs to continue searching can retain those spans and rank them by diagnostic coverage. At cap eight, Flat and DirectDFS each isolated 114 scripts, with 577 and 586 queries respectively. If the goal is the smallest supported span, Size checks candidates in increasing cost order and certifies a minimum on its first hit.

For DeepSeek W19, seed 101, the V2 tree exposed a local lemma body covering 74.8% of the proof (113/151 non-whitespace characters, record W19_101, DeepSeek V2 DFS, node 1). The native tree exposed the final `linarith` inside that lemma on line 9 (8/151, 5.3%, native node 3). The seed-303 trace in Figure 2 comes from a separate run. Extractor boundaries changed which spans the search could test on this script. The observed benefit of the tree lies in defining those boundaries; Section 6.3 compares traversal with a flat diagnostic ranking.

Replacing a span with sorry tests whether the remaining declaration checks under the placeholder assumption. A successful mask can hide several obligations, and disjoint masks can produce the same checker outcome. Measuring causal localization would require controlled faults or independent labels. A declaration containing a placeholder remains incomplete. Single-span minimality also gives no guarantee of joint minimality for several masks or of successful patch synthesis.

The pooled results reflect a selected sample. Under the 1,024-token cap, 144/201 Goedel and 96/201 Qwen outputs were truncated. Compatibility with the native parser further affected entry into the analysis. DeepSeek supplied 102/115 attainable scripts, Goedel 11/115, and Qwen only 2/115. These selection effects preclude attributing differences to model quality. We do not rank the generators.

Seeds share tasks and probes share scripts. Flat was designed after the traversal results were inspected. The 10,000 task-level resamples in Section 5.2 apply only to the frozen V2 comparison. The native AST comparisons report descriptive paired counts without task-cluster confidence intervals. A prospective test should freeze the extractor, ranking rules and query cap before collecting new tasks.

## 8  Conclusion

At one query per script, Flat isolated 94 scripts versus 10 for Size. At eight queries, Flat and DirectDFS isolated the same 114 of 194 parsed scripts, using 577 and 586 queries respectively. Requiring all diagnostics to fall inside a span excluded 21 attainable scripts. These counts favor retaining out-of-line candidates when coverage matters; the post hoc comparison leaves the performance of the policies on new tasks open.

## Statements and declarations

Funding. The author received no funding for this research.

Competing interests. The author declares no competing interests.

Use of AI. Language models generated the proof attempts. AI tools assisted with analysis code, literature searches, drafting and revision. The single-region reference uses Lean replay.

Author contributions (CRediT). The sole author contributed Conceptualization, Methodology, Investigation, and Writing – review and editing.

Version freeze. Manuscript v29 reports analysis ledger snapshot v2.4. The archived v0.6–v1.0 cohorts supply no additional observations. The v2.0 backtracking archive is retained as a fixed record of native probes on the same scripts. Later audits reuse matching observations without counting them as independent samples. No historical cohort was pooled with the repeated run. Only the V2 comparison in Section 5.2 was frozen prospectively. The analysis snapshot does not confer prospective status on the native comparisons.

Data availability. Online Resource 1 contains the analysis ledgers. Their CSV files and manifest are identical to those in Review-ledgers.zip under papers/v29 at commit f3e189d9d355e3a0f826e16912028b83b896721b in this repository. Online Resource 2 provides the scripts and inputs for aggregate checks and selected Lean replays. The supplements omit model weights, the full Lean/Mathlib installation and the complete set of edited declarations.

The repository archives the experimental Mathlib sources under third_party/mathlib4 at commit 14b1819a9082325dd77c352591a91dd7f9c7b2fc. The paths and Git blob hashes of Mathlib.lean and all 8,712 Lean modules under Mathlib/ match Mathlib v4.36.0 [7] (upstream commit fc4f59e577feb1a4956671bc04ac18aaaf8cd842). The local installation lacks Git history. This comparison establishes source identity for those files only.

### Supplementary information

**Online Resource 1** (ESM_1.zip) — Eighteen CSV ledgers for Tables 1–3 and the empirical figures, with relative paths and SHA-256 checksums in manifest.csv.

**Online Resource 2** (ESM_2.zip) — Ledger audit, native span extractor, Lean toolchain and dependency files, and representative W19 replays for seeds 101 and 303.

Generation and source selection. v17_models contains prospective.csv under each of deepseek, goedel and qwen, plus comparison.csv. v21_paper contains cases.csv and cohort.csv.

Native probes and minima. v20_backtrack contains traces.csv and summary.csv. v22_theory contains certificates.csv, summary.csv and paired.csv.

Traversal and controls. v23_dfs contains nodes.csv, traces.csv, summary.csv, fallback.csv and multi_first.csv. v24_jar contains paired.csv and controls.csv.

## References

[1] Chen, Y., Liu, H., Qian, R., Shan, J., Yang, X., Ding, Y., Bastani, O., Feng, Y. (2026). [From Sorry to QED: Refining LLM Math Proofs via Angelic Execution](https://arxiv.org/abs/2611.22103). Preprint.

[2] Ying, H., Wu, Z., Geng, Y., Wang, J., Lin, D., Chen, K. (2024). [Lean Workbook: A Large-Scale Lean Problem Set Formalized from Natural Language Math Problems](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bf236666a2cc5f3ae05d2e08485efc4c-Abstract-Datasets_and_Benchmarks_Track.html). Advances in Neural Information Processing Systems 37, Datasets and Benchmarks Track.

[3] Tsoukalas, G., Lee, J., Jennings, J., Xin, J., Ding, M., Jennings, M., Thakur, A., Chaudhuri, S. (2024). [PutnamBench: Evaluating Neural Theorem-Provers on the Putnam Mathematical Competition](https://papers.nips.cc/paper_files/paper/2024/hash/1582eaf9e0cf349e1e5a6ee453100aa1-Abstract-Datasets_and_Benchmarks_Track.html). Advances in Neural Information Processing Systems 37, Datasets and Benchmarks Track.

[4] Pavlinović, Z., King, T., Wies, T. (2015). Practical SMT-based type error localization. In: Proceedings of the 20th ACM SIGPLAN International Conference on Functional Programming (ICFP 2015), pp. 412–423. ACM. https://doi.org/10.1145/2784731.2784765

[5] de Moura, L., Ullrich, S. (2021). [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37). Automated Deduction – CADE 28, LNCS 12699, pp. 625–635. Springer.

[6] Lean developers. Lean 4, release v4.36.0. https://github.com/leanprover/lean4/releases/tag/v4.36.0

[7] The mathlib Community. Mathlib for Lean 4, release v4.36.0. https://github.com/leanprover-community/mathlib4/releases/tag/v4.36.0

[8] Yang, K., Swope, A., Gu, A., Chalamala, R., Song, P., Yu, S., Godil, S., Prenger, R.J., Anandkumar, A. (2023). [LeanDojo: Theorem Proving with Retrieval-Augmented Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4441469427094f8873d0fecb0c4e1cee-Abstract-Datasets_and_Benchmarks.html). Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track.
