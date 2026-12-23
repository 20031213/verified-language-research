# Locating Errors in Lean Proofs under a Verification Budget

Code and materials: [https://github.com/20031213/verified-language-research](https://github.com/20031213/verified-language-research)

## Abstract

Lean reports where checking a proof failed. A developer may instead need a small region that can be set aside while the rest of the proof is checked. We investigate how diagnostic locations should guide that search. Among 603 model-generated proof attempts on 67 tasks, 227 failed with located diagnostics and 194 of these parsed successfully. We checked all 1,571 eligible single regions in the parsed scripts. In 115 scripts at least one replacement with a temporary placeholder isolated the failure. A policy requiring coverage of every diagnostic line isolated 92 scripts in 106 queries. On 21 further scripts no region covered all diagnostic lines, although a single replacement sufficed. Using diagnostics to order a complete search recovered all 115 cases. With eight queries allowed per script, diagnostic-guided depth-first search preceded by the coverage policy and a simple ranking of spans isolated the same 114 scripts in 586 and 577 queries, respectively. The results support using diagnostic coverage as a priority when omissions are costly. They provide little evidence of an additional advantage from traversal order. Isolation measures what can be checked under a placeholder assumption and leaves the causal fault open.

Keywords: Lean, proof diagnostics, fault localization, abstract syntax trees, verification budgets

## 1  Introduction

In one generated proof, Lean reported a failure on line 8, where the theorem statement ended. None of the eligible proof regions included that line. Yet replacing the tactic `linarith` on line 25 with `sorry` allowed the remaining declaration to check. A procedure that confined its search to the reported line could never have returned this location.

This example raises a practical question for an interactive proof assistant. Given a failed declaration and a small budget of additional checks, which region should a tool show the user first? A report spanning most of the proof preserves little information. Testing every tactic in source order can also be expensive, especially when no single tactic or block suffices. Our objective is to return a small, independently checkable candidate for inspection. We stop before generating a replacement proof.

We distinguish three uses of diagnostic information. A structural rule can use a reported position to select a parent or sibling group. A coverage constraint can require a candidate to contain all reported lines. A ranking can prefer regions containing more reported lines while retaining other regions for later inspection. These choices differ most sharply when the evidence from Lean is incomplete or points outside the relevant proof block.

We make three contributions. First, we give an operational definition of single-region isolation and separate the number of checks, the observed frequency of finding a region, and the size of the returned region. Second, we specify a selective policy and a complete search with diagnostic ordering, and establish the conditions under which each can return a minimum. Third, we evaluate every eligible single region in a fixed corpus. The resulting table lets us identify which omissions follow from the candidate set, which follow from the selection rule, and how much of the observed efficiency survives a simple ranking control.

## 2  Related work and scope

Chen et al. [1, Sect. 4.2] describe CHECK, a component of a proof-refinement system. It replaces a failing tactic with a placeholder and can ascend the syntax tree to an enclosing block. Useful edits may persist while other failures are processed. Our backtracking comparison follows this idea on a common set of spans. It omits their parser recovery and subsequent proof synthesis. Its results describe our implementation.

Masking program fragments and minimizing the cost of an error source also have a history in type-error localization. Pavlinović, King and Wies [4] use constraint solving to locate low-cost error sources. We treat Lean as an external checker and count the edited declarations submitted to it. This lets us compare ordering rules without encoding elaboration or tactic execution as constraints. Minimum cost in our study is relative to an explicit list of spans and a fixed set of observations.

The benchmarks supply formal declarations alongside mathematical problems [2, 3]. We study errors in generated proof bodies with the declaration fixed. Our observations cannot determine whether a formal statement captures the intent of a natural-language problem.

## 3  What counts as a location?

### 3.1  Candidate regions and observations

For a declaration s, let V be the finite set of supported proof regions. Each region v has a half-open character range, an inclusive line interval I(v), and a cost c(v) equal to the number of non-whitespace characters removed. Dividing by the non-whitespace length of the original proof body gives the edit fraction. Both costs induce the same within-script order.

For a single-region query, replace exactly v with `sorry` in a fresh copy of s. We record a hit if the declaration produces no Lean error and the expected placeholder warning is present. We also check the placeholder dependency in the successful native probes. The result is evidence that the surrounding code checks under the assumption introduced by the placeholder. A masked tactic may have been valid in isolation. In particular, an earlier choice of tactic may have created an inappropriate goal.

Let W be the set of successful single regions. A script is attainable when W is nonempty. A minimum hit returns a member of W with the least c(v), allowing ties. A hit at budget b must occur within the first b queries on that script. We report the total number of such hits and the sum of queries actually used, including failed checks. An abstention uses zero queries. Cached observations count as queries when a policy requests them. Batch startup, parsing and elapsed time are outside this cost model.

### 3.2  Why a complete audit helps

Once a successful region has been observed, it suffices to check every strictly cheaper candidate to certify its minimum cost. Under arbitrary fixed checker outcomes this condition is also necessary. If a cheaper candidate is untested and no cheaper success is known, two assignments of outcomes agree on every observation yet give opposite answers about minimality. The same argument requires testing every candidate to certify that W is empty.

We extended an earlier audit of cheaper candidates to every supported single region. The audit supplies a common reference for comparing policies. During replay the policy sees a candidate outcome only when it requests that candidate. The investigators had access to earlier results when designing the later policies, so these comparisons are exploratory.

## 4  Search policies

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

We compare source-order preorder and postorder, increasing cost alone (Size), and a flat ranking (Flat). Flat sorts all spans by decreasing diagnostic-line count and then increasing cost and source offsets. It uses the same native spans without traversing parent-child links. Size returns a minimum whenever it succeeds because every cheaper candidate precedes the returned one. Flat tests the same first region as Direct when a covering region exists. If none exists, Flat can still query a region.

### 4.3  Structural backtracking

FirstAST starts at the innermost supported span containing the first diagnostic position and tries its ancestors. MultiAST may keep a replacement if subsequent diagnostics map outside it, then continue from a mappable diagnostic. It can return a set of disjoint spans. We count each tested declaration as one query regardless of its number of placeholders. We report multi-region results separately because the search space and the meaning of a minimum change.

## 5  Study design

### 5.1  From generation requests to parsed failures

We used 22 Lean Workbook tasks [2] and 45 PutnamBench tasks [3]. DeepSeek-Prover-V2-7B, Goedel-Prover-V2-8B and Qwen2.5-Coder-3B-Instruct received the same user messages at seeds 101, 202 and 303. We used the embedded chat templates, temperature 0.7, top-p 1 and a limit of 1,024 generated tokens. Lean and Mathlib were at version 4.36.0. We report a repeated run on the same tasks and seeds as an earlier run. The inference device changed during resumption.

**Table 1. Generation outcomes and entry into the native analysis.** Parsed is a subset of located failures. Each model received 201 requests.

| Model | Truncated | Rejected | Verified | Located failures | Parsed |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 0 | 4 | 44 | 153 | 153 |
| Goedel | 144 | 4 | 34 | 19 | 15 |
| Qwen | 96 | 49 | 1 | 55 | 26 |
| Total | 240 | 57 | 79 | 227 | 194 |

Rejections include declaration and filtering failures. Of the 227 failed declarations with diagnostic positions, 33 failed the Lean command parser. The 194 parsed declarations represent 58 tasks. We extracted members and blocks of tactic sequences, merged identical spans and excluded spans removing the whole proof body. Sixteen scripts with no eligible span remain in all native denominators.

### 5.2  Earlier structural study and frozen contrast

Our earlier source tree, V2, attached the first diagnostic in emission order to its deepest enclosing node. Rule A chose its parent at depths of at least two. Rule B selected direct explicit branches when the mapped node had two or more such children. Consecutive local lemmas did not count as branches. The union of the two rules fired in 23 of 227 scripts at the first diagnostic, in 24 across all diagnostics and in 44 on scanning the tree. Of the 18 scripts with an isolating V2 candidate, 11 also activated a rule at some diagnostic. This intersection concerns scripts and does not imply that the rule selected the successful region.

The locally frozen comparison concerned DirectE, which spends unused Direct budget on untested all-diagnostic rule targets in node order, against preorder DFS on V2. The outcome was a minimum hit per generation request at cap one. We averaged paired differences within tasks and resampled the 67 tasks 10,000 times. Estimated differences in percentage points were 3.98 for DeepSeek (95% percentile interval 0.50 to 8.46), 1.99 for Goedel (0.50 to 3.98) and zero for Qwen. Only four, four and zero tasks respectively showed a difference, below the required ten. The primary comparison did not meet its decision rule.

DirectE spent 29 queries for 18 isolations. Direct alone spent 18 for the same count. This motivated examining selection separately from fallback. The native analysis below changes the candidate set and the policies. It cannot reverse the frozen result.

## 6  Results

### 6.1  Which failures admit a single isolating region?

The complete audit combines 1,491 archived single-region observations and 80 additional checks. Among 1,571 candidates across 194 scripts, 115 scripts admitted at least one isolating region. The attainable counts were 102 of 153 for DeepSeek, 11 of 15 for Goedel and 2 of 26 for Qwen. Of the other 79 scripts, 16 had no candidates and 63 failed every eligible single replacement.

Direct isolated 92 scripts in 106 queries. It attained a minimum on 89 of its 92 successes (96.7%) and on 89 of the 115 attainable scripts (77.4%). Of the 23 missed attainable cases, 21 had no span covering all diagnostic lines. The remaining two were queried unsuccessfully. The opening example is DeepSeek P04, seed 101. Its successful eight-character mask lay entirely outside the reported line.

Coverage also failed in the other direction. Fourteen of the 103 first probes failed despite covering every diagnostic line. Three recovered on a second probe. In DeepSeek P01, seed 101, the diagnostic pointed to a local lemma header on line 7. Direct's second attempt isolated the failure by removing 79 of 136 non-whitespace characters. Masking only lines 8–9 succeeded at a cost of 22 characters. The coverage constraint had excluded the cheaper region before the first query.

### 6.2  How much does diagnostic ordering buy?

**Table 2. Single-region policies on the same 194 scripts.** Each entry gives total queries, hits and minimum hits, in that order. Stop allows each policy to reach its own stopping condition.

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

At one query per script, Direct spent 52 fewer queries than FirstAST and found three additional isolations in aggregate. It made no query on 91 scripts. Among minimum hits, 79 were shared, nine were unique to Direct and four were unique to FirstAST. Four of the net five additional minima came from Goedel. DirectDFS used the unused first query on scripts where Direct abstained and obtained four extra hits at the cost of 75 additional queries.

Changing only the order of siblings in postorder raised first-query hits from 8 to 89. In the flat comparison, adding diagnostic priority to Size raised the count from 10 to 94. Both comparisons preserve the 178 first queries. Thus the observed gain from prioritizing diagnostics does not depend on allowing a policy to abstain.

### 6.3  Does the tree traversal add value beyond ranking?

At cap four, Flat found two cases missed by DirectDFS and lost none. At cap eight both found the same 114 attainable scripts. Both first reached all 115 at cap 13 on these data. This is a retrospective observation, not a bound for unseen declarations.

**Table 3. Uncapped search by generator.** All three complete policies recovered the attainable count in each row. Entries give queries and minimum hits.

| Model | Attainable | ErrorDFS | DirectDFS | Flat |
|---|---:|---:|---:|---:|
| DeepSeek | 102 | 549 / 100 | 487 / 97 | 477 / 99 |
| Goedel | 11 | 149 / 11 | 106 / 11 | 107 / 11 |
| Qwen | 2 | 309 / 2 | 285 / 2 | 285 / 2 |
| Total | 115 | 1007 / 113 | 878 / 110 | 869 / 112 |

On the 115 attainable scripts, Flat reached the first hit earlier in three cases and DirectDFS did so in one. The other 111 required equal query counts. Flat saved nine queries overall and returned two more minima. Although DirectDFS used 30.6% fewer queries than preorder, this comparison with Flat gives little support to attributing the savings to hierarchical traversal itself.

The 79 unattainable scripts consumed 700 queries under every complete order. For Flat, they accounted for 80.6% of the total. On attainable scripts alone, Flat required 169 queries and DirectDFS 178. Ordering can reduce the time to a first success. It cannot lower the number of probes needed to certify absence when the outcomes of untested spans remain unrestricted.

### 6.4  When more than one region can be returned

MultiAST isolated 115 scripts in 270 queries, including 26 successful masks with several holes. The total happens to equal the number attainable with one region. Only 93 scripts belonged to both sets. MultiAST isolated 22 for which every supported single region failed and missed 22 with a single-region solution.

Replaying MultiAST first and then DirectDFS on failures, with identical masks reused, isolated 137 of 194 scripts in 724 logical queries. Reversing these policies gave the same union in 962 queries. Among the remaining 57 scripts, 16 had no candidate and 41 had candidates but no observed success. We did not enumerate arbitrary combinations. The union is an observed lower bound on attainable coverage when several regions are allowed.

## 7  Discussion and limitations

The opening example illustrates a distinction between a location reported by Lean and a region that can be isolated. When missing an attainable case is costly, a tool can preserve candidates outside the reported lines and prioritize the ones covering many diagnostics. If early abstention is acceptable, Direct provides an inexpensive first pass. For a developer who wants the smallest supported span regardless of query cost, increasing size alone gives the strongest guarantee in this candidate family.

Candidate boundaries matter. For DeepSeek W19, seed 101, the earlier source tree could mask a local lemma body covering 74.8% of the proof. The native tree exposed the final tactic alone at 5.3%. A tree can therefore improve the available locations even when its traversal order adds little. The results concern the specific extraction rules and versions used here.

The audit cannot measure agreement with the actual faulty line. Replacing a block can hide several obligations, and several disjoint explanations can yield the same checker outcome. Testing causal location accuracy would require independent labels or controlled faults with known origins. A placeholder also prevents treating an isolated declaration as a verified proof.

The sample is conditional on generation, filtering and parsing. Truncation was common for Goedel and Qwen. The two attainable Qwen cases give little information about generalization. Repeated seeds share tasks, and individual queries within scripts are dependent. Flat was added after the other results were known. The native tables are descriptive comparisons on the same observations. An independent evaluation should freeze the candidate extractor, the ranking rules and the per-script cap before collecting new tasks.

## 8  Conclusion

In the audited Lean scripts, diagnostic lines were useful for choosing the next region to check. Requiring all diagnostics to lie inside a candidate excluded 21 attainable scripts before any check. Prioritizing diagnostic coverage while retaining the other candidates recovered those cases. A flat order over native spans matched the eight-query coverage of the hybrid traversal at slightly lower cost. The largest remaining expense was checking scripts for which no eligible single region worked.

## Statements and declarations

Funding. The author received no funding for this research.

Competing interests. The author declares no competing interests.

Use of AI. Language models generated the proof attempts. AI tools assisted with analysis code, literature searches, drafting and revision. Earlier AI-assisted annotations were excluded from the reference outcomes. The single-region reference uses Lean replay.

Data availability. The local research package contains the script-level observations, query traces and analysis scripts. A public release location has yet to be specified.

## References

[1] Chen, Y., Liu, H., Qian, R., Shan, J., Yang, X., Ding, Y., Bastani, O., Feng, Y. (2026). [From Sorry to QED: Refining LLM Math Proofs via Angelic Execution](https://arxiv.org/abs/2611.22103). Preprint.

[2] Ying, H., et al. (2024). [Lean Workbook: A Large-Scale Lean Problem Set Formalized from Natural Language Math Problems](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bf236666a2cc5f3ae05d2e08485efc4c-Abstract-Datasets_and_Benchmarks_Track.html).

[3] Tsoukalas, G., et al. (2024). [PutnamBench: Evaluating Neural Theorem-Provers on the Putnam Mathematical Competition](https://papers.nips.cc/paper_files/paper/2024/hash/1582eaf9e0cf349e1e5a6ee453100aa1-Abstract-Datasets_and_Benchmarks_Track.html).

[4] Pavlinović, Z., King, T., Wies, T. [Practical SMT-Based Type Error Localization](https://cs.nyu.edu/~wies/publ/practical_smt-based_type_error_localization.pdf).
