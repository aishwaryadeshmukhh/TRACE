# TRACE: statements and proofs

Short, elementary proofs of the properties used in the paper. The last section lists the
numerical checks that agree with each statement on the real data (a numerical check is not a
proof, but it catches implementation errors).

## Setup

- Features `j = 1..d`; set `N = {1..d}`. A visit is a vector in which an entry may be "missing".
  "Missing" is treated as an ordinary value: missing equals missing and differs from every number.
- `f` is any function of one visit (here the XGBoost raw margin).
- One patient has visits `x^1..x^T`, `T >= 2`.
- For visits `r, t` define the game `v_rt(S) = f(x^t on S, x^r off S) - f(x^r)`.
- `phi_j(r->t)` is the Shapley value of player `j` in `v_rt` (Baseline Shapley).

## Lemma 0 (facts about one pair)

- **(a) Add-up:** `sum_j phi_j(r->t) = f(x^t) - f(x^r)`.
- **(b) Unchanged input:** if `x^r_j = x^t_j` then `phi_j(r->t) = 0`.
- **(c) Antisymmetry:** `phi_j(t->r) = -phi_j(r->t)`, hence `phi_j(t->t) = 0`.
- **(d) Bound:** `|phi_j(r->t)| <= D`, where `D = sup f - inf f`.

*Proof.* (a) Shapley efficiency: the values sum to `v_rt(N) - v_rt(empty)`. (b) Adding `j` to
any `S` leaves the hybrid visit unchanged, so `j` is a null player. (c) By definition
`v_tr(S) = v_rt(N \ S) - v_rt(N)`. Hence, for `j` not in `S`,
`v_tr(S + j) - v_tr(S) = -[ v_rt(W + j) - v_rt(W) ]` with `W = N \ (S + j)`. The map `S -> W`
is a bijection on subsets of `N \ j` and the Shapley weight of a set of size `k` equals that of
size `d-1-k`. (d) Each marginal contribution is a difference of two values of `f`, and the
Shapley value is a weighted average of marginal contributions. ∎

## Definition (TRACE)

`u_j(t) = (1/T) sum_r phi_j(r->t)` and `psi_j(s->t) = u_j(t) - u_j(s)`.

## Theorem 1 (route consistency)

For all `s, t, q`: `psi(s->t) + psi(t->q) = psi(s->q)`.

*Proof.* The `u(t)` terms cancel. ∎

## Theorem 2 (add-up)

`sum_j u_j(t) = f(x^t) - fbar`, where `fbar = (1/T) sum_r f(x^r)`. Hence
`sum_j psi_j(s->t) = f(x^t) - f(x^s)`.

*Proof.* Swap the sums and apply Lemma 0(a):
`sum_j u_j(t) = (1/T) sum_r [ f(x^t) - f(x^r) ]`. ∎

## Theorem 3 (least-squares fit, and uniqueness)

Fix a feature `j` (index dropped). Over all `w` in `R^T`, the loss
`L(w) = sum_{r<t} ( phi(r->t) - (w_t - w_r) )^2` is minimised exactly by `w = u + c` for a
constant `c`. Therefore `psi` is the **unique** route-consistent family of pairwise
explanations closest, in squared error, to all of the patient's pairwise Baseline Shapley
values.

*Proof.* A family `a(s->t)` is route consistent if and only if `a(s->t) = w_t - w_s` for some
`w` (take `w_t = a(1->t)`). Let `e_rt = phi(r->t) - (u_t - u_r)`; `e` is antisymmetric.

First, `sum_r u_r = (1/T) sum_r sum_q phi(q->r) = 0` by Lemma 0(c). So for every `t`,
`sum_r e_rt = T u_t - T u_t + sum_r u_r = 0`.

Second, for any `h` in `R^T`, both `e_rt` and `h_t - h_r` are antisymmetric, so
`sum_{r<t} e_rt (h_t - h_r) = (1/2) sum_{r,t} e_rt (h_t - h_r) = sum_t h_t sum_r e_rt = 0`.

Hence `L(u + h) = L(u) + sum_{r<t} (h_t - h_r)^2 >= L(u)`, with equality if and only if
`h_t = h_r` for all `r, t`, that is, `h` is constant. ∎

*Remarks.* (i) The fit is done feature by feature with no constraint, yet by Theorem 2 it also
adds up. (ii) **Consequence for comparisons:** every other route-consistent method (a fixed
reference visit, or differences of per-visit attributions) has a squared distance to the
pairwise values at least as large, and strictly larger unless it equals TRACE. This follows
from the definition of the target; it is **not** evidence that TRACE is more clinically correct.
(iii) This is least-squares potential fitting of pairwise flows on a complete graph, the
construction used in HodgeRank (Jiang, Lim, Yao, Ye, *Mathematical Programming*, 2011); the
least-squares fit itself is standard.

## Theorem 4 (equivalence with interventional SHAP)

`u(t)` equals the interventional SHAP values of visit `t` when the background set is the
patient's own `T` visits (repeated rows counted each time).

*Proof.* With background `B`, the interventional game of `x`, centred at its empty value, is
`v_B(S) = (1/|B|) sum_{b in B} [ f(x on S, b off S) - f(b) ]`, the average of the games
`v_{b->x}`. The Shapley value is linear, so it is the average of `phi(b->x)`. ∎

*Consequence:* `u` can be computed with **one** TreeSHAP call per patient. The `T^2` pairwise
calls are needed only for the inconsistency score. TreeSHAP itself is not a contribution.

## Theorem 5 (zeros and reductions)

- **(a)** If `x_j` is the same at all of the patient's visits, `u_j = 0`.
- **(b)** If `f` does not depend on feature `j`, `u_j = 0`.
- **(c)** If `T = 2`, `psi(1->2) = phi(1->2)`.
- **(d)** If the pairwise values are already route consistent, `psi = phi`.

*Proof.* (a), (b): every `phi_j(r->t)` is 0. (c): `u_2 = phi(1->2)/2` and
`u_1 = phi(2->1)/2 = -phi(1->2)/2`. (d): then `L` can be made 0, and Theorem 3 applies. ∎

## Theorem 6 (inconsistency score)

`I = sum_j sum_{r<t} e_{j,rt}^2 / sum_j sum_{r<t} phi_j(r->t)^2` lies in `[0, 1]` whenever the
denominator is not 0, and `I = 0` if and only if the pairwise values are route consistent.

*Proof.* Take `h = u` in the orthogonality identity of Theorem 3:
`sum phi^2 = sum (u_t - u_r)^2 + sum e^2`. ∎

`I` is larger when there is **more** contradiction, so we call it the inconsistency score.

## Theorem 7 (what no method can do)

No rule can satisfy all three of the following for every model and every set of visits:
add-up; route consistency; and zero credit to any feature whose value is the same at the two
visits being compared.

*Proof.* Take two features, `f(a, b) = a*b`, and four visits `A = (0,0)`, `B = (1,0)`,
`C = (1,1)`, `E = (0,1)`. In each step below only one feature changes, so the third property
and add-up give all the credit to that feature.

- `A->B`: credits `(0, 0)`. `B->C`: credits `(0, 1)`. So via `B`, `A->C` is `(0, 1)`.
- `A->E`: credits `(0, 0)`. `E->C`: credits `(1, 0)`. So via `E`, `A->C` is `(1, 0)`.

Route consistency requires the two to be equal. ∎

If `f` is a sum of one-feature terms, all three properties can hold together. So TRACE **can**
give credit to a feature that did not change between `s` and `t`; how much it does on real data
is measured in `results/supplement/`.

## Theorem 8 (effect of deleting one visit)

For `T >= 3`, delete a visit `q` other than `s` and `t`, and write `psi'` for the new
explanation. Then exactly
`psi'_j(s->t) - psi_j(s->t) = [ psi_j(s->t) - (phi_j(q->t) - phi_j(q->s)) ] / (T - 1)`,
and therefore `|psi'_j(s->t) - psi_j(s->t)| <= 4D / (T - 1)`.

*Proof.* Baseline Shapley values depend only on their two visits, so
`u'(t) = (T u(t) - phi(q->t)) / (T - 1)` and
`u'(t) - u(t) = (u(t) - phi(q->t)) / (T - 1)`. Subtract the same expression for `s`. For the
bound, `psi(s->t) = (1/T) sum_r [phi(r->t) - phi(r->s)]` has size at most `2D` by Lemma 0(d),
and so does `phi(q->t) - phi(q->s)`. ∎

For a tree ensemble, `D <= sum over trees of (largest leaf - smallest leaf)`. **The bound is
worst-case and very loose:** on our data the observed changes used under 2% of it, so it
is not a practical stability guarantee. The theorem covers deletion only, not a noisy or
mis-recorded visit.

## Which properties separate TRACE from the alternatives

| Method | Add-up | Route consistent | Zero for never-changing inputs | Closest to all pairwise values |
|---|---|---|---|---|
| Direct pairwise | yes | **no** | yes | (it is the target) |
| Step-by-step chain | yes | **yes** (see below) | yes | no |
| Fixed first (or last) visit | yes | yes | yes | no |
| Population or path-dependent SHAP difference | yes | yes | **no** | no |
| TRACE | yes | yes | yes | **yes** |

**Step-by-step chaining is itself route consistent:** with
`c_t = sum_{k<t} phi(k->k+1)`, the chain explanation of `s->t` is `c_t - c_s`. What fails is its
**agreement with the direct comparison** of the same two visits. The empirical problem the paper
measures ("step-by-step and direct name different top causes") is a disagreement between two
reasonable methods, not an internal contradiction of chaining. The family that really is
inconsistent is the set of direct pairwise explanations.

So add-up, route consistency and zeros for never-changing inputs **do not** set TRACE apart from
chaining or from a fixed reference visit. The distinguishing property is Theorem 3: it is the
least-squares fit to all direct comparisons, and it needs no choice of reference visit or route.

## Numerical agreement on real data

| Statement | Check |
|---|---|
| Theorem 2 | Check G1, `results/exactness/summary.md` |
| Theorems 1, 3, 4 | Check G2 (all triples; least-squares solve; background call) |
| Theorem 5(a), (b) | Check G3 (5(b) is vacuous: every model uses all its features) |
| Lemma 0(c) and the pairwise values | Check G4 (brute force, no `shap`) |
| Theorem 8 | Bound check in the deletion experiment, `results/stability/summary.md` |
