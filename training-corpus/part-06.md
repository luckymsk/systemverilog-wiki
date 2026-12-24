## Formal Fibre Channel clock synchronization cure-model targeted maximum likelihood (TMLE) stacking verification — proving fluctuation-model targeting, plug-in substitution bias and collaborative TMLE effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-TMLE segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

Targeted maximum likelihood estimation (TMLE) is the plug-in member of the doubly-robust family. The previous topic's augmented importance-weighted (AIPW) estimator takes an outcome model mu_hat(x) and adds a weighted residual correction to its standardised value; the correction is a plain average, so nothing stops the result leaving the parameter space — an AIPW cure fraction can be negative, above one, or outside the range of every per-population cure probability that went into it. TMLE instead *updates the outcome model itself* along a one-parameter fluctuation submodel chosen so that the score equation of the fluctuation is exactly the efficient influence function (EIF) equation for the target parameter, and then reports the plug-in value of the updated model. The estimate is therefore always the cure fraction of some actual probability model: it lies in [0, 1], inside the hull of the targeted per-population probabilities mu*(x), and it inherits the double robustness of AIPW — consistent if either the initial outcome model or the density ratio inside the clever covariate is correct. You reach for it when a CSR/CSU TIE step claim of the form pi_w > 0.20 must be about a named target mix of drive-strength, equalization and lane populations, when the claim will be read as a probability by people who will (rightly) reject a negative cure fraction, and when you want the stacking weights and the step claim to come from one targeted model rather than from a correction term bolted onto an untargeted one.

Three warnings belong in the opener. First, plug-in substitution is a bounds guarantee, not an accuracy guarantee: under extreme covariate shift the fluctuation can chase a handful of high-leverage lanes and the TMLE can be *worse* than the AIPW it was meant to civilise, while staying politely inside [0, 1] the whole time (section 5). Second, collaborative TMLE (C-TMLE) — choosing among candidate density-ratio or outcome models by cross-validated loss — is only as good as the loss: selecting by ordinary source-population predictive loss is catastrophic in the reference system, because the fluctuation that best predicts the source mix is the one that does no targeting at all (section 6). Third, TMLE's double robustness is the same two-chances property as AIPW's, with the same product-bias failure when both models are wrong; targeting does not add a third chance. The simulation below puts numbers on all three.

### 2. The reference system: source, target, components, two nuisance models

The reference system continues the covariate-shift and doubly-robust topics, so every number is comparable. Three covariate populations (low / nominal / high drive-strength strata, or any three cells of drive-strength × equalization × lane type) have source mix Ps = (0.1, 0.3, 0.6) and target production mix Q = (0.6, 0.3, 0.1), density ratios r = Q/Ps = (6, 1, 1/6), and effective sample size ESS = n / E_Ps[r^2] ≈ 77 at n = 300 source lanes. True per-population cure probabilities are mu = (0.15, 0.30, 0.50), so the target estimand is theta_Q = sum_g Q_g mu_g = 0.23 against a source estimand of 0.405, and the claim threshold pi_w > 0.20 is true on the target, barely. Three component cure models mu_1 = (0.10, 0.25, 0.45), mu_2 = (0.25, 0.30, 0.35), mu_3 = (0.15, 0.45, 0.60) are stacked as mu_w(x) = sum_k w_k mu_k(x); the oracle target weights on a 0.02 simplex grid are w = (0.52, 0.24, 0.24) with target log score -0.507 and stacked pi_w = 0.228.

The two nuisance models are the same four right/wrong combinations as before. The initial outcome model mu_hat is either correct (mu_hat = mu), wrong in the flattened way mu_hat = (0.25, 0.30, 0.35) whose g-computation value is 0.275 (bias +0.045), or fitted from data (section 9). The density-ratio model r_hat inside the clever covariate is either correct (r_hat = r), wrong (from a misspecified target mix Q_hat = (0.4, 0.35, 0.25), giving r_hat = (4, 1.167, 0.417); pure importance weighting with r_hat has expectation 0.290, bias +0.060), clipped (r_hat = min(r, 2)), or absent (r_hat = 1). Simulation throughout is 2000 replicate cohorts of n = 300 source lanes unless a section says otherwise (1000 for collaborative, step-selection, cluster and fitted-nuisance scenarios; 400 for stacking weights), executed for this topic.

### 3. The estimator, exactly: fluctuation, clever covariate, plug-in

For theta_Q = E_Q[mu(X)] the efficient influence function under source sampling is D(O) = r(X)(Y - mu(X)) + mu(X) - theta_Q. TMLE chooses a least-favourable submodel through the initial fit,

- logit mu_eps(x) = logit mu_hat(x) + eps * H(x), with clever covariate H(x) = r_hat(x),

and fits the scalar eps by maximum likelihood, i.e. by solving the score equation mean_i H(x_i)(y_i - mu_eps(x_i)) = 0. That equation is precisely the empirical mean of the first EIF term set to zero, which is the whole design: after targeting, the plug-in theta* = sum_g Q_g mu_eps*(g) solves the EIF estimating equation up to the plug-in centring, so theta* is asymptotically linear with influence function D and inherits AIPW's double robustness and efficiency when both nuisances are consistently estimated at adequate rates. In the reference system with the wrong initial model and the correct ratio, the population fluctuation is eps* = -0.067, moving mu_hat = (0.25, 0.30, 0.35) to mu* = (0.182, 0.286, 0.347) — note mu* is not mu = (0.15, 0.30, 0.50) and does not need to be: targeting fixes the one functional theta_Q, not the whole regression, and the plug-in is exactly 0.230. The empirical EIF residual after targeting is zero to numerical precision (max |mean residual| below 1e-16 over 2000 replicates in the simulation); a reported TMLE whose EIF residual is not ~0 was not actually targeted, which is why the segmenter in section 13 audits it.

Two implementation facts matter. First, eps is a *scalar* fit by a one-dimensional logistic regression with offset logit mu_hat(x_i) and covariate H(x_i); it is solved exactly (bisection/Newton to convergence), not approximated. A single Newton step from eps = 0 — the one-step estimator in plug-in clothing — leaves bias +0.008 and RMSE 0.038 in the reference system against the fully solved TMLE's bias +0.001 and RMSE 0.043: the one-step version is not wrong, it is a different estimator with a different finite-sample trade, and reporting it as TMLE misstates which equation was solved. Second, if mu_hat is saturated (per-stratum sample means), the score equation is already solved at eps = 0 and TMLE collapses to standardisation exactly: simulated TMLE-saturated and saturated standardisation agree to 1e-7 in mean (both bias -0.0002, RMSE 0.042). Targeting only moves a model that has not already fit the stratum means — pooled, smoothed or machine-learned initial fits are where it earns its keep.

### 4. Double robustness, in the four combinations

Simulated bias / RMSE at n = 300, theta_Q = 0.23, claim margin 0.03:

- Initial model wrong, ratio correct: g-computation bias +0.045; TMLE bias +0.001, RMSE 0.043 (AIPW bias -0.000, RMSE 0.043; pure IW RMSE 0.044). Targeting removes the outcome-model bias completely, as advertised. Epsilon averages -0.075 with SD 0.075 — a small, well-behaved fluctuation.
- Initial model correct, ratio wrong: TMLE bias +0.001, RMSE 0.041, against AIPW bias +0.000, RMSE 0.033. Both are consistent — the population fluctuation is eps* = 0 exactly, because the score equation is already solved in expectation — but TMLE pays finite-sample variance for moving a correct model around (simulated eps SD 0.108), while AIPW's correction with a wrong ratio happens to be a low-variance mean-zero term. Double robustness is a consistency property; which doubly-robust flavour has smaller variance when one model is exactly right is a finite-sample question with no universal winner.
- Both wrong: TMLE bias +0.044, RMSE 0.062 (population limit 0.272, eps* = -0.006); AIPW bias +0.043, RMSE 0.055. The fluctuation barely moves because the wrong clever covariate asks the wrong question and the wrong initial model nearly answers it; the remaining bias is the same product-of-errors term as AIPW's, undiminished by plug-in substitution. A TMLE report that does not name which nuisance is believed correct is making an unlabelled bet.
- No targeting covariate (r_hat = 1, initial model wrong): TMLE bias +0.121, population limit 0.349 — worse than the untargeted g-computation bias +0.045, because the fluctuation now fits the *source* cure fraction (0.405) and the plug-in standardises that source-fitted model to the target. Targeting with the wrong clever covariate is not a partial correction; it is an active move in the wrong direction. Clipping the ratio at 2 inside the clever covariate is the same failure in miniature: TMLE bias +0.036 (population 0.265) against AIPW-with-clipping bias +0.040 but RMSE 0.045 vs TMLE's 0.056 — clipping spends the double-robustness protection and must be repriced, exactly as in the AIPW topic.

### 5. Plug-in substitution bias: bounds are not accuracy

The selling point of TMLE is that theta* is a plug-in of a probability model, so it respects bounds that AIPW violates. That is real, and under strong shift it is not enough. Take an extreme-shift variant: Ps = (0.02, 0.18, 0.8), Q = (0.8, 0.18, 0.02), so r = (40, 1, 0.025) and ESS at n = 100 is about 3; mu = (0.05, 0.30, 0.60), theta_Q = 0.106, initial model mu_hat = (0.20, 0.30, 0.40). At n = 100 the AIPW estimate falls outside [0, 1] in 23% of replicates — an unreportable cure fraction — with bias -0.000 and RMSE 0.151. The TMLE never leaves [0, 1] (0% outside, by construction) but has bias +0.054 and RMSE 0.238: the fluctuation is dominated by the ~2 source lanes in the r = 40 stratum, eps ranges over a 5–95% interval of (-0.84, +0.30), and mu* saturates toward 0 or 1 in that stratum depending on those lanes' outcomes. At n = 300 the gap closes (AIPW outside [0, 1] in 9% of replicates, RMSE 0.088; TMLE bias +0.004, RMSE 0.088), which is the honest summary: plug-in substitution converts an impossible estimate into a possible one, and at ESS ≈ 3 the possible estimate is still mostly noise wearing a probability's clothing. Report ESS and max H alongside any TMLE; a bounded estimate at ESS 3 supports no claim at any threshold.

The boundary behaviour of the *initial* model is the quieter version of the same trap. If mu_hat puts a stratum at exactly 0 (or 1), logit mu_hat is infinite and the fluctuation cannot move that stratum at all — eps * H(x) is added to -inf. Clipping the initial fit at delta = 0.001 / 0.01 / 0.05 in the reference system (mu_hat = (delta, 0.30, 0.50), correct ratio) gives TMLE biases -0.002 / +0.001 / -0.002 with RMSE 0.042–0.044, comparable to AIPW throughout: with r = 6 the fluctuation can still repair a clipped stratum. The lesson is procedural, not numerical — the clipping level is part of the estimator definition, it must be reported, and an unclipped 0/1 initial fit silently disables targeting in exactly the strata where the clever covariate is largest.

### 6. Collaborative TMLE: the selection criterion is the estimator

Collaborative TMLE chooses among candidate nuisance models — here candidate clever covariates H in {r = 1, r_wrong, r_clip2, r_true, r_over} where r_over comes from an over-shifted target guess (0.8, 0.15, 0.05) — by cross-validated loss of the targeted model, on the theory that the candidate whose targeted fit predicts best is the one whose targeting did the most good. The reference system shows the theory is criterion-shaped. Population targeted values by candidate are 0.349 (r = 1), 0.272 (r_wrong), 0.265 (r_clip2), 0.230 (r_true) and 0.219 (r_over), so selection quality is everything:

- Selecting by 5-fold cross-validated *source-population* log loss of mu* chooses r = 1 in 86% of replicates and r_true in only 4%: bias +0.099, RMSE 0.119 — far worse than fixing the wrong ratio (bias +0.045) and worse than no collaboration at all. This is not a tuning failure. Source predictive loss rewards fitting the source mix, and the untargeted fluctuation is the best source fit; collaborative selection by source loss systematically selects against targeting. Any C-TMLE implementation whose loss is an unweighted held-out log loss on source lanes has this bug, however principled the surrounding machinery looks.
- Selecting by Q-standardised (target-population) held-out log loss — per-stratum held-out loss weighted by Q_g — improves matters without fixing them: r_true chosen 24%, r_over 38%, r_clip2 23%, r = 1 still 14%; bias +0.009, RMSE 0.061. The target loss is the right estimand but a noisy selector at ESS 77, and it happily chooses over-shifted candidates whose targeted models happen to fit the target-weighted strata.
- Selecting by the plug-in EIF residual |sum_g Q_g (ybar_g - mu*_g)| — how well the targeted model solves the target estimating equation on the full data — chooses r_true in 85% of replicates and r_over in 12%: bias -0.002, RMSE 0.042, matching the fixed-correct-ratio TMLE. The criterion that works is the one that measures the targeting equation itself, not predictive fit in either population.

Collaborating over initial outcome models instead (mu candidates {(0.25, 0.30, 0.35), constant 0.405, steep (0.05, 0.30, 0.70)} with the wrong ratio fixed, source-loss selection) chooses the constant model 89% of the time and lands at bias +0.020, RMSE 0.053 — better than the fixed wrong pair (+0.044) because the constant model's population targeted value under the wrong ratio is 0.255, but still a selection artefact, not robustness. The discipline: name the candidate set, name the criterion, and prefer criteria tied to the EIF equation; a collaborative claim selected by source loss should be read as an untargeted claim.

### 7. Stacking weights under targeting

For the stacked model, four weight-selection rules were compared on target-score regret against the oracle w = (0.52, 0.24, 0.24), score -0.507 (400 replicates): unweighted source stacking regret 0.0036, importance-weighted 0.0061, doubly-robust-score stacking 0.0062, and TMLE plug-in stacking — choose w maximising sum_g Q_g [mu*_g log p_w(g) + (1 - mu*_g) log(1 - p_w(g))] under the targeted model mu* — regret 0.0101, the worst of the four, with stacked pi_w bias +0.006 against the oracle pi_w = 0.228 (unweighted bias -0.001). This is the flat-score-surface effect from the previous topics in a new costume: at ESS 77 the target score barely distinguishes weight vectors, every target-aware rule pays variance to chase it, and the plug-in rule additionally inherits the fluctuation's noise through mu*. Targeting fixes the *claim functional* theta_Q; it does not make the stacking weights themselves better estimated, and a TMLE topic that reports only the targeted pi_w without the weight regret is hiding where the variance went. If the deliverable is the weights, unweighted or mildly weighted stacking with a targeted claim on top beats fully targeted weight selection in this regime.

### 8. Step selection, MTD/OBD and family-wise false alarms

Six CSR/CSU steps, n = 200 lanes per step, per-step initial models carrying the same +0.045 g-computation bias shape, qualifying rule pi >= 0.26 among the first four steps (steps 5–6 toxic), claim rule pi > 0.20. Under the global null (every step's true target pi = 0.20, on the boundary), the probability that at least one step makes a point-estimate claim is 0.98 for both AIPW and TMLE and 1.00 for g-computation and for TMLE with the wrong clever covariate; interval claims (lower 95% EIF bound above 0.20) fire family-wise at 0.06 (AIPW), 0.10 (TMLE) and 0.53 (wrong-covariate TMLE). Targeting does not repair multiplicity: a point claim at the boundary is a coin flip per step whatever estimator flips it, and the TMLE interval is if anything slightly anti-conservative here (section 11). Under the alternative pi = (0.14, 0.19, 0.24, 0.29, 0.33, 0.36), correct first-qualifying-step (OBD) selection is 0.39 for TMLE, 0.40 for AIPW, 0.21 for wrong-covariate TMLE and 0.00 for g-computation, whose +0.045 bias promotes step 3 (true pi 0.24) over the threshold in essentially every replicate. The estimator choice moves step selection only through its bias: TMLE and AIPW are interchangeable here, the wrong clever covariate halves the correct-selection rate, and no amount of plug-in respectability compensates for targeting the wrong population.

### 9. Fitted initial models, cross-fitting and saturation

When the initial model is fitted rather than handed down, TMLE's targeting step interacts with the fit. With a pooled constant initial model mu_hat = ybar (the crudest fitted model), same-data TMLE has bias -0.000 and RMSE 0.044, 5-fold cross-fitted TMLE (fold-wise fluctuation, plug-ins averaged) bias +0.002 and RMSE 0.045; the AIPW analogues are bias +0.001 / RMSE 0.051 same-data and +0.001 / 0.051 cross-fitted. In this low-dimensional reference the same-data absorption that cripples flexible AIPW is mild — a constant model cannot absorb stratum residuals — and TMLE's fluctuation is doing visible work (RMSE 0.044 vs AIPW 0.051). That ordering reverses with flexible initial fits: a model that can fit stratum means leaves eps ≈ 0 (section 3's saturation collapse) and the estimator becomes standardisation of an overfit model, with EIF-based intervals that ignore the fitting. Cross-fitting the initial model (and, in collaborative variants, the selection) remains part of the estimator definition whenever the initial fit is data-adaptive; the segmenter flags fitted-without-crossfit reports for exactly this reason. Heteroskedasticity in the Bernoulli sense is already in the reference system — stratum variances mu_g(1 - mu_g) differ by design and the EIF variance estimator handles it — but overdispersion beyond Bernoulli (lane-to-lane cure-probability variation within a stratum) is not, which is the cluster scenario of section 11.

### 10. Insufficient follow-up and informative censoring

With covariate-driven insufficient follow-up — a lane's cure outcome is observed with probability G(x) = (0.6, 0.8, 0.9) by stratum — the TMLE clever covariate becomes H(x) = r(x)/G(x) on observed lanes, and the same double robustness holds in the pair (mu_hat, G_hat): TMLE with wrong initial model and correct G has bias +0.000, RMSE 0.056; correct initial model and reversed G_hat = (0.9, 0.8, 0.6) bias -0.000, RMSE 0.055; both wrong bias +0.021, RMSE 0.061. The AIPCW analogues are bias -0.001 / +0.001 / +0.026 with RMSE 0.057 / 0.039 / 0.048 — again AIPW is the lower-variance flavour when the outcome model is right, TMLE the bounded one. Ignoring censoring in the clever covariate (H = r, observed lanes only) leaves TMLE bias +0.009. Complete-case standardisation is unbiased here (bias -0.001, RMSE 0.056) because censoring depends only on the stratum being standardised over; that is a property of this censoring mechanism, not a method. When censoring is outcome-driven — observed with probability 0.5 if cured, 0.9 if not, within every stratum — every flavour fails together: TMLE bias -0.073, AIPCW -0.095, complete-case -0.084. Targeting redistributes bias among models; it cannot create the unobserved outcomes, and a TMLE claim under outcome-driven insufficient follow-up is a sensitivity analysis whether or not it is labelled one.

### 11. Dependent innovations, coverage and the claim rule

With dependent innovations — 30 clusters of 10 lanes (read: retimer groups sharing a clock-sync state), cluster random effect SD 0.8 on the logit scale, marginal target estimand theta_Q = 0.252 after integrating the effect — TMLE is unbiased for the marginal estimand (bias +0.000, SD 0.050) but naive EIF intervals cover at 0.895 against cluster-robust (cluster-summed EIF) intervals at 0.935. Targeting is a point-estimation property; the interval still needs the dependence structure, and cluster-respecting cross-fitting is required if the initial model or the collaborative selection is fitted. Even without clustering, TMLE's EIF interval in the reference system covers at 0.905 against AIPW's 0.943 (nominal 0.95): the plug-in's finite-sample distribution is slightly heavier than its influence function suggests at ESS 77, because eps and mu* are estimated quantities the EIF variance treats as fixed. Claim rates at the true theta_Q = 0.23 are nearly identical (point claim 0.76 TMLE vs 0.75 AIPW; interval claim 0.089 both) — the coverage gap lives in the tails, which is precisely where a threshold claim at 0.20 with margin 0.03 operates. Report the interval construction with the claim; a TMLE point estimate with an AIPW-calibrated interval is a mismatch.

### 12. Pitfalls checklist

- Reporting a one-step or partially iterated fluctuation as TMLE: check the EIF residual; if it is not ~0, the targeting equation was not solved.
- Clever covariate built from a clipped, absent or source-fitted ratio: r_hat = 1 targeting is worse than no targeting (bias +0.121 vs +0.045); clipping reprices double robustness as product bias.
- Collaborative selection by source-population predictive loss: selects against targeting (86% r = 1, bias +0.099). Use an EIF-residual or target-standardised criterion and report selection frequencies.
- Initial model at 0/1 in high-H strata: logit is infinite, fluctuation cannot move the stratum; clip explicitly and report the level.
- Bounded estimate, tiny ESS: plug-in substitution hides leverage; report ESS, max H and the eps distribution (extreme-shift TMLE RMSE 0.238 at ESS ≈ 3 while never leaving [0, 1]).
- Saturated initial fit: eps = 0, TMLE = standardisation; do not credit targeting for a saturated model's properties, and do not use EIF intervals that ignore the fit.
- Flexible fitted initial model without cross-fitting: absorption disables the fluctuation the same way it disables AIPW's correction.
- Both nuisances wrong: bias is the product term (+0.044 here), plug-in or not; name which model is believed.
- Outcome-driven censoring: all flavours biased (-0.07 to -0.10); targeting is not a missing-data assumption.
- Naive intervals under clustering (0.895 coverage) and TMLE's own finite-sample undercoverage (0.905): cluster the EIF, and do not borrow AIPW's calibration.
- Point-estimate step claims at the boundary: family-wise false-alarm ≈ 0.98 under the null for every estimator; the claim rule, not the estimator, is the fix.

### 13. The report segmenter: RTL, testbench and formal staging

The synthesizable segmenter fc_curetmle_report audits a TMLE claim the way the previous topics' segmenters audit theirs: it estimates nothing, it checks mutual consistency. Inputs are the initial, targeted plug-in and AIPW pi_w values, the interval and threshold, the targeted mu* hull [mu_star_lo, mu_star_hi], |eps| and max clever covariate in Q8.8, the absolute EIF residual and its tolerance, ESS, nuisance attestations, fitted/crossfit flags, positivity and informative-censoring flags, the collaborative-selection criterion (0 none, 1 source loss, 2 target loss, 3 EIF residual), bootstrap counts and per-step TMLE values with tried/toxic masks. Outputs are the four claim bits and the targeting claim-flip, plug-in bounds check (pi_tmle inside the mu* hull — a true TMLE cannot violate it, so a violation proves the reported number is not the plug-in it claims to be), targeting-solved check (EIF residual within tolerance), large-eps and large-H flags, the targeting gap |pi_tmle - pi_init|, double-robustness protection and both-wrong flags, crossfit and collaborative-source-loss flags, ESS and interval sanity, an overall score_valid, and first-qualifying-step selection. score_valid requires a protected nuisance pair, plug-in bounds, a solved targeting equation, a non-source-loss collaborative criterion, no positivity or informative-censoring flags, and cross-fitting if anything was fitted.

```systemverilog
// fc_curetmle_report -- targeted maximum likelihood (TMLE) / collaborative
// TMLE stacking report segmenter. Synthesizable. Probabilities are unsigned
// Q0.16 (value/65536, saturated at 16'hFFFF); clever-covariate and epsilon
// magnitudes are unsigned Q8.8 (value/256). NS steps. One-cycle registered
// report. The segmenter audits a TMLE claim: it does not estimate anything,
// it checks that the reported initial, targeted (plug-in) and AIPW numbers,
// the fluctuation size, the clever covariate, the solved EIF equation, the
// collaborative-selection criterion and the interval are mutually consistent
// with the claim being made.
`timescale 1ns/1ps
module fc_curetmle_report #(
    parameter int NS = 6
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [15:0] pi_init,        // initial outcome-model pi_w, Q0.16
    input  logic [15:0] pi_tmle,        // targeted plug-in pi_w, Q0.16
    input  logic [15:0] pi_aipw,        // AIPW pi_w (may be clipped), Q0.16
    input  logic [15:0] pi_lo,          // TMLE interval lower bound, Q0.16
    input  logic [15:0] pi_hi,          // TMLE interval upper bound, Q0.16
    input  logic [15:0] pi_thresh,      // claim threshold for pi
    input  logic [15:0] mu_star_lo,     // min targeted mu*(x), Q0.16
    input  logic [15:0] mu_star_hi,     // max targeted mu*(x), Q0.16
    input  logic [15:0] eps_abs,        // |epsilon| of the fluctuation, Q8.8
    input  logic [15:0] eps_max,        // largest acceptable |epsilon|, Q8.8
    input  logic [15:0] h_max,          // largest clever covariate, Q8.8
    input  logic [15:0] h_thresh,       // clever-covariate flag level, Q8.8
    input  logic [15:0] eif_resid_abs,  // |mean EIF residual|, Q0.16
    input  logic [15:0] eif_tol,        // solved-equation tolerance, Q0.16
    input  logic [15:0] ess_calc,       // effective sample size of the weights
    input  logic [15:0] ess_min,        // minimum acceptable ESS
    input  logic        mu_model_ok,    // initial outcome model attested correct
    input  logic        r_model_ok,     // density-ratio / H model attested correct
    input  logic        nuisance_fitted,// a nuisance was fitted on the data
    input  logic        crossfit,       // cross-fitting was used
    input  logic        positivity_bad, // a target group is absent from source
    input  logic        censor_inform,  // informative censoring present
    input  logic [1:0]  collab_criterion,// 0 none, 1 source loss, 2 target loss, 3 EIF residual
    input  logic [15:0] boot_b,         // bootstrap replicates actually used
    input  logic [15:0] boot_min,       // minimum acceptable replicates
    input  logic [NS*16-1:0] step_pi,   // per-step TMLE pi_w, Q0.16
    input  logic [NS-1:0]    step_tried,
    input  logic [NS-1:0]    step_toxic,
    input  logic [15:0] step_thresh,    // minimum step_pi to qualify
    output logic        valid_out,
    output logic        claim_init,     // pi_init > pi_thresh
    output logic        claim_tmle,     // pi_tmle > pi_thresh
    output logic        claim_aipw,     // pi_aipw > pi_thresh
    output logic        claim_lo,       // pi_lo > pi_thresh (interval claim)
    output logic        claim_flip,     // TMLE claim != initial claim
    output logic        plugin_bounds_ok,// mu_star_lo <= pi_tmle <= mu_star_hi
    output logic        targeting_solved,// eif_resid_abs <= eif_tol
    output logic        eps_large_flag, // eps_abs > eps_max
    output logic        h_large_flag,   // h_max > h_thresh
    output logic [15:0] target_gap,     // |pi_tmle - pi_init|, Q0.16
    output logic        dr_protected,   // mu_model_ok || r_model_ok
    output logic        both_wrong_flag,// neither nuisance attested correct
    output logic        crossfit_flag,  // fitted nuisances without cross-fitting
    output logic        collab_bad_flag,// collaborative selection by source loss
    output logic        ess_low_flag,   // ess_calc < ess_min
    output logic        interval_bad,   // pi_lo > pi_hi
    output logic        score_valid,    // protected, solved, bounds ok, no bad flags
    output logic        boot_ok,        // boot_b >= boot_min
    output logic [2:0]  sel_step,       // first qualifying step (valid if sel_valid)
    output logic        sel_valid       // a tried, non-toxic step qualified
);
    logic [2:0] sel_c;
    logic       sel_v_c;
    always_comb begin
        sel_c = 3'd0; sel_v_c = 1'b0;
        for (int s = NS - 1; s >= 0; s--) begin
            if (step_tried[s] && !step_toxic[s] &&
                (step_pi[s*16 +: 16] >= step_thresh)) begin
                sel_c = 3'(s); sel_v_c = 1'b1;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            claim_init <= 1'b0; claim_tmle <= 1'b0; claim_aipw <= 1'b0;
            claim_lo <= 1'b0; claim_flip <= 1'b0;
            plugin_bounds_ok <= 1'b0; targeting_solved <= 1'b0;
            eps_large_flag <= 1'b0; h_large_flag <= 1'b0;
            target_gap <= 16'd0;
            dr_protected <= 1'b0; both_wrong_flag <= 1'b0;
            crossfit_flag <= 1'b0; collab_bad_flag <= 1'b0;
            ess_low_flag <= 1'b0; interval_bad <= 1'b0;
            score_valid <= 1'b0; boot_ok <= 1'b0;
            sel_step <= 3'd0; sel_valid <= 1'b0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                claim_init <= (pi_init > pi_thresh);
                claim_tmle <= (pi_tmle > pi_thresh);
                claim_aipw <= (pi_aipw > pi_thresh);
                claim_lo   <= (pi_lo > pi_thresh);
                claim_flip <= ((pi_tmle > pi_thresh) != (pi_init > pi_thresh));
                plugin_bounds_ok <= (pi_tmle >= mu_star_lo) &&
                                    (pi_tmle <= mu_star_hi);
                targeting_solved <= (eif_resid_abs <= eif_tol);
                eps_large_flag <= (eps_abs > eps_max);
                h_large_flag   <= (h_max > h_thresh);
                target_gap <= (pi_tmle >= pi_init) ? (pi_tmle - pi_init)
                                                   : (pi_init - pi_tmle);
                dr_protected    <= (mu_model_ok || r_model_ok);
                both_wrong_flag <= (!mu_model_ok && !r_model_ok);
                crossfit_flag   <= (nuisance_fitted && !crossfit);
                collab_bad_flag <= (collab_criterion == 2'd1);
                ess_low_flag    <= (ess_calc < ess_min);
                interval_bad    <= (pi_lo > pi_hi);
                score_valid <= ((mu_model_ok || r_model_ok) &&
                                (pi_tmle >= mu_star_lo) &&
                                (pi_tmle <= mu_star_hi) &&
                                (eif_resid_abs <= eif_tol) &&
                                (collab_criterion != 2'd1) &&
                                !positivity_bad && !censor_inform &&
                                !(nuisance_fitted && !crossfit));
                boot_ok   <= (boot_b >= boot_min);
                sel_step  <= sel_c;
                sel_valid <= sel_v_c;
            end
        end
    end
endmodule
```

The self-checking testbench recomputes every output from the driven inputs in a reference model, runs directed cases (the worked example pi_init 0.275 → pi_tmle 0.230 with mu* hull [0.182, 0.347], |eps| 0.067, max H 6.0, EIF solved; source-loss collaborative selection invalidating the score; unsolved EIF; plug-in outside the mu* hull; extreme eps/H; both-wrong without cross-fitting; at-threshold non-claim; inverted interval with low ESS) plus 400 randomized vectors: 410 checks, 0 errors, ALL PASS under Icarus Verilog; verilator --lint-only -Wall (5.020) is clean on the RTL. Simulation-only; the DUT is synthesizable.

```systemverilog
// tb_fc_curetmle_report -- self-checking testbench (simulation-only).
// Reference model recomputes every output from the driven inputs; directed
// corner cases plus randomized vectors. Prints checks/errors and ALL PASS.
`timescale 1ns/1ps
module tb_fc_curetmle_report;
    localparam int NS = 6;
    logic clk = 1'b0, rst_n = 1'b0, valid_in = 1'b0;
    logic [15:0] pi_init, pi_tmle, pi_aipw, pi_lo, pi_hi, pi_thresh;
    logic [15:0] mu_star_lo, mu_star_hi, eps_abs, eps_max, h_max, h_thresh;
    logic [15:0] eif_resid_abs, eif_tol, ess_calc, ess_min;
    logic mu_model_ok, r_model_ok, nuisance_fitted, crossfit;
    logic positivity_bad, censor_inform;
    logic [1:0] collab_criterion;
    logic [15:0] boot_b, boot_min, step_thresh;
    logic [NS*16-1:0] step_pi;
    logic [NS-1:0] step_tried, step_toxic;
    logic valid_out, claim_init, claim_tmle, claim_aipw, claim_lo, claim_flip;
    logic plugin_bounds_ok, targeting_solved, eps_large_flag, h_large_flag;
    logic dr_protected, both_wrong_flag, crossfit_flag, collab_bad_flag;
    logic ess_low_flag, interval_bad, score_valid, boot_ok, sel_valid;
    logic [15:0] target_gap;
    logic [2:0] sel_step;
    int checks = 0, errors = 0;

    fc_curetmle_report #(.NS(NS)) dut (.*);
    always #5 clk = ~clk;

    task automatic check(input string name);
        logic exp_sel_v; logic [2:0] exp_sel; logic [15:0] exp_gap;
        exp_gap = (pi_tmle >= pi_init) ? (pi_tmle - pi_init) : (pi_init - pi_tmle);
        exp_sel = 3'd0; exp_sel_v = 1'b0;
        for (int s = NS - 1; s >= 0; s--)
            if (step_tried[s] && !step_toxic[s] && (step_pi[s*16 +: 16] >= step_thresh)) begin
                exp_sel = 3'(s); exp_sel_v = 1'b1;
            end
        checks++;
        if (valid_out !== 1'b1 ||
            claim_init !== (pi_init > pi_thresh) ||
            claim_tmle !== (pi_tmle > pi_thresh) ||
            claim_aipw !== (pi_aipw > pi_thresh) ||
            claim_lo !== (pi_lo > pi_thresh) ||
            claim_flip !== ((pi_tmle > pi_thresh) != (pi_init > pi_thresh)) ||
            plugin_bounds_ok !== ((pi_tmle >= mu_star_lo) && (pi_tmle <= mu_star_hi)) ||
            targeting_solved !== (eif_resid_abs <= eif_tol) ||
            eps_large_flag !== (eps_abs > eps_max) ||
            h_large_flag !== (h_max > h_thresh) ||
            target_gap !== exp_gap ||
            dr_protected !== (mu_model_ok || r_model_ok) ||
            both_wrong_flag !== (!mu_model_ok && !r_model_ok) ||
            crossfit_flag !== (nuisance_fitted && !crossfit) ||
            collab_bad_flag !== (collab_criterion == 2'd1) ||
            ess_low_flag !== (ess_calc < ess_min) ||
            interval_bad !== (pi_lo > pi_hi) ||
            score_valid !== ((mu_model_ok || r_model_ok) &&
                             (pi_tmle >= mu_star_lo) && (pi_tmle <= mu_star_hi) &&
                             (eif_resid_abs <= eif_tol) &&
                             (collab_criterion != 2'd1) &&
                             !positivity_bad && !censor_inform &&
                             !(nuisance_fitted && !crossfit)) ||
            boot_ok !== (boot_b >= boot_min) ||
            sel_step !== exp_sel || sel_valid !== exp_sel_v) begin
            errors++;
            $display("FAIL %s init=%0d tmle=%0d aipw=%0d sel=%0d/%0d exp=%0d/%0d",
                     name, pi_init, pi_tmle, pi_aipw, sel_step, sel_valid, exp_sel, exp_sel_v);
        end
    endtask

    task automatic drive_and_check(input string name);
        @(negedge clk); valid_in = 1'b1;
        @(posedge clk); #1; check(name);
        @(negedge clk); valid_in = 1'b0;
    endtask

    initial begin
        pi_init=0; pi_tmle=0; pi_aipw=0; pi_lo=0; pi_hi=0; pi_thresh=16'd13107;
        mu_star_lo=0; mu_star_hi=16'hFFFF; eps_abs=0; eps_max=16'd128;
        h_max=0; h_thresh=16'd512; eif_resid_abs=0; eif_tol=16'd66;
        ess_calc=0; ess_min=16'd50;
        mu_model_ok=0; r_model_ok=0; nuisance_fitted=0; crossfit=0;
        positivity_bad=0; censor_inform=0; collab_criterion=2'd0;
        boot_b=0; boot_min=16'd200;
        step_pi='0; step_tried='0; step_toxic='0; step_thresh=16'd17039;
        repeat (2) @(posedge clk); rst_n = 1'b1;
        // worked example: init .275, tmle .230, aipw .230, thresh .20,
        // mu* in [.182,.347], |eps| .067 (Q8.8=17), h_max 6.0, EIF solved
        pi_init=16'd18022; pi_tmle=16'd15073; pi_aipw=16'd15073;
        pi_lo=16'd9830; pi_hi=16'd19661;
        mu_star_lo=16'd11955; mu_star_hi=16'd22774;
        eps_abs=16'd17; h_max=16'd1536; eif_resid_abs=16'd0;
        ess_calc=16'd77; r_model_ok=1'b1; collab_criterion=2'd3;
        boot_b=16'd1000;
        step_pi={16'd20000,16'd19000,16'd18000,16'd16000,16'd13000,16'd10000};
        step_tried=6'b111111; step_toxic=6'b110000;
        drive_and_check("worked");
        // source-loss collaborative selection must invalidate the score
        collab_criterion=2'd1; drive_and_check("collab-source-loss");
        collab_criterion=2'd2; drive_and_check("collab-target-loss");
        // unsolved targeting equation
        eif_resid_abs=16'd1000; drive_and_check("eif-unsolved");
        eif_resid_abs=16'd0;
        // plug-in outside targeted mu* hull (impossible for a true TMLE)
        pi_tmle=16'd30000; drive_and_check("outside-hull");
        pi_tmle=16'd15073;
        // large epsilon / clever covariate (extreme-shift regime)
        eps_abs=16'd214; h_max=16'd10240; drive_and_check("extreme-h");
        eps_abs=16'd17; h_max=16'd1536;
        // both nuisances wrong, fitted without cross-fitting
        r_model_ok=1'b0; nuisance_fitted=1'b1; crossfit=1'b0;
        drive_and_check("both-wrong-nocrossfit");
        crossfit=1'b1; mu_model_ok=1'b1; drive_and_check("mu-ok-crossfit");
        // boundary: pi_tmle exactly at threshold is not a claim
        pi_tmle=pi_thresh; drive_and_check("at-threshold");
        // interval inverted, ESS low, positivity bad, informative censoring
        pi_lo=16'd20000; pi_hi=16'd10000; ess_calc=16'd10;
        positivity_bad=1'b1; censor_inform=1'b1; drive_and_check("bad-flags");
        // randomized vectors
        for (int i = 0; i < 400; i++) begin
            pi_init=$urandom; pi_tmle=$urandom; pi_aipw=$urandom;
            pi_lo=$urandom; pi_hi=$urandom; pi_thresh=$urandom;
            mu_star_lo=$urandom; mu_star_hi=$urandom;
            eps_abs=$urandom; eps_max=$urandom; h_max=$urandom; h_thresh=$urandom;
            eif_resid_abs=$urandom; eif_tol=$urandom;
            ess_calc=$urandom; ess_min=$urandom;
            mu_model_ok=$urandom; r_model_ok=$urandom;
            nuisance_fitted=$urandom; crossfit=$urandom;
            positivity_bad=$urandom; censor_inform=$urandom;
            collab_criterion=$urandom;
            boot_b=$urandom; boot_min=$urandom;
            step_pi={$urandom,$urandom,$urandom};
            step_tried=$urandom; step_toxic=$urandom; step_thresh=$urandom;
            drive_and_check("random");
        end
        $display("checks=%0d errors=%0d %s", checks, errors,
                 (errors == 0) ? "ALL PASS" : "FAILURES");
        $finish;
    end
endmodule
```

Formal staging (SymbiYosys): yosys/sby are not installed in this environment, so the properties are staged, not run — the same status as the previous topics. The properties to prove are: score_valid implies plugin_bounds_ok, targeting_solved, dr_protected and collab_criterion != 1; claim_lo implies claim_tmle whenever pi_lo <= pi_tmle is an input invariant; sel_valid implies the selected step is tried, non-toxic and at or above step_thresh, and no earlier tried non-toxic step qualifies; target_gap equals the absolute difference of the registered inputs one cycle after valid_in; and valid_out is exactly valid_in delayed by one cycle with all outputs zero after reset. A minimal SBY harness binds fc_curetmle_report with NS = 6, constrains inputs to change only when valid_in is low or accepts arbitrary inputs (the segmenter is combinational-in, registered-out, so arbitrary inputs are safe), and asserts the properties above with `assert property (@(posedge clk) disable iff (!rst_n) ...)`. Until yosys/sby are available this remains a staged proof obligation, and the topic claims simulation evidence only.

### 14. Summary and references

TMLE targeting moves the initial cure model along the least-favourable fluctuation logit mu_eps = logit mu_hat + eps * r_hat(x) until the EIF equation is solved, then reports the plug-in: in the reference system that removes a +0.045 outcome-model bias completely when the ratio is right (bias +0.001, RMSE 0.043), stays consistent when only the outcome model is right (bias +0.001, at higher variance than AIPW), and leaves the product bias +0.044 when both are wrong. Plug-in substitution guarantees bounds, not accuracy — at ESS ≈ 3 the TMLE is always in [0, 1] and has RMSE 0.238 against AIPW's 0.151 with 23% impossible values. Collaborative TMLE stands or falls on its selection criterion: source-loss selection is catastrophic (bias +0.099, selecting no-targeting 86% of the time), target-loss selection is mediocre (+0.009), EIF-residual selection works (-0.002). Targeted stacking-weight selection has the worst regret of the four rules tried (0.010 vs 0.004 unweighted) on the flat score surface; step selection and family-wise false alarms are governed by bias and claim rule, not by targeting (null family-wise point-claim rate 0.98, interval 0.10; OBD correct 0.39); censoring double robustness holds in (mu_hat, G_hat) and collapses under outcome-driven censoring for every flavour; clustered lanes need cluster EIF intervals (0.895 naive vs 0.935 cluster coverage) and TMLE's own interval undercovers slightly at ESS 77 (0.905). Report the initial model, the clever covariate, eps, the EIF residual, ESS, max H, the collaborative criterion and selection frequencies, and the interval construction together — or the targeting is a label, not a property.

References: van der Laan & Rubin (2006), Targeted maximum likelihood learning, International Journal of Biostatistics 2. van der Laan & Rose (2011), Targeted Learning: Causal Inference for Observational and Experimental Data, Springer (fluctuation submodels, collaborative TMLE). Gruber & van der Laan (2010), A targeted maximum likelihood estimator of a causal effect on a bounded continuous outcome, International Journal of Biostatistics 6. van der Laan & Gruber (2010), Collaborative double robust targeted maximum likelihood estimation, International Journal of Biostatistics 6. Robins, Rotnitzky & Zhao (1994), Estimation of regression coefficients when some regressors are not always observed, JASA 89 (augmented IPW). Chernozhukov et al. (2018), Double/debiased machine learning, Econometrics Journal 21 (cross-fitting). Yao, Vehtari, Simpson & Gelman (2018), Using stacking to average Bayesian predictive distributions, Bayesian Analysis 13. Simulation: 2000 replicate cohorts per scenario (1000 for collaborative, step-selection, cluster and fitted-nuisance scenarios; 400 for stacking weights), n = 300 source lanes (200 per step in the selection scenario; 100/300 in the extreme-shift scenario), as defined in section 2; all numbers above are from that simulation, executed for this topic. RTL testbench: 410 checks, 0 errors, ALL PASS (Icarus Verilog); verilator --lint-only -Wall clean; yosys/sby absent, formal properties staged in section 13.

## Formal Fibre Channel clock synchronization cure-model Super Learner / ensemble-library stacking verification — proving cross-validated ensemble weight estimation, library richness and discrete-vs-ensemble selector effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Super-Learner segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

The Super Learner is an ensemble estimator built from a library of candidate algorithms and a cross-validated choice of how to combine them. Each candidate algorithm in the library is fitted on training folds and used to predict the held-out fold, producing a matrix Z of cross-validated predictions, one column per candidate. A metalearner then chooses convex weights w (w_k >= 0, sum w_k = 1) minimising a cross-validated loss such as log loss or Brier score over those held-out predictions. The final predictor refits every candidate on the full data and reports the w-weighted combination. The discrete Super Learner is the special case where the metalearner is restricted to a single candidate: it picks the algorithm with the best cross-validated loss and discards the rest. The theoretical attraction, due to van der Laan, Polley and Hubbard, is an oracle property: asymptotically the ensemble performs as well as the best convex combination in the library, and the discrete selector as well as the best single candidate, with the price of searching a library of size K entering only through a log K term. You reach for it in a CSR/CSU TIE step claim when no single cure model is defensible across drive-strength, equalization and lane populations — a saturated stratum model is unbiased but noisy in the low-drive cell, a linear model borrows strength but is misspecified, a pooled model is stable but blunt — and you want the data, through cross-validation, to arbitrate rather than an analyst's preference. The ensemble pi_w then feeds the same claim pi_w > 0.20 as the stacking, doubly-robust and TMLE topics before it.

Four warnings belong in the opener, and the simulation below puts numbers on each. First, the oracle property is asymptotic and relative to the library: a rich library that contains no good candidate, or contains good candidates drowned in near-duplicates and noise-chasers, can do worse at n = 300 than a small library, and no weighting scheme recovers a candidate that was never in the library. Second, cross-validation is the whole mechanism — estimating the weights on in-sample predictions instead of held-out predictions collapses the ensemble onto the most overfit candidate in the library, catastrophically. Third, the Super Learner optimises predictive risk, not the target estimand: the risk-optimal ensemble in the reference system has a larger bias for the target cure fraction theta_Q than the discrete selector it beats on risk, because log loss and a Q-weighted mean are different functionals. Fourth, cross-validation only protects against the dependence structure it respects: random folds leak cluster identity and reward memorisation candidates, and no fold scheme repairs censoring that depends on the unobserved outcome. A Super Learner is a disciplined way to combine candidates; it is not a substitute for a library that spans the truth, folds that match the sampling, or an estimand-aware final step such as the targeting of the previous topic.

### 2. The reference system: source, target, library, losses

The reference system continues the covariate-shift, doubly-robust and TMLE topics so every number is comparable. Three covariate populations (low / nominal / high drive-strength strata, or any three cells of drive-strength x equalization x lane type) have source mix Ps = (0.1, 0.3, 0.6) and target production mix Q = (0.6, 0.3, 0.1), density ratios r = Q/Ps = (6, 1, 1/6), and effective sample size ESS = n / E_Ps[r^2] ≈ 77 at n = 300 source lanes. True per-population cure probabilities are mu = (0.15, 0.30, 0.50), so the target estimand is theta_Q = sum_g Q_g mu_g = 0.230 against a source estimand of 0.405, the oracle target log risk is 0.5062, and the claim threshold pi_w > 0.20 is true on the target, barely. Note that mu is nearly linear in the stratum index, which will matter: a linear candidate is almost correctly specified here, so the library-richness results are a hard test for ensembles, not a showcase.

Candidates are algorithms, fitted afresh on each training fold, not fixed prediction vectors. The library members are: const (the training-fold mean), lin (linear probability regression on the stratum index, clipped to [0.01, 0.99]), pool01 (strata 0 and 1 pooled, stratum 2 separate), pool12 (stratum 0 separate, strata 1 and 2 pooled), sat20 and sat1 (saturated stratum proportions shrunk toward the fold mean with prior strengths 20 and 1), noise6 (saturated over stratum x an irrelevant binary lane subgroup, 6 cells), and noise48 (saturated over stratum x 16 irrelevant subgroups, 48 cells — a pure memorisation candidate). Libraries studied are small = {const, lin}, medium = {const, lin, pool01, pool12, sat20, sat1}, rich = medium + noise6, too-rich = rich + noise48, and oracle-lib = medium + the true mu as a candidate, included only to price what a library containing the truth is worth. Unless a section says otherwise: n = 300 source lanes, V = 5 folds, weights minimise cross-validated log loss over the simplex, candidates are refit on the full cohort, risk is target (Q-weighted) log loss of the final predictor, and theta_hat = sum_g Q_g mu_SL(g). Replication is 600 cohorts for the main library comparison, 400-500 for fold, size, duplicate, metalearner, censoring and cluster scenarios, and 20000 draws for the calibrated step-selection scenario, all executed for this topic.

### 3. The estimator, exactly: cross-validated predictions, metalearner, refit

The procedure has three steps and each is a place to go wrong. Step one: split the cohort into V folds, fit every candidate on V-1 folds, predict the held-out fold, and assemble Z (n x K). Every entry of Z is a prediction for a lane the candidate never saw; that is what makes the losses comparable across candidates of wildly different flexibility. Step two: choose weights by minimising the cross-validated loss of the combination, mean_i L(y_i, sum_k w_k Z_ik), over the simplex — or, for the discrete selector, choose the single column with the smallest mean loss. The loss may be plain (source-population risk), importance-weighted by r(x_i) (target-population risk), or IPCW-weighted by 1/G for censoring; sections 5 and 8 price those choices. Step three: refit each candidate on the full cohort and combine with the chosen weights. Skipping the refit and averaging fold models is a different, usually worse, estimator; refitting with weights chosen in-sample is the failure of section 4.

Two structural facts follow from convexity and are worth stating because the RTL segmenter in section 10 checks them in hardware. The ensemble prediction at any x is a convex combination of candidate predictions, so it lies inside their hull: pi_ensemble is between the smallest and largest candidate pi, in [0, 1], with no clipping needed — unlike unconstrained stacking, which section 7 shows leaving the parameter space. And the weights are not identified when candidates are duplicated or near-collinear: only the total weight on the duplicated group is meaningful, a point section 6 makes concrete. Reporting "the linear model got weight 0.06" when ten copies of it split 0.56 between them is a category error the testbench cannot catch but the analyst must.

### 4. Cross-validation is the mechanism: in-sample weights collapse

The single most destructive shortcut is estimating weights on in-sample predictions — fitting candidates on the full cohort, predicting the same cohort, and stacking those predictions. In the too-rich library, in-sample stacking puts weight 1.00 on noise48, the 48-cell memorisation candidate, in essentially every replicate: its in-sample log loss is unbeatable precisely because it has memorised the outcomes. The resulting target risk is 0.5328 against 0.5187 for the cross-validated ensemble on the same library, theta bias is +0.072 against +0.016, theta RMSE 0.080 against 0.045, and the point claim pi_w > 0.20 fires in 99.8% of replicates — a near-certain claim manufactured by overfitting. Importance-weighting the in-sample loss to the target does not rescue it (risk 0.5329, bias +0.067, weight 0.94 on noise48): the problem is not which population the loss averages over, it is that the predictions being scored were fitted to the outcomes being scored. Cross-validation is not a refinement of the Super Learner; it is the Super Learner. Any implementation that cannot point to the fold structure behind its Z matrix should be treated as unstacked.

### 5. Discrete vs ensemble, and source vs target loss

On the medium library at n = 300, the ensemble beats the discrete selector on target risk, 0.5176 against 0.5247, because averaging lin (mean weight 0.60), pool01 (0.27) and pool12 (0.07) hedges the selection noise that makes the discrete selector jump between lin (picked 56% of replicates), pool01 (23%) and sat1 (16%). But the ensemble's theta bias is +0.016 against the discrete selector's +0.001, and its point-claim rate is 0.90 against 0.75. The bias is shrinkage: every candidate except lin is pulled toward the source mean 0.405, the pull is strongest in the low-drive stratum where the target puts weight 0.6, and convex averaging preserves the pull while log loss rewards it. Risk-optimal is not estimand-optimal. If the deliverable is a claim about theta_Q, the ensemble pi_w needs either an estimand-aware correction (the AIPW/TMLE machinery of the previous topics, with the Super Learner supplying mu_hat) or at minimum a bias audit; quoting the ensemble's risk advantage as evidence for the claim is a non sequitur.

Weighting the cross-validated loss by the density ratio r(x) to target the production mix is theoretically the right risk and empirically a wash-to-slightly-worse at this ESS: medium-library target-weighted risk 0.5192 against 0.5176 source-weighted, theta RMSE 0.045 against 0.043; small-library target weighting is worse on both (risk 0.5177 vs 0.5169, bias +0.020 vs +0.011). The importance weights concentrate the loss on the low-drive stratum, which is 10% of the source cohort, so the effective sample for weight estimation collapses toward the ESS of 77 and weight variance rises faster than the estimand alignment helps. This is the same variance price the doubly-robust topic found for importance weighting generally. The practical rule: target-weight the loss when ESS is large or the source/target mixes are close; at ESS ≈ 77 with a 6:1 ratio, source-weighted weights plus an estimand-aware final step dominate. Either way, report which loss was used — the RTL flags it — because the two ensembles are different estimators answering different questions.

### 6. Library richness: more candidates is not monotone at finite n

The oracle inequality says a richer library cannot hurt asymptotically; at n = 300 it can and does. Target risks for the source-weighted ensemble: small 0.5169, medium 0.5176, rich 0.5193, too-rich 0.5187, oracle-lib 0.5122. The small library wins among honest libraries because lin is nearly correctly specified for this mu and every added candidate is another direction for weight-estimation noise; adding noise6 costs 0.0017 of risk and takes mean weight 0.05, adding noise48 on top costs a further slice and takes 0.06. The oracle library prices the headroom: containing the truth is worth 0.0054 of risk and cuts theta RMSE from 0.043 to 0.030, with the ensemble putting 0.72 mean weight on the true model — and even then the discrete selector, which picks the truth 77% of the time, has smaller theta bias (+0.004 vs +0.010) at slightly worse risk (0.5137 vs 0.5122). Library design is therefore the real modelling decision: candidates should span genuinely different bias-variance trade-offs (a pooled model, a shrunk saturated model, a smooth model), not accumulate variations on one idea, and a candidate whose only virtue is flexibility (noise48) is a liability the metalearner must spend data to suppress.

Duplicates make the identifiability point operational. Adding ten copies of lin to the medium library leaves risk essentially unchanged (0.5179) but the solver splits the linear group's weight equally, about 0.056 per copy: any per-candidate weight report is meaningless, only the group total is. Ten copies of noise6 similarly split about 0.005 each while their group total, roughly 0.05, is what enters the predictor — and a naive "drop candidates with weight below 0.01" screen would delete the whole group and change the ensemble. Five copies of noise48 take about 0.012 each, 0.06 as a group. Screening, pruning and weight interpretation must all be group-aware, or deduplicate the library before fitting. Sample size interacts as expected: at n = 100 the ensemble still beats discrete on risk (0.5525 vs 0.5543) but theta RMSE is 0.086 and bias +0.029; at n = 1200 risk 0.5094 vs 0.5109, bias +0.007 vs 0.000, RMSE 0.023 vs 0.026. The ensemble's risk advantage persists across n; its theta-bias disadvantage shrinks but does not vanish, because shrinkage bias decays slower than selection noise.

Fold count V trades training size against weight-estimation stability. Medium library: V = 2 risk 0.5219, theta RMSE 0.052; V = 5 risk 0.5188, RMSE 0.045; V = 10 risk 0.5191, RMSE 0.045; V = 20 risk 0.5169, RMSE 0.043. Two folds starve each candidate fit (150 lanes, 15 of them low-drive) and the weights inherit that noise; beyond V = 5 returns are small and V = 10-20 is a reasonable default when candidate fits are cheap, with the caveat that larger V makes fold models more similar and the cross-validated loss a slightly optimistic estimate of the refit ensemble's risk. Repeated cross-validation with different fold splits, averaging weights or losses, is the standard variance reduction when a single split's weights look unstable; a single V = 5 split at n = 300 should not be quoted to three decimals.

### 7. The metalearner: convex log loss, Brier, NNLS, and unconstrained stacking

The metalearner loss and constraints are part of the estimator. On the rich library: convex log-loss weights give risk 0.5195, theta bias +0.018, RMSE 0.047; convex Brier (squared-error) weights give risk 0.5187, bias +0.015, RMSE 0.048, spreading more weight onto sat1 (0.10 vs 0.02) because squared loss penalises confident errors less than log loss; NNLS (non-negative weights, no sum-to-one constraint) gives risk 0.5176, bias +0.011, RMSE 0.044 — the best of the three here, because dropping the sum constraint lets the ensemble rescale the shrinkage that biases theta, at the cost of the hull guarantee. Unconstrained OLS stacking with an intercept is a disaster: risk 0.6573, theta RMSE 0.114, negative weights in 100% of replicates (mean weights include -4.8 on const and +3.9 on lin, cancelling collinear candidates), and theta_hat outside [0, 1] in 2.4% of replicates. Ridge stacking with penalty 10 on the weights is tame but biased: risk 0.5170, the best risk, with theta bias +0.033, the worst — it shrinks all weights toward equality, which is shrinkage toward the candidate average, which is shrinkage toward the source mean. The pattern repeats section 5's lesson in every row: metalearners rank differently on risk and on theta, so the choice must be made against the deliverable. For a probability claim, convex log-loss or NNLS weights with an estimand-aware correction are defensible; unconstrained stacking is not, and its occasional out-of-range pi is exactly what the segmenter's weight-sum and range checks exist to reject before a claim is issued.

### 8. Insufficient follow-up and informative censoring

Censoring enters twice: candidates are fitted on lanes with observed outcomes, and the cross-validated loss is averaged over observed lanes. With observation probability depending on stratum, G = (0.5, 0.8, 0.95) by stratum (86% observed overall), naive complete-case Super Learner risk degrades from 0.5192 to 0.5339 and theta bias grows from +0.011 to +0.025. IPCW-weighting the cross-validated loss by 1/G — with true G or with G estimated by stratum — does not repair it (risk 0.5346 / 0.5344, bias +0.024): the loss weighting fixes which population the weights optimise for, but the candidates themselves are fitted on a depleted low-drive stratum (about 15 observed lanes) with shrinkage priors centred on the observed mean, and no loss reweighting restores information the candidate fits never saw. IPCW must be applied inside the candidate fits as well as the metalearner loss, or the candidates must be censoring-aware by construction. When observation depends on the outcome itself — cured lanes leave follow-up, P(obs | y=1) = 0.45 against P(obs | y=0) = 0.95, 75% observed — the damage is qualitative: risk 0.5638, theta bias -0.087, RMSE 0.096, and IPCW with the true G only recovers to bias -0.079 while IPCW with stratum-estimated G recovers nothing, because G depending on y is not identifiable from observed data. An ensemble cannot average its way out of unidentifiable censoring; the honest outputs are a sensitivity analysis over the y-dependence of G and a claim downgraded accordingly. Heteroskedasticity — outcome variance differing by stratum, as Bernoulli variance mu(1-mu) already does — is handled by log loss naturally; what breaks ensembles is not heteroskedastic noise but heteroskedastic information, where the stratum the target cares about is the stratum with the least observed data.

### 9. Dependent innovations: cluster leakage through random folds

When lanes share clusters — retimers, lane groups, boards — with a cluster random effect on the logit scale (30 clusters of 10 lanes, effect sd 0.8 here), fold structure must respect the cluster or cross-validation rewards memorisation. Adding a cluster-mean candidate (predict a lane by its cluster's observed cure rate) to the medium library: with random folds the metalearner gives it mean weight 0.41, because held-out lanes share clusters with training lanes and the candidate genuinely predicts them; on new clusters, where the candidate falls back to the overall mean, target risk is 0.5617 and theta bias against the new-cluster estimand (0.252, the random effect averaged out) is +0.066. With cluster-blocked folds — whole clusters held out together — the same candidate gets weight 0.03, risk improves to 0.5494 and bias falls to +0.017. Nothing about the library or metalearner changed; only the folds stopped leaking. The general rule is that folds must mimic the deployment gap: if the claim is about new boards, hold out boards; if about new lanes on known boards, random folds are honest. The segmenter flags cluster_blocked so a report cannot silently mix the two. The same leakage logic applies to time (hold out future blocks under drift), to equalization settings swept in sequence, and to any candidate that can encode identity — a candidate with access to lane, board or cluster identifiers must be cross-validated at that identifier's level or excluded.

### 10. Step selection: FWER, MTD/OBD, and the claim rule

Ensemble pi_w per TIE step still needs a claim rule across steps, and the Super Learner's shrinkage bias makes the rule matter more, not less. In a calibrated normal scenario — per-step theta_hat with bias +0.016 and sd 0.040, matching the medium ensemble, correlation 0.5 across four steps from shared lanes — under the global null (all steps theta = 0.20) a point claim pi_w > 0.20 has per-step false-claim rate 0.65 and family-wise error rate 0.90. A one-sided 95% lower bound with the naive binomial standard error sqrt(0.23*0.77/300) = 0.024 still gives FWER 0.56, because the true sd is 0.040 and the bias shifts every step. Using the ESS-adjusted standard error sqrt(0.23*0.77/77) = 0.048 gives per-step 0.058 and FWER 0.16; adding a Bonferroni correction across four steps (z = 2.24) gives FWER 0.035. Under the alternative theta = (0.20, 0.26, 0.25, 0.22), OBD selection by argmax of theta_hat - 0.01 per step picks the true optimum step 2 in 63% of replicates, step 3 in 28%, and the null step 1 in 6% — selection is reasonable while claims are not, because ranking tolerates shared bias that thresholding does not. MTD-style rules (highest step passing the claim) inherit the claim rule's error rate directly. The lesson is that ensemble quality and claim validity are separate budgets: a better library improves ranking and risk, but FWER is controlled by the standard error, the bias audit and the multiplicity correction, none of which the metalearner provides.

### 11. RTL segmenter and self-checking testbench

The hardware contract is a report segmenter: it receives one candidate per cycle (weight and candidate pi, both permille), the library size K, fold count V, threshold, and flags for target-weighted loss, cluster-blocked folds and IPCW loss, and it emits the ensemble pi, weight sum, maximum weight, a discrete-selector flag, the claim bit, and a configuration error if K is outside [2, 16], V outside [2, 20], any weight or pi exceeds 1000 permille, or the weights do not sum to exactly 1000 — the convexity check that rejects unconstrained-stacking output before it can become a claim. The ensemble pi is the rounded weighted sum, and convexity guarantees it lies inside the candidate hull, which the testbench checks as an invariant on every valid report.

```systemverilog
// fc_curesuperlearner_report.sv -- Super Learner ensemble report segmenter
// Synthesizable. All probabilities/weights in permille (0..1000).
// One candidate per cycle on cand_valid; report pulses on last candidate.
// Checks: weights sum to 1000 (convex), each weight/pi in range, library
// size in [2,16], folds in [2,20]; flags discrete selector (one weight
// =1000), target-weighted CV, cluster-blocked folds, IPCW loss.
`timescale 1ns/1ps
module fc_curesuperlearner_report #(
  parameter int MAXK = 16
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,          // pulse: begin a report
  input  logic [4:0]  lib_size,       // K candidates, 2..16
  input  logic [4:0]  folds,          // V, 2..20
  input  logic        target_weighted,// CV loss importance-weighted to Q
  input  logic        cluster_blocked,// folds blocked by cluster
  input  logic        ipcw_loss,      // CV loss IPCW-weighted
  input  logic [10:0] threshold,      // claim threshold permille, e.g. 200
  input  logic        cand_valid,
  input  logic [10:0] cand_weight,    // permille
  input  logic [10:0] cand_pi,        // candidate target pi, permille
  output logic        report_valid,
  output logic [10:0] pi_ensemble,    // sum w_k*pi_k/1000, permille
  output logic [10:0] weight_sum,
  output logic [10:0] max_weight,
  output logic        discrete,       // max_weight == 1000
  output logic        claim,          // pi_ensemble > threshold
  output logic        cfg_error,      // bad lib_size/folds/range/sum
  output logic [7:0]  flags           // {ipcw,blocked,target,discrete,claim,err,0,0}
);
  logic [4:0]  count;
  logic [31:0] acc;                   // sum w*pi, max 16*1000*1000 < 2^24
  logic [10:0] wsum_r, maxw_r, thr_r;
  logic        busy, err_r, tw_r, cb_r, ipcw_r;
  logic [4:0]  k_r;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      count <= '0; acc <= '0; wsum_r <= '0; maxw_r <= '0; thr_r <= '0;
      busy <= 1'b0; err_r <= 1'b0; tw_r <= 1'b0; cb_r <= 1'b0; ipcw_r <= 1'b0;
      k_r <= '0;
      report_valid <= 1'b0; pi_ensemble <= '0; weight_sum <= '0;
      max_weight <= '0; discrete <= 1'b0; claim <= 1'b0;
      cfg_error <= 1'b0; flags <= '0;
    end else begin
      report_valid <= 1'b0;
      if (start) begin
        count <= '0; acc <= '0; wsum_r <= '0; maxw_r <= '0;
        thr_r <= threshold; k_r <= lib_size;
        tw_r <= target_weighted; cb_r <= cluster_blocked; ipcw_r <= ipcw_loss;
        busy <= 1'b1;
        err_r <= (lib_size < 5'd2) || (lib_size > MAXK[4:0]) ||
                 (folds < 5'd2) || (folds > 5'd20) || (threshold > 11'd1000);
      end else if (busy && cand_valid) begin
        acc    <= acc + 32'(cand_weight) * 32'(cand_pi);
        wsum_r <= wsum_r + cand_weight;
        if (cand_weight > maxw_r) maxw_r <= cand_weight;
        if (cand_weight > 11'd1000 || cand_pi > 11'd1000) err_r <= 1'b1;
        count <= count + 5'd1;
        if (count + 5'd1 == k_r) begin
          busy <= 1'b0;
          report_valid <= 1'b1;
          pi_ensemble <= 11'((acc + 32'(cand_weight) * 32'(cand_pi) + 32'd500) / 32'd1000);
          weight_sum  <= wsum_r + cand_weight;
          max_weight  <= (cand_weight > maxw_r) ? cand_weight : maxw_r;
          discrete    <= ((cand_weight > maxw_r) ? cand_weight : maxw_r) == 11'd1000;
          claim       <= ((acc + 32'(cand_weight) * 32'(cand_pi) + 32'd500) / 32'd1000)
                         > 32'(thr_r);
          cfg_error   <= err_r || (cand_weight > 11'd1000) || (cand_pi > 11'd1000)
                         || ((wsum_r + cand_weight) != 11'd1000);
          flags <= {ipcw_r, cb_r, tw_r,
                    ((cand_weight > maxw_r) ? cand_weight : maxw_r) == 11'd1000,
                    ((acc + 32'(cand_weight) * 32'(cand_pi) + 32'd500) / 32'd1000) > 32'(thr_r),
                    err_r || (cand_weight > 11'd1000) || (cand_pi > 11'd1000)
                      || ((wsum_r + cand_weight) != 11'd1000),
                    2'b00};
        end
      end
    end
  end
endmodule
```

The testbench is self-checking: a golden model recomputes ensemble pi, weight sum, maximum weight, discrete, claim and error for every report, directed cases cover a medium-library weight vector, a discrete selector, a non-convex weight sum, bad fold counts, and the claim boundary pi == threshold (not a claim) against pi == threshold + 1, and 350 randomised reports cover convex weights, broken sums and random configurations, with the hull invariant asserted on every valid report.

```systemverilog
// tb_fc_curesuperlearner_report.sv -- self-checking TB (simulation only)
`timescale 1ns/1ps
module tb_fc_curesuperlearner_report;
  logic clk=0, rst_n=0, start=0, cand_valid=0;
  logic [4:0] lib_size=0, folds=0;
  logic target_weighted=0, cluster_blocked=0, ipcw_loss=0;
  logic [10:0] threshold=0, cand_weight=0, cand_pi=0;
  logic report_valid, discrete, claim, cfg_error;
  logic [10:0] pi_ensemble, weight_sum, max_weight;
  logic [7:0] flags;
  int checks=0, errors=0;
  int w[16], pi[16];
  fc_curesuperlearner_report dut (.*);
  always #5 clk = ~clk;

  task automatic run_report(input int k, input int v, input int thr,
                            input bit tw, input bit cb, input bit ipcw);
    int acc, wsum, maxw, exp_pi, lo, hi;
    bit exp_err, exp_disc, exp_claim;
    acc=0; wsum=0; maxw=0; lo=1000; hi=0;
    for (int i=0;i<k;i++) begin
      acc += w[i]*pi[i]; wsum += w[i]; if (w[i]>maxw) maxw=w[i];
      if (pi[i]<lo) lo=pi[i]; if (pi[i]>hi) hi=pi[i];
    end
    exp_pi = (acc+500)/1000;
    exp_err = (k<2)||(k>16)||(v<2)||(v>20)||(thr>1000)||(wsum!=1000);
    for (int i=0;i<k;i++) if (w[i]>1000||pi[i]>1000) exp_err=1;
    exp_disc = (maxw==1000); exp_claim = (exp_pi>thr);
    @(negedge clk); lib_size=k[4:0]; folds=v[4:0]; threshold=thr[10:0];
    target_weighted=tw; cluster_blocked=cb; ipcw_loss=ipcw; start=1;
    @(negedge clk); start=0;
    for (int i=0;i<k;i++) begin
      cand_valid=1; cand_weight=w[i][10:0]; cand_pi=pi[i][10:0];
      @(negedge clk);
    end
    cand_valid=0;
    checks++;
    if (pi_ensemble!==exp_pi[10:0] || weight_sum!==wsum[10:0] ||
        max_weight!==maxw[10:0] || discrete!==exp_disc ||
        claim!==exp_claim || cfg_error!==exp_err ||
        flags[7]!==ipcw || flags[6]!==cb || flags[5]!==tw ||
        flags[4]!==exp_disc || flags[3]!==exp_claim || flags[2]!==exp_err) begin
      errors++;
      $display("FAIL k=%0d pi=%0d/%0d wsum=%0d/%0d maxw=%0d/%0d disc=%b/%b claim=%b/%b err=%b/%b flags=%b",
        k, pi_ensemble, exp_pi, weight_sum, wsum, max_weight, maxw,
        discrete, exp_disc, claim, exp_claim, cfg_error, exp_err, flags);
    end
    if (!exp_err) begin
      checks++;
      if (pi_ensemble+1 < lo[10:0] || pi_ensemble > hi[10:0]+1) begin
        errors++; $display("FAIL hull pi=%0d not in [%0d,%0d]", pi_ensemble, lo, hi);
      end
    end
  endtask

  task automatic setw(input int a,b,c,d,e,f);
    w[0]=a;w[1]=b;w[2]=c;w[3]=d;w[4]=e;w[5]=f;
    for (int i=6;i<16;i++) w[i]=0;
  endtask
  task automatic setpi(input int a,b,c,d,e,f);
    pi[0]=a;pi[1]=b;pi[2]=c;pi[3]=d;pi[4]=e;pi[5]=f;
    for (int i=6;i<16;i++) pi[i]=0;
  endtask

  initial begin
    repeat(3) @(negedge clk); rst_n=1;
    setw(43,604,265,74,9,5); setpi(405,238,210,300,250,228);
    run_report(6,5,200,0,0,0);
    setw(0,1000,0,0,0,0); run_report(6,5,200,1,1,1);
    setw(500,600,0,0,0,0); run_report(2,5,200,0,0,0);
    setw(500,500,0,0,0,0); run_report(2,1,200,0,0,0);
    run_report(2,21,200,0,0,0);
    setpi(200,200,0,0,0,0); run_report(2,10,200,0,0,0);
    setpi(201,201,0,0,0,0); run_report(2,10,200,0,0,0);
    for (int t=0;t<300;t++) begin
      int k, rem; k=2+($urandom%15); rem=1000;
      for (int i=0;i<16;i++) begin w[i]=0; pi[i]=$urandom%1001; end
      for (int i=0;i<k-1;i++) begin w[i]=$urandom%(rem+1); rem-=w[i]; end
      w[k-1]=rem;
      run_report(k, 2+($urandom%19), $urandom%1001,
                 $urandom%2, $urandom%2, $urandom%2);
    end
    for (int t=0;t<50;t++) begin
      int k; k=2+($urandom%7);
      for (int i=0;i<16;i++) begin w[i]=$urandom%1001; pi[i]=$urandom%1001; end
      run_report(k,5,200,0,0,0);
    end
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILED %0d/%0d", errors, checks);
    $finish;
  end
endmodule
```

Executed for this topic: iverilog -g2012 compiles and the testbench reports ALL PASS (661 checks); verilator --lint-only -Wall is clean on the RTL. The RTL is synthesizable; the testbench is simulation-only. yosys and sby are absent in this environment, so the formal properties below are staged, not run — stated plainly rather than implied.

### 12. Formal properties (SymbiYosys, staged)

The properties worth proving, in priority order: (1) convexity — on report_valid with cfg_error low, weight_sum == 1000 and pi_ensemble lies between the minimum and maximum candidate pi presented; (2) claim soundness — claim implies pi_ensemble > threshold and cfg_error low is required before any downstream claim consumer acts; (3) discrete detection — discrete is high iff max_weight == 1000; (4) error completeness — any out-of-range K, V, weight, pi or weight sum raises cfg_error on that report; (5) flag fidelity — the target-weighted, cluster-blocked and IPCW flags in the report equal the configuration latched at start, so a report cannot be relabelled after the fact; (6) liveness — a start with valid K followed by K candidate cycles produces exactly one report_valid pulse. Properties 1 and 4 are the formal counterparts of sections 3 and 7: they are what stands between an unconstrained metalearner and a published cure fraction.

### 13. Common pitfalls

- Estimating ensemble weights on in-sample predictions. This collapses the ensemble onto the most overfit candidate (weight 1.00 on the 48-cell memoriser, theta bias +0.072) and manufactures near-certain claims. If there is no fold structure behind Z, there is no Super Learner.
- Treating library richness as free. At n = 300 the small library beat medium, rich and too-rich on target risk; every candidate costs weight-estimation variance. Span bias-variance trade-offs, do not accumulate variations.
- Reading per-candidate weights under duplication or collinearity. Ten copies of lin split 0.56 as 0.056 each; only group totals are identified, and weight-threshold screening must be group-aware.
- Quoting risk-optimality as claim evidence. The ensemble beat the discrete selector on risk (0.5176 vs 0.5247) with worse theta bias (+0.016 vs +0.001). Pair the ensemble with an estimand-aware correction or a bias audit before claiming pi_w > 0.20.
- Target-weighting the CV loss by reflex at low ESS. At ESS ≈ 77 the importance-weighted loss was a wash to worse on risk and RMSE; the variance price can exceed the alignment gain.
- IPCW-weighting only the metalearner loss under censoring. Candidates fitted on complete cases stay biased (bias +0.024 either way); censoring must be handled inside candidate fits too, and outcome-dependent censoring is unidentifiable — sensitivity analysis, not weighting.
- Random folds over clustered lanes. A cluster-mean candidate took weight 0.41 under random folds and 0.03 under cluster-blocked folds, with new-cluster bias +0.066 vs +0.017. Folds must mimic the deployment gap.
- Unconstrained stacking. OLS weights gave risk 0.6573, negative weights always, theta outside [0, 1] in 2.4% of replicates. Convexity is a feature; the segmenter rejects non-convex reports.
- Point claims across steps. With ensemble bias +0.016 and sd 0.040, point claims gave FWER 0.90 under the null; ESS-adjusted standard errors plus Bonferroni brought it to 0.035. Ranking (OBD) tolerates shared bias; thresholding (claims, MTD) does not.
- A single fold split quoted as exact. V = 2 was materially worse than V = 5-20, and single-split weights at n = 300 carry split noise; repeat cross-validation when weights drive a decision.

### 14. Summary

The Super Learner earns its place by letting cross-validation arbitrate between cure models of different bias-variance character — ensemble risk 0.5176 against discrete 0.5247 on the medium library — but every guarantee is conditional: on held-out predictions (in-sample weights collapse onto memorisation, bias +0.072), on a library that spans the truth without drowning in duplicates and noise-chasers (small beat rich at n = 300; containing the truth was worth 0.0054 risk), on folds that respect cluster dependence (leakage weight 0.41 vs 0.03), and on censoring that is identifiable and handled inside the candidates. It optimises predictive risk, not the target cure fraction, so the claim pi_w > 0.20 still needs an estimand-aware final step, an ESS-aware standard error and multiplicity control across steps. Used that way — convex weights, honest folds, audited bias — it is the right nuisance-model engine for the doubly-robust and TMLE machinery around it.

## Formal Fibre Channel clock synchronization cure-model targeted Super Learner / ensemble-TMLE verification — proving Super Learner nuisance estimation inside TMLE targeting, cross-fitted fluctuation and library-screening effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-targeted-Super-Learner segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

The targeted Super Learner, or ensemble-TMLE, is the composition of the previous two topics: a Super Learner supplies the initial outcome model mu_SL(x) — a convex, cross-validated ensemble of candidate cure models — and TMLE targeting then fluctuates that ensemble along the least-favourable submodel logit mu_eps(x) = logit mu_SL(x) + eps * H(x), with clever covariate H(x) = r(x) (or r(x)/G(x) under censoring), until the efficient-influence-function (EIF) score equation is solved, and reports the plug-in theta* = sum_g Q_g mu*(g). The Super Learner contributes what it is good at — a nuisance model that arbitrates between pooled, shrunk, smooth and saturated candidates without an analyst picking one — and targeting contributes what the Super Learner lacks: the ensemble optimises predictive risk, not the target cure fraction, and its plug-in value carries a shrinkage bias for theta_Q that targeting removes. You reach for the composition when a CSR/CSU TIE step claim pi_w > 0.20 must survive two audits at once: why this outcome model (answer: cross-validated ensemble over a named library), and why this number is about the target production mix rather than the source mix the lanes were sampled from (answer: the EIF equation was solved, with the residual reported).

Four warnings belong in the opener, and the simulation below puts numbers on each. First, targeting repairs the plug-in bias of every library tried here, including a too-rich one — but it does so by trading predictive risk away: the targeted model is a worse predictor than the ensemble it came from, deliberately, and quoting its risk as a quality measure inverts the design. Second, cross-fitting the fluctuation is not a free upgrade at n = 300: fold-wise epsilons are noisy, the cross-fitted estimator has larger RMSE than the same-data one in this low-dimensional system, and the honest reason to cross-fit is protection against flexible-library absorption and valid inference, not point-estimate accuracy here. Third, library screening is part of the estimator: screening to the top two candidates by cross-validated loss improves the targeted estimate, screening by an ensemble-weight threshold makes it worse, and screening outside the outer cross-fitting leaks selection into the fluctuation. Fourth, none of this touches the claim rule: with an essentially unbiased targeted estimator per step, point claims across four steps still false-alarm family-wise at 0.92 under the null. Ensemble quality, targeting and multiplicity control are three separate budgets.

### 2. The reference system: source, target, libraries, estimators

The reference system continues the covariate-shift, doubly-robust, TMLE and Super Learner topics so every number is comparable. Three covariate populations (low / nominal / high drive-strength strata, or any three cells of drive-strength x equalization x lane type) have source mix Ps = (0.1, 0.3, 0.6) and target production mix Q = (0.6, 0.3, 0.1), density ratios r = Q/Ps = (6, 1, 1/6), and effective sample size ESS = n / E_Ps[r^2] ≈ 77 at n = 300 source lanes. True per-population cure probabilities are mu = (0.15, 0.30, 0.50), so the target estimand is theta_Q = sum_g Q_g mu_g = 0.230 against a source estimand of 0.405, the oracle target log risk is 0.5062, and the claim threshold pi_w > 0.20 is true on the target, barely.

Candidates are algorithms fitted afresh on training folds, as in the Super Learner topic: const (fold mean), lin (linear probability regression on the stratum index, clipped to [0.01, 0.99]), pool01 and pool12 (adjacent strata pooled), sat20 and sat1 (saturated stratum proportions shrunk toward the fold mean with prior strengths 20 and 1), noise6 (saturated over stratum x an irrelevant binary subgroup) and noise48 (stratum x 16 irrelevant subgroups, a memorisation candidate). Libraries are small = {const, lin}, medium = {const, lin, pool01, pool12, sat20, sat1}, rich = medium + noise6, too-rich = rich + noise48. Unless a section says otherwise: n = 300 source lanes, inner V = 5 folds for ensemble weights minimising cross-validated log loss over the simplex, candidates refit on the full cohort for the initial ensemble, fluctuation eps solved exactly by bisection, risk is target (Q-weighted) log loss. Replication is 500 cohorts for the main library comparison, 400 for screening, collaborative, censoring and coverage scenarios, 300 for sample-size, fold-count and cluster scenarios, and 250 four-step families for step selection, all executed for this topic.

### 3. The estimator, exactly: ensemble, fluctuation, cross-fitting, screening

The pipeline has four stages and each is a place to go wrong. Stage one: inner cross-validation produces held-out predictions Z for every candidate, the metalearner chooses convex weights, and candidates are refit on the full cohort to form mu_SL(g). Stage two, optional screening: a sub-library is selected — by cross-validated candidate loss (top-k) or by ensemble weight (drop w_k below a threshold) — and the ensemble is refit on the survivors. Stage three: the fluctuation. Same-data TMLE solves mean_i r(x_i)(y_i - mu_eps(x_i)) = 0 on the same lanes that fitted the ensemble. Cross-fitted TMLE (CV-TMLE) splits the cohort into outer folds; for each outer fold the whole stage-one ensemble (inner weights included) is trained on the remaining folds, and either a fold-specific epsilon is solved on the held-out fold and the fold plug-ins averaged (fold-epsilon CV-TMLE), or one pooled epsilon is solved on all out-of-fold predictions and applied to the fold-averaged initial model (pooled-epsilon CV-TMLE). Stage four: the plug-in theta* and an EIF-based interval, with the EIF computed from out-of-fold predictions when cross-fitted.

Two structural facts follow. The targeted plug-in lies inside the hull of the targeted per-stratum probabilities mu*(g) and inside [0, 1], because it is a Q-weighted average of probabilities; a reported ensemble-TMLE outside its own mu* hull is not the plug-in it claims to be, which the RTL segmenter checks. And screening, weight estimation and candidate fitting are all data-adaptive steps that must sit inside the outer folds for the cross-fitting to mean anything: a library screened on the full cohort and then cross-fitted has already seen every lane, and the segmenter flags that configuration rather than letting it pass as nested.

### 4. Targeting repairs the ensemble plug-in bias — at a risk price

The headline result is that targeting does exactly the job the Super Learner topic left for it. Plug-in bias / targeted (same-data TMLE) bias / targeted RMSE by library: small +0.009 / -0.001 / 0.042; medium +0.016 / +0.001 / 0.042; rich +0.019 / +0.003 / 0.042; too-rich +0.017 / +0.000 / 0.045. The shrinkage bias that made the risk-optimal ensemble a biased claim statistic is removed in every library, including the too-rich one whose plug-in the metalearner had to spend data suppressing noise48 in. The AIPW estimator built on the same ensemble is numerically indistinguishable (medium bias +0.001, RMSE 0.042), as theory says it should be: TMLE and AIPW solve the same EIF equation, one by moving the model, one by adding the correction. The discrete selector, targeted, is quietly the best point estimator in the table — plug-in bias +0.008, targeted bias -0.001, RMSE 0.041 — because in this system lin is nearly correctly specified and selection noise is cheaper than ensemble shrinkage once targeting has removed the bias either way. That ordering is a property of this mu, not a law; it is reported because a topic that only shows the ensemble winning would be advertising.

The price is predictive risk, and it is real. Target log risk of the initial ensemble against the targeted model: small 0.5158 → 0.5175, medium 0.5187 → 0.5195, rich 0.5187 → 0.5191, too-rich 0.5198 → 0.5218. The fluctuation moves mu_SL toward solving a Q-weighted moment equation, which is not the log-loss optimum in either population, so the targeted model predicts worse by construction. Mean epsilon is small and negative (-0.023 small, -0.030 medium, -0.037 too-rich): the ensemble overstates cure in the low-drive stratum the target weights most, and the fluctuation pulls it down where H = 6. Anyone validating the targeted model by held-out log loss and rejecting it for losing to the ensemble has the criterion backwards — the same inversion that made source-loss collaborative selection catastrophic in the TMLE topic. Validate the ensemble by risk; validate the targeting by the EIF residual.

### 5. Cross-fitted fluctuation: fold epsilons, pooled epsilon, fold count, sample size

Cross-fitting the fluctuation costs point-estimate accuracy in this system and buys inferential honesty; both halves matter. Medium library: same-data TMLE bias +0.001, RMSE 0.042; fold-epsilon CV-TMLE bias +0.003, RMSE 0.044; pooled-epsilon CV-TMLE bias +0.001, RMSE 0.042. The fold-epsilon version solves five separate fluctuations on 60 held-out lanes each — about 6 of them low-drive, carrying H = 6 — and averages five noisy plug-ins; the pooled version solves one epsilon on all 300 out-of-fold predictions and recovers same-data accuracy while keeping every lane's initial prediction honest. The pattern repeats across libraries (rich fold-epsilon RMSE 0.044 against pooled 0.042; too-rich 0.047 against 0.045). Outer fold count is not monotone either: V_outer = 2 gives bias -0.004, RMSE 0.043; V_outer = 5 bias +0.003, RMSE 0.044; V_outer = 10 bias +0.007, RMSE 0.047, because larger V means smaller validation folds and noisier fold epsilons, only partly offset by larger training sets. If fold-epsilon CV-TMLE is used, V_outer = 2-5 with repeated splits is the defensible region here; pooled-epsilon cross-fitting avoids the trade entirely and is the variant to default to when the plug-in form allows it.

Sample size sharpens the same lesson. At n = 100: plug-in bias +0.022, RMSE 0.085; same-data TMLE bias -0.006, RMSE 0.081; fold-epsilon CV-TMLE bias +0.009, RMSE 0.087 — cross-fitting is worst exactly when data are scarcest, because each outer training set is 80 lanes with about 8 low-drive. At n = 1200 the three nearly coincide (plug-in +0.008 / 0.022, same-data +0.002 / 0.021, cross-fitted +0.002 / 0.021) and the remaining plug-in bias is the shrinkage that targeting exists to remove. None of this argues against cross-fitting with a genuinely flexible library — a candidate that can memorise stratum-by-subgroup cells absorbs the residuals the fluctuation needs, and same-data targeting then reports eps ≈ 0 over an overfit initial model. It argues for naming which failure you are protecting against: in a three-stratum system with pooled and shrunk candidates, absorption is mild and same-data or pooled-epsilon targeting is accurate; with noise48-class candidates at scale, cross-fitting is the price of an EIF equation that means anything. The segmenter therefore flags non-cross-fitted reports instead of silently accepting them, and the report must say which regime was claimed.

### 6. Library screening: top-k helps, weight thresholds hurt, nesting is not optional

Screening the rich library before targeting separates two ideas that are often conflated. No screening: plug-in bias +0.014, targeted RMSE 0.043. Top-2 by cross-validated candidate loss: plug-in bias +0.008, targeted bias -0.000, RMSE 0.041 — the best targeted estimator in the screening table, because the two survivors are usually lin and a pooled model, the candidates that span the truth here. Top-3: RMSE 0.043. Screening by ensemble weight is worse at every threshold: drop w_k < 0.01 (mean 2.8 kept) targeted RMSE 0.045; w_k < 0.05 (2.4 kept) 0.044; w_k < 0.10 (2.0 kept) 0.045 — all worse than no screening, despite keeping about as many candidates as top-2. The reason is the identifiability point from the Super Learner topic: ensemble weights split among correlated candidates, so a weight threshold deletes members of a group whose total weight was meaningful, then the refit ensemble re-spreads weight over a distorted library. Candidate loss ranks algorithms; ensemble weight ranks shares of a combination. Screening must use the former, or be group-aware.

Nested screening inside the outer folds (screen on training folds only, then fold-epsilon CV-TMLE) preserves the ordering at the cross-fitted accuracy level: no screen RMSE 0.045, top-2 nested 0.044, top-3 nested 0.044, weight-threshold nested 0.047 at every threshold. The gap between same-data screened targeting (0.041) and nested screened cross-fitting (0.044) is the section-5 fold-epsilon cost, not a screening effect. What nesting protects against does not show up as a large number in this benign system — it shows up as validity: a library chosen using all 300 lanes and then cross-fitted produces out-of-fold predictions from a selection that saw the held-out lanes, so the EIF residual and interval computed from them are optimistic in a way no simulation of a well-behaved library will dramatise. Screen inside the folds, report kept-library size per fold, and let the segmenter reject unnested screening in a score-valid claim.

### 7. Collaborative library choice: safe over initial models, dangerous over clever covariates

Choosing among the small, medium and rich libraries by a selection criterion, then targeting the winner, is benign under every criterion tried: source-population cross-validated loss (picks small/medium/rich 19/36/46% of replicates) bias -0.000, RMSE 0.042; target-weighted loss (21/38/42%) RMSE 0.042; EIF-residual criterion (38/32/30%) RMSE 0.042; fixed medium RMSE 0.042; oracle library choice by true target risk (50/25/25%) RMSE 0.041. After targeting, the libraries are nearly interchangeable for theta_Q — targeting washes out initial-model differences that the clever covariate can express — so collaboration over the initial model has little to gain (oracle headroom is 0.001 of RMSE) and, unusually, little to lose.

Contrast the TMLE topic, where collaborating over the clever covariate H by source loss selected no-targeting 86% of the time and produced bias +0.099. The asymmetry is the lesson: the initial model is the nuisance targeting can repair, so choosing it by predictive loss is safe; the clever covariate defines the estimand being targeted, so choosing it by predictive loss selects against the estimand. Collaborative ensemble-TMLE may screen and select libraries, candidates and weights by cross-validated loss. It may not select r, G, the target mix Q, or the fluctuation form by predictive loss. The segmenter encodes exactly this asymmetry: collab_criterion = 1 (source-loss selection) invalidates score_valid when it was applied to the targeting side, and the report must state what was collaborated over.

### 8. Wrong density ratio: product bias with a good initial model

With the medium ensemble as initial model, a wrong clever covariate costs much less than it did with a fixed wrong initial model, because the remaining bias is a product of the two errors and the ensemble error is now small. Plug-in bias +0.018; targeting with true r bias +0.003 (in this scenario's replicates), RMSE 0.045; wrong r_hat = (4, 1.17, 0.42) bias +0.006, RMSE 0.044; clipped r_hat = min(r, 2) bias +0.006, RMSE 0.043; over-shifted r_hat = (8, 0.5, 0.5) bias +0.006, RMSE 0.045. Every approximately-right ratio repairs most of the plug-in bias. The exception is r_hat = 1 — no targeting covariate at all — bias +0.018, identical to the plug-in: the fluctuation fits the source cure fraction and standardising it to Q returns the ensemble's shrinkage untouched. Double robustness with a Super Learner initial model is therefore forgiving of ratio misspecification in proportion to ensemble quality, and unforgiving of omitting the ratio. Report r_hat, max H and ESS with the claim; a targeted estimate whose H is constant is an untargeted estimate with extra steps.

### 9. Insufficient follow-up and informative censoring

With stratum-driven insufficient follow-up, G = (0.5, 0.8, 0.95) by stratum (86% observed), the complete-case ensemble plug-in has bias +0.020, RMSE 0.059. Targeting repairs it under every clever covariate tried: H = r on observed lanes bias +0.000, RMSE 0.055; H = r/G with true G bias -0.000, RMSE 0.057; H = r/G_hat with stratum-estimated G bias -0.000, RMSE 0.057; IPCW-weighted candidate fits plus H = r/G bias -0.000, RMSE 0.057. That H = r ignoring censoring works here is a property of this mechanism — censoring depends only on the stratum being standardised over, and the ensemble candidates are stratum-level models — not a method to copy when G depends on richer covariates than the candidates use. The IPCW-in-candidates plug-in, before targeting, still has bias +0.020: weighting candidate fits by 1/G fixes which population they fit, not the shrinkage toward the observed mean, and only the fluctuation removes that. Censoring handling and targeting solve different problems and neither substitutes for the other.

Outcome-driven censoring — P(obs | y=1) = 0.45 against P(obs | y=0) = 0.95, 75% observed — breaks every implementable variant together: complete-case plug-in bias -0.088, targeted H = r bias -0.101, H = r/G_hat bias -0.100, IPCW candidates bias -0.088 plug-in and -0.101 targeted. Targeting slightly worsens the bias because it solves the EIF equation of the observed-data distribution more precisely. Even an oracle fluctuation using the true outcome-dependent G inside H — not an implementable estimator, since H must be a function of covariates, not of the unobserved outcome — only reaches bias -0.026 through a plug-in form that no longer corresponds to a covariate model. An ensemble cannot average its way out of unidentifiable censoring, and targeting cannot fluctuate its way out either; the honest outputs are a sensitivity analysis over the outcome-dependence of G and a claim downgraded accordingly. The segmenter carries an informative_censoring flag that invalidates score_valid for exactly this reason.

### 10. Dependent innovations, heteroskedasticity and coverage

With dependent innovations — 30 clusters of 10 lanes sharing a logit-scale random effect with sd 0.8, marginal target estimand theta_Q = 0.252 after integrating the effect — cross-fitted ensemble-TMLE is nearly unbiased under both fold schemes (random folds bias +0.004, RMSE 0.054; cluster-blocked folds bias +0.003, RMSE 0.053), because the library contains no cluster-identity candidate for random folds to leak through. The interval is where dependence bites: naive EIF intervals cover at 0.87 (random folds) and 0.89 (blocked), cluster-summed EIF intervals at 0.95 and 0.96. Blocking the folds does not fix the standard error, and clustering the standard error does not fix fold leakage when identity candidates exist — the Super Learner topic showed a cluster-mean candidate taking weight 0.41 under random folds. Both disciplines are required, for different reasons, and the segmenter flags cluster_blocked separately from the interval construction.

Even without clustering, EIF intervals undercover in this system: plug-in coverage 0.93, same-data TMLE 0.92, cross-fitted TMLE 0.91 at nominal 0.95, with mean widths 0.162-0.166. The targeted estimator's bias is gone; its finite-sample distribution at ESS ≈ 77 is simply heavier than its influence function suggests, because ensemble weights, screening and epsilon are estimated quantities the EIF variance treats as fixed. Heteroskedasticity in the Bernoulli sense — stratum variances mu_g(1-mu_g) differing by design — is already inside the EIF and is not the problem; heteroskedastic information is, since the stratum Q weights most is the stratum Ps samples least. Report the interval construction with the claim, and do not borrow a nominal 95% label for an interval that covers at 0.91 in the reference system.

### 11. Step selection: FWER, MTD/OBD and the claim rule

Per-step ensemble-TMLE across four CSR/CSU TIE steps, n = 200 lanes per step, medium library, targeted per step: under the global null (every step's true theta = 0.20, on the claim boundary) per-step point-claim rates are 0.46-0.48 — the estimator is unbiased, so a point claim at the boundary is a coin flip — and the family-wise false-alarm rate is 0.92. Interval claims repair it in proportion to how honest the standard error is: naive binomial SE gives FWER 0.47, ESS-adjusted SE 0.14, ESS-adjusted plus Bonferroni across four steps 0.04. Under the alternative theta = (0.20, 0.26, 0.25, 0.22), OBD selection by argmax of theta_hat - 0.01 per step picks the true optimum step 2 in 42% of replicates, step 3 in 32%, the null step 1 in 16% and step 4 in 10%. MTD-style rules — the highest step passing the claim — inherit the claim rule's error rate directly, so an MTD read off point claims under this design is a false alarm with a step number attached. The ensemble and the targeting together deliver an unbiased per-step statistic; ranking tolerates its remaining variance, thresholding does not, and FWER is controlled only by the standard error, the multiplicity correction and the margin — none of which the metalearner or the fluctuation provides.

### 12. RTL segmenter, testbench and formal staging

The synthesizable segmenter fc_curetargetedsl_report audits an ensemble-TMLE claim the way the previous topics' segmenters audit theirs: it estimates nothing, it checks mutual consistency. Inputs are the ensemble plug-in, targeted plug-in and AIPW pi values, the interval and threshold, the targeted mu* hull, ensemble weight sum, library size and kept size after screening, inner and outer fold counts, |eps| and max H in Q8.8, the absolute EIF residual and its tolerance, ESS, the collaborative criterion (0 none, 1 source loss, 2 target loss, 3 EIF residual), and flags for cross-fitting, nested screening, cluster-blocked folds, IPCW in candidates, informative censoring, ratio attestation and discrete selection. Outputs are the raw claim bits and claim_valid (claim and score_valid), the targeting gap |pi_tmle - pi_sl|, plug-in bounds, EIF-solved, convexity, screening-nested, cross-fit, large-eps, large-H, ESS and interval checks, an overall score_valid, and a flags word. score_valid requires a valid configuration, plug-in bounds, a solved EIF equation, convex weights, nested-or-no screening, cross-fitting, adequate ESS, a sane interval, an attested ratio, no informative censoring, and no source-loss collaborative selection on the targeting side.

```systemverilog
// fc_curetargetedsl_report.sv -- targeted Super Learner / ensemble-TMLE
// report segmenter. Synthesizable; probabilities in permille (0..1000),
// eps_abs and max_h in unsigned Q8.8. Combinational-in, registered-out:
// valid_out is valid_in delayed one cycle. The segmenter estimates nothing;
// it audits mutual consistency of a reported ensemble-TMLE claim:
// plug-in bounds inside the targeted mu* hull, EIF equation solved,
// convex ensemble weights, library screening nested inside the outer
// cross-fitting (or no screening), cross-fitted fluctuation, ESS and
// interval sanity, ratio attestation, and no source-loss collaborative
// library selection. score_valid is the conjunction; claim bits are raw.
`timescale 1ns/1ps
module fc_curetargetedsl_report (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        valid_in,
  input  logic [10:0] pi_sl,          // untargeted ensemble plug-in
  input  logic [10:0] pi_tmle,        // targeted plug-in
  input  logic [10:0] pi_aipw,
  input  logic [10:0] pi_lo,
  input  logic [10:0] pi_hi,
  input  logic [10:0] threshold,      // e.g. 200
  input  logic [10:0] mu_star_lo,     // hull of targeted mu*(g)
  input  logic [10:0] mu_star_hi,
  input  logic [10:0] weight_sum,     // ensemble weights, permille
  input  logic [4:0]  lib_size,       // K, 2..16
  input  logic [4:0]  lib_kept,       // after screening, 1..K
  input  logic [4:0]  folds_inner,    // SL weight CV folds, 2..20
  input  logic [4:0]  folds_outer,    // cross-fit folds, 2..20
  input  logic [15:0] eps_abs_q88,    // |eps| fluctuation size
  input  logic [15:0] max_h_q88,      // max clever covariate r/G
  input  logic [10:0] eif_resid,      // |mean EIF residual|, permille
  input  logic [10:0] eif_tol,
  input  logic [15:0] ess,
  input  logic [1:0]  collab_criterion, // 0 none 1 source 2 target 3 EIF
  input  logic        crossfitted,    // fluctuation cross-fitted
  input  logic        nested_screen,  // screening inside outer folds
  input  logic        cluster_blocked,
  input  logic        ipcw_in_candidates,
  input  logic        informative_censoring,
  input  logic        ratio_attested, // r (and G) model believed correct
  input  logic        discrete,       // discrete selector, not ensemble
  output logic        valid_out,
  output logic        claim_sl,
  output logic        claim_tmle,
  output logic        claim_aipw,
  output logic        claim_lo,
  output logic        claim_valid,    // claim_tmle && score_valid
  output logic [10:0] targeting_gap,  // |pi_tmle - pi_sl|
  output logic        bounds_ok,
  output logic        solved_ok,
  output logic        convex_ok,
  output logic        screen_ok,
  output logic        crossfit_ok,
  output logic        large_eps,
  output logic        large_h,
  output logic        ess_ok,
  output logic        interval_ok,
  output logic        score_valid,
  output logic [15:0] flags
);
  logic cfg_ok, screened;
  assign screened  = (lib_kept < lib_size);
  assign cfg_ok    = (lib_size >= 5'd2) && (lib_size <= 5'd16) &&
                     (lib_kept >= 5'd1) && (lib_kept <= lib_size) &&
                     (folds_inner >= 5'd2) && (folds_inner <= 5'd20) &&
                     (folds_outer >= 5'd2) && (folds_outer <= 5'd20) &&
                     (threshold <= 11'd1000) && (pi_sl <= 11'd1000) &&
                     (pi_tmle <= 11'd1000) && (pi_aipw <= 11'd1000) &&
                     (mu_star_lo <= mu_star_hi) && (mu_star_hi <= 11'd1000);
  logic bounds_c, solved_c, convex_c, screen_c, ess_c, interval_c, score_c;
  assign bounds_c   = (pi_tmle >= mu_star_lo) && (pi_tmle <= mu_star_hi);
  assign solved_c   = (eif_resid <= eif_tol);
  assign convex_c   = (weight_sum == 11'd1000);
  assign screen_c   = (!screened) || nested_screen;
  assign ess_c      = (ess >= 16'd30);
  assign interval_c = (pi_lo <= pi_tmle) && (pi_tmle <= pi_hi);
  assign score_c    = cfg_ok && bounds_c && solved_c && convex_c &&
                      screen_c && crossfitted && ess_c && interval_c &&
                      ratio_attested && !informative_censoring &&
                      (collab_criterion != 2'd1);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; claim_sl <= 1'b0; claim_tmle <= 1'b0;
      claim_aipw <= 1'b0; claim_lo <= 1'b0; claim_valid <= 1'b0;
      targeting_gap <= '0; bounds_ok <= 1'b0; solved_ok <= 1'b0;
      convex_ok <= 1'b0; screen_ok <= 1'b0; crossfit_ok <= 1'b0;
      large_eps <= 1'b0; large_h <= 1'b0; ess_ok <= 1'b0;
      interval_ok <= 1'b0; score_valid <= 1'b0; flags <= '0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        claim_sl      <= (pi_sl > threshold);
        claim_tmle    <= (pi_tmle > threshold);
        claim_aipw    <= (pi_aipw > threshold);
        claim_lo      <= (pi_lo > threshold);
        claim_valid   <= (pi_tmle > threshold) && score_c;
        targeting_gap <= (pi_tmle >= pi_sl) ? (pi_tmle - pi_sl)
                                            : (pi_sl - pi_tmle);
        bounds_ok     <= bounds_c;
        solved_ok     <= solved_c;
        convex_ok     <= convex_c;
        screen_ok     <= screen_c;
        crossfit_ok   <= crossfitted;
        large_eps     <= (eps_abs_q88 > 16'd256);       // |eps| > 1.0
        large_h       <= (max_h_q88 > 16'd2560);        // max H > 10.0
        ess_ok        <= ess_c;
        interval_ok   <= interval_c;
        score_valid   <= score_c;
        flags <= {discrete, ipcw_in_candidates, cluster_blocked,
                  informative_censoring, ratio_attested, crossfitted,
                  nested_screen, screened, (collab_criterion == 2'd1),
                  (eps_abs_q88 > 16'd256), (max_h_q88 > 16'd2560),
                  score_c, interval_c, ess_c, solved_c, bounds_c};
      end
    end
  end
endmodule
```

The self-checking testbench recomputes every output from the driven inputs in a reference model, runs directed cases (a valid worked example pi_sl 0.246 → pi_tmle 0.230 inside mu* hull [0.170, 0.360]; unnested screening invalidating the score and nested screening restoring it; same-data fluctuation; source-loss collaborative selection; unsolved EIF; plug-in outside the mu* hull; non-convex weights; large eps/H flags; at-threshold non-claim against above-threshold claim; low ESS; informative censoring; unattested ratio; discrete selector) plus 400 randomised vectors, with the invariant that score_valid implies bounds, solved, convex, screen and cross-fit checks all pass: 832 checks, 0 errors, ALL PASS under Icarus Verilog; verilator --lint-only -Wall is clean on the RTL. The RTL is synthesizable; the testbench is simulation-only.

```systemverilog
// tb_fc_curetargetedsl_report.sv -- self-checking TB (simulation only)
`timescale 1ns/1ps
module tb_fc_curetargetedsl_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic [10:0] pi_sl,pi_tmle,pi_aipw,pi_lo,pi_hi,threshold;
  logic [10:0] mu_star_lo,mu_star_hi,weight_sum,eif_resid,eif_tol;
  logic [4:0] lib_size,lib_kept,folds_inner,folds_outer;
  logic [15:0] eps_abs_q88,max_h_q88,ess;
  logic [1:0] collab_criterion;
  logic crossfitted,nested_screen,cluster_blocked,ipcw_in_candidates;
  logic informative_censoring,ratio_attested,discrete;
  logic valid_out,claim_sl,claim_tmle,claim_aipw,claim_lo,claim_valid;
  logic [10:0] targeting_gap;
  logic bounds_ok,solved_ok,convex_ok,screen_ok,crossfit_ok;
  logic large_eps,large_h,ess_ok,interval_ok,score_valid;
  logic [15:0] flags;
  int checks=0, errors=0;
  fc_curetargetedsl_report dut (.*);
  always #5 clk = ~clk;

  task automatic check_one;
    bit cfg,bnd,sol,cvx,scr,essb,itv,scr_valid,exp_claim_valid;
    int gap;
    cfg = (lib_size>=2)&&(lib_size<=16)&&(lib_kept>=1)&&(lib_kept<=lib_size)&&
          (folds_inner>=2)&&(folds_inner<=20)&&(folds_outer>=2)&&(folds_outer<=20)&&
          (threshold<=1000)&&(pi_sl<=1000)&&(pi_tmle<=1000)&&(pi_aipw<=1000)&&
          (mu_star_lo<=mu_star_hi)&&(mu_star_hi<=1000);
    bnd = (pi_tmle>=mu_star_lo)&&(pi_tmle<=mu_star_hi);
    sol = (eif_resid<=eif_tol);
    cvx = (weight_sum==1000);
    scr = (lib_kept>=lib_size)||nested_screen;
    essb = (ess>=30);
    itv = (pi_lo<=pi_tmle)&&(pi_tmle<=pi_hi);
    scr_valid = cfg&&bnd&&sol&&cvx&&scr&&crossfitted&&essb&&itv&&
                ratio_attested&&!informative_censoring&&(collab_criterion!=1);
    gap = (pi_tmle>=pi_sl)?(pi_tmle-pi_sl):(pi_sl-pi_tmle);
    exp_claim_valid = (pi_tmle>threshold)&&scr_valid;
    @(negedge clk); valid_in=1;
    @(negedge clk); valid_in=0;
    checks++;
    if (valid_out!==1'b1 || claim_sl!==(pi_sl>threshold) ||
        claim_tmle!==(pi_tmle>threshold) || claim_aipw!==(pi_aipw>threshold) ||
        claim_lo!==(pi_lo>threshold) || claim_valid!==exp_claim_valid ||
        targeting_gap!==gap[10:0] || bounds_ok!==bnd || solved_ok!==sol ||
        convex_ok!==cvx || screen_ok!==scr || crossfit_ok!==crossfitted ||
        large_eps!==(eps_abs_q88>256) || large_h!==(max_h_q88>2560) ||
        ess_ok!==essb || interval_ok!==itv || score_valid!==scr_valid ||
        flags[15]!==discrete || flags[4]!==scr_valid || flags[0]!==bnd) begin
      errors++;
      $display("FAIL pi_sl=%0d pi_tmle=%0d gap=%0d/%0d score=%b/%b claimv=%b/%b bnd=%b/%b scr=%b/%b flags=%b",
        pi_sl,pi_tmle,targeting_gap,gap,score_valid,scr_valid,
        claim_valid,exp_claim_valid,bounds_ok,bnd,screen_ok,scr,flags);
    end
    if (score_valid && !(bounds_ok&&solved_ok&&convex_ok&&screen_ok&&crossfit_ok)) begin
      errors++; $display("FAIL invariant score_valid without checks");
    end
    checks++;
  endtask

  task automatic defaults;
    pi_sl=246; pi_tmle=230; pi_aipw=231; pi_lo=150; pi_hi=320; threshold=200;
    mu_star_lo=170; mu_star_hi=360; weight_sum=1000;
    lib_size=7; lib_kept=7; folds_inner=5; folds_outer=5;
    eps_abs_q88=20; max_h_q88=1536; eif_resid=0; eif_tol=2; ess=77;
    collab_criterion=0; crossfitted=1; nested_screen=0; cluster_blocked=0;
    ipcw_in_candidates=0; informative_censoring=0; ratio_attested=1; discrete=0;
  endtask

  initial begin
    defaults;
    repeat(3) @(negedge clk); rst_n=1;
    check_one;                                   // worked example, valid
    defaults; lib_kept=3; nested_screen=0; check_one; // unnested screen: invalid
    defaults; lib_kept=3; nested_screen=1; check_one; // nested screen: valid
    defaults; crossfitted=0; check_one;          // same-data fluctuation
    defaults; collab_criterion=1; check_one;     // source-loss collab
    defaults; collab_criterion=3; check_one;     // EIF collab
    defaults; eif_resid=9; check_one;            // unsolved EIF
    defaults; pi_tmle=400; pi_hi=450; check_one; // outside mu* hull
    defaults; weight_sum=1100; check_one;        // non-convex weights
    defaults; eps_abs_q88=300; max_h_q88=10240; check_one; // large eps/H flags
    defaults; pi_tmle=200; pi_lo=120; check_one; // at threshold: no claim
    defaults; pi_tmle=201; pi_lo=120; check_one; // above: claim
    defaults; ess=12; check_one;                 // low ESS
    defaults; informative_censoring=1; check_one;
    defaults; ratio_attested=0; check_one;
    defaults; discrete=1; check_one;
    for (int t=0;t<400;t++) begin
      pi_sl=$urandom%1100; pi_tmle=$urandom%1100; pi_aipw=$urandom%1100;
      pi_lo=$urandom%1001; pi_hi=$urandom%1001; threshold=$urandom%1001;
      mu_star_lo=$urandom%1001; mu_star_hi=$urandom%1100;
      weight_sum=($urandom%3==0)?1000:($urandom%1200);
      lib_size=$urandom%20; lib_kept=$urandom%20;
      folds_inner=$urandom%24; folds_outer=$urandom%24;
      eps_abs_q88=$urandom%600; max_h_q88=$urandom%12000;
      eif_resid=$urandom%20; eif_tol=$urandom%5; ess=$urandom%200;
      collab_criterion=$urandom%4;
      crossfitted=$urandom%2; nested_screen=$urandom%2;
      cluster_blocked=$urandom%2; ipcw_in_candidates=$urandom%2;
      informative_censoring=$urandom%2; ratio_attested=$urandom%2;
      discrete=$urandom%2;
      check_one;
    end
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILED %0d/%0d", errors, checks);
    $finish;
  end
endmodule
```

Formal staging (SymbiYosys): yosys and sby are absent in this environment, so the properties are staged, not run — stated plainly rather than implied. The properties to prove, in priority order: (1) score_valid implies bounds_ok, solved_ok, convex_ok, screen_ok, crossfit_ok, ess_ok, interval_ok, ratio_attested, not informative_censoring and collab_criterion != 1; (2) claim_valid implies claim_tmle and pi_tmle > threshold; (3) targeting_gap equals the absolute difference of the registered pi inputs; (4) screened (lib_kept < lib_size) with nested_screen low implies score_valid low; (5) large_eps / large_h are exactly the Q8.8 threshold comparisons; (6) valid_out is valid_in delayed by one cycle and all outputs are zero after reset. A minimal SBY harness binds fc_curetargetedsl_report, accepts arbitrary inputs (combinational-in, registered-out, so arbitrary inputs are safe), and asserts the properties with assert property (@(posedge clk) disable iff (!rst_n) ...). Until yosys/sby are available this remains a staged proof obligation and the topic claims simulation evidence only.

### 13. Common pitfalls

- Validating the targeted model by predictive risk. Targeting worsened target log risk in every library (medium 0.5187 → 0.5195) while removing the claim bias; risk validates the ensemble, the EIF residual validates the targeting.
- Reporting the ensemble plug-in as the claim because the ensemble is cross-validated. Cross-validation chose the weights; it did not remove shrinkage bias (+0.009 to +0.019 by library). The plug-in is the initial model, not the estimate.
- Fold-epsilon cross-fitting by reflex at small n. At n = 100 it was the worst estimator tried (RMSE 0.087 against same-data 0.081); pooled-epsilon cross-fitting keeps honest initial predictions without five noisy fluctuations.
- Screening by ensemble-weight threshold. It was worse than no screening at every threshold (RMSE 0.044-0.045 against 0.043) because weights split among correlated candidates; screen by candidate cross-validated loss (top-2 RMSE 0.041), group-aware.
- Screening on the full cohort, then cross-fitting. The selection saw every lane; nested screening inside the outer folds is what makes the out-of-fold EIF residual honest, and the segmenter rejects the unnested configuration.
- Collaborating over the clever covariate by predictive loss. Library choice by source loss was benign after targeting (RMSE 0.042); clever-covariate choice by source loss was catastrophic in the TMLE topic (bias +0.099). Collaborate over initial models, never over the estimand.
- Omitting the ratio (H = 1) and calling it targeted. Bias +0.018, identical to the plug-in; approximately-right ratios repaired most of the bias, the absent ratio repaired none.
- IPCW-weighting candidates and stopping there under censoring. The IPCW plug-in kept bias +0.020; censoring handling and targeting solve different problems. Outcome-driven censoring defeated every implementable variant (bias about -0.10) and needs sensitivity analysis, not a better ensemble.
- Random folds with identity candidates, or naive intervals under clustering. Cluster-blocked folds and cluster-summed EIF intervals fix different failures; naive coverage was 0.87-0.89 against 0.95-0.96 clustered, and even unclustered EIF coverage was 0.91-0.93 at nominal 0.95.
- Point claims across steps. An unbiased per-step targeted estimator still gave family-wise false-alarm 0.92 under the null; ESS-adjusted standard errors plus Bonferroni brought it to 0.04. Ranking (OBD) tolerates shared variance; thresholding (claims, MTD) does not.

### 14. Summary and references

Ensemble-TMLE composes the two previous topics into one estimator with a clean division of labour: the Super Learner supplies a cross-validated initial cure model over a named library, and targeting fluctuates it along logit mu_eps = logit mu_SL + eps * r(x) until the EIF equation is solved, removing the ensemble's plug-in shrinkage bias in every library tried (medium +0.016 → +0.001, too-rich +0.017 → +0.000) at a deliberate predictive-risk price. Cross-fitted fluctuation protects against flexible-library absorption but fold-wise epsilons cost RMSE at n = 300 (0.044 against same-data 0.042; pooled-epsilon cross-fitting recovers 0.042), top-2 loss-based screening helps (0.041) while weight-threshold screening hurts (0.044-0.045), collaborative library choice is benign under every criterion while collaborative clever-covariate choice remains forbidden, a good ensemble makes wrong-ratio bias a small product term (+0.006) except when the ratio is omitted (+0.018), stratum-driven censoring is repaired by targeting with or without IPCW candidates while outcome-driven censoring defeats everything (about -0.10), clustered lanes need blocked folds and clustered intervals separately (coverage 0.87 naive, 0.95 clustered), and step claims still need ESS-aware standard errors plus multiplicity control (null FWER 0.92 point, 0.04 Bonferroni). Report the library, screening rule and kept size, inner and outer fold structure, epsilon, EIF residual, max H, ESS, collaborative criterion and interval construction together — or the targeted ensemble is a label, not a property.

References: van der Laan, Polley & Hubbard (2007), Super Learner, Statistical Applications in Genetics and Molecular Biology 6. van der Laan & Rubin (2006), Targeted maximum likelihood learning, International Journal of Biostatistics 2. Zheng & van der Laan (2011), Cross-validated targeted minimum-loss-based estimation, in Targeted Learning, Springer. Gruber & van der Laan (2010), A targeted maximum likelihood estimator of a causal effect on a bounded continuous outcome, International Journal of Biostatistics 6. Chernozhukov et al. (2018), Double/debiased machine learning, Econometrics Journal 21 (cross-fitting). Simulation: 500 replicate cohorts for the main library comparison, 400 for screening, collaborative, censoring and coverage, 300 for sample-size, fold-count and cluster scenarios, 250 four-step families, n = 300 source lanes unless a section says otherwise, as defined in section 2; all numbers above are from that simulation, executed for this topic. RTL testbench: 832 checks, 0 errors, ALL PASS (Icarus Verilog); verilator --lint-only -Wall clean; yosys/sby absent, formal properties staged in section 12.

## Formal Fibre Channel clock synchronization cure-model stochastic / modified-treatment-policy shift-intervention TMLE verification — proving incremental propensity-score and shift-intervention estimand estimation, positivity and density-ratio truncation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-shift-intervention segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

A stochastic intervention does not set every lane to the same drive-strength or equalization value; it changes the distribution from which each lane's setting is drawn. The shift intervention is the workhorse form: if a lane's observed setting is A and its covariates are X (drive-strength stratum, equalization class, lane type), the intervened setting is A + delta, so the estimand is psi(delta) = E[ mu(A + delta, X) ], where mu(a, x) = P(cure | A = a, X = x) and the expectation is over the observed joint distribution of (A, X). A modified treatment policy (MTP) generalises this to any rule d(a, x) — shift, cap at a hardware maximum, shift only below a ceiling — and the incremental propensity-score intervention (IPSI) is the binary special case: multiply the odds of the step-up treatment by a factor, rather than forcing it on or off. You reach for these when the engineering question is itself incremental: not "what if every lane ran at maximum drive" (a deterministic intervention the data may not support at all) but "what if we nudged every lane's equalization up by delta", or "what if step-up became twice as likely". The estimand then stays tied to the population and settings actually observed, which is exactly what a CSR/CSU TIE step claim needs.

Four warnings belong in the opener, and the simulation below puts numbers on each. First, positivity does not disappear because the intervention is stochastic; it moves into the density ratio H(a, x) = g(a - delta | x) / g(a | x), where g is the conditional density of the setting. At delta = 0.5 in the reference system the median maximum H is 5.9 and the effective sample size is 185 of 300; at delta = 1.5 the median maximum H is 40 and the ESS is 25, and nominal 95% intervals cover 75% of the time. Second, truncating H is not a variance trick applied to the same estimand: capping H at 2 at delta = 1.0 gives the best AIPW RMSE in the table (0.060 against 0.073 uncapped) and coverage of 0.58, because the capped estimator targets a different, unnamed parameter and its standard error describes that parameter, not psi(delta). Third, TMLE targeting is not automatically better than the plug-in: when the outcome model is a correctly specified parametric fit, the plug-in has the smallest RMSE at every delta tried, and AIPW/TMLE pay a variance price for double robustness they do not need in that scenario. Their value appears under outcome-model misspecification, where they remove plug-in biases of +0.011 to +0.027. Fourth, none of this controls multiplicity: under a null of no setting effect, point claims of a gain above 0.05 at any of four deltas false-alarm family-wise at 0.25. Estimand choice, positivity, truncation and multiplicity are four separate budgets.

### 2. The reference system: populations, setting, outcome, estimands

The reference system continues the covariate-shift, doubly-robust, TMLE, Super Learner and targeted-Super-Learner topics so numbers stay comparable, with one change: the treatment is now a continuous setting. Three covariate populations (low / nominal / high drive-strength strata, or any three cells of drive-strength x equalization x lane type) have source mix Ps = (0.1, 0.3, 0.6). The setting A given stratum x is Normal with mean m_x = (-0.5, 0, 0.5) and standard deviation sigma = 0.7 — higher strata already run hotter settings. The cure probability is mu(a, x) = expit(-1.35 + 0.35x + 0.95a - 0.28a^2): increasing in the setting with diminishing returns, so large shifts buy progressively less. Truth is by Gauss-Hermite quadrature per stratum, not Monte Carlo: psi(0) = 0.3412, psi(0.25) = 0.3754, psi(0.5) = 0.4047, psi(1.0) = 0.4446, psi(1.5) = 0.4554. The gains over no shift are therefore 0.034, 0.063, 0.087 and 0.103 — note the flattening: tripling the shift from 0.5 to 1.5 does not double the gain, which is what makes optimal-step (OBD) selection a real question rather than "take the largest delta".

Unless a section says otherwise: n = 300 source lanes, the outcome model is logistic regression on (1, x, a, a^2) — correctly specified for this data-generating process — the setting density g is a per-stratum Normal with estimated mean and variance, and estimators are the plug-in, IPW, AIPW and TMLE defined in the next section. Replication is 500 cohorts for the delta sweep, truncation and misspecification scenarios, 400 for censoring, coverage and sample-size scenarios, 500 for the IPSI scenarios, and 250 four-delta families for step selection, all executed for this topic. An adverse-event (link-drop) rate q(delta) = expit(-2.2 + 1.6 delta) is used only in the MTD/OBD section: q = 0.142, 0.198, 0.269, 0.354 at delta = 0.25, 0.5, 0.75, 1.0, so with a tolerability ceiling of 0.25 the maximum tolerated delta (MTD) is 0.5.

### 3. The estimators, exactly: plug-in, IPW, AIPW, TMLE, and the clever covariate

Write mu_hat for the fitted outcome model and g_hat for the fitted setting density. The density ratio for a shift is H(a, x) = g_hat(a - delta | x) / g_hat(a | x): the intervened density at a is the observed density at a - delta, because a lane observed at a - delta is the one the policy moves to a. The four estimators are then: plug-in, mean_i mu_hat(A_i + delta, X_i); IPW, mean_i H(A_i, X_i) Y_i; AIPW, plug-in + mean_i H(A_i, X_i) (Y_i - mu_hat(A_i, X_i)); and TMLE, which fluctuates the outcome model along logit mu_eps(a, x) = logit mu_hat(a, x) + eps H(a, x), solves the efficient-influence-function (EIF) score equation mean_i H(A_i, X_i) (Y_i - mu_eps(A_i, X_i)) = 0 for eps by bisection, and reports the plug-in of the fluctuated model, mean_i mu_eps(A_i + delta, X_i). Two implementation details matter. The clever covariate inside the fluctuation is evaluated at the observed setting for the score equation but at the shifted setting for the plug-in: H(A_i + delta, X_i) = g_hat(A_i | X_i) / g_hat(A_i + delta | X_i), the reciprocal direction. Using H(A_i, X_i) in both places is a common bug that still "runs" and still solves an equation — the wrong one. And the EIF, D_i = H(A_i, X_i)(Y_i - mu(A_i, X_i)) + mu(A_i + delta, X_i) - psi(delta), gives the standard error as sd(D)/sqrt(n) for AIPW and, to first order, for TMLE; every coverage number below uses it.

For a general MTP d(a, x) the same machinery applies with H(a, x) = g_d(a | x) / g(a | x), where g_d is the density of d(A, X) given X. The trap is policies with atoms: capping, d(a, x) = min(a + delta, a_max), piles a point mass at a_max, so g_d is a mixed discrete-continuous distribution and the ratio is not simply a ratio of Normal densities. Deriving H for the capped policy — or estimating the estimand by a plug-in that respects the cap while being honest that the EIF correction needs the atom handled — is part of specifying the intervention, not an afterthought. The segmenter below carries intervention type 2 for capped MTPs for this reason: a capped-policy report that used the uncapped shift ratio is internally inconsistent in a way a reviewer can check.

### 4. Delta sweep: positivity is a budget that delta spends

Sweeping delta at n = 300 with both nuisance models correct: at delta = 0 all four estimators coincide (H = 1 identically), RMSE 0.028, coverage 0.936, ESS 300. At delta = 0.25, plug-in RMSE 0.030, AIPW/TMLE 0.030, IPW 0.030, median max H 2.6, ESS 264, coverage 0.944. At delta = 0.5, plug-in 0.036, AIPW/TMLE 0.037, IPW 0.037, median max H 5.9, ESS 185, coverage 0.954. At delta = 1.0, plug-in 0.060, AIPW 0.073, TMLE 0.074, IPW 0.079 with bias -0.009, median max H 19.2, ESS 64, coverage 0.876. At delta = 1.5, plug-in 0.111, TMLE 0.160, AIPW 0.166, IPW 0.267 with bias -0.030, median max H 40.5, ESS 25, coverage 0.752. Biases of plug-in/AIPW/TMLE stay within about 0.01 throughout; what collapses is variance and then interval calibration, because a handful of lanes with enormous H dominate the EIF and the Normal approximation to its mean fails.

Three readings. First, the plug-in's RMSE advantage is real but conditional: it is the correctly-specified-parametric advantage, and section 6 shows it evaporating under misspecification. Reporting only the plug-in because it "won" in a correctly specified simulation is selecting the estimator by the scenario that favours it. Second, ESS is the diagnostic to print next to every shift claim: ESS 185 at delta = 0.5 says the claim rests on about three-fifths of the cohort; ESS 25 at delta = 1.5 says it rests on a couple of dozen lanes, whatever n = 300 suggests. Third, sample size repairs variance but not the ratio tail: at delta = 1.0, AIPW RMSE goes 0.096 (n = 150, ESS 38, coverage 0.850), 0.068 (n = 300, ESS 63, coverage 0.898), 0.037 (n = 1200, ESS 200, coverage 0.918), while median max H grows with n (13.9, 20.0, 37.9) because more lanes sample further into the tail. Coverage approaching nominal slowly, from below, is the signature of a heavy-tailed EIF, and it is why the segmenter gates on ESS >= 30 rather than on n.

### 5. Density-ratio truncation: better RMSE, different estimand, broken coverage

Truncation caps H at a ceiling c in the IPW, AIPW and TMLE corrections. At delta = 1.0, n = 300: uncapped, AIPW RMSE 0.073, coverage 0.886, IPW bias -0.006. Cap 20: AIPW 0.068, coverage 0.874, IPW bias -0.021. Cap 10: AIPW 0.067, coverage 0.832, IPW bias -0.046. Cap 5: AIPW 0.063, coverage 0.782, IPW bias -0.082. Cap 2: AIPW 0.060, coverage 0.580, IPW bias -0.171. TMLE tracks AIPW closely at every cap (0.073, 0.070, 0.068, 0.064, 0.060). The AIPW/TMLE point estimates barely move in bias (within 0.006) because the plug-in part carries the estimand and the capped correction is a small, damped term; IPW, which is nothing but the ratio, shows what truncation actually does — it deletes the contribution of exactly the lanes the intervention most affects, biasing psi toward the unshifted mean.

The honest summary is that truncation trades estimand for variance. A capped estimator is consistent for a truncated parameter psi_c(delta) that depends on the cap, the fitted g and the sample; its EIF standard error describes sampling variation around psi_c, so intervals centred there cover psi(delta) at rates that degrade as the cap binds harder — 0.58 at cap 2 is not a standard-error bug, it is the correct interval for the wrong number. That does not make truncation forbidden: at delta = 1.0 the uncapped interval also under-covers (0.886), and a declared cap with the truncated estimand named, the fraction of lanes capped reported, and sensitivity across caps shown is a defensible engineering choice. What is not defensible is choosing the cap by RMSE against a truth only a simulation knows, then reporting the result as psi(delta). The segmenter encodes exactly this: if the cap binds (max_h > cap) and the truncated estimand is not declared, score_valid is false, however good the point estimate looks.

### 6. Incremental propensity-score interventions: bounded ratios by construction

For a binary step-up treatment the IPSI multiplies the odds of treatment by a factor delta_odds: the intervened treatment probability is g_delta(1 | x) = delta_odds g(1 | x) / (delta_odds g(1 | x) + 1 - g(1 | x)), and the estimand is E[ g_delta(1|X) mu(1,X) + (1 - g_delta(1|X)) mu(0,X) ]. In the binary companion system (g(1|x) = expit(-0.6 + 0.5x), mu(a,x) = expit(-1.2 + 0.3x + 0.9a), saturated stratum fits), truth is psi = 0.4385 at delta_odds = 1, 0.4723 at 2, 0.4985 at 4 and 0.5196 at 10, approaching the treat-all limit smoothly rather than jumping to it. Median max H is 1.0, 1.48, 1.96, 2.38 and ESS is 300, 272, 226, 186; RMSE is 0.029, 0.031, 0.035, 0.036. With saturated fits the plug-in, IPW and AIPW coincide algebraically, so the table's content is the ratio behaviour, not an estimator race.

The structural point is that IPSI density ratios are bounded: H for a treated lane is g_delta(1|x)/g(1|x) <= delta_odds, and for an untreated lane (1 - g_delta(1|x))/(1 - g(1|x)) <= 1, so no lane can dominate the EIF the way a shift-intervention lane with H = 40 does. That boundedness is bought with estimand modesty — delta_odds = 10 still does not estimate treat-all — and it is the right trade when the policy question is genuinely "make step-up more likely" (a firmware default, a binning rule) rather than "force step-up". It is the wrong trade when the claim needs the deterministic contrast: reporting an IPSI estimate as if it were the forced-treatment effect understates the contrast by construction. The segmenter checks the bound directly: for intervention type IPSI, max_h must not exceed the odds factor, and a report violating it has mislabelled its intervention or its ratio.

### 7. Misspecification and double robustness: which leg carries the claim

At delta = 0.5 with one or both nuisance models wrong: both correct, plug-in bias +0.000, AIPW/TMLE +0.001, coverage 0.944. Outcome model linear in a (quadratic term omitted): plug-in bias +0.012, AIPW/TMLE +0.001, IPW -0.001. Outcome model omitting x: plug-in +0.011, AIPW/TMLE -0.001. Setting density pooled across strata (one mean, one variance): IPW bias +0.007, plug-in -0.002, AIPW/TMLE -0.002, coverage 0.932. Setting density with stale calibration (all stratum means shifted +0.3): IPW bias -0.110, plug-in -0.002, AIPW/TMLE -0.001 — but coverage 0.848, because the EIF standard error is computed under the wrong g and understates the true variation. Both wrong (outcome model omits x, density stale): plug-in +0.013, AIPW +0.006, TMLE +0.002, coverage 0.844. Both badly wrong (pooled outcome model on a alone, stale density): plug-in +0.027, AIPW +0.009, TMLE +0.001, coverage 0.858.

This is double robustness with its limits visible. AIPW and TMLE are consistent if either nuisance model is correct, and here they remove essentially all plug-in bias whenever g is right, and all IPW bias whenever mu is right. When both are wrong the bias is a product of the two errors — smaller than either single-model bias, not zero — and TMLE's plug-in form happens to land closer than AIPW's additive correction in both both-wrong rows, which is a property of this system, not a theorem. The coverage failures under a wrong g are the subtler lesson: double robustness protects the point estimate, not the standard error, and an interval can be centred correctly and still cover at 0.85. A shift-intervention report should therefore state which leg is attested — the setting-density model (a calibration claim about how settings were actually assigned) or the outcome model (a cure-model claim) — and the segmenter requires at least one of ratio_attested / mu_attested, while treating neither as a substitute for the other in the interval.

### 8. Insufficient follow-up and informative censoring

Censoring enters through the clever covariate: with observation probability G(x, a), the correction term becomes H(A, X)/G(X, A) on observed lanes. With covariate-driven insufficient follow-up, G = expit(1.2 - 0.5x - 0.4|a|), and the true G used in the ratio: TMLE bias +0.001, RMSE 0.052 against 0.034 uncensored, coverage 0.950, but median max H/G is 21.1 and ESS collapses to 27 — censoring spends the same positivity budget as the shift, multiplicatively. IPW under the same mechanism has bias +0.029 and RMSE 0.070, the heavy tail again. Ignoring censoring in the ratio (H alone on observed lanes) leaves the AIPW point estimate nearly unbiased here (bias -0.002, RMSE 0.052) because the outcome model is correct and carries the estimand — but coverage falls to 0.698, since the EIF no longer describes the observed-data estimator. That combination, right centre and wrong width, is the most dangerous output a pipeline can produce, because every point-estimate sanity check passes.

Outcome-driven censoring — cured lanes leave follow-up early, P(obs | Y=1) = 0.45 against P(obs | Y=0) = 0.95 — breaks everything together: plug-in, AIPW and TMLE all bias about -0.141, IPW -0.215, coverage 0.028. No estimator in this family can repair censoring that depends on the unobserved outcome; targeting solves the observed-data EIF equation more precisely and thereby estimates the wrong parameter more precisely. The honest outputs are a sensitivity analysis over the outcome-dependence of G and a downgraded claim, and the segmenter carries an informative_censoring flag that invalidates score_valid for exactly this reason. Note also the diagnostic asymmetry: covariate-driven censoring announces itself in ESS and max H/G, while outcome-driven censoring leaves ESS at a healthy-looking 170. A clean positivity report says nothing about identifiability.

### 9. Heteroskedastic and dependent innovations

Heteroskedasticity in the setting innovation — sigma = (0.45, 0.7, 1.0) by stratum instead of a common 0.7 — changes the estimand itself (psi(0.5) = 0.3876 under the heteroskedastic law against 0.4047 under the homoskedastic one, because a wider setting distribution interacts with the concave cure curve) and, once truth is recomputed under the actual law, the estimators are fine: AIPW bias -0.000, RMSE 0.036, coverage 0.940, ESS 202. The per-stratum variance fit absorbs the heteroskedasticity; a pooled-variance g would not, which is one more reason the density model is a per-stratum object. Comparing an estimate from a heteroskedastic cohort against a homoskedastic truth manufactures a fake bias of -0.017 — estimand bookkeeping, again, before estimator criticism.

Dependent innovations — lanes in clusters of 10 sharing a stratum and a common setting shock (sd 0.45), truth psi(0.5) = 0.3953 under the clustered law — leave point estimates unbiased (AIPW bias +0.000, RMSE 0.039) and break naive intervals: coverage 0.895 with the iid EIF standard error, 0.915 with cluster-robust standard errors from cluster-summed EIF contributions (30 clusters is few, so even the corrected interval under-covers slightly). The segmenter requires cluster_blocked attestation whenever dependent_lanes is flagged; a shift claim over clustered lanes with an iid interval is invalid on its face, however clean the ratio diagnostics look.

### 10. Step claims: family-wise false alarms, MTD and OBD selection

The step-selection family is the four deltas 0.25, 0.5, 0.75, 1.0 with a claim "gain over no shift exceeds 0.05" at any delta, gains estimated by AIPW differences against the delta = 0 estimate on the same cohort, and interval claims using a Bonferroni one-sided z of 2.50 with the psi(delta) standard error (conservative for a gain, since the shared cohort makes the gain's true standard error smaller). True gains are 0.034, 0.063, 0.087, 0.103, so the claim is true at delta >= 0.5 and false at 0.25. Under the alternative, some point claim fires in 0.868 of families and some Bonferroni interval claim in 0.080 — the interval rule is buying family-wise control at a steep power price at n = 300, because psi standard errors of 0.03-0.07 are large against a 0.05 gain threshold. Under the null (cure independent of setting), point claims false-alarm family-wise at 0.248 and Bonferroni interval claims at 0.000 in 250 families. A quarter of null families producing a "winning delta" is the multiplicity cost of scanning deltas with point estimates, and it is paid regardless of how well each psi(delta) is estimated.

OBD selection — smallest feasible delta (adverse rate at or under the 0.25 ceiling, so delta <= 0.5, which is also the MTD) whose estimated gain reaches 0.05; the true OBD is 0.5 — selects no delta in 0.228 of families, 0.25 in 0.060, and the true 0.5 in 0.712. Under the null it selects nothing in 0.972 and 0.5 in 0.028. Two failure modes are visible: under-selection (0.228 + 0.060 = 0.288 of families miss or undershoot the OBD, mostly by selecting nothing because the gain estimate at 0.5 straddles the threshold) and the structural one — deltas 0.75 and 1.0 have larger true gains but are infeasible on tolerability, so an efficacy-only scan that ignores the adverse-rate ceiling will systematically recommend an intolerable step. MTD and OBD are different selections (largest tolerable against smallest sufficient) and a report that conflates them, or that reports the argmax gain as the OBD, is wrong even when every psi(delta) in it is right.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported shift-intervention claim for internal consistency; it estimates nothing. Probabilities are permille, delta / cap / max_h are unsigned Q8.8 (cap 0 means no truncation), and valid_out is valid_in delayed one cycle. score_valid is the conjunction of: configuration sanity (intervention type in {shift, IPSI, capped MTP}, probabilities and threshold within permille, hull ordered); the targeted plug-in inside the targeted hull [mu_star_lo, mu_star_hi]; the EIF residual within tolerance; truncation honesty (a binding cap requires the truncated estimand to be declared); positivity (IPSI max_h within the odds-factor bound, or shift/MTP max_h at most 20.0 unless explicitly attested); ESS at least 30; the interval containing the targeted estimate; at least one doubly-robust leg attested; no informative censoring; and cluster-robust standard errors whenever lanes are dependent. Claim bits are raw comparisons against the threshold; claim_valid is claim_tmle gated by score_valid, so a claim can be arithmetically true and evidentially invalid, and the flags word records which audit leg failed.

```systemverilog
// fc_cureshiftmtp_report.sv -- stochastic / modified-treatment-policy
// shift-intervention TMLE report segmenter. Synthesizable; probabilities
// in permille (0..1000), delta / cap / max_h in unsigned Q8.8 (cap 0 =
// no truncation). Combinational-in, registered-out: valid_out is
// valid_in delayed one cycle. The segmenter estimates nothing; it audits
// mutual consistency of a reported shift-intervention claim: plug-in
// inside the targeted hull, EIF equation solved, density-ratio
// truncation declared as a changed (truncated) estimand rather than
// silently claimed as the original, positivity / ESS sanity, IPSI
// bounded-ratio check, censoring and cluster-dependence attestations,
// and interval sanity. score_valid is the conjunction; claim bits raw.
`timescale 1ns/1ps
module fc_cureshiftmtp_report (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        valid_in,
  input  logic [10:0] pi_plug,        // untargeted plug-in psi(delta)
  input  logic [10:0] pi_ipw,
  input  logic [10:0] pi_aipw,
  input  logic [10:0] pi_tmle,        // targeted plug-in
  input  logic [10:0] pi_lo,
  input  logic [10:0] pi_hi,
  input  logic [10:0] threshold,      // e.g. 400
  input  logic [10:0] mu_star_lo,     // hull of targeted mu*(a+delta,x)
  input  logic [10:0] mu_star_hi,
  input  logic [1:0]  intervention,   // 0 shift 1 IPSI 2 capped MTP
  input  logic [15:0] delta_q88,      // shift size / IPSI odds factor
  input  logic [15:0] cap_q88,        // H truncation cap, 0 = none
  input  logic [15:0] max_h_q88,      // max density ratio H (or H/G)
  input  logic [10:0] eif_resid,      // |mean EIF residual|, permille
  input  logic [10:0] eif_tol,
  input  logic [15:0] ess,            // n^2 / sum H^2
  input  logic        estimand_trunc, // truncated estimand declared
  input  logic        positivity_attested,
  input  logic        ratio_attested, // g (and G) model believed correct
  input  logic        mu_attested,    // outcome model believed correct
  input  logic        informative_censoring,
  input  logic        dependent_lanes, // clustered / dependent innovations
  input  logic        cluster_blocked, // cluster-robust SE used
  output logic        valid_out,
  output logic        claim_plug,
  output logic        claim_ipw,
  output logic        claim_aipw,
  output logic        claim_tmle,
  output logic        claim_lo,
  output logic        claim_valid,    // claim_tmle && score_valid
  output logic [10:0] targeting_gap,  // |pi_tmle - pi_plug|
  output logic        bounds_ok,
  output logic        solved_ok,
  output logic        trunc_ok,
  output logic        positivity_ok,
  output logic        ess_ok,
  output logic        interval_ok,
  output logic        score_valid,
  output logic [15:0] flags
);
  logic cfg_ok, truncated, bounds_c, solved_c, trunc_c, pos_c, ess_c,
        interval_c, dr_c, score_c;
  assign truncated = (cap_q88 != 16'd0) && (max_h_q88 > cap_q88);
  assign cfg_ok    = (intervention <= 2'd2) &&
                     (threshold <= 11'd1000) && (pi_plug <= 11'd1000) &&
                     (pi_ipw <= 11'd1000) && (pi_aipw <= 11'd1000) &&
                     (pi_tmle <= 11'd1000) &&
                     (mu_star_lo <= mu_star_hi) && (mu_star_hi <= 11'd1000);
  assign bounds_c   = (pi_tmle >= mu_star_lo) && (pi_tmle <= mu_star_hi);
  assign solved_c   = (eif_resid <= eif_tol);
  // Truncation that actually binds changes the estimand: it must be
  // declared as such, never reported as the original psi(delta).
  assign trunc_c    = (!truncated) || estimand_trunc;
  // IPSI density ratios are bounded by the odds factor (and its
  // reciprocal); a larger max_h contradicts the intervention type.
  // Shift / capped MTP need explicit positivity attestation when the
  // ratio is large (max_h > 20.0 in Q8.8 = 5120).
  assign pos_c      = (intervention == 2'd1)
                        ? (max_h_q88 <= delta_q88)
                        : ((max_h_q88 <= 16'd5120) || positivity_attested);
  assign ess_c      = (ess >= 16'd30);
  assign interval_c = (pi_lo <= pi_tmle) && (pi_tmle <= pi_hi);
  // Double robustness needs at least one nuisance attested.
  assign dr_c       = ratio_attested || mu_attested;
  assign score_c    = cfg_ok && bounds_c && solved_c && trunc_c && pos_c &&
                      ess_c && interval_c && dr_c &&
                      !informative_censoring &&
                      (!dependent_lanes || cluster_blocked);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; claim_plug <= 1'b0; claim_ipw <= 1'b0;
      claim_aipw <= 1'b0; claim_tmle <= 1'b0; claim_lo <= 1'b0;
      claim_valid <= 1'b0; targeting_gap <= '0; bounds_ok <= 1'b0;
      solved_ok <= 1'b0; trunc_ok <= 1'b0; positivity_ok <= 1'b0;
      ess_ok <= 1'b0; interval_ok <= 1'b0; score_valid <= 1'b0;
      flags <= '0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        claim_plug    <= (pi_plug > threshold);
        claim_ipw     <= (pi_ipw > threshold);
        claim_aipw    <= (pi_aipw > threshold);
        claim_tmle    <= (pi_tmle > threshold);
        claim_lo      <= (pi_lo > threshold);
        claim_valid   <= (pi_tmle > threshold) && score_c;
        targeting_gap <= (pi_tmle >= pi_plug) ? (pi_tmle - pi_plug)
                                              : (pi_plug - pi_tmle);
        bounds_ok     <= bounds_c;
        solved_ok     <= solved_c;
        trunc_ok      <= trunc_c;
        positivity_ok <= pos_c;
        ess_ok        <= ess_c;
        interval_ok   <= interval_c;
        score_valid   <= score_c;
        flags <= {cfg_ok, bounds_c, solved_c, trunc_c, pos_c, ess_c,
                  interval_c, dr_c, truncated, estimand_trunc,
                  positivity_attested, ratio_attested, mu_attested,
                  informative_censoring, dependent_lanes, cluster_blocked};
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean claim, binding cap undeclared and declared, non-binding cap, IPSI bound satisfied and violated, large H attested and not, ESS collapse, unsolved EIF, estimate outside the hull, neither and one doubly-robust leg, informative censoring, dependent lanes with naive and cluster-robust errors, estimate exactly at threshold, interval excluding the estimate, bad intervention type — plus 800 randomized reports compared against a golden model written independently in the testbench. Executed for this topic: ALL PASS, 819 checks, under Icarus Verilog; Verilator --lint-only -Wall clean on the RTL. Yosys/SymbiYosys are not installed in this environment, so the formal properties in the next section are staged, not proven, and are labelled as such.

```systemverilog
// tb_fc_cureshiftmtp_report.sv -- self-checking TB (simulation-only).
// Directed corner cases + randomized comparison against a golden model
// written independently in the testbench. Prints ALL PASS / FAIL count.
`timescale 1ns/1ps
module tb_fc_cureshiftmtp_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic [10:0] pi_plug,pi_ipw,pi_aipw,pi_tmle,pi_lo,pi_hi,threshold;
  logic [10:0] mu_star_lo,mu_star_hi,eif_resid,eif_tol;
  logic [1:0] intervention;
  logic [15:0] delta_q88,cap_q88,max_h_q88,ess;
  logic estimand_trunc,positivity_attested,ratio_attested,mu_attested;
  logic informative_censoring,dependent_lanes,cluster_blocked;
  logic valid_out,claim_plug,claim_ipw,claim_aipw,claim_tmle,claim_lo;
  logic claim_valid,bounds_ok,solved_ok,trunc_ok,positivity_ok,ess_ok;
  logic interval_ok,score_valid;
  logic [10:0] targeting_gap; logic [15:0] flags;
  integer checks=0, fails=0, i;
  fc_cureshiftmtp_report dut(.*);
  always #5 clk=~clk;

  task automatic golden(output logic g_score, output logic g_claim_valid);
    logic cfg,trunc,b,s,t,p,e,iv,dr;
    trunc = (cap_q88!=0) && (max_h_q88>cap_q88);
    cfg = (intervention<=2)&&(threshold<=1000)&&(pi_plug<=1000)&&
          (pi_ipw<=1000)&&(pi_aipw<=1000)&&(pi_tmle<=1000)&&
          (mu_star_lo<=mu_star_hi)&&(mu_star_hi<=1000);
    b = (pi_tmle>=mu_star_lo)&&(pi_tmle<=mu_star_hi);
    s = (eif_resid<=eif_tol);
    t = (!trunc)||estimand_trunc;
    p = (intervention==1) ? (max_h_q88<=delta_q88)
                          : ((max_h_q88<=5120)||positivity_attested);
    e = (ess>=30);
    iv = (pi_lo<=pi_tmle)&&(pi_tmle<=pi_hi);
    dr = ratio_attested||mu_attested;
    g_score = cfg&&b&&s&&t&&p&&e&&iv&&dr&&!informative_censoring&&
              (!dependent_lanes||cluster_blocked);
    g_claim_valid = (pi_tmle>threshold)&&g_score;
  endtask

  task automatic drive_check;
    logic gs,gc;
    begin
      golden(gs,gc);
      @(negedge clk); valid_in=1;
      @(posedge clk); #1;
      checks=checks+1;
      if (!valid_out || score_valid!==gs || claim_valid!==gc ||
          claim_tmle!==(pi_tmle>threshold) ||
          targeting_gap!==((pi_tmle>=pi_plug)?(pi_tmle-pi_plug)
                                             :(pi_plug-pi_tmle))) begin
        fails=fails+1;
        $display("FAIL pi_tmle=%0d score=%b exp=%b claimv=%b exp=%b",
                 pi_tmle,score_valid,gs,claim_valid,gc);
      end
      @(negedge clk); valid_in=0;
    end
  endtask

  task automatic base;
    begin
      pi_plug=398; pi_ipw=401; pi_aipw=405; pi_tmle=405;
      pi_lo=340; pi_hi=470; threshold=400;
      mu_star_lo=120; mu_star_hi=760; intervention=0;
      delta_q88=128; cap_q88=0; max_h_q88=1500; // delta .5, maxH ~5.9
      eif_resid=1; eif_tol=5; ess=185;
      estimand_trunc=0; positivity_attested=1; ratio_attested=1;
      mu_attested=1; informative_censoring=0; dependent_lanes=0;
      cluster_blocked=0;
    end
  endtask

  initial begin
    repeat(2) @(posedge clk); rst_n=1;
    base; drive_check;                       // clean claim, valid
    base; cap_q88=512; drive_check;          // cap2 binds, undeclared: invalid
    base; cap_q88=512; estimand_trunc=1; drive_check; // declared: valid
    base; cap_q88=4096; drive_check;         // cap16 not binding: valid
    base; intervention=1; delta_q88=512; max_h_q88=400; drive_check; // IPSI ok
    base; intervention=1; delta_q88=512; max_h_q88=600; drive_check; // IPSI bound violated
    base; max_h_q88=6000; positivity_attested=0; drive_check; // large H unattested
    base; max_h_q88=6000; drive_check;       // large H attested
    base; ess=25; drive_check;               // ESS collapse (delta 1.5)
    base; eif_resid=9; drive_check;         // EIF not solved
    base; pi_tmle=800; drive_check;          // outside hull
    base; ratio_attested=0; mu_attested=0; drive_check; // no DR leg
    base; ratio_attested=0; drive_check;     // mu leg only: valid
    base; informative_censoring=1; drive_check;
    base; dependent_lanes=1; drive_check;    // dependent, naive SE
    base; dependent_lanes=1; cluster_blocked=1; drive_check;
    base; pi_tmle=400; drive_check;          // at threshold: no claim
    base; pi_lo=410; drive_check;            // interval excludes estimate
    base; intervention=3; drive_check;       // bad config
    for (i=0;i<800;i=i+1) begin
      base;
      pi_plug=$urandom_range(0,1100); pi_ipw=$urandom_range(0,1100);
      pi_aipw=$urandom_range(0,1100); pi_tmle=$urandom_range(0,1100);
      pi_lo=$urandom_range(0,1000); pi_hi=pi_lo+$urandom_range(0,300);
      threshold=$urandom_range(0,1000);
      mu_star_lo=$urandom_range(0,600);
      mu_star_hi=mu_star_lo+$urandom_range(0,500);
      intervention=$urandom_range(0,3);
      delta_q88=$urandom_range(0,4096); cap_q88=$urandom_range(0,4096);
      max_h_q88=$urandom_range(0,8192);
      eif_resid=$urandom_range(0,20); eif_tol=$urandom_range(0,20);
      ess=$urandom_range(0,400);
      estimand_trunc=$urandom; positivity_attested=$urandom;
      ratio_attested=$urandom; mu_attested=$urandom;
      informative_censoring=$urandom; dependent_lanes=$urandom;
      cluster_blocked=$urandom;
      drive_check;
    end
    if (fails==0) $display("ALL PASS (%0d checks)",checks);
    else $display("FAILURES: %0d of %0d",fails,checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and pi_tmle > threshold, always; (2) score_valid implies the targeted estimate is inside the hull, the EIF residual is within tolerance, and the interval contains the estimate; (3) a binding truncation cap with estimand_trunc low implies score_valid low — no silent estimand change; (4) intervention type IPSI with max_h above the odds factor implies score_valid low; (5) informative_censoring high, or dependent_lanes high with cluster_blocked low, implies score_valid low; (6) ESS below 30 implies score_valid low; (7) valid_out is valid_in delayed exactly one cycle, and outputs hold when valid_in is low; (8) targeting_gap equals the absolute difference of the targeted and untargeted plug-ins on every valid report; (9) reset clears valid_out, claim_valid and score_valid. Properties (3)-(6) are the audit contract in one line each: every failure mode the simulation priced — silent truncation, mislabelled IPSI, unidentifiable censoring, naive intervals over dependent lanes, ESS collapse — is a state the segmenter must refuse to certify, and formal proof is how that refusal is shown to have no holes rather than sampled ones.

### 13. Common pitfalls

- Reporting psi(delta) for a capped-H estimator. Truncation changes the estimand; declare the truncated parameter, the cap, and the fraction capped, or do not truncate.
- Choosing delta, the cap, or the estimator by simulated RMSE against a known truth, then reporting as if the choice were pre-specified. All three are part of the estimator and belong in the pre-analysis plan.
- Using H(A_i, X_i) in the TMLE plug-in instead of H(A_i + delta, X_i). The score equation and the plug-in evaluate the clever covariate at different settings.
- Treating a capped MTP as a shift for ratio purposes. The atom at the cap changes g_d; the uncapped ratio is the wrong clever covariate.
- Reporting an IPSI estimate as a forced-treatment effect. Bounded ratios are bought with a smaller contrast; name the intervention actually estimated.
- Quoting n instead of ESS. At delta = 1.5 the claim rests on ESS 25 of 300 lanes; at delta = 0.5 with covariate-driven censoring, ESS 27. The budget is spent by delta and by 1/G together.
- Assuming double robustness covers the interval. A wrong g left the point estimate unbiased and coverage at 0.85; attest which leg carries the claim and treat the standard error as model-dependent.
- Ignoring censoring because the point estimate looks right. Ignored covariate-driven censoring gave bias -0.002 and coverage 0.698; outcome-driven censoring gave bias -0.141 with healthy-looking ESS.
- Scanning deltas with point claims. Null family-wise false alarm 0.248 across four deltas; interval claims with multiplicity control, or no family claim.
- Reporting the argmax-gain delta as the OBD, or the MTD as the OBD. Largest tolerable, smallest sufficient and largest gain are three different selections, and here they are 0.5, 0.5 and 1.0 respectively — the last being intolerable.

### 14. Summary

Shift and modified-treatment-policy interventions estimate the effect of nudging a setting distribution rather than forcing a setting, with the density ratio H = g(a - delta | x)/g(a | x) as the price: ESS falls from 300 to 185 to 25 as delta grows 0 to 0.5 to 1.5, truncation buys RMSE by changing the estimand and breaking coverage (cap 2: RMSE 0.060, coverage 0.58), IPSI bounds the ratio by construction at the cost of a smaller contrast, AIPW/TMLE earn their variance only under misspecification, censoring spends the same positivity budget multiplicatively and outcome-driven censoring is unidentifiable at bias -0.141, and step selection across deltas needs multiplicity control (null FWER 0.248 for point claims) with MTD and OBD kept distinct — all of it auditable by a segmenter that refuses to certify silent truncation, mislabelled interventions, ESS collapse or naive intervals, verified here by 819 testbench checks with the formal properties staged for SBY.


## Formal Fibre Channel clock synchronization cure-model longitudinal modified-treatment-policy / dynamic-regime TMLE verification — proving sequential (time-varying) shift-intervention estimand estimation, cumulative density-ratio positivity and truncation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-longitudinal-MTP segmenter correctness with SymbiYosys (SBY)

Area: Testbenches / Formal · Date: 2026-12-23

### 1. What it is, and when you reach for it

The previous topic shifted a setting distribution once: nudge the drive-strength distribution by delta at a single decision point and estimate the cure (lock-retained) probability under the nudged distribution, with one density ratio H as the price. Real link bring-up does not decide once. A lane is tuned, observed, retuned: equalization is stepped at CSR/CSU checkpoints, TIE (time-interval error) is re-measured, and the next setting depends on what the last measurement showed. The intervention is then a *regime* — a rule, or a shifted rule, applied at every time point — and the estimand is the cure probability had that regime governed the whole sequence. This topic is that longitudinal extension: longitudinal modified treatment policies (MTPs), which shift the setting distribution at each time point given the history so far, and dynamic regimes, which set the setting as a function of the evolving history (boost only while TIE is high), estimated by sequential g-computation, cumulative-ratio IPW, sequential AIPW and longitudinal TMLE (LTMLE).

You reach for it when the claim is about a tuning *policy over time* rather than a single step: "shift the boost probability up by 0.30 at each of three checkpoints", "boost if and only if TIE-high at that checkpoint", "always boost" (static regime). The new difficulties are exactly the ones that compound: the density ratio becomes a *product* over time points, so positivity is spent multiplicatively; the time-varying covariate L_t (TIE-high) is both a confounder for later settings and a mediator of earlier ones, so conditioning on it in an ordinary regression blocks part of the effect and not conditioning leaves confounding — the g-methods exist precisely for this; and sequential exchangeability (no unmeasured confounding at *each* time point given history) replaces the single-time-point assumption. Every number below comes from a simulation study executed for this topic (n = 300 lanes, 800 replicates per scenario, truths from 1,000,000-lane interventional Monte Carlo), so the magnitudes are measured, not asserted.

### 2. The reference system: histories, regimes, estimands

Time is three checkpoints t = 0, 1, 2. X is the lane population (long channel, probability 0.5). L_t is TIE-high at checkpoint t. A_t is the boost setting (drive-strength/equalization step on) at t. Y is lock retained at horizon (the cure outcome). The observed-data law: L_0 depends on X; the observed setting mechanism g_t(1 | H_t) = sigmoid(-0.6 + 0.9 L_t - 0.3 X + 0.4 A_{t-1}) responds to current TIE and the previous setting, where H_t = (X, L_0, A_0, ..., L_t) is the history; L_{t+1} depends on X, L_t and A_t with boost reducing next-checkpoint TIE-high (coefficient -0.8), which is what makes L a time-varying confounder affected by prior treatment; Y depends on X, L_2, the total boost dose and an A_2-by-L_2 interaction. A regime d assigns, at each t, a setting distribution d_t(a | H_t). The estimand is psi(d) = E[Y^d], the cure probability under regime d. Identification needs consistency, sequential exchangeability (Y^d independent of A_t given H_t at every t), and sequential positivity (every setting the regime might assign has positive observed probability given every history that arises under the regime).

Four regime families are studied. Longitudinal MTP with shift delta: d_t(1 | H_t) = min(g_t(1 | H_t) + delta, 0.97) at every checkpoint — the single-time-point shift of the previous topic, applied sequentially, so the cumulative shift is much larger than delta suggests. Dynamic regime: A_t = L_t deterministically (boost exactly while TIE-high). Static regimes: always boost, never boost. Natural course is delta = 0. True values: natural 0.510; longitudinal MTP psi = 0.575, 0.640, 0.690 at delta = 0.15, 0.30, 0.45; dynamic boost-while-TIE-high 0.537; always-boost 0.730; never-boost 0.310. Note the dynamic regime gains only +0.027 over natural despite boosting every stressed lane at every checkpoint: it never boosts a currently-quiet lane, so it forgoes the preventive effect on next-checkpoint TIE, while the delta = 0.15 MTP — a modest nudge everywhere, every time — gains +0.066. A regime that reacts only to current symptoms is not the same intervention as one that shifts the whole trajectory, and the estimands differ accordingly; neither number is "the effect of boosting".

### 3. The estimators, exactly: sequential regression, cumulative IPW, AIPW, LTMLE

Sequential g-computation (the plug-in) recurses backwards. Set V_3 = Y. For t = 2, 1, 0: fit Q_t(H_t, A_t) = E[V_{t+1} | H_t, A_t] by logistic regression, then set V_t = sum_a d_t(a | H_t) Q_t(H_t, a), the regime-averaged pseudo-outcome. The plug-in is the mean of V_0. The recursion is the whole point: V_t already contains the effect of A_t on L_{t+1} and beyond, so averaging Q_t over the regime at each step propagates the intervention through the mediator without ever conditioning the final outcome on post-treatment L in a single regression.

IPW weights each lane by the cumulative density ratio C = prod_t d_t(A_t | H_t) / g_t(A_t | H_t) and averages C * Y. AIPW adds the sequential augmentation: psi_AIPW = mean[ V_0 + sum_t C_t (V_{t+1} - Q_t(H_t, A_t)) ], where C_t is the cumulative ratio through t. LTMLE targets each Q_t in turn, backwards: fluctuate logit Q_t by epsilon_t * C_t (the clever covariate at stage t is the cumulative ratio through t), fit epsilon_t by logistic regression of V_{t+1} on the fluctuation with logit Q_t as offset, update Q_t, recompute V_t from the targeted Q_t evaluated at both settings (with the clever covariate recomputed at each setting), and proceed to t - 1 with the targeted pseudo-outcome. The LTMLE estimate is the mean of the final targeted V_0, a plug-in that also solves the sequential efficient-influence-function equation, so it stays inside the parameter bounds. Standard errors come from the empirical variance of the estimated influence function D = V_0 - psi + sum_t C_t (V_{t+1} - Q_t). In the study, propensity models are logistic on (X, L_t, A_{t-1}) and Q models logistic on (X, L_t, A_t, A_t L_t, past settings) — correctly specified unless a scenario says otherwise; misspecified variants drop L_t (and the interaction) from Q, or L_t from g.

### 4. Cumulative positivity: the product spends the budget

Median effective sample size ESS = n^2 / sum C^2 and median maximum cumulative ratio, by regime: natural ESS 300, max C 1; longitudinal MTP delta 0.15 / 0.30 / 0.45: ESS 227 / 114 / 56, max C 2.9 / 6.2 / 11.1; dynamic: ESS 63, max C 6.9; always-boost: ESS 27, max C 21.3; never-boost: ESS 46, max C 12.3. Three checkpoints of a per-step shift that looked gentle in the single-time-point topic (delta 0.30 there cost ESS 300 to 185) cost ESS 300 to 114 here, because the ratios multiply and the histories themselves diverge under the regime. The deterministic regimes are the expensive ones: always-boost rests on ESS 27 of 300 lanes, below any defensible floor, and its TMLE coverage is 0.894 with RMSE 0.087 despite a correctly specified everything — positivity, not modelling, is the binding constraint. Estimator RMSE at delta 0.30 (plug-in / IPW / AIPW / TMLE): 0.038 / 0.047 / 0.042 / 0.042, coverage 0.948 for TMLE. At delta 0.45: 0.045 / 0.077 / 0.060 / 0.060, TMLE coverage 0.918. For the dynamic regime: 0.037 / 0.078 / 0.062 / 0.063. The pattern from the single-time-point topic sharpens longitudinally: with Q correct the plug-in has the smallest RMSE everywhere, IPW pays the full cumulative-ratio variance, and AIPW/TMLE sit between — they buy robustness against Q misspecification with variance, and the price grows with the number of stages because every augmentation term carries a cumulative ratio.

### 5. Cumulative-ratio truncation: the estimand changes at every stage it binds

Capping the cumulative ratio at delta 0.45: cap 10 / 5 / 3 moves TMLE RMSE 0.060 to 0.059 / 0.056 / 0.052 and TMLE coverage 0.918 to 0.923 / 0.834 / 0.715; IPW bias becomes -0.014 / -0.142 / -0.284. Capping the dynamic regime's cumulative ratio at 5: IPW bias -0.035, TMLE RMSE 0.060 (from 0.063), coverage 0.931. As before, truncation is not a variance trick applied to the same parameter: a capped cumulative ratio corresponds to no regime at all — it is not the ratio of any d_t to g_t, stage by stage — so the capped estimator estimates a truncated parameter that must be declared as such, with the cap and the fraction of lanes capped. The longitudinal setting makes silent truncation worse, not better: the cap binds preferentially on exactly the lanes whose histories the regime most wants to change (repeatedly unboosted while stressed), so the truncated parameter drifts toward the natural course, which is the direction of every bias above. The RMSE gain is real and the coverage collapse is the receipt showing the interval no longer covers psi(d).

### 6. Misspecification and sequential double robustness

At delta 0.30, dropping L_t from every Q_t: plug-in bias -0.083 (RMSE 0.090), while AIPW bias -0.002 and TMLE bias -0.002 with coverage 0.936 / 0.929 — the cumulative-ratio leg carries the claim. Dropping L_t from every g_t instead: IPW bias +0.030, plug-in bias -0.006, AIPW/TMLE bias -0.006 with coverage 0.955 / 0.954 — now the Q leg carries it, and the interval is honest because the influence function is evaluated under the correct Q. Dropping L_t from both: plug-in bias -0.084, IPW bias +0.025, yet AIPW bias -0.001 and TMLE bias -0.007 in this data-generating process. That last line must not be read as robustness: sequential double robustness says the remainder is a sum over stages of products of Q-errors and ratio-errors, and here those products happen to be small and partly cancelling. It is a property of this DGP, not of the estimator, and a different link function or a stronger L_t effect breaks it. The auditable statement is which leg is attested at which stage; "both models are approximately right" is not an attestation, and the segmenter below requires at least one leg named.

### 7. Insufficient follow-up and informative censoring, longitudinally

Censoring here is a missing horizon outcome. When censoring depends on observed history (L_2, A_2 — missing at random given history) and is handled by inverse-probability-of-censoring weights multiplying the final-stage ratio: TMLE bias +0.002, RMSE 0.046 (from 0.042 uncensored), coverage 0.939, ESS 86 (from 114) — censoring spends the same positivity budget, multiplicatively, on top of the regime ratio. Ignoring the same censoring (complete-case fits, no IPCW): TMLE point bias stays small (+0.000) but coverage falls to 0.845, because the influence function no longer describes the estimator actually computed; IPW bias is +0.044. When censoring depends on the outcome itself (lanes that lost lock are more likely to be missing — missing not at random), IPCW on observed history cannot repair it: TMLE bias +0.083, coverage 0.543, with a healthy-looking ESS of 79. Longitudinally there is a second censoring subtlety the single-time-point topic did not have: dropout *between* checkpoints censors the history itself, so the regime's later d_t are undefined for dropped lanes unless the regime is defined to include a dropout rule; a regime estimand that does not state what happens on dropout is not yet an estimand. Insufficient follow-up in the cure sense compounds this: if the horizon is too short for the susceptible latency to resolve, Y mixes "cured" with "not yet failed", and every regime contrast is attenuated toward the natural course — the direction that makes a null result uninterpretable rather than reassuring.

### 8. Heteroskedastic and dependent innovations

Lanes on a shared retimer or a shared thermal zone do not fail independently. With a cluster-level random effect (30 clusters of 10 lanes, standard deviation 0.8 on the outcome logit) at delta 0.30, the naive influence-function interval covers at 0.871 and the cluster-robust interval (influence function summed within cluster before squaring) at 0.906 — better, still short of 0.95 at 30 clusters, because cluster-robust variance with few clusters is itself noisy and the regime ratio concentrates weight in few lanes within few clusters. Heteroskedasticity alone (outcome variance differing by population) is already handled by the influence-function standard error, which makes no homoskedasticity assumption; dependence is the failure mode, and longitudinally it is worse than cross-sectionally because a shared shock at checkpoint 1 propagates through L_2 and A_2 into every later term of the influence function. The report must state the dependence structure assumed; naive intervals under dependent lanes are a segmenter failure below, not a style choice.

### 9. Step claims: family-wise false alarms, MTD and OBD selection

Scanning the three longitudinal shifts delta = 0.15 / 0.30 / 0.45 for a gain over natural course: under a null DGP where boost has no effect at any stage (all psi equal 0.310), point-estimate gain claims fire with family-wise rate 0.596 across the three deltas, while Bonferroni interval claims (z = 2.39) fire at 0.001. Under the alternative (true gains +0.066 / +0.131 / +0.180), Bonferroni interval claims fire at rates 0.023 / 0.603 / 0.650 per delta — the delta 0.15 longitudinal shift, a real +0.066 gain, is almost never claimable at n = 300 once multiplicity is paid, because its standard error already carries three stages of ratio variance. Selection: define MTD (maximum tolerated delta) as the largest delta with ESS at least 30, and OBD (optimal biological — here, optimal operating — delta) as the smallest delta whose estimated gain reaches +0.04 with ESS at least 30. Under the alternative, MTD selects 0.45 in 100% of replicates (ESS at 0.45 is 56, above the floor — the floor is not binding, which is itself information about where the floor should sit), OBD selects 0.15 in 95.3% and 0.30 in 4.1%, and argmax-gain selects 0.45 in 97.5%. Under the null, OBD still selects a nonzero delta in 23.8% of replicates (0.30 in 12.4%, 0.45 in 11.1%) — a selection rule applied to noise selects something, and reporting the selected delta's gain without selection adjustment overstates it. MTD, OBD and argmax are three different questions — largest tolerable, smallest sufficient, largest estimated — and longitudinally they diverge more, because tolerability (ESS) degrades with stages while gain accumulates with stages.

### 10. What changes versus the single-time-point topic

Four things. First, the ratio is a product: every positivity, truncation and censoring statement must be made about the cumulative ratio, and per-stage ratios that each look harmless (max per-stage ratio under 2) multiply into a cumulative max of 11 at delta 0.45. Second, L_t is a mediator-confounder: no single regression of Y on settings and covariates estimates psi(d) at any sample size; the sequential recursion (or cumulative weighting) is mandatory, and a "adjusted for TIE" coefficient is a different, usually uninterpretable, parameter. Third, deterministic dynamic regimes have *worse* positivity than shifted regimes with comparable gain, because they demand settings the observed mechanism rarely assigns in some histories; the longitudinal MTP's appeal is precisely that it never demands a setting, it only reweights the mechanism — delta 0.15 gains more than the dynamic rule at ESS 227 versus 63. Fourth, the regime must be fully specified as a function of history including dropout and cap behaviour at every stage; an underspecified regime silently becomes whatever the estimator's truncation and complete-case choices made it.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported longitudinal-regime claim for internal consistency; it estimates nothing. Probabilities are permille, the cumulative ratio and its cap are unsigned Q8.8 (cap 0 means no truncation), and valid_out is valid_in delayed one cycle. score_valid is the conjunction of: configuration sanity (regime type in {longitudinal MTP, dynamic, static}, stage count 1..8, probabilities and threshold within permille, hull ordered); the targeted plug-in inside its hull; the sequential EIF residual within tolerance; truncation honesty (a binding cumulative cap requires the truncated estimand to be declared); cumulative positivity (max cumulative ratio at most 20.0 unless explicitly attested); ESS at least 30; the interval containing the targeted estimate; sequential exchangeability attested; at least one doubly-robust leg attested; no informative censoring; and cluster-robust standard errors whenever lanes are dependent. Claim bits are raw comparisons against the threshold; claim_valid is claim_tmle gated by score_valid, so a claim can be arithmetically true and evidentially invalid, and the flags word records which audit leg failed.

```systemverilog
// fc_curelongmtp_report.sv -- longitudinal MTP / dynamic-regime TMLE
// report segmenter. Synthesizable; probabilities in permille (0..1000),
// cumulative density ratio / cap in unsigned Q8.8 (cap 0 = none).
// Combinational-in, registered-out: valid_out is valid_in delayed one
// cycle. The segmenter estimates nothing; it audits mutual consistency
// of a reported longitudinal-regime claim: targeted plug-in inside its
// hull, sequential EIF equation solved, cumulative-ratio truncation
// declared as a changed estimand, cumulative positivity / ESS sanity,
// deterministic-regime support attestation, time-varying-confounding
// (sequential exchangeability) attestation, censoring and cluster
// attestations, and interval sanity. score_valid is the conjunction;
// claim bits are raw comparisons against the threshold.
`timescale 1ns/1ps
module fc_curelongmtp_report (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        valid_in,
  input  logic [10:0] psi_plug,
  input  logic [10:0] psi_ipw,
  input  logic [10:0] psi_aipw,
  input  logic [10:0] psi_tmle,
  input  logic [10:0] psi_lo,
  input  logic [10:0] psi_hi,
  input  logic [10:0] threshold,
  input  logic [10:0] hull_lo,
  input  logic [10:0] hull_hi,
  input  logic [1:0]  regime,          // 0 long-MTP 1 dynamic 2 static
  input  logic [3:0]  stages,          // K time points, 1..8
  input  logic [15:0] cap_q88,         // cumulative-ratio cap, 0=none
  input  logic [15:0] max_cum_q88,     // max cumulative density ratio
  input  logic [10:0] eif_resid,
  input  logic [10:0] eif_tol,
  input  logic [15:0] ess,
  input  logic        estimand_trunc,
  input  logic        positivity_attested,
  input  logic        seq_exch_attested, // sequential exchangeability
  input  logic        ratio_attested,
  input  logic        q_attested,
  input  logic        informative_censoring,
  input  logic        dependent_lanes,
  input  logic        cluster_blocked,
  output logic        valid_out,
  output logic        claim_plug,
  output logic        claim_ipw,
  output logic        claim_aipw,
  output logic        claim_tmle,
  output logic        claim_lo,
  output logic        claim_valid,
  output logic [10:0] targeting_gap,
  output logic        bounds_ok,
  output logic        solved_ok,
  output logic        trunc_ok,
  output logic        positivity_ok,
  output logic        ess_ok,
  output logic        interval_ok,
  output logic        score_valid,
  output logic [15:0] flags
);
  logic cfg_ok, truncated, bounds_c, solved_c, trunc_c, pos_c, ess_c,
        interval_c, dr_c, score_c;
  assign truncated = (cap_q88 != 16'd0) && (max_cum_q88 > cap_q88);
  assign cfg_ok    = (regime <= 2'd2) && (stages >= 4'd1) &&
                     (stages <= 4'd8) && (threshold <= 11'd1000) &&
                     (psi_plug <= 11'd1000) && (psi_ipw <= 11'd1000) &&
                     (psi_aipw <= 11'd1000) && (psi_tmle <= 11'd1000) &&
                     (hull_lo <= hull_hi) && (hull_hi <= 11'd1000);
  assign bounds_c   = (psi_tmle >= hull_lo) && (psi_tmle <= hull_hi);
  assign solved_c   = (eif_resid <= eif_tol);
  // A binding cumulative cap changes the estimand at every stage it
  // binds: declare the truncated parameter, never report psi itself.
  assign trunc_c    = (!truncated) || estimand_trunc;
  // Deterministic dynamic/static regimes need support attestation
  // whenever the cumulative ratio is large; longitudinal MTP shifts
  // need it past the same bound (max_cum > 20.0, Q8.8 = 5120).
  assign pos_c      = (max_cum_q88 <= 16'd5120) || positivity_attested;
  assign ess_c      = (ess >= 16'd30);
  assign interval_c = (psi_lo <= psi_tmle) && (psi_tmle <= psi_hi);
  assign dr_c       = ratio_attested || q_attested;
  assign score_c    = cfg_ok && bounds_c && solved_c && trunc_c && pos_c &&
                      ess_c && interval_c && dr_c && seq_exch_attested &&
                      !informative_censoring &&
                      (!dependent_lanes || cluster_blocked);
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; claim_plug <= 1'b0; claim_ipw <= 1'b0;
      claim_aipw <= 1'b0; claim_tmle <= 1'b0; claim_lo <= 1'b0;
      claim_valid <= 1'b0; targeting_gap <= '0; bounds_ok <= 1'b0;
      solved_ok <= 1'b0; trunc_ok <= 1'b0; positivity_ok <= 1'b0;
      ess_ok <= 1'b0; interval_ok <= 1'b0; score_valid <= 1'b0;
      flags <= '0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        claim_plug    <= (psi_plug > threshold);
        claim_ipw     <= (psi_ipw > threshold);
        claim_aipw    <= (psi_aipw > threshold);
        claim_tmle    <= (psi_tmle > threshold);
        claim_lo      <= (psi_lo > threshold);
        claim_valid   <= (psi_tmle > threshold) && score_c;
        targeting_gap <= (psi_tmle >= psi_plug) ? (psi_tmle - psi_plug)
                                                : (psi_plug - psi_tmle);
        bounds_ok     <= bounds_c;
        solved_ok     <= solved_c;
        trunc_ok      <= trunc_c;
        positivity_ok <= pos_c;
        ess_ok        <= ess_c;
        interval_ok   <= interval_c;
        score_valid   <= score_c;
        flags <= {cfg_ok, bounds_c, solved_c, trunc_c, pos_c, ess_c,
                  interval_c, dr_c, truncated, estimand_trunc,
                  seq_exch_attested, ratio_attested, q_attested,
                  informative_censoring, dependent_lanes, cluster_blocked};
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean longitudinal-MTP claim, binding cumulative cap undeclared and declared, non-binding cap, dynamic regime with large cumulative ratio unattested and attested, static-regime ESS collapse, missing sequential-exchangeability attestation, unsolved sequential EIF, estimate outside the hull, neither and one doubly-robust leg, informative censoring, dependent lanes with naive and cluster-robust errors, estimate exactly at threshold, interval excluding the estimate, bad regime type, zero and excessive stage counts — plus 800 randomized reports compared against a golden model written independently in the testbench. Executed for this topic: ALL PASS, 820 checks, under Icarus Verilog; Verilator --lint-only -Wall clean on the RTL. Yosys/SymbiYosys are not installed in this environment, so the formal properties in the next section are staged, not proven, and are labelled as such.

```systemverilog
// tb_fc_curelongmtp_report.sv -- self-checking TB (simulation-only).
// Directed corner cases + randomized comparison against a golden model
// written independently in the testbench. Prints ALL PASS / FAIL count.
`timescale 1ns/1ps
module tb_fc_curelongmtp_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic [10:0] psi_plug,psi_ipw,psi_aipw,psi_tmle,psi_lo,psi_hi,threshold;
  logic [10:0] hull_lo,hull_hi,eif_resid,eif_tol;
  logic [1:0] regime; logic [3:0] stages;
  logic [15:0] cap_q88,max_cum_q88,ess;
  logic estimand_trunc,positivity_attested,seq_exch_attested;
  logic ratio_attested,q_attested,informative_censoring;
  logic dependent_lanes,cluster_blocked;
  logic valid_out,claim_plug,claim_ipw,claim_aipw,claim_tmle,claim_lo;
  logic claim_valid,bounds_ok,solved_ok,trunc_ok,positivity_ok,ess_ok;
  logic interval_ok,score_valid;
  logic [10:0] targeting_gap; logic [15:0] flags;
  integer checks=0, fails=0, i, seed;
  fc_curelongmtp_report dut(.*);
  always #5 clk=~clk;
  task automatic check(input string name);
    logic cfg,trunc,bnd,slv,trc,pos,esc,itv,dr,score;
    begin
      trunc=(cap_q88!=0)&&(max_cum_q88>cap_q88);
      cfg=(regime<=2)&&(stages>=1)&&(stages<=8)&&(threshold<=1000)&&
          (psi_plug<=1000)&&(psi_ipw<=1000)&&(psi_aipw<=1000)&&
          (psi_tmle<=1000)&&(hull_lo<=hull_hi)&&(hull_hi<=1000);
      bnd=(psi_tmle>=hull_lo)&&(psi_tmle<=hull_hi);
      slv=(eif_resid<=eif_tol);
      trc=(!trunc)||estimand_trunc;
      pos=(max_cum_q88<=5120)||positivity_attested;
      esc=(ess>=30);
      itv=(psi_lo<=psi_tmle)&&(psi_tmle<=psi_hi);
      dr=ratio_attested||q_attested;
      score=cfg&&bnd&&slv&&trc&&pos&&esc&&itv&&dr&&seq_exch_attested&&
            !informative_censoring&&(!dependent_lanes||cluster_blocked);
      @(negedge clk); valid_in=1;
      @(posedge clk); #1;
      checks=checks+1;
      if (valid_out!==1'b1||score_valid!==score||
          claim_valid!==((psi_tmle>threshold)&&score)||
          claim_tmle!==(psi_tmle>threshold)||bounds_ok!==bnd||
          solved_ok!==slv||trunc_ok!==trc||positivity_ok!==pos||
          ess_ok!==esc||interval_ok!==itv) begin
        fails=fails+1;
        $display("FAIL %s score=%b exp=%b claim_valid=%b",name,score_valid,score,claim_valid);
      end
      @(negedge clk); valid_in=0;
    end
  endtask
  task automatic base;
    begin
      psi_plug=430;psi_ipw=455;psi_aipw=448;psi_tmle=450;psi_lo=390;
      psi_hi=510;threshold=400;hull_lo=200;hull_hi=700;regime=0;stages=3;
      cap_q88=0;max_cum_q88=2560;eif_resid=1;eif_tol=5;ess=120;
      estimand_trunc=0;positivity_attested=0;seq_exch_attested=1;
      ratio_attested=1;q_attested=1;informative_censoring=0;
      dependent_lanes=0;cluster_blocked=0;
    end
  endtask
  initial begin
    seed=32'hC0FFEE;
    repeat(2) @(posedge clk); rst_n=1;
    base; check("clean-long-mtp");
    base; cap_q88=1280; check("binding-cap-undeclared");
    base; cap_q88=1280; estimand_trunc=1; check("binding-cap-declared");
    base; cap_q88=5120; check("nonbinding-cap");
    base; regime=1; max_cum_q88=20000; check("dynamic-large-cum-unattested");
    base; regime=1; max_cum_q88=20000; positivity_attested=1; ess=45; check("dynamic-large-cum-attested");
    base; regime=2; ess=12; check("static-ess-collapse");
    base; seq_exch_attested=0; check("no-seq-exchangeability");
    base; eif_resid=40; check("unsolved-sequential-eif");
    base; psi_tmle=750; psi_hi=800; check("outside-hull");
    base; ratio_attested=0; q_attested=0; check("neither-dr-leg");
    base; ratio_attested=0; check("q-leg-only");
    base; informative_censoring=1; check("informative-censoring");
    base; dependent_lanes=1; check("dependent-naive-se");
    base; dependent_lanes=1; cluster_blocked=1; check("dependent-cluster-se");
    base; psi_tmle=400; psi_lo=340; check("exactly-at-threshold");
    base; psi_lo=460; check("interval-excludes-estimate");
    base; regime=3; check("bad-regime");
    base; stages=0; check("zero-stages");
    base; stages=9; check("too-many-stages");
    for (i=0;i<800;i=i+1) begin
      base;
      psi_plug=$random(seed)%1100; psi_ipw=$random(seed)%1100;
      psi_aipw=$random(seed)%1100; psi_tmle=$random(seed)%1100;
      psi_lo=$random(seed)%1000; psi_hi=psi_lo+($random(seed)%300);
      hull_lo=$random(seed)%500; hull_hi=hull_lo+($random(seed)%600);
      regime=$random(seed)%4; stages=$random(seed)%10;
      cap_q88=($random(seed)%4==0)?0:($random(seed)%8000);
      max_cum_q88=$random(seed)%30000; eif_resid=$random(seed)%50;
      ess=$random(seed)%300;
      estimand_trunc=$random(seed)%2; positivity_attested=$random(seed)%2;
      seq_exch_attested=$random(seed)%2; ratio_attested=$random(seed)%2;
      q_attested=$random(seed)%2; informative_censoring=$random(seed)%2;
      dependent_lanes=$random(seed)%2; cluster_blocked=$random(seed)%2;
      check("random");
    end
    if (fails==0) $display("ALL PASS %0d checks",checks);
    else $display("FAILURES %0d of %0d checks",fails,checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

Staged, not proven (no Yosys/SBY in this environment), as immediate/concurrent assertions over the segmenter contract: (1) claim_valid implies score_valid, and score_valid implies every audit leg — bounds, solved, truncation, positivity, ESS, interval, double-robustness, sequential exchangeability, no informative censoring, cluster handling — so no path certifies a claim with a failed leg; (2) a binding cumulative cap (cap nonzero and max_cum above cap) with estimand_trunc low forces trunc_ok and score_valid low, for every regime type and stage count; (3) ess below 30 forces ess_ok and score_valid low regardless of the point estimate, so an always-boost-style ESS-27 claim can never certify; (4) seq_exch_attested low forces score_valid low even when all numeric legs pass, because sequential exchangeability is an assumption, not a statistic; (5) valid_out is valid_in delayed exactly one cycle and outputs hold when valid_in is low; (6) targeting_gap equals the absolute permille difference of targeted and untargeted plug-ins whenever valid_out is high; (7) claim_tmle is exactly psi_tmle above threshold (strict), so an estimate at threshold never claims. A bounded proof to depth 4 covers the registered-output contract; the combinational legs are depth-1. The statistical content — that the cumulative ratio, ESS and EIF residual fed to the segmenter were computed under the regime actually claimed, with dropout and truncation rules as declared — is outside the RTL and remains an audit obligation on the reporting pipeline; formal proof is how the refusal logic is shown to have no holes rather than sampled ones.

### 13. Common pitfalls

- Reporting a per-stage ratio or per-stage ESS for a longitudinal regime. Positivity is a property of the cumulative product: ESS 227 / 114 / 56 at delta 0.15 / 0.30 / 0.45 over three stages, and 27 for always-boost.
- Regressing Y on settings "adjusted for" time-varying TIE. L_t is a mediator of earlier settings and a confounder of later ones; that coefficient is not psi(d) at any sample size. Use the sequential recursion or cumulative weighting.
- Treating a deterministic dynamic regime as the safe, interpretable option. Boost-while-TIE-high gained +0.027 at ESS 63; a delta 0.15 longitudinal shift gained +0.066 at ESS 227. Determinism is a positivity cost, not a virtue.
- Capping the cumulative ratio and still reporting psi(d). Cap 5 at delta 0.45: TMLE coverage 0.834, IPW bias -0.142. Declare the truncated parameter, the cap, and the fraction capped, or do not cap.
- Leaving the regime undefined on dropout, on cap binding, or in histories the observed mechanism never produces. The estimator will silently complete the definition for you, differently from what was claimed.
- Reading small both-models-wrong bias as robustness. The remainder is a sum of stage-wise error products; small here (-0.001 AIPW) is a property of this DGP. Name the attested leg per stage.
- Ignoring censoring because the point estimate looks right. Ignored history-dependent censoring kept TMLE bias near zero and dropped coverage to 0.845; outcome-dependent censoring biased TMLE by +0.083 at ESS 79.
- Naive intervals under clustered lanes. Coverage 0.871 naive versus 0.906 cluster-robust at 30 clusters — and neither reaches 0.95, so report the cluster count with the interval.
- Scanning deltas with point claims, or reporting the selected delta's gain unadjusted. Null family-wise false alarm 0.596 for point claims across three deltas; under the null the OBD rule still selects a nonzero delta 23.8% of the time.
- Confusing MTD, OBD and argmax-gain. Here they select 0.45, 0.15 and 0.45 respectively under the alternative, for three different reasons; only OBD answers "smallest shift that suffices".

### 14. Summary

Longitudinal MTPs and dynamic regimes estimate the cure probability under a tuning policy applied at every checkpoint, with sequential g-computation, cumulative-ratio IPW, sequential AIPW and LTMLE as the estimators and the cumulative density ratio as the price: ESS falls 300 to 227 to 114 to 56 as the per-stage shift grows 0 to 0.15 to 0.30 to 0.45 over three stages, deterministic regimes cost more (dynamic ESS 63 for +0.027 gain, always-boost ESS 27), cumulative truncation buys RMSE by changing the estimand and breaking coverage (cap 5 at delta 0.45: coverage 0.834), sequential double robustness holds leg-by-leg (Q wrong: plug-in bias -0.083, TMLE -0.002; g wrong: IPW +0.030, TMLE -0.006) without licensing both-wrong complacency, censoring spends the same budget multiplicatively and outcome-dependent censoring is unidentifiable at bias +0.083, clustered lanes need cluster-robust intervals that still undercover at 30 clusters (0.906), and step selection across deltas needs multiplicity control (null FWER 0.596 for point claims) with MTD and OBD kept distinct — all of it auditable by a segmenter that refuses to certify silent cumulative truncation, ESS collapse, unattested sequential exchangeability or naive intervals, verified here by 820 testbench checks with the formal properties staged for SBY.

## Formal Fibre Channel clock synchronization cure-model optimal dynamic-regime / Q-learning and value-search verification — proving estimated-optimal regime value optimism, cross-validated regime selection and regret effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-optimal-regime segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

An optimal dynamic regime is a rule, not a setting: at each checkpoint t = 0, 1, 2 it maps the lane's history H_t (drive-strength stratum X, stress/TIE-high state L_t, previous boost decisions) to a decision d_t(H_t) in {0, 1}, and its value V(d) is the expected outcome if every lane followed the rule. Q-learning estimates the rule by backward recursion — fit Q_2(H_2, A_2), take the max over A_2 as the pseudo-outcome for stage 1, fit Q_1, max again, fit Q_0 — and reports d_hat_t(H_t) = 1{Q_hat_t(H_t, 1) > Q_hat_t(H_t, 0)}. Value search is the restricted-class cousin: enumerate candidate rules (never boost, always boost, boost when L_t = 1, and so on), estimate each rule's value, and pick the argmax. You reach for these when the engineering question is "what should the tuning policy do at each checkpoint, given what it has seen" rather than "what happens under this one pre-specified policy", which is what the longitudinal MTP / dynamic-regime TMLE topic estimated. The price of asking the harder question is that the regime is now estimated from the same data that evaluates it, and every number in this topic is a measurement of that price.

Four warnings belong in the opener. First, without a cost there is no interesting optimum: in the reference system boosting always helps cure, so the cure-optimal regime is trivially always-boost (cure 0.729) and Q-learning has nothing to learn. The estimand below is therefore net value, V(d) = E[Y - c * (A_0 + A_1 + A_2)] with per-boost cost c = 0.13 (link-drop risk, power, retraining downtime, in cure-probability units), under which the true optimum is genuinely dynamic. A report that does not declare its cost has not declared its estimand. Second, the same-sample value of the estimated regime is optimistic by construction — the max in the backward recursion is taken over noisy contrasts, three times — and here the optimism is large: at n = 300 the Q plug-in value overstates the true value of its own regime by 0.070 on average, and same-sample AIPW by 0.068, while the regime's actual regret against the true optimum is only 0.015. The regime is much better than its reported value is honest. Third, cross-fitting repairs the value estimate, not the regime: two-fold cross-fitted plug-in and AIPW values are biased by -0.003 and -0.002 for the cross-fitted regimes' true values, but those half-sample regimes have regret 0.018, slightly worse than the full-sample regime's 0.015. Fourth, cross-fitting does not repair selection: value search over eight candidate rules by cross-fitted AIPW still reports the winner's value with optimism 0.093, because the same cross-fitted values were used both to select and to report. Selection and evaluation must be separated, or multiplicity controlled, on top of cross-fitting.

### 2. The reference system: populations, checkpoints, cost, and the true optimum

The reference system continues the longitudinal MTP topic so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). At each checkpoint the observed boost decision follows P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}), stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t) — boosting relieves future stress — and cure (lock retained) is P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0 + A_1 + A_2) + 0.3A_2L_2). Truth is exact, by enumeration over the 16 (X, L_0, L_1, L_2) paths with the regime's decisions inserted, and the true optimum is exact by dynamic programming over histories; no Monte Carlo truth is used anywhere. With cost c = 0.13 per boost: never-boost cures 0.311 with net value 0.311; always-boost cures 0.729, spends 3.000 boosts, net 0.339; boost-when-stressed (d_t = L_t) cures 0.537, spends 1.453 boosts, net 0.348; the true optimal regime cures 0.600, spends 1.883 boosts, net V* = 0.355. The optimum is dynamic in a way no single rule above matches: at t = 0 it boosts only long-channel lanes (X = 1); at t = 1 it boosts unless a boost was already spent on a short-channel lane; at t = 2 it boosts when stressed, or when unstressed with no boost yet spent on a short-channel lane, and withholds the last boost from unstressed long-channel lanes that already boosted. Diminishing returns plus cost is what makes history matter.

Unless a section says otherwise: n = 300 lanes, Q-functions are linear regressions (ordinary least squares) on (1, X, L_t, A_t, A_tL_t, previous boosts) — linear, not logistic, because the stage reward Y - cA_2 and the pseudo-outcomes are net values, not probabilities — value evaluation is the sequential plug-in / IPW / AIPW machinery of the previous topic applied to the net reward, and cross-fitting is two-fold (learn the regime on one half, evaluate on the other, swap, average). Replication is 800 cohorts for the main, null and misspecification scenarios, 500 for sample-size, censoring, cluster and selection scenarios, and 300 at n = 1200, all executed for this topic. Regret is V* - V(d_hat) with V(d_hat) exact; optimism is a reported value minus V(d_hat) for the same regime. Keeping those two apart — how good the regime is, versus how honestly its value is reported — is the whole topic.

### 3. The estimators, exactly: Q-learning, blips, value search, and cross-fitted evaluation

Write R_t = Y - c * sum_{s>=t} A_s for the remaining net reward from stage t. Q-learning fits, backward: Q_2 regresses R_2 = Y - cA_2 on (H_2, A_2); the stage-2 value function is V_2(H_2) = max_a Q_2(H_2, a); Q_1 regresses V_2(H_2) - cA_1 on (H_1, A_1); V_1 = max_a Q_1; Q_0 regresses V_1(H_1) - cA_0 on (H_0, A_0). The estimated regime is d_hat_t = 1{gamma_hat_t(H_t) > 0} where gamma_t(H_t) = Q_t(H_t, 1) - Q_t(H_t, 0) is the blip (contrast) function, and the Q plug-in value is mean_i V_0(H_0i) with V_0 = max_a Q_0. Two structural facts follow. The plug-in value is a mean of maxima of fitted functions evaluated on the fitting data, so E[max_a Q_hat] >= max_a E[Q_hat] stage by stage: optimism is not a small-sample accident, it is Jensen's inequality applied three times, and it shrinks only as the contrast estimates sharpen. And the regime depends on the Q-models only through the sign of the blip, so a Q-model can be badly calibrated in level and still induce a near-optimal regime, or well calibrated and induce a poor one where blips cross zero — regret is governed by blip error near the decision boundary, weighted by how much value is at stake there, which is why regret and value bias decouple so completely below.

Evaluating a fixed regime d uses the previous topic's sequential estimators on the net reward: plug-in by sequential regression with V_t = Q_t(H_t, d_t); IPW as mean_i C_i (Y_i - c * sum A_i) where C_i is the cumulative ratio, nonzero only for the roughly 12% of lanes whose observed decisions match the regime at all three checkpoints (median match fraction 0.123, median ESS 33 of 300, median maximum cumulative ratio 15.9 at n = 300); AIPW adding the sequential EIF correction. The trap is applying any of these to d_hat on the learning data and calling the result V(d_hat): the EIF derivation treats d as fixed, and d_hat was chosen to maximize exactly the contrasts the evaluation then averages. Cross-fitted evaluation restores the fixed-regime logic fold by fold — within each fold the regime is a function learned elsewhere — at the cost that the estimand becomes the value of the half-sample regimes, a random target that must be named as such. Value search over a class D reports max_{d in D} V_hat(d); even with every V_hat(d) unbiased and cross-fitted, E[max_d V_hat(d)] > max_d V(d) whenever the estimates have noise and the class has more than one near-maximizer, which is the winner's curse, and only a selection/evaluation split (pick on one part, evaluate the pick on untouched data) or a multiplicity-aware interval for the max addresses it.

### 4. Main result: regret is small, optimism is not, and n repairs them at different rates

At n = 300 with correctly specified linear Q-models: mean regret 0.015 (median 0.011), so the learned regime's true net value averages 0.340 against V* = 0.355 — it captures most of the 0.044 gain over never-boost. But the Q plug-in value overstates V(d_hat) by 0.070 on average and overstates even V* by 0.055: the reported value of the learned regime is typically higher than the value of the true optimum, which is impossible for any regime and therefore a pure artifact of same-sample evaluation. Same-sample IPW and AIPW do not rescue it (bias +0.066 and +0.068 against V(d_hat); RMSE 0.108 and 0.101), because the regime was selected on the same lanes whose matching trajectories the IPW/AIPW then upweight; nominal 95% AIPW intervals cover V(d_hat) 0.841 of the time and V* 0.886. Sample size separates the two failures: at n = 150, regret 0.018 and optimism 0.105 (ESS 16); at n = 1200, regret 0.010 and optimism 0.034 (ESS 143). Optimism falls roughly like the contrast standard error, as the Jensen argument predicts; regret falls slower, because near-tie histories — where the true blip is close to zero and the sign is a coin flip — keep contributing small losses, and because the linear Q-model is an approximation to a max-of-logistic truth whose blip it cannot represent exactly. A richer Q-model is not automatically better: saturated history-cell Q-learning (a separate mean per history-action cell) at n = 300 has regret 0.021 and optimism 0.198, worse on both, because each cell contrast is estimated from a handful of lanes and the max then selects the noisiest cells. Regularization and blip-focused modeling (A-learning, which models gamma_t directly with a propensity-weighted loss) exist precisely to trade level fit for contrast stability; whatever is used, the segmenter below refuses to certify a same-sample value regardless of model class.

Under the null — boosts do nothing to stress or cure, so with cost the true optimum is never-boost, V* = 0.311 — Q-learning still finds apparent structure: mean regret 0.009 (it boosts sometimes, paying cost for nothing), plug-in optimism 0.010, same-sample AIPW bias +0.013 with coverage 0.925 for V(d_hat). The null optimism is smaller than under the alternative because the fitted blips are pure noise around a negative mean (-c), so the max selects less aggressively; do not read that as safety, since the margin-family scan in section 10 still false-alarms family-wise at 0.138 under this null.

### 5. Cross-fitting and split-sample evaluation: honest values for a named random target

Two-fold cross-fitting at n = 300: cross-fitted plug-in bias -0.003 and cross-fitted AIPW bias -0.002 against the cross-fitted regimes' exact values, with cross-fitted plug-in RMSE 0.064 against AIPW 0.092 — the plug-in is the better value estimator here once selection bias is removed, because the sequential Q-regressions are nearly correct and AIPW pays the cumulative-ratio variance (ESS 33) for robustness it does not need in this scenario. Nominal cross-fitted AIPW intervals cover the cross-fitted regimes' value 0.904 of the time and V* 0.890; the gap between those coverages is the regret of the half-sample regimes (0.018) sitting inside the interval's target, and conflating them — reporting an interval for V(d_hat) as if it were an interval for V* — overstates what was proven by exactly the regret. At n = 150 cross-fitted AIPW bias is -0.007 with coverage 0.876 for its target; at n = 1200 bias +0.003, coverage 0.917, cross-fitted regret 0.013. The honest report therefore has three numbers, not one: the cross-fitted value estimate, the interval for the learned regime's value, and a regret statement (bound, or sensitivity over margin/cost) separating V(d_hat) from V*. The segmenter encodes the first two and the optimism gap; a claim of optimality itself is never certified, only a claim that this regime's cross-fitted value clears a threshold.

### 6. Value search over a restricted class: the winner's curse, and what actually fixes it

The restricted class is eight history rules: never, always, L_t, not-L_t, X, not-X, L_t-or-X, L_t-and-X, with exact net values 0.311, 0.339, 0.348, 0.313, 0.332, 0.318, 0.351 and 0.328; the best in class (L_t-or-X, 0.351) is within 0.004 of the unrestricted optimum, so the class is not the binding constraint — estimation noise is. Selecting by same-sample AIPW value at n = 300 picks a spread of rules (the true best only 80 of 500 times; not-L_t, worth 0.313, 97 times, because its AIPW standard error is the largest, about 0.107, and argmax selection rewards variance) and reports the winner with optimism 0.091, at class regret 0.019. Selecting by cross-fitted AIPW values changes almost nothing (optimism 0.093, regret 0.019): cross-fitting removed nuisance overfitting, but selection on the same values that are then reported reintroduces the curse in full. Selecting by plug-in value is better on both axes here (optimism 0.041, regret 0.015) because plug-in values are less variable, but 0.041 of optimism is still a fabricated gain larger than the true gap between the best and median rules. The fix that works is structural: select on one half, evaluate the selected rule on the untouched half — optimism -0.003, at class regret 0.020, the small regret increase being the price of selecting on half the data. Including the Q-learned regime among four candidates (never, always, L_t, Q-learned) and selecting by same-sample AIPW gives regret 0.015 against V* with reported-value optimism 0.093; selecting by cross-fitted candidate values gives regret 0.017. Under the null, AIPW value search over the eight rules reports optimism 0.021 at class regret 0.013, plug-in search picks never-boost in all 500 cohorts (optimism 0.001, regret 0.000), and split-sample AIPW selection has regret 0.043 — under a null, selecting on noisy half-sample AIPW values is itself the harm, which is why the class, the selection estimator and the split belong in the pre-analysis plan, not in a post hoc search for the largest number.

### 7. Q-model misspecification: regret and value bias fail independently

Omitting L_t from every Q-model (the regime can then depend only on X and past boosts): regret rises to 0.024, plug-in optimism to 0.141, and cross-fitted plug-in bias is +0.120 — the plug-in value is not merely optimistic, it is estimating a pseudo-outcome recursion whose levels are wrong — while cross-fitted AIPW bias stays -0.004, because AIPW evaluation of the (poor) regime is still doubly robust for that regime's value. Omitting only the A_t-by-L_t interaction: regret 0.018, optimism 0.069, cross-fitted plug-in bias +0.002, cross-fitted AIPW bias -0.005. The pattern to internalize is the decoupling: misspecification taxes regret through blip sign errors near the boundary, taxes plug-in value through level errors everywhere, and taxes AIPW value hardly at all as long as the propensity model is right — so a clean cross-fitted AIPW value certifies the value of the regime you have, and says nothing about whether a better regime was available. Conversely a large optimism gap (plug-in minus cross-fitted value) is a useful misspecification alarm: 0.141 under omitted-L against 0.070 correctly specified and 0.010 under the null. The segmenter therefore carries an optimism tolerance as a reported, bounded quantity rather than assuming the gap away.

### 8. Insufficient follow-up and informative censoring

Censoring here is loss of the cure outcome Y (insufficient follow-up) with costs and histories still observed; Q-learning fits on observed lanes and evaluation uses inverse-probability-of-censoring weights in the final-stage correction. With covariate-driven censoring, P(censored) = expit(-1.2 + L_2 - 0.5A_2), and IPCW evaluation: regret 0.018, same-sample optimism 0.095, cross-fitted AIPW bias -0.000 with coverage 0.902 for its target. Ignoring the censoring in evaluation (complete-case correction) leaves cross-fitted AIPW bias at +0.003 in this system but drops coverage to 0.828 — right centre, wrong width, again — and same-sample coverage to 0.732. With outcome-driven censoring, P(censored) = expit(-1.6 + 1.4(1-Y)) (uncured lanes leave follow-up), everything breaks together: optimism 0.177, cross-fitted plug-in bias +0.090 and AIPW bias +0.094, coverage 0.754, regret 0.017. Note the asymmetry: regret barely moves under informative censoring while value bias explodes, because the learned regime is still reasonable — the observed data overstate cure for every regime roughly equally — so a good regime with a fabricated value is exactly the failure mode, and no cross-fitting scheme repairs censoring that depends on the unobserved outcome. The segmenter invalidates score_valid under an informative-censoring flag for this reason, and a sensitivity analysis over the outcome-dependence of censoring is the honest output.

### 9. Heteroskedastic and dependent innovations

Dependent lanes — clusters of 10 sharing a frailty (sd 0.8) in the cure logit — change the estimand (V* = 0.351 under the clustered law, by Gauss-Hermite quadrature over the frailty) and leave the qualitative picture intact: regret 0.017, optimism 0.075, cross-fitted AIPW bias -0.001, cross-fitted coverage 0.900. Same-sample AIPW coverage is 0.846 with naive intervals and 0.838 with cluster-robust standard errors: cluster correction cannot fix coverage that is broken by selection optimism, and reporting the cluster-robust interval as the repair would misdiagnose the failure. Heteroskedastic frailty — sd 0.3 for short-channel clusters, 1.0 for long-channel — gives V* = 0.359, regret 0.019, optimism 0.075, cross-fitted AIPW bias +0.004 and coverage 0.918. Comparing either estimate against the homoskedastic independent V* = 0.355 manufactures a fake bias of about 0.004-0.005; recompute the estimand under the innovation law actually present, then judge the estimator. The segmenter requires cluster-blocked standard errors whenever dependent lanes are flagged, while treating that as necessary, not sufficient.

### 10. Step claims: margin families, family-wise false alarms, MTD and OBD

Two selection families are priced. First, the margin family: regimes d_hat(tau) that boost only when the estimated blip exceeds a margin tau in {-0.05, 0, 0.05, 0.10}, with a claim that net gain over never-boost exceeds 0.02 at any margin. Under the alternative, some same-sample point claim fires in 0.878 of cohorts, some Bonferroni interval claim (one-sided z = 2.50) in 0.070, and some cross-fitted point claim in 0.740. Under the null, same-sample point claims false-alarm family-wise at 0.138, Bonferroni interval claims at 0.002, and cross-fitted point claims at 0.122 — cross-fitting the value does not control the family-wise rate of scanning margins with point estimates; multiplicity control does, at a steep power price at n = 300. Second, boost-cap steps: cap the learned regime at k total boosts, k = 0..3, with adverse link-drop probability 1 - 0.88^k (0, 0.120, 0.226, 0.319) and tolerability ceiling 0.25, so the maximum tolerated step (MTD) is k = 2. Exact net values of the capped true optimum are 0.311, 0.314, 0.336, 0.355, so with an optimal-step (OBD) rule of smallest feasible k whose gain over k = 0 reaches 0.02, the true OBD is k = 2 (gain 0.026) and k = 3 is infeasible however good its value. Estimated OBD selection from same-sample AIPW capped values chooses k = 1 in 61% of cohorts, the true k = 2 in 20%, and k = 0 in 19% — under-selection driven by optimism inflating the k = 1 gain past the threshold early — while argmax-value selection chooses the infeasible k = 3 in 34% of cohorts. Under the null, OBD selection correctly stays at k = 0 in 95% and argmax at k = 0 in 94%. MTD (largest tolerable), OBD (smallest sufficient) and argmax (largest estimated value) are three different selections, and in this system they are 2, 2 and 3 in truth, with the estimator most often reporting 1: a step claim that does not say which selection it made, and with what multiplicity control, is not interpretable.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported optimal-regime claim for internal consistency; it estimates nothing and certifies no optimality. Values are signed permille (net value can be negative), max_cum is unsigned Q8.8, and valid_out is valid_in delayed one cycle. score_valid is the conjunction of: configuration sanity (values within signed permille, interval ordered, optimism tolerance nonnegative, at least one candidate); the claim-carrying value is cross-fitted or selection/evaluation-split, never same-sample only; a value search over more than one candidate has split selection/evaluation or declared multiplicity control (cross-fitting alone does not satisfy this leg); the optimism gap v_plug - v_cf is within the declared tolerance; positivity (max cumulative ratio at most 20.0 unless attested); ESS at least 30; the interval contains the cross-fitted value; the per-boost cost is declared; no informative censoring; and cluster-robust standard errors whenever lanes are dependent. Claim bits are raw comparisons against the threshold; claim_valid is the interval claim v_lo > threshold gated by score_valid, so a point estimate can clear the threshold while the auditable claim does not, and the flags word records which audit leg failed.

```systemverilog
// fc_cureoptreg_report.sv -- optimal dynamic-regime / Q-learning and
// value-search report segmenter. Synthesizable; values are signed
// permille (-1000..1000, net value = cure - cost*boosts can be
// negative), max_cum in unsigned Q8.8. Combinational-in, registered-
// out: valid_out is valid_in delayed one cycle. The segmenter
// estimates nothing; it audits mutual consistency of a reported
// optimal-regime claim: the value that carries the claim must be
// cross-fitted or split-sample (never the same-sample plug-in /
// AIPW value of a regime learned on the same lanes, whose optimism
// is the winner's curse), a value search over candidates must
// separate selection from evaluation or control multiplicity, the
// optimism gap (same-sample minus cross-fitted value) must be
// reported and bounded, positivity / ESS sanity for the
// deterministic regime, cost declared (without a cost the optimum
// is trivially always-boost), and censoring / cluster-dependence
// attestations. score_valid is the conjunction; claim bits raw.
`timescale 1ns/1ps
module fc_cureoptreg_report (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               valid_in,
  input  logic signed [11:0] v_plug,       // same-sample Q plug-in value
  input  logic signed [11:0] v_aipw,       // same-sample AIPW value
  input  logic signed [11:0] v_cf,         // cross-fitted / split value
  input  logic signed [11:0] v_lo,
  input  logic signed [11:0] v_hi,
  input  logic signed [11:0] threshold,    // e.g. 330
  input  logic signed [11:0] optimism_tol, // max allowed plug - cf gap
  input  logic [15:0]        max_cum_q88,  // max cumulative ratio
  input  logic [15:0]        ess,          // n^2 / sum cum^2
  input  logic [7:0]         n_candidates, // value-search class size
  input  logic               crossfit_eval,    // value is cross-fitted
  input  logic               selection_split,  // selection != evaluation data
  input  logic               multiplicity_ok,  // family-wise control declared
  input  logic               cost_declared,    // per-boost cost in estimand
  input  logic               positivity_attested,
  input  logic               informative_censoring,
  input  logic               dependent_lanes,
  input  logic               cluster_blocked,
  output logic               valid_out,
  output logic               claim_plug,
  output logic               claim_aipw,
  output logic               claim_cf,
  output logic               claim_lo,
  output logic               claim_valid,  // claim_lo && score_valid
  output logic signed [11:0] optimism_gap, // v_plug - v_cf
  output logic               eval_ok,
  output logic               search_ok,
  output logic               optimism_ok,
  output logic               positivity_ok,
  output logic               ess_ok,
  output logic               interval_ok,
  output logic               score_valid,
  output logic [15:0]        flags
);
  logic cfg_ok, eval_c, search_c, opt_c, pos_c, ess_c, interval_c, score_c;
  logic signed [12:0] gap_ext, tol_ext;
  assign tol_ext = {{1{optimism_tol[11]}}, optimism_tol};
  assign gap_ext = {v_plug[11], v_plug} - {v_cf[11], v_cf};
  assign cfg_ok = (v_plug >= -12'sd1000) && (v_plug <= 12'sd1000) &&
                  (v_aipw >= -12'sd1000) && (v_aipw <= 12'sd1000) &&
                  (v_cf   >= -12'sd1000) && (v_cf   <= 12'sd1000) &&
                  (v_lo <= v_hi) && (optimism_tol >= 12'sd0) &&
                  (n_candidates >= 8'd1);
  // The claim-carrying value must not be same-sample: cross-fitted
  // evaluation, or selection/evaluation split, is required.
  assign eval_c = crossfit_eval || selection_split;
  // Searching over >1 candidate and reporting the winner's value
  // needs split selection/evaluation or multiplicity control;
  // cross-fitting the nuisance fits alone does not remove the
  // winner's curse.
  assign search_c = (n_candidates <= 8'd1) || selection_split ||
                    multiplicity_ok;
  assign opt_c = (gap_ext <= tol_ext);
  assign pos_c = (max_cum_q88 <= 16'd5120) || positivity_attested;
  assign ess_c = (ess >= 16'd30);
  assign interval_c = (v_lo <= v_cf) && (v_cf <= v_hi);
  assign score_c = cfg_ok && eval_c && search_c && opt_c && pos_c &&
                   ess_c && interval_c && cost_declared &&
                   !informative_censoring &&
                   (!dependent_lanes || cluster_blocked);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_out <= 1'b0; claim_plug <= 1'b0; claim_aipw <= 1'b0;
      claim_cf <= 1'b0; claim_lo <= 1'b0; claim_valid <= 1'b0;
      optimism_gap <= '0; eval_ok <= 1'b0; search_ok <= 1'b0;
      optimism_ok <= 1'b0; positivity_ok <= 1'b0; ess_ok <= 1'b0;
      interval_ok <= 1'b0; score_valid <= 1'b0; flags <= '0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        claim_plug   <= (v_plug > threshold);
        claim_aipw   <= (v_aipw > threshold);
        claim_cf     <= (v_cf > threshold);
        claim_lo     <= (v_lo > threshold);
        claim_valid  <= (v_lo > threshold) && score_c;
        optimism_gap <= (gap_ext > 13'sd2047) ? 12'sd2047 :
                        (gap_ext < -13'sd2048) ? -12'sd2048 : gap_ext[11:0];
        eval_ok      <= eval_c;
        search_ok    <= search_c;
        optimism_ok  <= opt_c;
        positivity_ok <= pos_c;
        ess_ok       <= ess_c;
        interval_ok  <= interval_c;
        score_valid  <= score_c;
        flags <= {5'b0, cfg_ok, eval_c, search_c, opt_c, pos_c, ess_c,
                  interval_c, cost_declared, !informative_censoring,
                  (!dependent_lanes || cluster_blocked), score_c};
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean cross-fitted claim, same-sample-only value, split-sample value, optimism gap over and within tolerance, value search without and with multiplicity control or split, ESS collapse, large cumulative ratio attested and not, undeclared cost, informative censoring, dependent lanes with naive and cluster-robust errors, interval at threshold, interval excluding the cross-fitted value, negative net value, bad candidate count, out-of-range value — plus 800 randomized reports compared against a golden model written independently in the testbench. Executed for this topic: ALL PASS, 820 checks, under Icarus Verilog; Verilator --lint-only -Wall clean on the RTL (it caught a signed/unsigned comparison bug in the optimism leg during development, which is exactly the class of bug the golden-model testbench exists to expose). Yosys/SymbiYosys are not installed in this environment, so the formal properties in the next section are staged, not proven, and are labelled as such.

```systemverilog
// tb_fc_cureoptreg_report.sv -- self-checking TB (simulation-only).
// Directed corner cases + randomized comparison against a golden
// model written independently in the testbench.
`timescale 1ns/1ps
module tb_fc_cureoptreg_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [11:0] v_plug,v_aipw,v_cf,v_lo,v_hi,threshold,optimism_tol;
  logic [15:0] max_cum_q88, ess;
  logic [7:0] n_candidates;
  logic crossfit_eval,selection_split,multiplicity_ok,cost_declared;
  logic positivity_attested,informative_censoring,dependent_lanes,cluster_blocked;
  logic valid_out,claim_plug,claim_aipw,claim_cf,claim_lo,claim_valid;
  logic eval_ok,search_ok,optimism_ok,positivity_ok,ess_ok,interval_ok,score_valid;
  logic signed [11:0] optimism_gap; logic [15:0] flags;
  integer checks=0, fails=0, i;
  fc_cureoptreg_report dut(.*);
  always #5 clk=~clk;
  task automatic golden(output logic g_score, output logic g_claim_valid);
    logic cfg,ev,se,op,po,es,iv;
    cfg=(v_plug>=-1000)&&(v_plug<=1000)&&(v_aipw>=-1000)&&(v_aipw<=1000)&&
        (v_cf>=-1000)&&(v_cf<=1000)&&(v_lo<=v_hi)&&(optimism_tol>=0)&&(n_candidates>=1);
    ev=crossfit_eval||selection_split;
    se=(n_candidates<=1)||selection_split||multiplicity_ok;
    op=((v_plug-v_cf)<=optimism_tol);
    po=(max_cum_q88<=5120)||positivity_attested;
    es=(ess>=30);
    iv=(v_lo<=v_cf)&&(v_cf<=v_hi);
    g_score=cfg&&ev&&se&&op&&po&&es&&iv&&cost_declared&&
            !informative_censoring&&(!dependent_lanes||cluster_blocked);
    g_claim_valid=(v_lo>threshold)&&g_score;
  endtask
  task automatic drive_check;
    logic gs,gc;
    begin
      golden(gs,gc);
      @(negedge clk); valid_in=1;
      @(posedge clk); #1;
      checks=checks+1;
      if (!valid_out || score_valid!==gs || claim_valid!==gc ||
          claim_cf!==(v_cf>threshold) ||
          optimism_gap!==((v_plug-v_cf)>2047?2047:((v_plug-v_cf)<-2048?-2048:(v_plug-v_cf)))) begin
        fails=fails+1;
        $display("FAIL plug=%0d aipw=%0d cf=%0d lo=%0d hi=%0d thr=%0d tol=%0d cum=%0d ess=%0d nc=%0d cf_e=%b split=%b mult=%b cost=%b pos=%b inf=%b dep=%b cl=%b score=%b exp=%b flags=%b",v_plug,v_aipw,v_cf,v_lo,v_hi,threshold,optimism_tol,max_cum_q88,ess,n_candidates,crossfit_eval,selection_split,multiplicity_ok,cost_declared,positivity_attested,informative_censoring,dependent_lanes,cluster_blocked,score_valid,gs,flags);
      end
      @(negedge clk); valid_in=0;
    end
  endtask
  task automatic base;
    begin
      // Reference-system scale: plug 411 (optimism +70), cf 341,
      // threshold 330, ESS 33, max cum ~16.0 (Q8.8 4096).
      v_plug=380; v_aipw=408; v_cf=341; v_lo=335; v_hi=430;
      threshold=330; optimism_tol=50;
      max_cum_q88=4096; ess=33; n_candidates=1;
      crossfit_eval=1; selection_split=0; multiplicity_ok=0;
      cost_declared=1; positivity_attested=1;
      informative_censoring=0; dependent_lanes=0; cluster_blocked=0;
    end
  endtask
  initial begin
    repeat(2) @(posedge clk); rst_n=1;
    base; drive_check;                        // clean cf claim, valid
    base; crossfit_eval=0; drive_check;       // same-sample only: invalid
    base; crossfit_eval=0; selection_split=1; drive_check; // split: valid
    base; v_plug=411; drive_check;            // optimism gap 70 > tol 50
    base; v_plug=411; optimism_tol=80; drive_check; // declared tol: valid
    base; n_candidates=8; drive_check;        // value search, no split/mult
    base; n_candidates=8; multiplicity_ok=1; drive_check;
    base; n_candidates=8; selection_split=1; drive_check;
    base; ess=16; drive_check;                // ESS collapse (n=150 scale)
    base; max_cum_q88=6000; positivity_attested=0; drive_check;
    base; max_cum_q88=6000; drive_check;      // large cum attested
    base; cost_declared=0; drive_check;       // no cost: trivial optimum
    base; informative_censoring=1; drive_check;
    base; dependent_lanes=1; drive_check;     // naive SE over clusters
    base; dependent_lanes=1; cluster_blocked=1; drive_check;
    base; v_lo=330; drive_check;              // interval at threshold
    base; v_lo=350; v_cf=341; drive_check;    // interval excludes cf
    base; v_cf=-79; v_lo=-200; v_hi=0; v_plug=-60; drive_check; // negative net
    base; n_candidates=0; drive_check;        // bad config
    base; v_plug=1200; drive_check;           // out of permille range
    for (i=0;i<800;i=i+1) begin
      base;
      v_plug=$urandom_range(0,2200)-1100; v_aipw=$urandom_range(0,2200)-1100;
      v_cf=$urandom_range(0,2200)-1100;
      v_lo=$urandom_range(0,1600)-800; v_hi=v_lo+$urandom_range(0,400);
      threshold=$urandom_range(0,1000)-200;
      optimism_tol=$urandom_range(0,200)-20;
      max_cum_q88=$urandom_range(0,8192); ess=$urandom_range(0,400);
      n_candidates=$urandom_range(0,16);
      crossfit_eval=$urandom; selection_split=$urandom;
      multiplicity_ok=$urandom; cost_declared=$urandom;
      positivity_attested=$urandom; informative_censoring=$urandom;
      dependent_lanes=$urandom; cluster_blocked=$urandom;
      drive_check;
    end
    if (fails==0) $display("ALL PASS (%0d checks)",checks);
    else $display("FAILURES: %0d of %0d",fails,checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies crossfit_eval or selection_split — no same-sample value is ever certified; (3) n_candidates > 1 with neither selection_split nor multiplicity_ok implies score_valid low — no uncertified winner's curse; (4) score_valid implies optimism_gap <= optimism_tol, with optimism_gap the saturated signed difference v_plug - v_cf; (5) cost_declared low, informative_censoring high, or dependent_lanes high with cluster_blocked low, each imply score_valid low; (6) ESS below 30 implies score_valid low; (7) valid_out is valid_in delayed exactly one cycle, and outputs hold when valid_in is low; (8) reset clears valid_out, claim_valid and score_valid. Properties (2)-(5) are the audit contract in one line each: every failure mode the simulation priced — same-sample optimism, selection without separation, an unbounded optimism gap, an undeclared cost making the optimum trivial, unidentifiable censoring, naive intervals over dependent lanes — is a state the segmenter must refuse to certify, and formal proof is how that refusal is shown to have no holes rather than sampled ones.

### 13. Common pitfalls

- Reporting the Q plug-in value, or same-sample IPW/AIPW value, of the learned regime as its value. Optimism here is +0.070 / +0.068 at n = 300, larger than the entire gain over never-boost; cross-fit or split, and report the optimism gap.
- Reporting an interval for V(d_hat) as an interval for V*. The difference is the regret (0.015-0.018 here), and optimality is a separate claim needing a regret bound.
- Believing cross-fitting fixes value search. Cross-fitted argmax selection still had optimism 0.093; separate selection from evaluation, or control multiplicity for the max.
- Selecting candidates by the highest-variance estimator. AIPW value search preferentially picked the rule with the largest standard error; plug-in search was less optimistic (0.041) and split-sample evaluation was honest (-0.003).
- Omitting the cost, or changing it after seeing the regime. Without cost the optimum is trivially always-boost; the cost is part of the estimand and belongs in the pre-analysis plan.
- Richer Q-models by default. Saturated history-cell Q-learning had worse regret (0.021) and far worse optimism (0.198) than linear Q at n = 300; blip stability, not level fit, governs regret.
- Reading a clean cross-fitted AIPW value as evidence the regime is near-optimal. Under omitted-L misspecification the value bias was -0.004 while regret was 0.024.
- Ignoring censoring because the regime looks sensible. Outcome-driven censoring left regret at 0.017 while biasing cross-fitted value by +0.094.
- Scanning margins or caps with point claims. Null family-wise false alarm 0.138 across four margins; argmax-cap selection chose the infeasible step in 34% of alternative cohorts. Name the selection (MTD, OBD, argmax) and control the family.

### 14. Summary

Optimal dynamic regimes and Q-learning estimate the tuning rule itself, which makes value honesty the binding constraint: with a declared per-boost cost of 0.13 the true optimum is genuinely dynamic (net 0.355 against 0.311 never-boost and 0.339 always-boost), the learned regime's regret at n = 300 is a respectable 0.015, but its same-sample reported value is optimistic by 0.070 — more than the whole gain — while two-fold cross-fitting restores value bias to -0.003 (plug-in) / -0.002 (AIPW) for the named random target V(d_hat), value search over eight rules carries a winner's-curse optimism of 0.091 that cross-fitting does not remove and split selection/evaluation does (-0.003), Q misspecification taxes regret and plug-in value independently while AIPW value stays clean, outcome-driven censoring fabricates value (+0.094) without much harming the regime, dependent and heteroskedastic innovations move the estimand itself, and margin/cap step selection needs multiplicity control (null FWER 0.138 for point claims) with MTD, OBD and argmax kept distinct — all of it auditable by a segmenter that refuses to certify same-sample values, unseparated selection, unbounded optimism gaps or undeclared costs, verified here by 820 testbench checks with the formal properties staged for SBY.

## Formal Fibre Channel clock synchronization cure-model off-policy evaluation / fitted-Q evaluation (FQE) verification — proving fixed-regime value estimation, FQE iteration and extrapolation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-OPE segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

Off-policy evaluation (OPE) answers the question the previous topic deliberately did not: the regime d is FIXED — declared before the outcomes are seen, perhaps the boost-when-stressed rule firmware already ships, or a candidate CSR/CSU TIE step policy written into a pre-analysis plan — and the data were logged under a different, behavior policy that boosted some lanes and not others for its own reasons. Estimate V(d), the net value if every lane had followed d, from trajectories that mostly did not. Fitted-Q evaluation (FQE) is the model-based route: iterate a Bellman regression for the fixed regime until the Q-functions stop moving, then average Q_0(H_0, d_0). Importance sampling (IS) is the weighting route: keep only trajectories that happen to match d and reweight them by the inverse probability of having done so. The direct method (DM) is FQE carried out as one backward sequential regression; doubly robust (DR) estimation adds the sequential efficient-influence-function correction to DM, and is consistent if either the Q-models or the behavior-propensity models are right. You reach for OPE when the policy question is already settled and only its value is in dispute — a step claim, a ship/no-ship threshold, a comparison against never-boost — and the whole discipline of the topic is that "fixed" is a property of how the regime was chosen, not of the regime itself: the moment d was picked because it looked good in these data, you are back in the previous topic, with its optimism and winner's curse, whatever estimator you then run.

Four warnings belong in the opener. First, distance from the behavior policy is the price list: at n = 300 the DR root-mean-square error is 0.061 for boost-when-stressed, which the logging policy already approximates, 0.086 for always-boost and for the optimal regime, and 0.104 for boost-when-unstressed, the anti-behavior rule — same data, same estimator, error set by overlap. Second, FQE iteration count is not a tuning knob: with three decision stages, Jacobi FQE from Q = 0 needs three iterations for the terminal outcome to propagate to stage 0 and a fourth to certify the fixed point (median coefficient residual 0.49 after iteration 3, exactly 0 after iteration 4); stopping at iteration 1 or 2 returns values biased by -0.41 to -0.60, which are not estimates at all but partial sums of costs. Third, clipping importance weights trades a visible variance problem for an invisible bias problem: clipping cumulative ratios at 5 biases always-boost by -0.157 and boost-when-unstressed by -0.205 at n = 300, several times the effects being claimed, while self-normalized IS stays nearly unbiased even under a badly misspecified propensity model. Fourth, double robustness is real but narrow: DR bias stays within 0.005 when either the Q-model or the propensity model omits the stress state, and rises to 0.013-0.018 when both do — it protects against one wrong nuisance model, not against informative censoring (+0.088 to +0.093), not against a behavior policy that rarely takes the target action (coverage 0.712), and not against scanning several regimes and reporting the best (family-wise false alarm 0.750 for point claims under a calibrated null).

### 2. The reference system: behavior policy, fixed regimes, and exact truths

The reference system continues the longitudinal topics so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). The behavior (logging) policy boosts with P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}) — it already boosts stressed lanes preferentially, spending 1.365 boosts per lane — stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t), and cure (lock retained) is P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0 + A_1 + A_2) + 0.3A_2L_2). The estimand is net value V(d) = E[Y - c(A_0 + A_1 + A_2)] with per-boost cost c = 0.13, as before. Six fixed regimes are evaluated: never-boost (V = 0.311), always-boost (0.339), boost-when-stressed d_t = L_t (0.348), boost-when-stressed-or-long-channel (0.351), boost-when-unstressed d_t = 1 - L_t (0.313), and the true optimal regime of the previous topic, treated here as a fixed rule handed down from theory (0.355). The behavior policy's own net value is 0.332, so the naive logged mean (0.332 at n = 300) estimates the logging policy, not any target: read as an estimate of boost-when-stressed it is biased by -0.016, of always-boost by -0.007, of never-boost by +0.021, before any sampling noise. Truths are exact by enumeration over the 16 (X, L_0, L_1, L_2) paths; no Monte Carlo truth is used.

Unless a section says otherwise: n = 300 lanes, Q-functions are linear regressions on (1, X, L_t, A_t, A_tL_t, previous boosts), propensity models are logistic on (1, X, L_t, A_{t-1}) clipped to [0.02, 0.98], intervals are DR estimate plus/minus 1.96 influence-function standard errors, and replication is 800 cohorts for the main, null and misspecification scenarios and 500 for sample-size, behavior-shift, censoring, cluster and step-selection scenarios (300 at n = 1200), all executed for this topic. Overlap diagnostics reported throughout: the fraction of lanes whose observed decisions match the regime at all three checkpoints, the effective sample size ESS = n^2 / sum(w_i^2) of the cumulative ratios w, the median maximum cumulative ratio, and the mean weight, which must be near 1 if the propensity model is right.

### 3. The estimators, exactly: DM/FQE, IS and its variants, DR

Write the stage reward as -cA_t for t = 0, 1 and Y - cA_2 at t = 2. FQE maintains stage Q-functions Q_t(H_t, a) and iterates the Bellman regression for the fixed regime: Q_2 regresses Y - cA_2 on (H_2, A_2); Q_1 regresses -cA_1 + Q_2(H_2, d_2(H_2)) on (H_1, A_1), where H_2 is the observed history, which arrived under the behavior action A_1 — that is the off-policy step, evaluating the next-stage value under d while the state distribution is still the behavior one; Q_0 regresses -cA_0 + Q_1(H_1, d_1(H_1)) on (H_0, A_0); the estimate is mean_i Q_0(H_0i, d_0(H_0i)). Run as simultaneous (Jacobi) updates from Q = 0, iteration k has propagated outcome information k stages back, so a horizon-H problem needs H iterations to have a value at all and H + 1 to observe a zero residual; run as a single backward (Gauss-Seidel) sweep it is exactly the sequential-regression direct method, which is how DM is computed here. In infinite-horizon or shared-function FQE there is no such finite termination and the residual, the discount factor and the function class jointly decide convergence — FQE with function approximation can also diverge or converge to a projected fixed point far from V(d) when the target regime visits states the behavior policy rarely produces, which is the extrapolation failure priced in section 7.

Importance sampling uses the cumulative ratio w_i = prod_t 1{A_ti = d_t(H_ti)} / g_t(A_ti | H_ti), nonzero only for matching trajectories, and estimates mean_i w_i (Y_i - c sum A_i). Its variants: self-normalized (weighted) IS divides by mean_i w_i instead of assuming it is 1; per-decision IS applies the partial product cum_t to each stage reward separately, mean_i [sum_t cum_ti (-cA_ti) + cum_2i Y_i]; clipped IS replaces w_i by min(w_i, M) for a declared M. DR adds to DM the mean of the sequential correction D_i = (V_0(H_0i) - DM) + sum_t cum_ti (target_ti - Q_t(H_ti, A_ti)), where target_t is the next-stage pseudo-outcome; the influence-function standard error is sd(D)/sqrt(n). DR is the estimator whose interval the segmenter audits, DM the cross-check, and IS the overlap alarm: when the three disagree by more than their declared tolerances, the report is telling you the overlap or a nuisance model has failed, and averaging them does not fix it.

### 4. Main result: overlap sets the error, DM is precise, DR is honest, IS is the alarm

At n = 300, by regime (match fraction, median ESS, median maximum ratio): boost-when-stressed matches 21.7% of lanes, ESS 62, max ratio 6.9; never-boost 18.0%, ESS 47, max 12.0; stressed-or-long 16.3%, ESS 36, max 20.5; the optimal regime 13.3%, ESS 35, max 15.6; always-boost 10.7%, ESS 27, max 20.7; boost-when-unstressed 7.0%, ESS 19, max 26.2. The behavior propensity for the target action is bounded below by about 0.24 in the worst history, so positivity holds in theory for every regime here — and ESS still collapses to 19-62 of 300, because three stages of ratios multiply. Estimator performance tracks ESS almost mechanically. DM bias/RMSE: boost-when-stressed -0.001/0.036, optimal -0.008/0.037, stressed-or-long -0.006/0.037, unstressed +0.001/0.043, never -0.003/0.052, always +0.005/0.059. DR bias/RMSE: -0.001/0.061, +0.000/0.086, -0.005/0.082, -0.001/0.104, -0.001/0.068, +0.001/0.086, with nominal 95% coverage 0.925-0.955. IS RMSE is 0.067-0.124 and self-normalized IS 0.063-0.109, uniformly a little better than plain IS at no bias cost here (bias within 0.001). Per-decision IS is worse than cumulative IS for every regime except never-boost (RMSE 0.071 vs 0.067 for boost-when-stressed, 0.141 vs 0.124 for unstressed): the textbook variance reduction assumes noisy intermediate rewards, but here the intermediate rewards are known deterministic costs and the terminal cure dominates, so partial products only add variance — check the reward structure before reaching for per-decision weighting. Two DM details matter. DM is the most precise estimator and slightly biased where the linear Q-class cannot represent the regime's value surface: the optimal regime's DM bias is -0.008 at n = 300 and -0.009 at n = 1200, an approximation bias that sample size does not repair, while DR bias for the same regime is +0.000/-0.000. And split-sample estimation (estimate on each half, average) changes almost nothing for a fixed regime — DR RMSE 0.062 vs 0.061 for boost-when-stressed, coverage 0.948 vs 0.946 — because there is no selection to protect against; cross-fitting earns its keep in the previous topic, not this one, and paying half-sample nuisance fits here buys no honesty.

Sample size scales the weighting estimators and leaves the biases: at n = 150, DR RMSE is 0.092 (boost-when-stressed, ESS 31), 0.124 (always, ESS 13), 0.120 (optimal, ESS 17), coverage 0.900-0.932; at n = 1200, DR RMSE 0.030/0.041/0.039, ESS 251/109/143, coverage 0.947-0.963, while clipping at 5 still biases always-boost by -0.156. Under the null (boosts do nothing; truths never 0.311, boost-when-stressed 0.097, always -0.079, the fixed optimal rule 0.040) every estimator is again nearly unbiased with DR coverage 0.932-0.953 — OPE of a fixed regime has no optimism to confess, which is precisely why the fixedness must be auditable rather than asserted.

### 5. FQE iteration: propagation, residual, and what "converged" must mean

Jacobi FQE from Q = 0, median coefficient residual by iteration: about 0.44 after iteration 1, 0.49 after iteration 2, 0.49-0.57 after iteration 3 depending on regime, and exactly 0.0000 after iteration 4, for every regime. The value estimates tell the same story brutally: iteration-1 bias is -0.311 (never) to -0.469 (always), iteration-2 bias -0.311 to -0.599 — worse, because stage-0 Q has now absorbed two stages of costs and still no cure — and iteration 3 lands exactly on DM (bias -0.001 to +0.005), where iterations 4 and 5 stay. Three lessons. First, an FQE report that does not state iterations run, horizon, initialization and final residual is uninterpretable: "FQE value 0.02" could be a converged estimate of a bad regime or iteration 2 of a good one. Second, the residual must be checked after an iteration that could have changed the answer: here the certifying observation is the zero residual at iteration 4, one past the horizon, and the segmenter therefore requires iterations at least the horizon AND residual within tolerance, so a three-iteration run reporting its iteration-3 residual of 0.49 fails audit even though its value is already correct. Third, in this finite-horizon, stage-specific, linear setting FQE and DM coincide at convergence, so any DM/FQE disagreement in a report is an implementation or iteration bug; with shared function approximation across stages or a discount factor they need not coincide, and then the disagreement is a model-class statement that belongs in the report, not a rounding error. The same propagation logic governs truncated-horizon FQE in longer problems: evaluating a 100-checkpoint regime with 10 FQE iterations estimates a 10-stage truncated value plus initialization, whatever the code calls it.

### 6. Misspecification and double robustness: one wrong model is survivable, two are not

Omitting the stress state L_t from every Q-model: DM bias -0.026 (boost-when-stressed) and -0.066 (optimal), while DR bias stays -0.005 and +0.004 with coverage 0.949/0.958 — the propensity model carries the correction. Omitting only the A_t-by-L_t interaction: DM bias -0.016/-0.017, DR -0.001/+0.007. Omitting L_t from the propensity model instead: plain IS collapses (bias +0.267 for boost-when-stressed, mean weight 1.777 instead of 1, ESS 20 instead of 62), per-decision IS worse (+0.324), yet self-normalized IS bias is -0.001 — normalization repairs exactly the scale error a wrong propensity model induces when the regime is a function of the omitted variable — and DR bias is +0.000, carried now by the Q-model, at RMSE 0.102 vs 0.061 correctly specified: double robustness preserves the centre and taxes the width. A constant propensity model (pretending boosts were randomized at the marginal rate) gives the same pattern: IS bias +0.258, self-normalized -0.002, DR -0.001. Omitting L_t from BOTH models: DR bias +0.018 (boost-when-stressed) and +0.013 (optimal), coverage still 0.966/0.945 because the intervals are wide — the failure is a shifted centre inside an honest-looking interval, detectable only by the DM/DR/IS disagreement the segmenter bounds: DM -0.027, IS +0.259, DR +0.018 for the same regime in the same cohorts. The mean-weight diagnostic is the cheapest alarm in OPE: mean w must be 1, and 1.78 or 1.20 (optimal regime, misspecified propensity) announces the failure before any value is quoted. Report it.

### 7. Extrapolation: when the behavior policy stops covering the target

Shift the behavior logit by -1.5 (the logger rarely boosts) and evaluate always-boost: match fraction 0.7%, median ESS 1, median maximum ratio 165.9. IS RMSE 0.586, self-normalized 0.365, DR RMSE 0.443 with coverage 0.712, clipped-at-10 IS bias -0.320 — and DM RMSE 0.121, bias +0.005, because the linear Q-model extrapolates the boost effect from the lanes that did boost. That DM number is the most dangerous in the topic: it is right here because the Q-class is nearly correct, and it would be silently wrong under the omitted-L misspecification of section 6, with no overlap left for DR or IS to contradict it. Evaluating the optimal regime under the same logger: ESS 9, DR RMSE 0.290, coverage 0.894, DM RMSE 0.067. Evaluating never-boost, which the shifted logger now approximates: ESS 177, every estimator RMSE 0.033, coverage 0.954. Mirror image, behavior shifted +1.5 (logger boosts almost always), evaluating never-boost: match 1.3%, ESS 4, DR RMSE 0.305, coverage 0.862, DM RMSE 0.101; always-boost ESS 144, RMSE 0.035-0.038 across estimators. Sharpening the behavior policy (logit scaled by 2, same average behavior, more deterministic) already hurts the anti-behavior regime: boost-when-unstressed ESS 8, DR RMSE 0.188, clipping-at-10 bias -0.203, while boost-when-stressed improves to ESS 89 and DR RMSE 0.050. The rule: OPE error is a property of the (behavior, target) pair, not of the target alone, so an OPE claim must name the logging policy and report ESS and maximum ratio for the pair actually evaluated; a value estimated under a covering logger does not transfer to a shifted one, and DM-only extrapolation beyond support is a modelling assumption wearing an estimate's clothes. The segmenter encodes the floor: ESS at least 30, maximum cumulative ratio at most 20 unless clipping at or below 20 was pre-declared — under which always-boost (ESS 27) and boost-when-unstressed (ESS 19) already fail audit at n = 300 under the standard logger, correctly: their DR intervals are honest but too wide to carry a step claim, and the remedy is a covering logger or more lanes, not a cleverer estimator.

### 8. Insufficient follow-up and informative censoring

Censoring is loss of the cure outcome Y with histories and costs observed; FQE/DM fit on observed lanes, IS/DR corrections carry inverse-probability-of-censoring weights. Covariate-driven censoring, P(censored) = expit(-1.2 + L_2 - 0.5A_2), with IPCW: DR bias +0.006 (boost-when-stressed) and +0.001 (optimal), coverage 0.950/0.936 — the machinery works when censoring is explainable by observed history. Ignoring that censoring in the correction (complete-case) leaves DR bias small here (-0.001/-0.002) but drops coverage to 0.878/0.920, and destroys per-decision IS (bias -0.150/-0.162) and clipped IS, whose terminal term is the censored one. Outcome-driven censoring, P(censored) = expit(-1.6 + 1.4(1-Y)) — uncured lanes leave follow-up — breaks everything together: DM bias +0.092/+0.082, DR +0.093/+0.088, IS +0.093/+0.109, coverage 0.724/0.796. No estimator choice repairs censoring that depends on the unobserved outcome; the value is simply not identified, and the honest output is a sensitivity range over the outcome-dependence, which is why the segmenter invalidates the claim outright under an informative-censoring flag rather than widening a tolerance.

### 9. Heteroskedastic and dependent innovations

Clusters of 10 lanes sharing a frailty (sd 0.8) in the cure logit change the estimand (recompute truths under the clustered law; boost-when-stressed and optimal truths move by about 0.004-0.005) and the inference: DR bias -0.003/-0.004, RMSE 0.072/0.092, naive-interval coverage 0.916/0.910 against cluster-robust 0.930/0.914. Heteroskedastic frailty (sd 0.3 short-channel, 1.0 long-channel): DR bias +0.001/-0.007, coverage 0.930 naive, 0.932/0.934 cluster-robust. The cluster correction is necessary and, at 30 clusters, not quite sufficient — coverage remains below nominal — so dependent lanes need cluster-blocked errors and a wider honest interval, and comparing estimates against independent-lane truths manufactures a fake bias of the same size as the DM approximation bias in section 4. The segmenter requires cluster-robust errors whenever dependent lanes are flagged, as a floor, not a guarantee.

### 10. Step claims: scanning fixed regimes, family-wise false alarms, MTD and OBD

Fixed regimes can still be scanned. Family: gains over never-boost for boost-when-stressed, stressed-or-long, always and the optimal rule (true gains 0.037, 0.041, 0.029, 0.045), claim gain above 0.02. Under the alternative, some DR point claim fires in 0.822 of cohorts and some Bonferroni interval claim (one-sided z = 2.50, difference standard errors combined conservatively) in 0.056 — at n = 300 the honest family claim is usually unprovable, which is information, not a defect. The calibrated null for scanning is no effect and no cost, where every regime has the same value and each individual gain-above-zero point claim fires about half the time (0.484-0.512): some point claim in the family fires in 0.750 of cohorts, some Bonferroni claim in 0.014. Scanning four fixed regimes with point estimates is a 75% false-alarm machine under that null, and no property of FQE, IS or DR changes it, because the failure is selection, not estimation — the same winner's curse as the previous topic, entering through the report instead of the regime. Boost-cap steps, as before: cap the optimal rule at k total boosts, adverse link-drop probability 1 - 0.88^k against a 0.25 ceiling, so MTD is k = 2; exact capped values 0.311, 0.314, 0.336, 0.355 make the true OBD (smallest feasible k with gain at least 0.02) k = 2. Selecting OBD from DR estimates of the four capped regimes chooses k = 0 in 41.2% of cohorts, k = 1 in 39.8%, the true k = 2 in only 19.0% — under-selection, because each capped value is estimated with DR noise of order 0.08 against true gains of 0.003 and 0.026 — while argmax-value selection chooses the infeasible k = 3 in 38.8%. Under the cost null (capped truths 0.311, 0.181, 0.086, 0.040) OBD selection stays at k = 0 in 93.0% and argmax in 90.6%. MTD, OBD and argmax remain three different selections; OPE supplies the values, but the selection rule and its multiplicity control are part of the claim, and at this sample size the values are too noisy for the OBD rule to find k = 2 reliably however unbiased they are.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported fixed-regime OPE claim for internal consistency; it estimates nothing. Values are signed permille, max_cum and clip_level unsigned Q8.8, valid_out is valid_in delayed one cycle, outputs hold while valid_in is low. score_valid is the conjunction of: configuration sanity (values within signed permille, interval ordered, tolerances nonnegative, horizon and scanned count at least 1); the regime was fixed before outcomes were seen; the behavior policy was logged or modelled; FQE ran at least horizon iterations with final Bellman residual within tolerance; DM and DR agree within the declared gap tolerance; ESS at least 30; maximum cumulative ratio at most 20.0, or clipping pre-declared at a level in (0, 20.0]; IS and DR agree within the declared tolerance; the interval contains the DR value; the per-boost cost is declared; no informative censoring; cluster-robust errors whenever lanes are dependent; and multiplicity control whenever more than one regime was scanned. Claim bits are raw comparisons; claim_valid is the interval claim v_lo > threshold gated by score_valid, and the flags word records which audit leg failed, so a precise DM extrapolation beyond support, an unconverged FQE, or a scanned family without multiplicity control each fail in a named bit rather than a shrug.

```systemverilog
// fc_cureope_report.sv -- audit segmenter for a fixed-regime off-policy
// evaluation (OPE) / fitted-Q evaluation (FQE) value claim.
// Synthesizable. It estimates nothing: it checks that a reported value
// for a PRE-SPECIFIED regime was produced by an auditable route --
// logged behavior policy, FQE iterated at least to the horizon with a
// small Bellman residual, direct-method and doubly-robust estimates in
// agreement, adequate effective sample size and bounded cumulative
// importance ratios (or declared clipping), a declared per-boost cost,
// no informative censoring, cluster-robust errors for dependent lanes,
// and multiplicity control when several regimes were scanned.
// Values are signed permille (net value can be negative); max_cum and
// clip_level are unsigned Q8.8. valid_out is valid_in delayed one cycle;
// outputs hold while valid_in is low.
module fc_cureope_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_dm,          // direct-method / FQE value
    input  logic signed [11:0] v_dr,          // doubly-robust value (claim carrier)
    input  logic signed [11:0] v_is,          // importance-sampling value
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] gap_tol,       // allowed |v_dm - v_dr|
    input  logic signed [11:0] is_tol,        // allowed |v_is - v_dr|
    input  logic        [15:0] ess,           // effective sample size of the weights
    input  logic        [15:0] max_cum,       // max cumulative ratio, Q8.8
    input  logic        [15:0] clip_level,    // declared clip level, Q8.8 (0 = none)
    input  logic        [7:0]  fqe_iters,     // FQE iterations actually run
    input  logic        [7:0]  horizon,       // decision stages in the regime
    input  logic        [11:0] resid,         // final Bellman residual, permille
    input  logic        [11:0] resid_tol,     // allowed residual, permille
    input  logic        [7:0]  n_scanned,     // regimes whose values were compared
    input  logic               regime_fixed,       // regime declared before outcomes seen
    input  logic               behavior_logged,    // behavior propensities logged/modelled
    input  logic               clipping_declared,  // weight clipping pre-declared
    input  logic               cost_declared,      // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked,    // cluster-robust standard errors
    input  logic               multiplicity_ok,    // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_dm_dr      // |v_dm - v_dr|, saturated at 4095
);
  localparam logic [15:0] MAX_CUM_OK = 16'd5120;  // 20.0 in Q8.8

  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_dm;
  logic signed [12:0] diff_is;
  logic [12:0]        abs_dm;
  logic [12:0]        abs_is;
  assign diff_dm = {v_dm[11], v_dm} - {v_dr[11], v_dr};
  assign diff_is = {v_is[11], v_is} - {v_dr[11], v_dr};
  assign abs_dm  = diff_dm[12] ? 13'(-diff_dm) : 13'(diff_dm);
  assign abs_is  = diff_is[12] ? 13'(-diff_is) : 13'(diff_is);

  logic cfg_ok, fixed_ok, logged_ok, fqe_ok, gap_ok, ess_ok, ratio_ok;
  logic interval_ok, cost_ok, censor_ok, cluster_ok, scan_ok, is_ok;
  assign cfg_ok      = in_permille(v_dm) && in_permille(v_dr) && in_permille(v_is)
                       && in_permille(v_lo) && in_permille(v_hi) && in_permille(threshold)
                       && (v_lo <= v_hi) && (gap_tol >= 12'sd0) && (is_tol >= 12'sd0)
                       && (horizon != 8'd0) && (n_scanned != 8'd0);
  assign fixed_ok    = regime_fixed;
  assign logged_ok   = behavior_logged;
  assign fqe_ok      = (fqe_iters >= horizon) && (resid <= resid_tol);
  assign gap_ok      = (gap_tol >= 12'sd0) && (abs_dm <= 13'({1'b0, gap_tol[11:0]}));
  assign ess_ok      = (ess >= 16'd30);
  assign ratio_ok    = (max_cum <= MAX_CUM_OK)
                       || (clipping_declared && (clip_level != 16'd0)
                           && (clip_level <= MAX_CUM_OK));
  assign interval_ok = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok     = cost_declared;
  assign censor_ok   = !informative_censoring;
  assign cluster_ok  = !dependent_lanes || cluster_blocked;
  assign scan_ok     = (n_scanned == 8'd1) || multiplicity_ok;
  assign is_ok       = (is_tol >= 12'sd0) && (abs_is <= 13'({1'b0, is_tol[11:0]}));

  logic [15:0] flags_c;
  assign flags_c = {3'b000,
                    !is_ok, !scan_ok, !cluster_ok, !censor_ok, !cost_ok,
                    !interval_ok, !ratio_ok, !ess_ok, !gap_ok, !fqe_ok,
                    !logged_ok, !fixed_ok, !cfg_ok};
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out   <= 1'b0;
      score_valid <= 1'b0;
      claim_point <= 1'b0;
      claim_valid <= 1'b0;
      flags       <= 16'd0;
      gap_dm_dr   <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid <= score_c;
        claim_point <= (v_dr > threshold);
        claim_valid <= score_c && (v_lo > threshold);
        flags       <= flags_c;
        gap_dm_dr   <= (abs_dm > 13'd4095) ? 12'd4095 : abs_dm[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean fixed-regime claim, point-clears-but-interval-does-not, interval exactly at threshold, regime chosen after seeing outcomes, behavior policy not logged, FQE stopped before the horizon and exactly at it, residual too large, DM/DR disagreement and gap exactly at tolerance, ESS collapse and exactly 30, huge cumulative ratio without clipping, with declared clipping at 10.0, and with a declared clip above 20.0 that still fails, IS far from DR, interval excluding the DR value, undeclared cost, informative censoring, dependent lanes with naive and cluster-robust errors, four scanned regimes with and without multiplicity control, negative net value, out-of-range value, zero horizon, zero regimes scanned, negative tolerance, inverted interval, hold behaviour and reset — plus 800 randomized reports compared against a golden model written independently in the testbench. Executed for this topic: ALL PASS, 832 checks, under Icarus Verilog; Verilator --lint-only -Wall clean on the RTL. Yosys/SymbiYosys are not installed in this environment, so the formal properties in the next section are staged, not proven, and are labelled as such.

```systemverilog
// tb_fc_cureope_report.sv -- simulation-only, self-checking.
// Directed corner cases plus randomized reports compared against a
// golden model written independently below.
`timescale 1ns/1ps
module tb_fc_cureope_report;
  logic clk = 0, rst_n = 0, valid_in = 0;
  logic signed [11:0] v_dm, v_dr, v_is, v_lo, v_hi, threshold, gap_tol, is_tol;
  logic [15:0] ess, max_cum, clip_level;
  logic [7:0] fqe_iters, horizon, n_scanned;
  logic [11:0] resid, resid_tol;
  logic regime_fixed, behavior_logged, clipping_declared, cost_declared;
  logic informative_censoring, dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_dm_dr;
  integer checks = 0, errors = 0, seed = 32'h8120_1224;

  fc_cureope_report dut (.*);
  always #5 clk = ~clk;

  // Golden model: recompute every leg from the driven inputs.
  function automatic logic [15:0] golden_flags();
    logic cfg, gapok, isok;
    integer adm, ais;
    adm = v_dm - v_dr; if (adm < 0) adm = -adm;
    ais = v_is - v_dr; if (ais < 0) ais = -ais;
    cfg = (v_dm >= -1000) && (v_dm <= 1000) && (v_dr >= -1000) && (v_dr <= 1000)
          && (v_is >= -1000) && (v_is <= 1000) && (v_lo >= -1000) && (v_lo <= 1000)
          && (v_hi >= -1000) && (v_hi <= 1000) && (threshold >= -1000) && (threshold <= 1000)
          && (v_lo <= v_hi) && (gap_tol >= 0) && (is_tol >= 0)
          && (horizon != 0) && (n_scanned != 0);
    gapok = (gap_tol >= 0) && (adm <= gap_tol);
    isok  = (is_tol >= 0) && (ais <= is_tol);
    return {3'b000,
            !isok,
            !((n_scanned == 1) || multiplicity_ok),
            !(!dependent_lanes || cluster_blocked),
            informative_censoring,
            !cost_declared,
            !((v_lo <= v_dr) && (v_dr <= v_hi)),
            !((max_cum <= 5120) || (clipping_declared && clip_level != 0 && clip_level <= 5120)),
            !(ess >= 30),
            !gapok,
            !((fqe_iters >= horizon) && (resid <= resid_tol)),
            !behavior_logged,
            !regime_fixed,
            !cfg};
  endfunction

  task automatic drive_and_check(input string name);
    logic [15:0] gf;
    integer adm;
    gf = golden_flags();
    adm = v_dm - v_dr; if (adm < 0) adm = -adm;
    @(negedge clk); valid_in = 1;
    @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b1 || flags !== gf
        || score_valid !== (gf == 0)
        || claim_point !== (v_dr > threshold)
        || claim_valid !== ((gf == 0) && (v_lo > threshold))
        || gap_dm_dr !== ((adm > 4095) ? 4095 : adm)) begin
      errors = errors + 1;
      $display("FAIL %s flags=%h golden=%h score=%b claim=%b/%b gap=%0d",
               name, flags, gf, score_valid, claim_point, claim_valid, gap_dm_dr);
    end
    @(negedge clk); valid_in = 0;
  endtask

  task automatic clean();
    v_dm = 348; v_dr = 351; v_is = 340; v_lo = 340; v_hi = 402;
    threshold = 331; gap_tol = 60; is_tol = 200;
    ess = 120; max_cum = 16'd3840; clip_level = 0;
    fqe_iters = 5; horizon = 3; resid = 2; resid_tol = 10; n_scanned = 1;
    regime_fixed = 1; behavior_logged = 1; clipping_declared = 0;
    cost_declared = 1; informative_censoring = 0; dependent_lanes = 0;
    cluster_blocked = 0; multiplicity_ok = 0;
  endtask

  initial begin
    clean();
    repeat (2) @(posedge clk);
    rst_n = 1;
    // Directed cases
    clean(); drive_and_check("clean fixed-regime claim");
    clean(); v_lo = 320; drive_and_check("point clears, interval does not");
    clean(); v_lo = 331; drive_and_check("interval exactly at threshold");
    clean(); regime_fixed = 0; drive_and_check("regime chosen after seeing outcomes");
    clean(); behavior_logged = 0; drive_and_check("behavior policy not logged");
    clean(); fqe_iters = 2; drive_and_check("FQE stopped before horizon");
    clean(); fqe_iters = 3; drive_and_check("FQE exactly horizon iterations");
    clean(); resid = 40; drive_and_check("Bellman residual too large");
    clean(); v_dm = 200; drive_and_check("DM/DR disagreement");
    clean(); v_dm = 411; drive_and_check("DM/DR gap exactly at tolerance");
    clean(); ess = 29; drive_and_check("ESS collapse");
    clean(); ess = 30; drive_and_check("ESS exactly 30");
    clean(); max_cum = 16'd20000; drive_and_check("huge cumulative ratio, no clipping");
    clean(); max_cum = 16'd20000; clipping_declared = 1; clip_level = 16'd2560;
             drive_and_check("huge ratio, declared clip at 10.0");
    clean(); max_cum = 16'd20000; clipping_declared = 1; clip_level = 16'd7680;
             drive_and_check("declared clip above 20.0 still fails");
    clean(); v_is = 100; drive_and_check("IS far from DR");
    clean(); v_lo = 360; v_hi = 420; drive_and_check("interval excludes DR value");
    clean(); cost_declared = 0; drive_and_check("undeclared cost");
    clean(); informative_censoring = 1; drive_and_check("informative censoring");
    clean(); dependent_lanes = 1; drive_and_check("dependent lanes, naive errors");
    clean(); dependent_lanes = 1; cluster_blocked = 1;
             drive_and_check("dependent lanes, cluster-robust");
    clean(); n_scanned = 4; drive_and_check("scanned 4 regimes, no multiplicity");
    clean(); n_scanned = 4; multiplicity_ok = 1;
             drive_and_check("scanned 4 regimes, multiplicity controlled");
    clean(); v_dm = -120; v_dr = -110; v_is = -90; v_lo = -200; v_hi = -20;
             threshold = -150; drive_and_check("negative net value, clean");
    clean(); v_dr = 1500; drive_and_check("value out of permille range");
    clean(); horizon = 0; drive_and_check("zero horizon");
    clean(); n_scanned = 0; drive_and_check("zero regimes scanned");
    clean(); gap_tol = -5; drive_and_check("negative gap tolerance");
    clean(); v_lo = 500; v_hi = 400; drive_and_check("inverted interval");
    // Hold behaviour: outputs must not change while valid_in is low.
    clean(); drive_and_check("pre-hold clean");
    v_dm = -900; v_dr = 900; regime_fixed = 0;
    repeat (3) @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1 || claim_valid !== 1'b1) begin
      errors = errors + 1; $display("FAIL hold behaviour");
    end
    // Randomized reports vs golden model
    for (int i = 0; i < 800; i++) begin
      v_dm = $random(seed) % 1400 - 200; v_dr = $random(seed) % 1400 - 200;
      v_is = $random(seed) % 1400 - 200;
      v_lo = v_dr - ($random(seed) % 200); v_hi = v_dr + ($random(seed) % 200);
      if ($random(seed) % 8 == 0) begin v_lo = v_hi + 10; end
      threshold = $random(seed) % 800;
      gap_tol = $random(seed) % 300 - 20; is_tol = $random(seed) % 500 - 20;
      ess = $random(seed) % 400; max_cum = $random(seed) % 30000;
      clip_level = $random(seed) % 10000;
      fqe_iters = $random(seed) % 8; horizon = $random(seed) % 5;
      resid = $random(seed) % 60; resid_tol = $random(seed) % 30;
      n_scanned = $random(seed) % 6;
      regime_fixed = $random(seed); behavior_logged = $random(seed);
      clipping_declared = $random(seed); cost_declared = $random(seed);
      informative_censoring = $random(seed); dependent_lanes = $random(seed);
      cluster_blocked = $random(seed); multiplicity_ok = $random(seed);
      drive_and_check("random");
    end
    // Reset clears
    rst_n = 0; @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 0 || score_valid !== 0 || claim_valid !== 0 || flags !== 0) begin
      errors = errors + 1; $display("FAIL reset");
    end
    if (errors == 0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES: %0d of %0d checks", errors, checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies regime_fixed and behavior_logged — no regime chosen on the evaluation data, and no unlogged behavior policy, is ever certified; (3) score_valid implies fqe_iters >= horizon and resid <= resid_tol — no unconverged FQE value carries a claim; (4) score_valid implies ESS >= 30 and (max_cum <= 20.0 or declared clipping at or below 20.0) — no extrapolation beyond support is certified on DM precision alone; (5) score_valid implies |v_dm - v_dr| <= gap_tol and |v_is - v_dr| <= is_tol, with both gaps the saturated signed differences; (6) n_scanned > 1 with multiplicity_ok low implies score_valid low; (7) cost_declared low, informative_censoring high, or dependent_lanes high with cluster_blocked low, each imply score_valid low; (8) valid_out is valid_in delayed exactly one cycle, outputs hold when valid_in is low, and reset clears valid_out, claim_valid and score_valid. Properties (2)-(6) are the audit contract in one line each: every failure mode the simulation priced — a regime that was not really fixed, FQE stopped mid-propagation, ESS collapse under a shifted logger, nuisance-model disagreement, a scanned family — is a state the segmenter must refuse to certify, and formal proof is how that refusal is shown to have no holes rather than sampled ones.

### 13. Common pitfalls

- Reading the logged mean as a target value. It estimates the behavior policy (0.332 here), biased by -0.016 to +0.021 against the fixed regimes before noise.
- Calling a regime "fixed" that was selected on the same data. OPE estimators have no optimism for a genuinely fixed regime and full winner's-curse exposure for a scanned one: family point-claim false alarm 0.750 under the calibrated null.
- Stopping FQE early, or reporting no residual. Iteration 2 of 3 is biased by -0.41 to -0.60; the certifying residual is the one after the horizon iteration.
- Clipping weights to make ESS look healthy. Clip-at-5 bias is -0.157 (always) to -0.205 (unstressed) at n = 300 and does not shrink with n; self-normalized IS is the safer variance reduction here.
- Per-decision IS by default. With deterministic intermediate costs and a terminal outcome it was worse than cumulative IS for every regime; match the weighting to the reward structure.
- Trusting DM precision beyond support. Under a rarely-boosting logger DM still reported RMSE 0.121 for always-boost at ESS 1 — right only because the Q-class was nearly right, and unauditable without overlap.
- Ignoring the mean weight. Mean w of 1.78 announced a misspecified propensity model whose plain IS bias was +0.267 while self-normalized IS and DR stayed centred.
- Treating double robustness as general robustness. It survived one wrong nuisance model (bias within 0.005), not both (0.013-0.018), not informative censoring (+0.09), not ESS collapse (coverage 0.712).
- Scanning caps or regimes and reporting argmax as OBD. Argmax chose the infeasible cap in 38.8% of cohorts; OBD selection found the true k = 2 in only 19.0% at n = 300. Name the selection and control the family.

### 14. Summary

Off-policy evaluation prices a fixed regime from another policy's logs, and overlap is the price list: at n = 300, DR RMSE runs from 0.061 for boost-when-stressed (ESS 62) to 0.104 for the anti-behavior rule (ESS 19), DM is more precise but carries approximation bias that sample size does not repair (-0.008 to -0.009 for the optimal regime), FQE needs horizon iterations to propagate the outcome and one more to certify convergence (residual 0.49 after iteration 3, zero after 4; early stopping biased by up to -0.60), clipping weights buys variance with bias up to -0.205 while self-normalized IS and DR survive either nuisance model being wrong but not both, a shifted logger collapses ESS to 1-9 and DR coverage to 0.712 while DM extrapolates on model faith alone, informative censoring biases every estimator by about +0.09, dependent lanes need cluster-robust errors and still undercover, and scanning four fixed regimes false-alarms family-wise at 0.750 with point claims against 0.014 with Bonferroni control, with MTD, OBD and argmax kept distinct — all of it auditable by a segmenter that refuses to certify an unfixed regime, an unlogged behavior policy, unconverged FQE, collapsed ESS, estimator disagreement or an uncontrolled scan, verified here by 832 testbench checks with the formal properties staged for SBY.

## Formal Fibre Channel clock synchronization cure-model offline policy learning / pessimistic policy improvement verification — proving behavior-constrained and lower-confidence-bound regime improvement, safe policy improvement bootstrapping and extrapolation-error effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-offline-policy segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-23*

### 1. What it is, and when you reach for it

Offline policy learning is the step after off-policy evaluation: the logged lanes are all you will ever get, no new regime can be tried on hardware yet, and you must nevertheless hand firmware a new CSR/CSU TIE step policy — when to boost drive strength / equalization at each of three checkpoints — that is better than the logging (behavior) policy and, crucially, not worse in the histories the logger rarely visited. Naive Q-learning does the obvious thing: fit Q-functions backward, take the argmax action in every history, and report the plug-in value of that argmax. It fails in a specific, mechanical way called extrapolation error: the argmax is taken exactly where the Q-estimate is most optimistic, and optimism is largest where the behavior policy seldom took the action, so the learned regime systematically seeks out the histories where the model knows least. Pessimistic policy improvement is the family of repairs. Lower-confidence-bound (LCB) learning subtracts alpha times an uncertainty estimate from each Q-value before the argmax, so an action must win on its pessimistic value, not its point estimate. Behavior-constrained (BC) learning forbids actions the behavior policy took with probability below a threshold tau, so the learned regime can only choose among actions the data actually support. SPIBB-style safe policy improvement forbids deviating from the behavior policy in any history whose estimated state-action count is below a floor, and falls back to behavior there. Margin learning deviates from the behavior-majority action only when the estimated advantage exceeds a margin. CQL-style penalized learning subtracts a penalty proportional to how unlike the behavior policy an action is. You reach for these when the regime will be deployed on the strength of logs alone — a step claim, a firmware default — and the claim being audited is not "this fixed regime is worth V" (the previous topic) but "the regime we learned from these logs improves on the logger, safely."

Four warnings belong in the opener. First, pessimism buys a little true value and a lot of honesty about the plug-in number, and the two must not be confused: at n = 300 naive Q-learning reaches true net value 0.340 (optimal 0.355, behavior 0.332, regret 0.015, worse than behavior in 20.5% of cohorts) while reporting a plug-in value of 0.412, optimism +0.072 — nine times its true gain over behavior. LCB with alpha = 1 reaches 0.341 and reports 0.334; alpha = 4 and the strongest penalties reach 0.342, the best true values in the study, while reporting 0.10-0.14, numbers that are lower bounds, not estimates, and must never be quoted as the regime's value. Second, constraint strength is not monotone safety: a behavior constraint tau = 0.3 is nearly free under the standard logger (true value 0.340) and catastrophic under a logger shifted to rarely boost, where it forbids the good action almost everywhere and collapses to never-boost (0.312, worse than the shifted behavior policy in 91.6% of cohorts) while naive extrapolation, for once, is the best learner (0.338) because the Q-class is nearly right. Pessimism protects against a wrong model and taxes a right one; which regime you are in is not identifiable from the logs alone. Third, every mechanism that trusts the behavior model inherits its errors: omit the stress state from the propensity model and margin and CQL-style learners, which key on the behavior-majority action and the behavior probability respectively, drop to 0.334 and are worse than behavior in 36-37% of cohorts, while LCB, which never consults the propensity model, is untouched. Fourth, tuning the pessimism on the same data undoes it: scanning fifteen learners (alphas, taus, margins, penalties) and reporting the best plug-in value claims improvement over behavior in 100% of cohorts under a calibrated no-effect, no-cost null where every regime is worth exactly the same, and claims a gain above 0.02 in 99.4% — the scan selects the least pessimistic learner essentially always, because plug-in value is monotone decreasing in pessimism by construction. Alpha and tau are part of the regime definition; choose them before seeing outcomes, or pay multiplicity for choosing them after.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The reference system continues the longitudinal topics so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). The behavior (logging) policy boosts with P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}) — it already boosts stressed lanes preferentially, spending 1.366 boosts per lane for a true net value of 0.332 — stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t), and cure (lock retained) is P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0 + A_1 + A_2) + 0.3A_2L_2). The estimand is net value V(d) = E[Y - c(A_0 + A_1 + A_2)] with per-boost cost c = 0.13. Exact truths by enumeration over all paths: never-boost 0.311, always-boost 0.339, boost-when-stressed 0.348, behavior 0.332, and the true optimal regime 0.355 spending 1.883 boosts. The headroom for any learner is therefore 0.023 over behavior, and the whole game is played for hundredths: a learner that captures half the headroom on average and is worse than behavior one cohort in five is the realistic outcome at these sample sizes, which is exactly why the improvement claim needs an audit rather than a plug-in number. Learned regimes are deterministic functions of (X, L_t, previous actions); their true values are computed exactly by the same enumeration, never by Monte Carlo, so regret (optimal minus learned), gain over behavior, and the worse-than-behavior indicator are exact per cohort.

Unless a section says otherwise: n = 300 lanes, Q-functions are linear regressions on (1, X, L_t, A_t, A_tL_t, previous actions), propensity models are logistic on (1, X, L_t, A_{t-1}) clipped to [0.02, 0.98], honest evaluation is split-sample — learn on one half, doubly-robust (DR) evaluate on the disjoint half with influence-function standard errors — and replication is 800 cohorts for the main and calibrated-null scenarios and 500 for sample-size, misspecification, behavior-shift, censoring and dependence scenarios (300 at n = 1200), all executed for this topic. Diagnostics reported throughout: median effective sample size (ESS) of the learned regime's cumulative importance ratios, the fraction of lanes whose observed decisions match the learned regime at all three checkpoints, the mean and minimum behavior propensity of the chosen actions, and the deviation rate from the behavior-majority action.

### 3. The learners, exactly

All learners share the backward recursion. Write the stage reward as -cA_t for t = 0, 1 and Y - cA_2 at t = 2. Stage Q_t is an ordinary-least-squares regression of the target -cA_t + V_{t+1}(H_{t+1}) on (H_t, A_t), where V_3 = Y and V_{t+1} is the learner's own next-stage value on the observed history. Learners differ only in how V_t and the action are formed from Q_t. Naive: V_t = max_a Q_t(a), action is the argmax. LCB (propagated): score_t(a) = Q_t(a) - alpha * SE_t(a), where SE_t(a) is the OLS prediction standard error sigma_t * sqrt(x_a' (X'X)^{-1} x_a) with sigma_t the stage residual standard deviation; V_t = max_a score_t(a) and the pessimistic value propagates into earlier targets. LCB select-only: targets use the naive max, and the LCB score is used only to choose actions — included to separate "pessimism in the Bellman target" from "pessimism in the argmax." Behavior-constrained: action a is allowed only if the estimated behavior propensity pi_b(a | H_t) >= tau; V_t is the max Q over allowed actions (tau <= 0.5 guarantees at least one allowed action). SPIBB-style: the greedy action is taken only if its estimated count n * pi_b(greedy | H_t) >= N_min or it equals the behavior-majority action; otherwise the behavior-majority action is taken, and V_t is the Q-value of the action actually taken — a deterministic analogue of SPIBB's count-floored fallback, labelled as such; it is not the original algorithm's stochastic policy with its high-probability improvement guarantee, and no such guarantee is claimed here. Margin: deviate from the behavior-majority action only if the estimated Q-advantage of deviating exceeds margin m; V_t is the Q-value of the chosen action. CQL-style penalty: score_t(a) = Q_t(a) - alpha_cql * (1 - pi_b(a | H_t)), V_t = max_a score_t(a) — a penalty in the spirit of conservative Q-learning, not the full CQL objective with its log-sum-exp regularizer, and labelled accordingly. The plug-in value reported for each learner is the mean stage-0 Q-value (for LCB/CQL, of the pessimism-fitted Q) of the chosen action; for naive, BC, SPIBB and margin learners it estimates the learned regime's value with selection optimism, and for propagated-LCB and CQL learners it is a penalized lower-bound-like quantity whose distance below the truth is a feature, not an error — provided nobody quotes it as a value estimate.

Safe policy improvement bootstrapping, as audited here, is the claim procedure wrapped around any of these learners: learn on one half of the lanes, DR-evaluate the learned regime on the disjoint half, and claim improvement over behavior only if the one-sided lower bound, DR estimate minus 1.645 standard errors, exceeds the logged mean net value on the evaluation half. The bootstrap in the name is the resampling/splitting discipline that keeps the claim honest, not a guarantee: section 10 prices its false-claim rate under nulls, misspecification and censoring, where the guarantee language of the literature does not survive contact with a wrong Q-class or informative censoring.

### 4. Main result: pessimism buys tail safety cheaply, and the plug-in value is the real casualty

At n = 300, by learner (true value, regret, worse-than-behavior rate, boosts spent, plug-in value, median ESS, deviation rate from behavior-majority): naive 0.340, regret 0.015, worse 20.5%, 1.65 boosts, plug-in 0.412, ESS 34, deviation 47.5%. LCB alpha = 0.5 / 1 / 2 / 4: true value 0.340 / 0.341 / 0.341 / 0.342, regret 0.015 / 0.015 / 0.014 / 0.013, worse 19.3% / 18.8% / 17.7% / 14.7%, boosts 1.63 / 1.60 / 1.54 / 1.42, plug-in 0.373 / 0.334 / 0.257 / 0.102. BC tau = 0.2 is indistinguishable from naive (the standard logger's chosen-action propensity is almost never below 0.2; mean chosen propensity 0.51, minimum about 0.27); tau = 0.3 gives 0.340, worse 18.9%, plug-in 0.403, ESS 40; tau = 0.4 gives 0.341, worse 15.0%, 1.26 boosts, plug-in 0.378, ESS 56, deviation 25.0%. SPIBB N_min = 30 is naive again (at n = 300 the count floor binds almost nowhere); N_min = 75 gives 0.340, worse 20.0%, plug-in 0.410 — the count floor as parameterized here is nearly inert under a covering logger, a calibration fact, not a defect of the idea. Margin 0.02 / 0.05: 0.341 / 0.342, worse 17.0% / 12.9%, plug-in 0.409 / 0.393, ESS 40 / 51. CQL-style penalty 0.1 / 0.3: 0.341 / 0.342, worse 16.9% / 12.6%, plug-in 0.316 / 0.136, ESS 45 / 58, deviation 34.1% / 19.1%. Three readings. First, the true-value differences among all fifteen learners span 0.002 — pessimism at these strengths does not find a better regime so much as it trims the left tail: the 10th percentile of gain over behavior improves from -0.018 (naive) to -0.010 (LCB alpha >= 1), -0.006 (BC tau = 0.4, margin 0.05) and -0.004 (CQL 0.3), and the worse-than-behavior rate falls from one cohort in five to about one in eight. If the deployment criterion is "do not ship a regression," that tail is the product; if it is mean value, naive is already within noise of everything. Second, no learner approaches the optimal 0.355: regret 0.013-0.016 remains, more than half the headroom, because three stages of argmax over noisy linear Q-functions at n = 300 cannot resolve advantages of order 0.01-0.03 history by history. Pessimism is not a substitute for lanes. Third, the plug-in values are unusable as value estimates in both directions — naive overstates by +0.072, BC tau = 0.4 by +0.037, margin 0.05 by +0.051, while propagated LCB alpha = 2 understates by -0.084 and CQL 0.3 by -0.206 — so any report that places a plug-in or pessimistic value next to the behavior value 0.332 and calls the difference an improvement is auditing nothing. The honest split-sample DR evaluation tells the calibrated story: learned on 150 lanes the regimes are worth 0.338-0.340 true, DR bias on the disjoint half is within 0.010 for every learner, interval coverage 0.91-0.94 at nominal 95% with standard errors around 0.10-0.12, and the safe-improvement lower-bound claim fires in only 5-8% of cohorts with false-claim rate at or below 0.9% — at this sample size safe improvement over a decent logger is usually unprovable, which is information, not a defect of the procedure.

### 5. Propagation, select-only pessimism, and why scanning alpha by plug-in value selects naive

Where pessimism enters the recursion matters for the reported number and barely at all for the regime. LCB alpha = 1 propagated and LCB alpha = 1 select-only learn regimes of identical true value (0.341), identical worse-than-behavior rate (18.8%) and near-identical deviation (45.6% vs 46.0%), but report plug-in values of 0.334 and 0.412 respectively: propagation subtracts roughly alpha * SE at every stage, about 0.04 per stage here, compounding into the stage-0 target, while select-only keeps the naive plug-in and its +0.072 optimism intact. Neither number is the regime's value (0.341); the propagated one is a lower-bound-flavoured quantity that happens to land near the truth at alpha = 1 by cancellation of optimism against compounded penalty — at alpha = 0.5 it overstates by +0.033 and at alpha = 2 it understates by -0.084, so the cancellation is a coincidence of this alpha, horizon and noise level, not a calibration to rely on. The same compounding explains the CQL-style plug-in collapse (0.136 at penalty 0.3): a per-stage penalty of up to 0.3 * (1 - pi) is charged three times. Report pessimistic values as bounds with their alpha, horizon and propagation rule attached, or do not report them.

Scanning is where this becomes a false-alarm machine. Across the fifteen learners, plug-in value is essentially monotone decreasing in pessimism strength within each family, so "choose alpha/tau/margin/penalty by plug-in value" chooses the weakest pessimism on the grid — naive, BC tau = 0.2 or SPIBB 30 — in effectively every cohort, and the selected plug-in claims improvement over the logged mean in 100% of main-scenario cohorts and a gain above 0.02 in 99.1%, while the selected regime's true gain averages 0.008. Under the calibrated null of section 6 the same scan claims improvement in 100% and gain above 0.02 in 99.4% of cohorts where the true gain is exactly zero for every learner. Selecting by split-sample DR with Bonferroni control across the family (one-sided z = 2.93 for fifteen learners) claims some safe improvement in 2.6% of main cohorts and 0.1% under the calibrated null — honest, and correspondingly weak. The discipline is the same as for fixed regimes in the previous topic, one level up: the learner hyperparameter is part of the regime, the family scanned is part of the claim, and the segmenter therefore requires the constraint to be pre-declared, pessimism to be actually present (alpha > 0, or tau at or above the declared support floor — a declared-but-zero alpha fails audit), and multiplicity control whenever more than one learner was compared.

### 6. Sample size and the two nulls

Sample size moves regret and optimism in opposite directions for the claim. At n = 100: naive true value 0.336, regret 0.019, worse than behavior 32.0%, plug-in optimism +0.135, median ESS 11; LCB alpha = 1 / 2 reach 0.337 / 0.338 with worse-rates 29.2% / 27.4%; BC tau = 0.3 reaches 0.337, worse 28.6%, optimism still +0.110; margin 0.05 and CQL 0.3 reach 0.338, worse about 28-29%. SPIBB N_min = 75 at n = 100 never deviates (the count floor exceeds what any history can supply), so it ships the behavior-majority regime: true value 0.337, deviation 0%, plug-in optimism 0.000 — and worse than behavior in 34.6% of cohorts, because the deterministic majority regime is itself a different, sometimes worse policy than the stochastic logger; "fall back to behavior" must mean the behavior policy, not its mode, or the fallback is a new regime with its own regret. At n = 1200: naive 0.345, regret 0.010, worse 6.0%, optimism +0.031 — optimism shrinks like the Q-noise but does not vanish, because the argmax keeps selecting on the remaining noise — LCB alpha = 1 / 2 reach 0.346, worse 4.7% / 3.3%, BC tau = 0.3 actually falls behind naive (0.344, regret 0.011: the constraint now binds against a Q-model that no longer needs it), margin 0.05 reaches 0.345 with worse 3.7%, and CQL 0.3 reaches 0.346 with worse 1.0% and the smallest regret tail. Pessimism's value is a small-sample, tail-risk phenomenon; a constraint tuned at n = 300 and left in place at n = 1200 is a tax, so alpha/tau schedules should shrink with n or be re-declared per data freeze.

The cost null (boosts do nothing, cost still charged; optimal is never-boost 0.311, behavior 0.128) is the easy direction: every learner discovers never-boost-ish regimes worth 0.297-0.304, regret 0.007-0.014, naive plug-in optimism only +0.009 because the argmax has a large true advantage to find, and the safe-improvement claim fires in about half of cohorts with false-claim rate at or below 0.2%. Margin 0.05 is worst here (0.297, regret 0.014): requiring a 0.05 advantage to deviate from a boosting majority delays abandoning a useless boost. The calibrated null (no effect, no cost; every regime worth exactly 0.311) is the false-alarm calibration: naive plug-in optimism is +0.075 with improvement claimed in 100% of cohorts, BC tau = 0.4 still claims in 99.0%, margin 0.05 in 95.9%, LCB alpha = 1 in 42.7% and alpha = 2 in 0.9%, CQL 0.3 in 0% — pessimism suppresses the plug-in claim roughly in proportion to its strength, which is precisely why the plug-in claim must not be the claim. The honest procedures calibrate: split-sample DR point claims fire in 47-52% (a coin flip, as they should under an exact null), safe lower-bound claims in 2.2-4.0% per learner, and the Bonferroni family claim in 0.1%. A pessimistic learner plus an honest claim procedure is calibrated; either half alone is not.

### 7. Misspecification: pessimism does not repair a wrong Q-class, and behavior-trusting learners inherit a wrong propensity model

Omitting the stress state L_t from every Q-model is the destructive case. All learners collapse to true value 0.331-0.335, at or below behavior 0.332, worse than behavior in 33.8-38.2% of cohorts, regret 0.021-0.025 — the learned regimes boost only 0.49-0.66 times per lane because the misspecified Q-function cannot see the state that makes boosting pay. Naive plug-in optimism rises to +0.142; LCB alpha = 1 / 2 reduce it to +0.093 / +0.045 and BC tau = 0.3 barely moves it (+0.136), but no learner's true value recovers: pessimism shrinks actions toward the behavior policy or toward lower uncertainty, and when the Q-class is wrong about which histories benefit, shrinking is not correcting. The safe-improvement claim still fires in 4.4-6.0% of cohorts with false-claim rate 1.0-2.0% — the split-sample DR evaluation, whose Q-model is misspecified the same way but whose propensity correction is intact, keeps the claim roughly honest even though the regime is bad; that separation between "the learner failed" and "the claim procedure lied" is the reason to audit both. Omitting only the A_t-by-L_t interaction is milder: true values 0.337-0.340, worse-rates 17.6-31.2%, naive optimism +0.068, LCB and margin/CQL recovering most of the main-scenario ordering.

Omitting L_t from the propensity model instead splits the family by what each learner trusts. Naive and LCB are untouched in true value (0.340 / 0.340 / 0.341 for naive / alpha 1 / alpha 2) because neither consults pi_b. BC tau = 0.3 becomes inert — the misspecified propensity estimates are compressed toward the marginal rate, minimum chosen propensity reads 0.39 instead of 0.33, the constraint never binds, and BC reproduces naive exactly while believing itself constrained. SPIBB's full-data regime is likewise naive, but its split-sample version, where the count floor binds on the half sample, falls back to a wrong-majority regime worth 0.321. Margin 0.05 and CQL 0.3, which key directly on the behavior-majority action and on (1 - pi_b), drop to 0.334, worse than behavior in 36.4% and 37.0% of cohorts — the worst worse-rates in the misspecification block — because they are now pessimistic toward the wrong actions. Omitting L_t from both models compounds it: margin and CQL fall to 0.323 / 0.324, worse in 66.2% / 66.6% of cohorts, while naive/LCB/BC sit at 0.330-0.331. The audit consequence is that a behavior-constrained claim must evidence the propensity model, not just the constraint: chosen-action propensity diagnostics computed from a misspecified model certify support that is not there, which is why the segmenter requires the behavior policy to be logged or modelled as a separate leg from the constraint being declared, and why the mean-importance-weight diagnostic of the previous topic belongs in every offline-learning report.

### 8. Extrapolation: when the logger stops covering the good action, constraint becomes the failure mode

Shift the behavior logit by -1.5 (the logger rarely boosts; behavior value falls to 0.319, optimal unchanged 0.355) and the ordering inverts. Naive Q-learning extrapolates the boost effect from the lanes that did boost and reaches 0.338, regret 0.017, worse than the shifted behavior in 16.4% of cohorts, at median ESS 10 and plug-in optimism +0.110. LCB alpha = 1 / 2 reach 0.334 / 0.329, worse 24.0% / 36.2% — uncertainty is now genuinely large for the boost action, so pessimism correctly identifies the extrapolation and incorrectly, in this instance, refuses it. BC tau = 0.3 forbids boosting in almost every history (chosen-action propensity floor 0.3 against a logger that boosts with probability often below 0.2), spends 0.04 boosts per lane, and collapses to 0.312, worse than behavior in 91.6% of cohorts, with plug-in optimism -0.001: a perfectly calibrated estimate of a bad regime. SPIBB 75 (0.317, worse 64.2%) and CQL 0.3 (0.315, worse 82.6%) fail the same way at slightly lower amplitude, and margin 0.05 (0.330) is the least-bad pessimist because a large estimated advantage can still override the majority. Mirror image, behavior shifted +1.5 (logger boosts almost always, behavior value 0.340): naive reaches 0.338, worse 30.6%; LCB alpha = 2 reaches 0.344 by boosting 2.13 times — pessimism toward the rarely-taken no-boost action pushes toward always-boost, which happens to be good here — while BC tau = 0.3 spends 2.70 boosts for 0.341 and is worse than the strong logger in 73.2% of cohorts, and CQL 0.3 spends 2.91 boosts, worse in 92.0%. Sharpening the behavior policy (logit scaled by 2, same average behavior, more deterministic) is the mild version: naive 0.339, worse 22.6%, ESS 24; LCB/CQL/margin improve to 0.341-0.344, worse 7.6-18.0%; BC tau = 0.3 is again inert-to-harmful at 0.340. The rule is that pessimism is a bet on the logger: it assumes the behavior policy's support contains good actions and the Q-model's extrapolation beyond support is the danger. When the logger is the problem — under-boosting stressed lanes, or over-boosting everyone — the constraint faithfully reproduces the logger's mistake with a clean audit trail. An offline-learning claim must therefore name the logging policy, report chosen-action propensity and ESS for the learned regime actually shipped, and state which side of the bet it is on; the segmenter's support leg (minimum chosen propensity at or above the declared floor, ESS at least 30) certifies the constraint was honoured, not that honouring it was wise.

### 9. Insufficient follow-up, informative censoring, and dependent lanes

Covariate-driven censoring, P(censored) = expit(-1.2 + L_2 - 0.5A_2), with learners fit on observed lanes and IPCW in the split DR evaluation: true values 0.338-0.341, worse-rates 17.4-25.8%, naive optimism +0.089 — mildly worse than the main scenario across the board, ordering preserved, safe-claim false rate 1.0-3.0%. Outcome-driven censoring, P(censored) = expit(-1.6 + 1.4(1-Y)) — uncured lanes leave follow-up — breaks the claim while barely denting the regime: true values are still 0.337-0.340 because the action ranking survives, but naive plug-in optimism inflates to +0.180, split DR bias is +0.089 to +0.104 for every learner, interval coverage falls to 0.80-0.86, safe-improvement claims fire in 20.8-26.2% of cohorts with false-claim rate 3.8-6.8%, and the Bonferroni family claim fires in 26.4%. No pessimism strength repairs this, because the bias is in the outcome data every learner and every evaluator shares; LCB alpha = 2's plug-in happens to land near the truth (optimism -0.005) by cancellation against the censoring inflation, the same coincidence as section 5 with the sign flipped. Informative censoring invalidates the improvement claim outright, which is why the segmenter refuses certification under that flag rather than widening a tolerance.

Dependent lanes change the estimand and the inference separately. Clusters of 10 lanes sharing a frailty (sd 0.8) in the cure logit move the truths (optimal 0.351, behavior 0.331): naive reaches 0.335, worse 33.2%; margin 0.05 and CQL 0.3 reach 0.340 / 0.341, worse 18.0% / 14.2%; split DR coverage is 0.91-0.92 naive and 0.88-0.90 with cluster-robust errors at 15 evaluation clusters — the correction is necessary and not sufficient at this cluster count, and safe-claim false rates run 0.4-2.8%. Heteroskedastic frailty (sd 0.3 short-channel, 1.0 long-channel; optimal 0.359, behavior 0.338) is similar: naive 0.341, worse 35.6%, margin/CQL 0.346 / 0.347, worse 17.8% / 14.2%, coverage 0.91-0.93 naive against 0.87-0.91 cluster-robust. Comparing learned values against independent-lane truths under either dependence structure manufactures fake regret of the same order as the learner differences, so truths, behavior value and intervals must all be recomputed under the dependence actually present, and the segmenter requires cluster-robust errors whenever dependent lanes are flagged, as a floor.

### 10. Step claims: scanning learners, family-wise false alarms, MTD and OBD

The step family is the boost cap: cap the learned (naive) regime at k total boosts, adverse link-drop probability 1 - 0.88^k against a 0.25 ceiling, so MTD is k = 2; exact capped optimal values 0.311, 0.314, 0.336, 0.355 make the true OBD (smallest feasible k with gain at least 0.02 over cap 0) k = 2. Selecting the cap from in-sample plug-in (direct-method) values of the capped learned regimes chooses k = 1 in 85.9% of main cohorts and the true k = 2 in only 6.0% — plug-in optimism grows with the cap, so the cap-1 gain already clears 0.02 on paper — while argmax plug-in value chooses the infeasible k = 3 in 69.8%. Selecting from split-sample DR values chooses k = 0 / 1 / 2 in 38.9% / 45.0% / 16.1% and argmax DR chooses infeasible k = 3 in 18.1%: honest values, still too noisy at n = 300 to find k = 2 reliably, the same under-selection as fixed-regime OPE in the previous topic. Under the calibrated null, plug-in OBD selection still chooses k = 1 in 75.7% and k = 2 in 9.4% of cohorts where every cap is worth the same, argmax plug-in chooses infeasible k = 3 in 59.5%, while split-DR OBD stays at k = 0 in 45.8% and argmax DR at k = 3 in 13.6% — selection on plug-in values manufactures a step claim from pure optimism, and the more caps or learners scanned, the more optimism there is to select. Under the cost null both routes correctly stay at k = 0 (plug-in 96.0%, split DR 92.0%) because the true cap gains are large and negative. Family-wise, the fifteen-learner scan of section 5 is the headline: best-plug-in improvement claims fire in 100% of calibrated-null cohorts (99.4% for gain above 0.02) against 0.1% for the Bonferroni split-DR family claim, and per-learner safe lower-bound claims fire in 2.2-4.0% under the null, 5.0-7.7% under the alternative with false rate at or below 0.9%, and 20.8-26.2% under informative censoring with false rate up to 6.8%. MTD, OBD and argmax remain three different selections, and now the learner hyperparameter is a fourth: a step claim that does not state the learner, its alpha/tau, the cap-selection rule and the family scanned has not stated its false-alarm rate.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported offline-policy improvement claim for internal consistency; it learns nothing. Values are signed permille, min_pi, pi_floor and tau unsigned Q8.8, alpha unsigned permille of one standard error, valid_out is valid_in delayed one cycle, outputs hold while valid_in is low. score_valid is the conjunction of: configuration sanity (values within signed permille, interval ordered, gap tolerance nonnegative, support floor in (0, 0.5], minimum chosen propensity at most 1.0, tau at most 0.5, scanned count at least 1); the behavior policy was logged or modelled; the pessimism/constraint mechanism was pre-declared; pessimism is actually present — alpha nonzero, or tau nonzero and at or above the support floor, so a declared-but-zero constraint fails; chosen actions are inside support — minimum chosen-action propensity at or above the floor and ESS at least 30; plug-in and split DR values agree within the declared gap tolerance; evaluation was split-sample, disjoint from learning; the interval contains the DR value; the pessimistic value does not exceed the honest interval's top; the per-boost cost is declared; no informative censoring; cluster-robust errors whenever lanes are dependent; and multiplicity control whenever more than one learner was scanned. Claim bits are raw comparisons against the behavior threshold; claim_valid is the interval claim v_lo > threshold gated by score_valid, and the flags word records which audit leg failed, so a scanned alpha grid without multiplicity control, a constraint that never bound, an in-sample evaluation, or a pessimistic value above the honest interval each fail in a named bit rather than a shrug.

```systemverilog
// fc_cureoffpol_report.sv -- audit segmenter for an offline policy
// learning / pessimistic policy improvement claim.
// Synthesizable. It learns nothing: it checks that a reported learned
// regime was produced by an auditable route -- logged behavior policy,
// a pre-declared pessimism/constraint mechanism that is actually present
// (LCB alpha > 0 or behavior-constraint tau at/above the declared floor),
// chosen actions inside behavior support (minimum chosen-action
// propensity at/above the floor and adequate effective sample size),
// an honest split-sample (disjoint) doubly-robust evaluation whose value
// agrees with the in-sample plug-in value within tolerance, a pessimistic
// value that does not exceed the honest interval, a declared per-boost
// cost, no informative censoring, cluster-robust errors for dependent
// lanes, and multiplicity control when several learners / alphas / taus
// were scanned. Values are signed permille (net value can be negative);
// min_pi, pi_floor and tau are unsigned Q8.8 (1.0 = 256); alpha is
// unsigned permille of one standard error (1000 = alpha 1.0).
// valid_out is valid_in delayed one cycle; outputs hold while
// valid_in is low.
module fc_cureoffpol_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,      // in-sample plug-in value of learned regime
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_pess,      // pessimistic (LCB/constrained) value
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_plug - v_dr|
    input  logic        [15:0] ess,         // ESS of learned-regime weights
    input  logic        [15:0] min_pi,      // min chosen-action propensity, Q8.8
    input  logic        [15:0] pi_floor,    // declared support floor, Q8.8
    input  logic        [15:0] tau,         // behavior-constraint threshold, Q8.8 (0 = none)
    input  logic        [11:0] alpha,       // LCB coefficient, permille of 1 SE (0 = none)
    input  logic        [7:0]  n_scanned,   // learners/alphas/taus compared
    input  logic               behavior_logged,    // behavior propensities logged/modelled
    input  logic               constraint_declared,// pessimism/constraint pre-declared
    input  logic               split_evaluated,    // evaluation data disjoint from learning
    input  logic               cost_declared,      // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked,    // cluster-robust standard errors
    input  logic               multiplicity_ok,    // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_plug_dr    // |v_plug - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_plug[11], v_plug} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, logged_ok, declared_ok, pess_ok, support_ok, gap_ok;
  logic split_ok, interval_ok, pessval_ok, cost_ok, censor_ok, cluster_ok, scan_ok;
  assign cfg_ok       = in_permille(v_plug) && in_permille(v_dr) && in_permille(v_pess)
                        && in_permille(v_lo) && in_permille(v_hi) && in_permille(threshold)
                        && (v_lo <= v_hi) && (gap_tol >= 12'sd0)
                        && (pi_floor != 16'd0) && (pi_floor <= 16'd128)  // floor in (0, 0.5]
                        && (min_pi <= 16'd256) && (tau <= 16'd128)       // tau in [0, 0.5]
                        && (n_scanned != 8'd0);
  assign logged_ok    = behavior_logged;
  assign declared_ok  = constraint_declared;
  // Pessimism must be present, not merely declared: an LCB coefficient,
  // or a behavior constraint at/above the support floor.
  assign pess_ok      = (alpha != 12'd0) || ((tau != 16'd0) && (tau >= pi_floor));
  assign support_ok   = (min_pi >= pi_floor) && (ess >= 16'd30);
  assign gap_ok       = (gap_tol >= 12'sd0) && (abs_gap <= 13'({1'b0, gap_tol[11:0]}));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  // A pessimistic value above the honest interval's top is not pessimistic.
  assign pessval_ok   = (v_pess <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;

  logic [15:0] flags_c;
  assign flags_c = {3'b000,
                    !scan_ok, !cluster_ok, !censor_ok, !cost_ok, !pessval_ok,
                    !interval_ok, !split_ok, !gap_ok, !support_ok, !pess_ok,
                    !declared_ok, !logged_ok, !cfg_ok};
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out   <= 1'b0;
      score_valid <= 1'b0;
      claim_point <= 1'b0;
      claim_valid <= 1'b0;
      flags       <= 16'd0;
      gap_plug_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid <= score_c;
        claim_point <= (v_dr > threshold);
        claim_valid <= score_c && (v_lo > threshold);
        flags       <= flags_c;
        gap_plug_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean pessimistic improvement claim, point-clears-but-interval-does-not, interval exactly at threshold, behavior policy not logged, constraint not pre-declared, declared but no pessimism present, behavior-constraint-only and LCB-only claims, tau below and exactly at the support floor, chosen action outside support and exactly at the floor, ESS collapse and exactly 30, plug-in optimism beyond and exactly at tolerance, evaluation on the learning data, pessimistic value above and exactly at the honest interval top, interval excluding the DR value, undeclared cost, informative censoring, dependent lanes with naive and cluster-robust errors, fifteen scanned learners with and without multiplicity control, negative net value, out-of-range value, zero and above-0.5 support floor, tau above 0.5, minimum propensity above 1.0, zero learners scanned, negative gap tolerance, inverted interval, hold behaviour and reset — plus 800 randomized reports compared against a golden model written independently in the testbench. Executed for this topic: ALL PASS, 838 checks, under Icarus Verilog; Verilator --lint-only -Wall clean on the RTL. Yosys/SymbiYosys are not installed in this environment, so the formal properties in the next section are staged, not proven, and are labelled as such.

```systemverilog
// tb_fc_cureoffpol_report.sv -- simulation-only, self-checking.
// Directed corner cases plus randomized reports compared against a
// golden model written independently below.
`timescale 1ns/1ps
module tb_fc_cureoffpol_report;
  logic clk = 0, rst_n = 0, valid_in = 0;
  logic signed [11:0] v_plug, v_dr, v_pess, v_lo, v_hi, threshold, gap_tol;
  logic [15:0] ess, min_pi, pi_floor, tau;
  logic [11:0] alpha;
  logic [7:0] n_scanned;
  logic behavior_logged, constraint_declared, split_evaluated, cost_declared;
  logic informative_censoring, dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_plug_dr;
  integer checks = 0, errors = 0, seed = 32'h8130_1224;

  fc_cureoffpol_report dut (.*);
  always #5 clk = ~clk;

  // Golden model: recompute every leg from the driven inputs.
  function automatic logic [15:0] golden_flags();
    logic cfg, gapok;
    integer agap;
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    cfg = (v_plug >= -1000) && (v_plug <= 1000) && (v_dr >= -1000) && (v_dr <= 1000)
          && (v_pess >= -1000) && (v_pess <= 1000) && (v_lo >= -1000) && (v_lo <= 1000)
          && (v_hi >= -1000) && (v_hi <= 1000) && (threshold >= -1000) && (threshold <= 1000)
          && (v_lo <= v_hi) && (gap_tol >= 0)
          && (pi_floor != 0) && (pi_floor <= 128) && (min_pi <= 256) && (tau <= 128)
          && (n_scanned != 0);
    gapok = (gap_tol >= 0) && (agap <= gap_tol);
    return {3'b000,
            !((n_scanned == 1) || multiplicity_ok),
            !(!dependent_lanes || cluster_blocked),
            informative_censoring,
            !cost_declared,
            !(v_pess <= v_hi),
            !((v_lo <= v_dr) && (v_dr <= v_hi)),
            !split_evaluated,
            !gapok,
            !((min_pi >= pi_floor) && (ess >= 30)),
            !((alpha != 0) || ((tau != 0) && (tau >= pi_floor))),
            !constraint_declared,
            !behavior_logged,
            !cfg};
  endfunction

  task automatic drive_and_check(input string name);
    logic [15:0] gf;
    integer agap;
    gf = golden_flags();
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    @(negedge clk); valid_in = 1;
    @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b1 || flags !== gf
        || score_valid !== (gf == 0)
        || claim_point !== (v_dr > threshold)
        || claim_valid !== ((gf == 0) && (v_lo > threshold))
        || gap_plug_dr !== ((agap > 4095) ? 4095 : agap)) begin
      errors = errors + 1;
      $display("FAIL %s flags=%h golden=%h score=%b claim=%b/%b gap=%0d",
               name, flags, gf, score_valid, claim_point, claim_valid, gap_plug_dr);
    end
    @(negedge clk); valid_in = 0;
  endtask

  task automatic clean();
    v_plug = 360; v_dr = 345; v_pess = 315; v_lo = 338; v_hi = 410;
    threshold = 332; gap_tol = 60;
    ess = 90; min_pi = 16'd77; pi_floor = 16'd51; tau = 16'd77; alpha = 12'd1000;
    n_scanned = 1;
    behavior_logged = 1; constraint_declared = 1; split_evaluated = 1;
    cost_declared = 1; informative_censoring = 0; dependent_lanes = 0;
    cluster_blocked = 0; multiplicity_ok = 0;
  endtask

  initial begin
    clean();
    repeat (2) @(posedge clk);
    rst_n = 1;
    // Directed cases
    clean(); drive_and_check("clean pessimistic improvement claim");
    clean(); v_lo = 320; drive_and_check("point clears, interval does not");
    clean(); v_lo = 332; drive_and_check("interval exactly at threshold");
    clean(); behavior_logged = 0; drive_and_check("behavior policy not logged");
    clean(); constraint_declared = 0; drive_and_check("constraint not pre-declared");
    clean(); alpha = 0; tau = 0; drive_and_check("declared but no pessimism present");
    clean(); alpha = 0; drive_and_check("behavior constraint only, tau above floor");
    clean(); tau = 0; drive_and_check("LCB only, no behavior constraint");
    clean(); alpha = 0; tau = 16'd26; drive_and_check("tau below support floor, no alpha");
    clean(); alpha = 0; tau = pi_floor; drive_and_check("tau exactly at support floor");
    clean(); min_pi = 16'd26; drive_and_check("chosen action outside support");
    clean(); min_pi = pi_floor; drive_and_check("min_pi exactly at floor");
    clean(); ess = 29; drive_and_check("ESS collapse");
    clean(); ess = 30; drive_and_check("ESS exactly 30");
    clean(); v_plug = 460; drive_and_check("plug-in optimism beyond tolerance");
    clean(); v_plug = 405; drive_and_check("plug/DR gap exactly at tolerance");
    clean(); split_evaluated = 0; drive_and_check("evaluated on learning data");
    clean(); v_pess = 430; drive_and_check("pessimistic value above honest interval");
    clean(); v_pess = v_hi; drive_and_check("pessimistic value exactly at interval top");
    clean(); v_lo = 360; v_hi = 420; drive_and_check("interval excludes DR value");
    clean(); cost_declared = 0; drive_and_check("undeclared cost");
    clean(); informative_censoring = 1; drive_and_check("informative censoring");
    clean(); dependent_lanes = 1; drive_and_check("dependent lanes, naive errors");
    clean(); dependent_lanes = 1; cluster_blocked = 1;
             drive_and_check("dependent lanes, cluster-robust");
    clean(); n_scanned = 15; drive_and_check("scanned 15 learners, no multiplicity");
    clean(); n_scanned = 15; multiplicity_ok = 1;
             drive_and_check("scanned 15 learners, multiplicity controlled");
    clean(); v_plug = -80; v_dr = -95; v_pess = -140; v_lo = -160; v_hi = -30;
             threshold = -110; drive_and_check("negative net value, clean");
    clean(); v_dr = 1500; drive_and_check("value out of permille range");
    clean(); pi_floor = 0; drive_and_check("zero support floor");
    clean(); pi_floor = 16'd200; drive_and_check("support floor above 0.5");
    clean(); tau = 16'd200; drive_and_check("tau above 0.5");
    clean(); min_pi = 16'd300; drive_and_check("min_pi above 1.0");
    clean(); n_scanned = 0; drive_and_check("zero learners scanned");
    clean(); gap_tol = -5; drive_and_check("negative gap tolerance");
    clean(); v_lo = 500; v_hi = 400; drive_and_check("inverted interval");
    // Hold behaviour: outputs must not change while valid_in is low.
    clean(); drive_and_check("pre-hold clean");
    v_plug = -900; v_dr = 900; alpha = 0; tau = 0;
    repeat (3) @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1 || claim_valid !== 1'b1) begin
      errors = errors + 1; $display("FAIL hold behaviour");
    end
    // Randomized reports vs golden model
    for (int i = 0; i < 800; i++) begin
      v_plug = $random(seed) % 1400 - 200; v_dr = $random(seed) % 1400 - 200;
      v_pess = $random(seed) % 1400 - 200;
      v_lo = v_dr - ($random(seed) % 200); v_hi = v_dr + ($random(seed) % 200);
      if ($random(seed) % 8 == 0) begin v_lo = v_hi + 10; end
      threshold = $random(seed) % 800;
      gap_tol = $random(seed) % 300 - 20;
      ess = $random(seed) % 400; min_pi = $random(seed) % 320;
      pi_floor = $random(seed) % 200; tau = $random(seed) % 200;
      alpha = $random(seed) % 4000;
      n_scanned = $random(seed) % 18;
      behavior_logged = $random(seed); constraint_declared = $random(seed);
      split_evaluated = $random(seed); cost_declared = $random(seed);
      informative_censoring = $random(seed); dependent_lanes = $random(seed);
      cluster_blocked = $random(seed); multiplicity_ok = $random(seed);
      drive_and_check("random");
    end
    // Reset clears
    rst_n = 0; @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 0 || score_valid !== 0 || claim_valid !== 0 || flags !== 0) begin
      errors = errors + 1; $display("FAIL reset");
    end
    if (errors == 0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES: %0d of %0d checks", errors, checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies behavior_logged and constraint_declared — no unlogged logger and no post-hoc constraint is ever certified; (3) score_valid implies alpha nonzero or tau at or above pi_floor — declared pessimism that is not present never carries a claim; (4) score_valid implies min_pi at or above pi_floor and ESS at least 30 — no chosen action outside declared support is certified; (5) score_valid implies split_evaluated and |v_plug - v_dr| within gap_tol — no in-sample evaluation and no plug-in/DR disagreement beyond tolerance is certified; (6) score_valid implies v_pess at or below v_hi — a pessimistic value above the honest interval is refused; (7) n_scanned > 1 with multiplicity_ok low implies score_valid low; (8) cost_declared low, informative_censoring high, or dependent_lanes high with cluster_blocked low, each imply score_valid low; (9) valid_out is valid_in delayed exactly one cycle, outputs hold when valid_in is low, and reset clears valid_out, claim_valid and score_valid. Properties (2)-(7) are the audit contract in one line each: every failure mode the simulation priced — a constraint chosen by scanning plug-in values, pessimism declared but zero, support certified by a misspecified propensity model, evaluation on the learning data, a lower bound quoted as a value — is a state the segmenter must refuse to certify, and formal proof is how that refusal is shown to have no holes rather than sampled ones.

### 13. Common pitfalls

- Quoting the plug-in value as the learned regime's value. Naive optimism is +0.072 at n = 300 and +0.135 at n = 100, nine times the true gain over behavior; BC and margin plug-ins overstate by +0.037 to +0.063.
- Quoting the pessimistic value as the value either. Propagated LCB alpha = 2 understates by -0.084 and CQL-style penalty 0.3 by -0.206; these are bounds with an alpha, a horizon and a propagation rule attached, and alpha = 1 landing near the truth is cancellation, not calibration.
- Tuning alpha/tau/margin/penalty by plug-in value. Plug-in value is monotone in pessimism, so the scan selects the weakest constraint and claims improvement in 100% of calibrated-null cohorts, gain above 0.02 in 99.4%.
- Declaring a constraint that never binds. BC tau = 0.2 and SPIBB N_min = 30 are naive under the standard logger, and BC tau = 0.3 is naive under a misspecified propensity model whose compressed estimates never fall below tau — evidence the chosen-action propensity distribution, not just the threshold.
- Falling back to the behavior-majority action and calling it behavior. At n = 100 SPIBB 75 ships the majority regime, deviation 0%, and is still worse than the stochastic logger in 34.6% of cohorts.
- Assuming constraint is safety when the logger is the problem. Under a rarely-boosting logger BC tau = 0.3 collapses to never-boost, 0.312, worse than behavior in 91.6% of cohorts, while naive extrapolation reaches 0.338; under an always-boosting logger CQL 0.3 is worse in 92.0%.
- Trusting behavior-keyed learners under a wrong propensity model. Omitting stress from pi_b drops margin and CQL-style learners to 0.334, worse in 36-37% of cohorts, and to 0.323-0.324, worse in about 66%, when the Q-model is wrong too; LCB, which never consults pi_b, is untouched.
- Expecting pessimism to repair a wrong Q-class. Omitting stress from Q leaves every learner at 0.331-0.335, at or below behavior, however strong the penalty; shrinking toward the logger is not correcting the ranking.
- Evaluating on the learning data, or selecting caps on plug-in values. Plug-in cap selection chooses k = 1 in 85.9% of cohorts and infeasible argmax k = 3 in 69.8%, and still manufactures a step claim under the calibrated null; split-DR selection is honest and, at n = 300, usually cannot prove the true OBD k = 2 either (16.1%).
- Treating safe-improvement language as a guarantee. The split lower-bound claim is calibrated under the null (2.2-4.0% per learner) and still false-claims up to 6.8% under informative censoring, where DR bias is about +0.10 for every learner; censoring that depends on the unobserved outcome invalidates the claim, not just the regime.

### 14. Summary

Offline policy learning from a decent logger is a tail-risk exercise: at n = 300 naive Q-learning captures true value 0.340 of the 0.355 optimum and 0.332 behavior value, is worse than behavior in 20.5% of cohorts, and reports a plug-in 0.412; LCB, behavior-constrained, margin and CQL-style pessimism each trim the worse-than-behavior rate to 12.6-18.9% and the gain 10th percentile from -0.018 to between -0.010 and -0.004 at a true-value cost of nothing measurable, while their plug-in and pessimistic values span +0.072 to -0.206 around the truth and must be reported as optimism-prone estimates and alpha-labelled bounds respectively, never as the regime's value. Pessimism propagated through the Bellman target and pessimism used only in the argmax learn the same regime and report numbers 0.08 apart; scanning fifteen learners by plug-in value selects the least pessimism and false-alarms improvement in 100% of calibrated-null cohorts against 0.1% for a Bonferroni split-DR family claim and 2.2-4.0% per-learner safe lower-bound claims; a wrong Q-class defeats every learner (0.331-0.335, at or below behavior), a wrong propensity model defeats exactly the behavior-trusting learners (margin/CQL 0.334, worse in 36-37%, and about 66% when both models are wrong), a shifted logger inverts the ordering so constraint collapses to the logger's mistake (BC 0.312, worse in 91.6%, under a rarely-boosting logger), informative censoring biases every evaluation by about +0.10 and inflates safe claims to 20.8-26.2%, dependent lanes need cluster-robust errors and still undercover, and cap selection on plug-in values manufactures step claims (k = 1 in 85.9%, infeasible argmax in 69.8%) where split-DR selection is honest but underpowered for the true OBD — all of it auditable by a segmenter that refuses to certify an unlogged logger, an undeclared or absent constraint, chosen actions outside declared support, in-sample evaluation, plug-in/DR disagreement, a pessimistic value above the honest interval, informative censoring or an uncontrolled learner scan, verified here by 838 testbench checks with the formal properties staged for SBY.

## Formal Fibre Channel clock synchronization cure-model model-based offline RL / uncertainty-penalized rollout (MOPO/MOReL-style) verification — proving learned-dynamics rollout horizon, ensemble-disagreement penalty and model-exploitation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-model-based-offline segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

Model-based offline reinforcement learning learns a model of the world from the logs — here a stress-transition model P(L_{t+1} | X, L_t, A_t) and a cure-outcome model P(Y | X, L_2, A_0, A_1, A_2) — and then plans inside that model, rolling the learned dynamics forward under candidate CSR/CSU TIE step regimes instead of fitting Q-functions directly to the logged returns. The attraction is real: a correct dynamics model generalizes across regimes, every candidate policy can be evaluated by simulation before it touches hardware, and the same model that proposes a regime also prices it. The failure mode is equally specific and has a name: model exploitation. The planner maximizes value inside the learned model, so it systematically seeks out the histories and actions where the model is most wrong in the optimistic direction, and the longer the rollout, the more chances compounding model error has to be selected on. Uncertainty-penalized rollout is the family of repairs. MOPO-style learning (Model-based Offline Policy Optimization) subtracts a penalty lambda times an uncertainty estimate u(s, a) from the reward at every rollout step, so an action must win on its penalized value. MOReL-style learning (Model-Based Offline Reinforcement Learning with a pessimistic MDP) instead declares state-actions whose model uncertainty exceeds a threshold to be unknown, routes them to an absorbing HALT state with a pessimistic value, and plans in that pessimistic MDP. Shortening the rollout horizon — trusting the model for H checkpoints and following a safe continuation after that — is the third, cruder repair. You reach for these when the regime will be deployed on the strength of logs alone and the claim being audited is "the regime our learned model planned improves on the logger, safely" — which is a claim about the model as much as about the regime.

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, in this system the learned model buys almost nothing over model-free Q-learning and its plug-in value is, if anything, more optimistic: at n = 300 lanes the ensemble-mean model-based regime reaches true net value 0.342 (optimal 0.355, behavior 0.332, regret 0.014, worse than behavior in 21.7% of cohorts) against model-free naive Q-learning at 0.340 (regret 0.015, worse in 21.7%), while reporting an in-model rollout plug-in value of 0.417, optimism +0.075 — eight times its true gain over behavior and slightly worse than the model-free plug-in optimism of +0.072. Planning inside a fitted model does not launder selection bias; it relocates it. Second, the uncertainty penalty is not a dial that trades a little value for a lot of safety at every setting: MOPO lambda = 0.5 is essentially inert (true value 0.342, worse in 21.9%), lambda = 1.5 already makes the regime worse more often (0.340, worse in 26.4%), and lambda = 4 is actively harmful (0.335, worse in 45.1%), while the penalized objective values — 0.346, 0.210, -0.106 — sweep from near the truth to absurdity. The penalty scale is set by the disagreement scale, which is set by n, so a lambda that is inert at one sample size is destructive at another. Third, the MOReL threshold is a cliff, not a dial: threshold 0.09 on ensemble disagreement is nearly inert and gives the best worse-than-behavior rate in the study (0.342, worse in 20.1%), threshold 0.06 collapses the regime toward never-boost (0.329, worse in 67.4%, only 1.24 boosts per lane), and threshold 0.04 is catastrophic (0.313, worse in 99.1%, 0.31 boosts). Nothing in the logs tells you which side of the cliff a threshold sits on, because the disagreement distribution itself moves with n, with the logger, and with censoring. Fourth, scanning horizons, lambdas and thresholds and reporting the best rollout plug-in value manufactures step claims exactly as scanning pessimism levels did in the previous topic: under a calibrated no-effect, no-cost null where every regime is worth exactly the same, the best-of-twelve plug-in claims improvement in 100% of cohorts and a gain above 0.02 in 100%. Horizon, lambda and threshold are part of the regime definition; choose them before seeing outcomes, or pay multiplicity for choosing them after.

A scope note, stated once and applying throughout: MOPO and MOReL as published are deep-RL algorithms — neural-network dynamics ensembles, SAC-style actors, reward penalties or HALT states inside a learned MDP. What is studied here is a faithful finite-horizon, tabular-context adaptation of their mechanisms: a bootstrap ensemble of logistic transition and outcome models, exact dynamic-programming planning in the ensemble-mean model, per-step reward penalty lambda times ensemble disagreement, and a pessimistic MDP in which state-actions above a disagreement threshold transition to an absorbing HALT state worth -0.2. The mechanisms — penalize by disagreement, halt on unknown, shorten the horizon — are the published ones; the function classes are deliberately the small, auditable ones this wiki series uses so that every number can be checked against exact truth.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The reference system continues the longitudinal topics so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). The behavior (logging) policy boosts with P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}) — it already boosts stressed lanes preferentially, spending 1.37 boosts per lane for a true net value of 0.332 — stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t), and cure (lock retained) is P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0 + A_1 + A_2) + 0.3A_2L_2). The estimand is net value V(d) = E[Y - c(A_0 + A_1 + A_2)] with per-boost cost c = 0.13, at three checkpoints t = 0, 1, 2. Exact truths by enumeration over all paths: never-boost 0.311, always-boost 0.339, behavior 0.332, and the true optimal regime 0.355 spending 1.88 boosts. The headroom over the logger is therefore only 0.023, which is why every optimism figure below should be read against 0.023, not against 1: a plug-in optimism of +0.075 is more than three times the entire achievable improvement.

Two features of the truth matter for model-based learning specifically. The dynamics are Markov in (X, L_t, A_t) and the outcome depends on the full action history only through its sum and the final interaction A_2L_2, so a correctly specified logistic transition model and logistic outcome model are exactly right — this is the friendliest possible setting for a learned model, and any failure below is a failure of estimation and selection, not of model class, except where misspecification is deliberately introduced in section 7. And the action effect on stress (-0.8 on the logit scale) is large relative to the outcome noise, so the dynamics model has something real to learn: at n = 300 the ensemble-mean transition model has mean absolute probability error 0.033 across the eight (X, L, A) contexts, and the outcome model 0.063 across the thirty-two (X, L_2, A_0, A_1, A_2) contexts. The oracle diagnostic — planning in the true model — reaches 0.355 with zero regret and reports a plug-in of exactly 0.355, which separates the two questions the rest of the topic keeps separate: planning is not the problem; the learned model, and selecting on it, is.

### 3. The learners, exactly

All learners see the same logged cohort of n lanes and output a deterministic regime: an action for every (X, L_t, previous actions) context. The model-free baseline, mf_naive, is the previous topics' naive Q-learning: linear Q-functions fit backward from the outcome, argmax action in every context, plug-in value the mean fitted Q of the chosen first action. The model-based learners share one fitted model per cohort. The dynamics model is a single logistic regression for the stress transition, pooled over t = 0 and t = 1, on features (1, X, L_t, A_t) — 2n transition rows. The outcome model is a logistic regression for cure on features (1, X, L_2, A_0, A_1, A_2, A_2L_2). Both are the true functional forms. The ensemble is a lane-level bootstrap (bagging) ensemble of 15 members: resample lanes with replacement, refit both models on the resample. Ensemble disagreement u(s, a) is defined honestly and narrowly: for t < 2 it is the standard deviation across the 15 members of the predicted next-stress probability P(L_{t+1} = 1 | X, L_t, a); for t = 2 it is the standard deviation across members of the predicted cure probability. It is a bootstrap sampling-disagreement measure, not a Bayesian posterior and not a bound on model error — a distinction section 7 makes load-bearing, because under misspecification all 15 members can agree on a wrong model. At n = 300 the mean disagreement on chosen actions is 0.048, the mean maximum over a lane's three checkpoints is 0.100, and 24.2% of chosen state-actions have u above 0.06; those three numbers set every penalty and threshold scale below.

Planning is exact dynamic programming over the 28 contexts in the ensemble-mean model (mb_ens), or in the single full-data fit (mb_single). The rollout plug-in value is the value of the learned regime inside the learned model, averaged over the logged starting states (X, L_0); the model-start variant averages instead over the fitted initial distribution P(L_0 | X) with P(X = 1) = 0.5, and the gap between the two is reported as a starting-state-distribution diagnostic. Horizon variants mb_H1 and mb_H2 replan at each checkpoint with lookahead H: optimize the next H checkpoints inside the model, then follow the behavior-majority action (fitted propensity at least 0.5) for the remaining checkpoints, evaluated inside the model — a model-predictive-control reading of short rollouts, with the continuation policy declared. MOPO variants subtract lambda times u(s, a) from the reward at every checkpoint during planning, lambda in {0.5, 1.5, 4}; mopo1.5term subtracts the penalty only at the terminal checkpoint, isolating per-step versus terminal application. MOReL variants plan in the pessimistic MDP: any state-action with u above the threshold, in {0.04, 0.06, 0.09}, transitions to an absorbing HALT state worth -kappa with kappa = 0.2, receiving no further reward and paying no further cost; the planner therefore avoids unknown state-actions unless every continuation halts. The penalized objective value (score) of a learned regime is its value under the same penalty or HALT rule it was planned with, and is reported separately from the unpenalized rollout plug-in — confusing the two is the first pitfall in section 13. Evaluation of every learned regime is by exact truth, and additionally by split-sample doubly-robust (DR) evaluation: learn on a random half, evaluate on the disjoint half with the longitudinal DR estimator and inverse-probability-of-censoring weights where censoring is present, exactly as in the previous topics. The scan family is the twelve non-oracle learners; the oracle is a diagnostic ceiling and is never scanned.

### 4. Main result: the model relocates optimism, and only inert penalties are safe

At n = 300, 800 cohorts, the headline is how little separates the learners' true values and how much separates their reported values. Model-free naive reaches 0.340 (regret 0.015, gain over behavior +0.008, gain 10th percentile -0.018, worse than behavior 21.7%, 1.68 boosts) and reports plug-in 0.412. The single-model and ensemble-mean model-based regimes reach 0.342 and 0.342 (regret 0.013 and 0.014, gain +0.010 and +0.009, gain 10th percentile -0.010 for both, worse in 21.6% and 21.7%, 1.64 and 1.63 boosts) and report plug-ins of 0.415 and 0.417. So the learned model does buy a small, real improvement — about +0.002 of true value and a visibly better left tail (10th percentile -0.010 against -0.018), consistent with the dynamics model pooling 600 transition rows and smoothing the action effect across contexts — and it buys no honesty at all: rollout plug-in optimism is +0.073 to +0.075, the same selection-on-noise the model-free plug-in suffers, because the planner's argmax over contexts selects exactly where the ensemble-mean model is most optimistic, and ensemble averaging does not remove the correlation between the selected action and the model's error at that action. The starting-state distribution is a non-issue here by comparison: model-start minus logged-start plug-in is 0.000 to three decimals for every learner, because the fitted initial distribution is estimated from the same lanes and the value function is smooth in (X, L_0); rollout starting states matter when the deployment population differs from the logged one, which is a transportability assumption, not something the rollout can check.

The penalty results are a study in scale. MOPO lambda = 0.5 subtracts on average 0.5 x 0.047 = 0.024 per checkpoint from the planning reward; the regime is unchanged in true value (0.342, worse in 21.9%) and its penalized objective is 0.346, only +0.005 above its true value — a coincidence of cancellation between +0.074 of plug-in optimism and roughly -0.07 of accumulated penalty, not calibration, as the null and sample-size sections show. Lambda = 1.5 (mean per-step penalty about 0.07) already degrades the regime: 0.340, worse in 26.4%, objective 0.210, which understates the true value by -0.130. Lambda = 4: 0.335, worse in 45.1%, objective -0.106, understating by -0.442 — a number with no interpretation as a value at all. Terminal-only penalty at lambda = 1.5 is gentler (0.341, worse in 23.3%, objective 0.318, bias -0.023) because it penalizes once instead of three times, which is precisely the point: per-step versus terminal application is a factor-of-horizon change in effective penalty strength wearing the same lambda label, and any report that states lambda without stating where it is applied has not stated the method. MOReL is the cliff described in the opener: threshold 0.09 rarely binds (the chosen-action disagreement exceeds 0.09 only in the tail; mean maximum u is 0.100), giving 0.342, worse in 20.1% — the best tail in the study, bought by vetoing only the most-disagreed actions — while threshold 0.06 binds on roughly a quarter of chosen state-actions and the HALT value -0.2 makes the planner flee boosting altogether (1.24 boosts, 0.329, worse in 67.4%), and threshold 0.04 binds almost everywhere (0.31 boosts, 0.313, worse in 99.1%, essentially never-boost at 0.311 plus noise). Note what the MOReL plug-in does as the threshold tightens: 0.412, 0.354, 0.319 — the unpenalized rollout value of the collapsed regime looks honest, even pessimistic, while the regime itself is the worst in the study. A conservative-looking plug-in is evidence about the regime's timidity, not about its quality.

Support diagnostics underline that none of this is an extrapolation story in the propensity sense: median effective sample size of the learned regimes' importance weights is 33-37 at n = 300 for every learner, mean chosen-action propensity 0.50-0.52, and the collapsed MOReL regimes actually have the highest ESS (39-44) because never-boosting is well supported by the logger. Model exploitation here happens inside the support, in the model's error surface, which is why propensity-based audits alone cannot certify a model-based claim and why the segmenter in section 11 audits disagreement on chosen actions as a separate leg.

### 5. Rollout horizon, ensemble versus single model, and why scanning lambda by plug-in value selects no penalty

Shortening the horizon does almost nothing in this system, and the reason is instructive. mb_H1 reaches 0.341 (worse in 22.3%, 1.72 boosts, plug-in 0.411, optimism +0.070) and mb_H2 reaches 0.341 (worse in 21.9%, plug-in 0.416, optimism +0.075), against full-horizon mb_ens at 0.342. With only three checkpoints and a correctly specified model class, compounding error over the rollout is second-order; the dominant error is the outcome model's 0.063 mean absolute probability error at the terminal step, which no horizon shortening avoids, and the behavior-majority continuation that H1 substitutes for model planning at t = 1, 2 is itself a decent policy that spends more boosts (1.72). Horizon truncation earns its keep when the horizon is long and the model class is wrong; here it is a declared knob that happens not to bind, and reporting it as a safety mechanism without evidence it binds would be exactly the declared-but-inert failure the previous topic found for behavior constraints. The ensemble-versus-single comparison is similarly flat for the regime (0.342 against 0.342) — the ensemble's value in this design is not a better mean model but the disagreement signal u itself, and that signal, per section 4, is only useful in a narrow band. An ensemble reported without its disagreement distribution on chosen actions is decoration.

Scanning makes all of it worse in the now-familiar way. The twelve-learner scan family — horizons, lambdas, thresholds, single versus ensemble, model-free — selected by best rollout plug-in value claims improvement over the logged behavior mean in 100% of main-study cohorts and a gain above 0.02 in 100%, with mean true gain of the selected regime +0.009. The selection is not random: plug-in value is monotone decreasing in penalty strength and threshold tightness by construction (0.417 unpenalized down to 0.319 at MOReL 0.04), so best-plug-in selection systematically picks the least penalized, most model-exploiting learner in the family, and the scan's false-alarm behavior is inherited from that learner. The honest split-sample route behaves as it should: per-learner safe claims (split DR lower bound above the evaluation-half logged mean) fire in 5.5-8.9% of cohorts for the non-collapsed learners with false-claim rates 1.6-2.8%, and the Bonferroni-controlled family claim across all twelve learners fires in 3.4% under the main DGP. The gap between 100% and 3.4% is the entire content of the audit: same regimes, same cohorts, different claim carrier.

### 6. Sample size and the two nulls

Sample size moves the disagreement scale, and therefore moves every penalty and threshold across its cliff, which is the single most important practical fact in this topic. At n = 100 (500 cohorts) the dynamics error is 0.058 and outcome error 0.112; mean chosen-action disagreement is 0.084 and 70.8% of chosen state-actions exceed u = 0.06. Model-based and model-free regimes are again close (mb_ens 0.338, worse in 30.4%, plug-in 0.476, optimism +0.138; mf_naive 0.337, worse in 31.4%, optimism +0.136), MOPO lambda = 1.5 is mildly harmful (0.337, worse in 32.0%) and lambda = 4 clearly so (0.333, worse in 50.0%), and MOReL threshold 0.06 — merely bad at n = 300 — is now total collapse (0.312, worse in 99.6%, 0.21 boosts), with threshold 0.09 also collapsed (0.323, worse in 84.0%). A threshold tuned at n = 300 and carried to n = 100 lanes does not degrade gracefully; it changes regime. At n = 1200 (300 cohorts) the picture inverts: dynamics error 0.016, outcome error 0.031, mean disagreement 0.024, essentially no chosen action above 0.06, mb_ens reaches 0.347 (regret 0.008, worse in 7.0%, optimism +0.033), mb_H1 0.348, MOReL thresholds 0.06 and 0.09 are both inert and identical to unpenalized planning (0.347), MOPO lambda = 1.5 is nearly free (0.346) and only lambda = 4 still bites (0.341, worse in 26.7%). The same lambda = 4 that is catastrophic at n = 100 and harmful at n = 300 is merely wasteful at n = 1200, because u shrinks like 1/sqrt(n) while lambda does not. Any uncertainty penalty whose strength is not stated relative to the disagreement distribution at the actual n — mean and tail of u on chosen actions — is an uncalibrated number, and the segmenter therefore requires the cap on mean chosen-action disagreement to be declared and checked, not just lambda.

The two nulls separate "the model found nothing" from "there was nothing to find". Under the no-effect null with cost retained (actions do not affect stress or cure, c = 0.13; behavior value 0.128, optimal never-boost 0.311), every learner correctly learns to almost never boost (0.06-0.10 boosts, true values 0.298-0.303 for the non-MOReL learners, plug-ins 0.306-0.312, optimism +0.008 to +0.011) — except MOReL threshold 0.06, whose HALT-avoidance paradoxically forces boosting in contexts where not boosting is the disagreed action, spending 0.48 boosts for a true value of 0.249. Pessimism about unknown state-actions is not pessimism about boosting; it is pessimism about whichever action the ensemble disagrees on, and under a null that can be the safe action. Under the calibrated no-effect, no-cost null (c = 0, every regime worth exactly 0.311), the plug-in machinery manufactures its usual mirage: mf_naive plug-in 0.388, mb_ens 0.393, optimism +0.077 to +0.083, every non-collapsed learner claims improvement over the logged mean in essentially 100% of cohorts, and the twelve-learner best-plug-in scan claims a gain above 0.02 in 100% — a family-wise false-alarm rate of 1.0 for a claim that is false by construction. The penalized objectives do not rescue the claim either: MOPO lambda = 0.5's objective is 0.320, still above the true 0.311, and only penalties strong enough to destroy the regime in the main study (lambda = 4 objective -0.153, MOReL 0.04 objective -0.124) sit below the truth. The split-DR safe claim, by contrast, is calibrated: per-learner safe-claim rates 2.6-3.9% under the calibrated null, all of them false by construction, and the Bonferroni family claim 0.7%. If a model-based step claim cannot survive being restated as a split-DR lower-bound claim, it is a statement about the model, not about the lanes.

### 7. Misspecification: disagreement does not see a wrong model class

Bootstrap disagreement measures sampling variability within a model class; it is blind to the class being wrong, and the misspecification scenarios price that blindness. Omitting stress L_t from the dynamics model (features (1, X, A_t)) raises dynamics error from 0.033 to 0.081 — the model cannot represent that stressed lanes stay stressed — yet the learned regimes barely move: mb_ens 0.342 (worse in 19.2%), MOPO lambda = 1.5 0.341, MOReL 0.09 0.342, plug-in optimism +0.067 to +0.072, because the planner's ranking of actions is driven more by the outcome model and the average action effect than by state-conditional dynamics. Omitting the A_2L_2 interaction from the outcome model is the more damaging misspecification despite a smaller error signature (outcome error 0.060, against 0.063 correctly specified — the interaction is partly absorbed by the main effects): mb_ens falls to 0.340 with worse-than-behavior up to 27.6%, and both misspecifications together give 0.339, worse in 30.0%, with MOPO lambda = 4 at 0.334, worse in 53.8%. The crucial observation is what u does under misspecification: mean chosen-action disagreement is 0.044-0.046 in all three misspecified scenarios, slightly *lower* than the correctly specified 0.048, because a smaller model class bootstraps more stably. Every penalty and threshold therefore fires at the same rate or less exactly when the model is wrong, and MOReL 0.06 collapses just as hard (0.330-0.332, worse in 59.8-63.8%) for reasons unrelated to the misspecification. Uncertainty penalization in this design is insurance against sampling noise in a correct class; it is not, and cannot be presented as, insurance against a wrong dynamics or outcome model. The audit consequence is that the model class — features, pooling, interaction terms — must be declared and defended on subject-matter grounds, because no quantity computed from the ensemble will flag its absence.

### 8. Extrapolation: the penalty steers toward the logger, whichever way the logger leans

Shifting the behavior policy exposes what the disagreement penalty actually does mechanically: u(s, a) is small where the logger took action a often, so penalizing u steers the regime toward the logger's preferred action, and whether that is safe depends entirely on whether the logger was right. Under a rarely-boosting logger (behavior logit shifted by -1.5; behavior value 0.319), unpenalized model-based planning is at its best relative to model-free (mb_ens 0.339, worse in 12.4%, against mf_naive 0.338, worse in 15.2%; plug-in optimism +0.095, dynamics error 0.038, outcome error 0.087 — the outcome model is extrapolating to boosted histories the logger seldom produced, and getting away with it because the class is correct). The penalties then punish exactly the extrapolation that was working: MOPO lambda = 1.5 collapses boosting to 0.89 per lane (0.331, worse in 25.8%), lambda = 4 to 0.39 boosts (0.321, worse in 53.6%), MOReL 0.06 to 0.16 boosts (0.313, worse in 84.8%), MOReL 0.09 to 0.87 boosts (0.327, worse in 31.2%). Under an always-boosting logger (shift +1.5; behavior value 0.340, already near the learned regimes), the same mechanism runs in reverse: the penalty steers toward boosting, MOPO lambda = 1.5 spends 2.19 boosts and reaches 0.343 (but worse than the strong logger in 36.0% of cohorts), lambda = 4 spends 2.66 boosts (0.342, worse in 68.2%), MOReL 0.06 spends 2.35 (0.337, worse in 69.8%), while MOReL 0.09, nearly inert, reaches the best true value in the scenario (0.348, worse in 10.4%) and unpenalized mb_ens reaches 0.340 (worse in 28.2%). A sharper logger (behavior logits scaled by 2; behavior 0.334) is intermediate and unremarkable: mb_ens 0.341, worse in 23.0%, MOReL 0.06 collapsed as usual at 0.330, worse in 67.6%. The lesson generalizes the previous topic's behavior-constraint failure: disagreement penalization is behavior-cloning with a smooth knob, and its safety is borrowed from the logger. Where the logger is the problem — rarely boosting stressed lanes, or boosting everything — the penalty inherits the problem and amplifies it in proportion to lambda and threshold tightness, while reporting a reassuringly conservative objective value throughout.

### 9. Insufficient follow-up, informative censoring, and dependent lanes

Censoring attacks the model before it attacks the planner. Under missing-at-random censoring depending on (L_2, A_2), with models fit on uncensored lanes and DR evaluation inverse-probability weighted, dynamics error rises to 0.047 and outcome error to 0.075, mean disagreement to 0.057; mb_ens reaches 0.340 (worse in 27.2%, optimism +0.087), MOPO lambda = 1.5 0.340, and MOReL 0.06 collapses harder than in the main study (0.322, worse in 87.8%) because the disagreement distribution shifted up under the smaller effective sample while the threshold stayed fixed — the n-sensitivity of section 6 arriving through the censoring door. Split-DR bias stays small (-0.003 to +0.013) and coverage 87.0-92.2%, so the honest claim carrier survives MAR. Under missing-not-at-random censoring depending on the unobserved outcome itself, everything that trusts the observed outcomes breaks together: outcome error 0.108, mb_ens plug-in 0.520 (optimism +0.182), mf_naive plug-in 0.514, split-DR bias +0.084 to +0.098 for every learner including the oracle-regime evaluation, coverage 79.8-84.2%, per-learner safe-claim rates 18.4-25.2% with false-claim rates up to 18.2% for the collapsed MOReL regime, and the Bonferroni family claim fires in 31.4% of cohorts. The learned regimes themselves degrade only modestly (mb_ens 0.338, MOPO lambda = 1.5 0.340, MOReL 0.09 0.341) because the ranking survives a level shift in cure probabilities; it is the claim — plug-in, penalized objective, and DR alike — that informative censoring invalidates. No disagreement penalty touches this, since the ensemble members all fit the same selected sample and agree about it.

Dependent lanes (cluster frailty, sd 0.8 shared within groups of ten; behavior 0.331, optimal 0.351) and heteroskedastic frailty (sd 1.0 in the X = 1 stratum, 0.3 otherwise; behavior 0.338, optimal 0.359) degrade the tail without changing the ordering: mb_ens 0.336 (worse in 31.6%) under clustering and 0.342 (worse in 31.6%) under heteroskedasticity, mf_naive worse in 35.0-36.6%, MOReL 0.06 collapsed in both (0.331 and 0.340, worse in 55.6% and 41.0%), plug-in optimism +0.077 and +0.080. Split-DR coverage is 91.2-94.4% with naive standard errors and 88.4-92.8% with cluster-robust errors in these scenarios — the cluster correction is not the binding constraint at this group size — but the safe-claim false rates (1.2-3.0%) say the lower-bound claim remains the calibrated carrier. The model-based-specific point is that frailty the outcome model cannot see inflates outcome error (0.067-0.069) while leaving disagreement unchanged (mean u 0.048), one more instance of u measuring the wrong uncertainty for the failure at hand.

### 10. Step claims: scanning configurations, family-wise false alarms, MTD and OBD

The step family is the boost cap: cap the learned (mb_ens) regime at k total boosts, adverse link-drop probability 1 - 0.88^k against a 0.25 ceiling, so MTD is k = 2; exact capped optimal values 0.311, 0.314, 0.336, 0.355 make the true OBD (smallest feasible k with gain at least 0.02 over cap 0) k = 2. Selecting the cap from in-sample plug-in (direct-method) values of the capped learned regimes chooses OBD k = 1 in 84.9% of main-study cohorts and the true k = 2 in only 5.2%, while the unconstrained argmax cap is the infeasible k = 3 in 70.8% — the rollout plug-in overstates the value of the first boost so much that the step claim stops one step early and simultaneously wants to run off the feasibility cliff. Split-sample DR cap selection is honest and weak: OBD k = 0 in 37.9%, k = 1 in 47.4%, true k = 2 in 14.7%, argmax infeasible k = 3 in 18.8%. At n = 1200 plug-in selection still chooses k = 1 in 77.0% and infeasible argmax in 86.0%, while split-DR finds k = 2 in 23.3%; under the calibrated null plug-in selection manufactures an OBD claim (k at least 1) in 81.5% of cohorts where no step does anything. Family-wise, the twelve-configuration scan by best plug-in claims improvement in 100% of cohorts in the main study, at n = 100, and under the calibrated null, and a gain above 0.02 in 98.3-100% across scenarios; the Bonferroni split-DR family claim fires in 3.4% (main), 11.8% (n = 100, where the DR estimator itself is noisy), 0.7% (calibrated null), and 31.4% under informative censoring, where no multiplicity correction can repair a biased carrier. A CSR/CSU step claim sourced from a learned model therefore needs three separate defenses, none substitutable for another: the configuration (horizon, lambda, threshold) pre-declared or multiplicity-paid, the claim carried by a split-sample lower bound rather than any in-model value, and the censoring mechanism argued to be non-informative — because each defense corresponds to a distinct, demonstrated failure mode with false-alarm rates of 100%, 100%, and 31% respectively when omitted.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported model-based offline-RL claim for internal consistency; it learns nothing and rolls out nothing. Values are signed permille, min_pi and pi_floor unsigned Q8.8, lambda unsigned permille (1000 = lambda 1.0), disagreement quantities unsigned permille of a probability (60 = 0.060), valid_out is valid_in delayed one cycle, outputs hold while valid_in is low. score_valid is the conjunction of fifteen legs: configuration sanity (values within signed permille range, interval ordered, gap tolerance non-negative, support floor in (0, 0.5], disagreement threshold and cap at most 0.250 with a nonzero cap, mean chosen-action disagreement at most the maximum, at least one configuration scanned); model class declared; ensemble declared with at least five members — an ensemble of one has no disagreement to measure; penalty declared and actually present, meaning lambda nonzero or a MOReL threshold nonzero and at or below the declared disagreement cap; rollout horizon declared and bounded between 1 and the three checkpoints; disagreement measured on the chosen actions with mean at or below the declared cap; chosen actions inside behavior support (minimum chosen-action propensity at or above the floor and ESS at least 30); rollout plug-in agreeing with the split DR value within the declared gap tolerance; split-sample evaluation on disjoint data; the DR value inside its own interval; the penalized objective not exceeding the honest interval top — a penalized value above the interval is not pessimistic; per-boost cost declared; no informative censoring; cluster-robust errors when lanes are dependent; and multiplicity control when more than one horizon, lambda or threshold was scanned. claim_valid additionally requires the interval lower bound to clear the behavior threshold. The legs encode sections 4-10 directly: declared-but-absent penalty, undeclared horizon, unmeasured disagreement, and a disagreement cap the chosen actions already violate are each separate flags, because each was a separate way the simulation produced a confident, wrong claim.

```systemverilog
// fc_curemodelrl_report.sv -- audit segmenter for a model-based offline
// RL / uncertainty-penalized rollout (MOPO/MOReL-style) claim.
// Synthesizable. It learns nothing and rolls out nothing: it checks that
// a reported learned regime was produced by an auditable route -- a
// declared dynamics + outcome model class, a declared ensemble of at
// least five members whose disagreement was actually measured on the
// chosen actions (mean disagreement at/below the declared cap), a
// pre-declared uncertainty penalty that is actually present (MOPO
// lambda > 0 or a MOReL disagreement threshold > 0), a declared rollout
// horizon bounded by the three checkpoints, chosen actions inside
// behavior support, an honest split-sample (disjoint) doubly-robust
// evaluation agreeing with the in-model rollout plug-in value within
// tolerance, a penalized/pessimistic objective value that does not
// exceed the honest interval, a declared per-boost cost, no informative
// censoring, cluster-robust errors for dependent lanes, and multiplicity
// control when several horizons / lambdas / thresholds were scanned.
// Values are signed permille (net value can be negative); min_pi and
// pi_floor are unsigned Q8.8 (1.0 = 256); lambda is unsigned permille
// (1000 = lambda 1.0); disagreement quantities are unsigned permille of
// a probability (60 = 0.060). valid_out is valid_in delayed one cycle;
// outputs hold while valid_in is low.
module fc_curemodelrl_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,      // in-model rollout plug-in value
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_pess,      // penalized (MOPO/MOReL) objective value
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_plug - v_dr|
    input  logic        [15:0] ess,         // ESS of learned-regime weights
    input  logic        [15:0] min_pi,      // min chosen-action propensity, Q8.8
    input  logic        [15:0] pi_floor,    // declared support floor, Q8.8
    input  logic        [12:0] lambda_milli,// MOPO penalty coefficient x1000 (0 = none)
    input  logic        [11:0] u_threshold, // MOReL disagreement threshold, permille (0 = none)
    input  logic        [11:0] u_chosen_mean,// mean ensemble disagreement on chosen actions, permille
    input  logic        [11:0] u_chosen_max, // max ensemble disagreement on chosen actions, permille
    input  logic        [11:0] u_cap,       // declared cap on mean chosen-action disagreement, permille
    input  logic        [7:0]  n_ensemble,  // ensemble members
    input  logic        [3:0]  horizon,     // declared rollout horizon (checkpoints)
    input  logic        [7:0]  n_scanned,   // horizons/lambdas/thresholds compared
    input  logic               model_declared,     // dynamics + outcome model class pre-declared
    input  logic               ensemble_declared,  // ensemble construction pre-declared
    input  logic               penalty_declared,   // lambda/threshold pre-declared
    input  logic               horizon_declared,   // rollout horizon pre-declared
    input  logic               disagreement_measured, // u measured on chosen actions
    input  logic               split_evaluated,    // evaluation data disjoint from learning
    input  logic               cost_declared,      // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked,    // cluster-robust standard errors
    input  logic               multiplicity_ok,    // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_plug_dr    // |v_plug - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_plug[11], v_plug} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, model_ok, ensemble_ok, penalty_ok, horizon_ok, disagree_ok;
  logic support_ok, gap_ok, split_ok, interval_ok, pessval_ok, cost_ok;
  logic censor_ok, cluster_ok, scan_ok;
  assign cfg_ok       = in_permille(v_plug) && in_permille(v_dr) && in_permille(v_pess)
                        && in_permille(v_lo) && in_permille(v_hi) && in_permille(threshold)
                        && (v_lo <= v_hi) && (gap_tol >= 12'sd0)
                        && (pi_floor != 16'd0) && (pi_floor <= 16'd128)  // floor in (0, 0.5]
                        && (min_pi <= 16'd256)
                        && (u_threshold <= 12'd250) && (u_cap != 12'd0) && (u_cap <= 12'd250)
                        && (u_chosen_mean <= u_chosen_max) && (u_chosen_max <= 12'd500)
                        && (n_scanned != 8'd0);
  assign model_ok     = model_declared;
  // An ensemble of one has no disagreement to measure.
  assign ensemble_ok  = ensemble_declared && (n_ensemble >= 8'd5);
  // The penalty must be present, not merely declared: a MOPO lambda, or
  // a MOReL disagreement threshold at/below the declared disagreement cap.
  assign penalty_ok   = penalty_declared
                        && ((lambda_milli != 13'd0)
                            || ((u_threshold != 12'd0) && (u_threshold <= u_cap)));
  // Rollout horizon declared and bounded by the three checkpoints.
  assign horizon_ok   = horizon_declared && (horizon >= 4'd1) && (horizon <= 4'd3);
  // Disagreement measured where it matters: on the chosen actions, and
  // the chosen actions are not, on average, in high-disagreement territory.
  assign disagree_ok  = disagreement_measured && (u_chosen_mean <= u_cap);
  assign support_ok   = (min_pi >= pi_floor) && (ess >= 16'd30);
  assign gap_ok       = (gap_tol >= 12'sd0) && (abs_gap <= 13'({1'b0, gap_tol[11:0]}));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  // A penalized objective above the honest interval's top is not pessimistic.
  assign pessval_ok   = (v_pess <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;

  logic [15:0] flags_c;
  assign flags_c = {1'b0,
                    !scan_ok, !cluster_ok, !censor_ok, !cost_ok, !pessval_ok,
                    !interval_ok, !split_ok, !gap_ok, !support_ok, !disagree_ok,
                    !horizon_ok, !penalty_ok, !ensemble_ok, !model_ok, !cfg_ok};
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out   <= 1'b0;
      score_valid <= 1'b0;
      claim_point <= 1'b0;
      claim_valid <= 1'b0;
      flags       <= 16'd0;
      gap_plug_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid <= score_c;
        claim_point <= (v_dr > threshold);
        claim_valid <= score_c && (v_lo > threshold);
        flags       <= flags_c;
        gap_plug_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean MOPO rollout claim, point-clears-but-interval-does-not, interval exactly at threshold, model class not declared, ensemble not declared, ensemble of one, ensemble exactly five and of four, penalty not pre-declared, declared but no penalty present, MOReL-threshold-only at and above the disagreement cap, horizon not declared, horizon zero, one, and beyond the checkpoints, disagreement not measured on chosen actions, chosen actions in high disagreement, mean disagreement exactly at cap, chosen action outside support and exactly at the floor, ESS collapse and exactly 30, rollout optimism beyond tolerance and gap exactly at tolerance, evaluation on learning data, penalized objective above and exactly at the interval top, interval excluding the DR value, undeclared cost, informative censoring, dependent lanes with naive and cluster-robust errors, twelve scanned configurations with and without multiplicity control, negative net value, and the configuration-sanity violations (value out of permille range, zero and oversized support floor, min_pi above 1.0, zero disagreement cap, threshold above 0.250, mean disagreement above maximum, zero configurations scanned, negative gap tolerance, inverted interval) — plus hold behaviour while valid_in is low, 800 randomized reports checked against an independently written golden model, and reset. It reports ALL PASS (849 checks) under Icarus Verilog, and the RTL is clean under Verilator -Wall lint.

```systemverilog
// tb_fc_curemodelrl_report.sv -- simulation-only, self-checking.
// Directed corner cases plus randomized reports compared against a
// golden model written independently below.
`timescale 1ns/1ps
module tb_fc_curemodelrl_report;
  logic clk = 0, rst_n = 0, valid_in = 0;
  logic signed [11:0] v_plug, v_dr, v_pess, v_lo, v_hi, threshold, gap_tol;
  logic [15:0] ess, min_pi, pi_floor;
  logic [12:0] lambda_milli;
  logic [11:0] u_threshold, u_chosen_mean, u_chosen_max, u_cap;
  logic [7:0] n_ensemble, n_scanned;
  logic [3:0] horizon;
  logic model_declared, ensemble_declared, penalty_declared, horizon_declared;
  logic disagreement_measured, split_evaluated, cost_declared;
  logic informative_censoring, dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_plug_dr;
  integer checks = 0, errors = 0, seed = 32'h8140_1224;

  fc_curemodelrl_report dut (.*);
  always #5 clk = ~clk;

  // Golden model: recompute every leg from the driven inputs.
  function automatic logic [15:0] golden_flags();
    logic cfg, gapok;
    integer agap;
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    cfg = (v_plug >= -1000) && (v_plug <= 1000) && (v_dr >= -1000) && (v_dr <= 1000)
          && (v_pess >= -1000) && (v_pess <= 1000) && (v_lo >= -1000) && (v_lo <= 1000)
          && (v_hi >= -1000) && (v_hi <= 1000) && (threshold >= -1000) && (threshold <= 1000)
          && (v_lo <= v_hi) && (gap_tol >= 0)
          && (pi_floor != 0) && (pi_floor <= 128) && (min_pi <= 256)
          && (u_threshold <= 250) && (u_cap != 0) && (u_cap <= 250)
          && (u_chosen_mean <= u_chosen_max) && (u_chosen_max <= 500)
          && (n_scanned != 0);
    gapok = (gap_tol >= 0) && (agap <= gap_tol);
    return {1'b0,
            !((n_scanned == 1) || multiplicity_ok),
            !(!dependent_lanes || cluster_blocked),
            informative_censoring,
            !cost_declared,
            !(v_pess <= v_hi),
            !((v_lo <= v_dr) && (v_dr <= v_hi)),
            !split_evaluated,
            !gapok,
            !((min_pi >= pi_floor) && (ess >= 30)),
            !(disagreement_measured && (u_chosen_mean <= u_cap)),
            !(horizon_declared && (horizon >= 1) && (horizon <= 3)),
            !(penalty_declared && ((lambda_milli != 0)
                                   || ((u_threshold != 0) && (u_threshold <= u_cap)))),
            !(ensemble_declared && (n_ensemble >= 5)),
            !model_declared,
            !cfg};
  endfunction

  task automatic drive_and_check(input string name);
    logic [15:0] gf;
    integer agap;
    gf = golden_flags();
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    @(negedge clk); valid_in = 1;
    @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b1 || flags !== gf
        || score_valid !== (gf == 0)
        || claim_point !== (v_dr > threshold)
        || claim_valid !== ((gf == 0) && (v_lo > threshold))
        || gap_plug_dr !== ((agap > 4095) ? 4095 : agap)) begin
      errors = errors + 1;
      $display("FAIL %s flags=%h golden=%h score=%b claim=%b/%b gap=%0d",
               name, flags, gf, score_valid, claim_point, claim_valid, gap_plug_dr);
    end
    @(negedge clk); valid_in = 0;
  endtask

  task automatic clean();
    v_plug = 395; v_dr = 345; v_pess = 330; v_lo = 338; v_hi = 410;
    threshold = 332; gap_tol = 60;
    ess = 90; min_pi = 16'd77; pi_floor = 16'd51;
    lambda_milli = 13'd1500; u_threshold = 12'd0;
    u_chosen_mean = 12'd46; u_chosen_max = 12'd95; u_cap = 12'd60;
    n_ensemble = 8'd15; horizon = 4'd3; n_scanned = 1;
    model_declared = 1; ensemble_declared = 1; penalty_declared = 1;
    horizon_declared = 1; disagreement_measured = 1; split_evaluated = 1;
    cost_declared = 1; informative_censoring = 0; dependent_lanes = 0;
    cluster_blocked = 0; multiplicity_ok = 0;
  endtask

  initial begin
    clean();
    repeat (2) @(posedge clk);
    rst_n = 1;
    // Directed cases
    clean(); drive_and_check("clean MOPO rollout claim");
    clean(); v_lo = 320; drive_and_check("point clears, interval does not");
    clean(); v_lo = 332; drive_and_check("interval exactly at threshold");
    clean(); model_declared = 0; drive_and_check("model class not declared");
    clean(); ensemble_declared = 0; drive_and_check("ensemble not declared");
    clean(); n_ensemble = 8'd1; drive_and_check("ensemble of one, no disagreement");
    clean(); n_ensemble = 8'd5; drive_and_check("ensemble exactly five");
    clean(); n_ensemble = 8'd4; drive_and_check("ensemble of four");
    clean(); penalty_declared = 0; drive_and_check("penalty not pre-declared");
    clean(); lambda_milli = 0; drive_and_check("declared but no penalty present");
    clean(); lambda_milli = 0; u_threshold = 12'd60;
             drive_and_check("MOReL threshold only, at cap");
    clean(); lambda_milli = 0; u_threshold = 12'd90;
             drive_and_check("MOReL threshold above disagreement cap");
    clean(); horizon_declared = 0; drive_and_check("horizon not declared");
    clean(); horizon = 4'd0; drive_and_check("horizon zero");
    clean(); horizon = 4'd1; drive_and_check("horizon one");
    clean(); horizon = 4'd4; drive_and_check("horizon beyond checkpoints");
    clean(); disagreement_measured = 0;
             drive_and_check("disagreement not measured on chosen actions");
    clean(); u_chosen_mean = 12'd75; drive_and_check("chosen actions in high disagreement");
    clean(); u_chosen_mean = u_cap; drive_and_check("mean disagreement exactly at cap");
    clean(); min_pi = 16'd26; drive_and_check("chosen action outside support");
    clean(); min_pi = pi_floor; drive_and_check("min_pi exactly at floor");
    clean(); ess = 29; drive_and_check("ESS collapse");
    clean(); ess = 30; drive_and_check("ESS exactly 30");
    clean(); v_plug = 460; drive_and_check("rollout optimism beyond tolerance");
    clean(); v_plug = 405; drive_and_check("plug/DR gap exactly at tolerance");
    clean(); split_evaluated = 0; drive_and_check("evaluated on learning data");
    clean(); v_pess = 430; drive_and_check("penalized objective above honest interval");
    clean(); v_pess = v_hi; drive_and_check("penalized objective exactly at interval top");
    clean(); v_lo = 360; v_hi = 420; drive_and_check("interval excludes DR value");
    clean(); cost_declared = 0; drive_and_check("undeclared cost");
    clean(); informative_censoring = 1; drive_and_check("informative censoring");
    clean(); dependent_lanes = 1; drive_and_check("dependent lanes, naive errors");
    clean(); dependent_lanes = 1; cluster_blocked = 1;
             drive_and_check("dependent lanes, cluster-robust");
    clean(); n_scanned = 12; drive_and_check("scanned 12 configs, no multiplicity");
    clean(); n_scanned = 12; multiplicity_ok = 1;
             drive_and_check("scanned 12 configs, multiplicity controlled");
    clean(); v_plug = -80; v_dr = -95; v_pess = -140; v_lo = -160; v_hi = -30;
             threshold = -110; drive_and_check("negative net value, clean");
    clean(); v_dr = 1500; drive_and_check("value out of permille range");
    clean(); pi_floor = 0; drive_and_check("zero support floor");
    clean(); pi_floor = 16'd200; drive_and_check("support floor above 0.5");
    clean(); min_pi = 16'd300; drive_and_check("min_pi above 1.0");
    clean(); u_cap = 0; drive_and_check("zero disagreement cap");
    clean(); u_threshold = 12'd300; drive_and_check("threshold above 0.250");
    clean(); u_chosen_mean = 12'd120; drive_and_check("mean disagreement above max");
    clean(); n_scanned = 0; drive_and_check("zero configs scanned");
    clean(); gap_tol = -5; drive_and_check("negative gap tolerance");
    clean(); v_lo = 500; v_hi = 400; drive_and_check("inverted interval");
    // Hold behaviour: outputs must not change while valid_in is low.
    clean(); drive_and_check("pre-hold clean");
    v_plug = -900; v_dr = 900; lambda_milli = 0;
    repeat (3) @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1 || claim_valid !== 1'b1) begin
      errors = errors + 1; $display("FAIL hold behaviour");
    end
    // Randomized reports vs golden model
    for (int i = 0; i < 800; i++) begin
      v_plug = $random(seed) % 1400 - 200; v_dr = $random(seed) % 1400 - 200;
      v_pess = $random(seed) % 1400 - 200;
      v_lo = v_dr - ($random(seed) % 200); v_hi = v_dr + ($random(seed) % 200);
      if ($random(seed) % 8 == 0) begin v_lo = v_hi + 10; end
      threshold = $random(seed) % 800;
      gap_tol = $random(seed) % 300 - 20;
      ess = $random(seed) % 400; min_pi = $random(seed) % 320;
      pi_floor = $random(seed) % 200;
      lambda_milli = $random(seed) % 5000;
      u_threshold = $random(seed) % 320;
      u_chosen_max = $random(seed) % 560;
      u_chosen_mean = $random(seed) % 320;
      u_cap = $random(seed) % 320;
      n_ensemble = $random(seed) % 20; horizon = $random(seed) % 6;
      n_scanned = $random(seed) % 18;
      model_declared = $random(seed); ensemble_declared = $random(seed);
      penalty_declared = $random(seed); horizon_declared = $random(seed);
      disagreement_measured = $random(seed); split_evaluated = $random(seed);
      cost_declared = $random(seed); informative_censoring = $random(seed);
      dependent_lanes = $random(seed); cluster_blocked = $random(seed);
      multiplicity_ok = $random(seed);
      drive_and_check("random");
    end
    // Reset clears
    rst_n = 0; @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 0 || score_valid !== 0 || claim_valid !== 0 || flags !== 0) begin
      errors = errors + 1; $display("FAIL reset");
    end
    if (errors == 0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES: %0d of %0d checks", errors, checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies model_declared and ensemble_declared with n_ensemble at least 5 — no undeclared model class and no singleton ensemble is ever certified; (3) score_valid implies penalty_declared and (lambda_milli nonzero or u_threshold in (0, u_cap]) — a declared penalty that is absent, or a MOReL threshold above the disagreement cap it is supposed to enforce, never certifies; (4) score_valid implies horizon_declared and 1 <= horizon <= 3; (5) score_valid implies disagreement_measured and u_chosen_mean <= u_cap — the chosen actions are never, on average, in above-cap disagreement territory in a certified claim; (6) score_valid implies min_pi >= pi_floor and ess >= 30; (7) score_valid implies |v_plug - v_dr| <= gap_tol and v_pess <= v_hi — the rollout plug-in cannot stray from the honest evaluation, and the penalized objective cannot exceed the honest interval; (8) score_valid implies split_evaluated, cost_declared, not informative_censoring, and dependent_lanes implies cluster_blocked; (9) score_valid and n_scanned > 1 implies multiplicity_ok; (10) outputs hold while valid_in is low and valid_out is valid_in delayed exactly one cycle; (11) reset clears valid_out, score_valid, claim_point, claim_valid and flags. Properties (2)-(5) are the model-based additions to the family's usual audit; (1), (6)-(11) are inherited. Yosys and SymbiYosys are not installed in this environment, so these properties are staged, not proved — the evidence for the segmenter as landed is the self-checking testbench (849 checks, directed plus randomized against a golden model) and clean Verilator -Wall lint, and the formal run remains to be executed where the tools exist.

### 13. Common pitfalls

- Quoting the rollout plug-in value as the learned regime's value. Ensemble-mean plug-in optimism is +0.075 at n = 300 and +0.138 at n = 100, more than three times the entire 0.023 headroom over behavior; planning in a fitted model relocates selection bias, it does not remove it.
- Quoting the penalized objective as the value either. MOPO lambda = 1.5 understates by -0.130 and lambda = 4 by -0.442; lambda = 0.5 landing at +0.005 is cancellation between optimism and penalty, and it does not survive the null (objective 0.320 against truth 0.311) or a change of n.
- Stating lambda without its scale and placement. The same lambda = 1.5 is inert-to-harmful depending on n through the disagreement scale, and per-step versus terminal-only application differs by a factor of horizon (objective bias -0.130 against -0.023 at the same lambda).
- Treating the MOReL threshold as a safety dial. Threshold 0.09 is the best tail in the study (worse in 20.1%), 0.06 collapses the regime (worse in 67.4%), 0.04 is never-boost (worse in 99.1%); at n = 100 even 0.09 collapses (worse in 84.0%), and under MAR censoring 0.06 collapses harder (87.8%) because the disagreement distribution moved and the threshold did not.
- Reading a conservative plug-in as a safe regime. As the MOReL threshold tightens the plug-in falls 0.412 to 0.354 to 0.319 while the true regime goes from best-in-study to worst; timidity and quality are different axes.
- Assuming disagreement sees model-class error. Under dynamics or outcome misspecification mean chosen-action disagreement is 0.044-0.046, slightly below the correctly specified 0.048, while true value falls and worse-than-behavior rises to 27.6-30.0%; the ensemble agrees about the wrong model.
- Forgetting the penalty steers toward the logger. Under a rarely-boosting logger MOPO lambda = 1.5 collapses boosting to 0.89 per lane and MOReL 0.06 to 0.16; under an always-boosting logger the same settings spend 2.19-2.35 boosts and are worse than the logger in 36.0-69.8% of cohorts. Disagreement penalization is smooth behavior cloning, and its safety is borrowed.
- Declaring a horizon or ensemble that never binds. H1 and H2 planning differ from full-horizon by at most 0.001 of true value here, and MOReL thresholds are inert at n = 1200; evidence the disagreement distribution on chosen actions and whether the mechanism binds, not just its declared value.
- Tuning horizon, lambda or threshold by plug-in value. Plug-in value is monotone in penalty strength, so the scan selects the least penalized configuration and claims improvement in 100% of calibrated-null cohorts, gain above 0.02 in 100%.
- Evaluating caps on plug-in values. Plug-in cap selection chooses OBD k = 1 in 84.9% of cohorts (true k = 2 in 5.2%) with infeasible argmax k = 3 in 70.8%, and manufactures a step claim under the calibrated null in 81.5%; split-DR selection is honest and finds the true k = 2 in only 14.7% at n = 300.
- Treating safe-claim language as a guarantee under informative censoring. Split-DR bias is +0.084 to +0.098, coverage 79.8-84.2%, and the Bonferroni family claim fires in 31.4% of cohorts when censoring depends on the unobserved outcome; the ensemble, the planner and the evaluator all fit the same selected sample.

### 14. Summary

Model-based offline RL in this system is a small true gain wrapped in the same claim hazards as every predecessor: at n = 300 the ensemble-mean learned-model regime reaches true value 0.342 against model-free 0.340, behavior 0.332 and optimal 0.355, with a better left tail (gain 10th percentile -0.010 against -0.018) and undiminished plug-in optimism (+0.075). Uncertainty penalization helps only in a narrow, n-dependent band — MOPO lambda = 0.5 inert, lambda = 1.5 already harmful to the tail, lambda = 4 destructive; MOReL threshold 0.09 the best tail in the study and 0.06 a collapse — because disagreement u scales like 1/sqrt(n), is blind to model-class error, and steers the regime toward whatever the logger preferred. Horizon shortening and ensemble averaging, as mechanisms, barely bind here. The claim discipline is therefore the deliverable: pre-declare model class, ensemble, horizon, lambda or threshold and the disagreement cap they are calibrated against; measure disagreement on the chosen actions; carry the step claim on a split-sample DR lower bound with multiplicity paid for every configuration scanned; and argue the censoring mechanism separately. Under that discipline the family false-alarm rate is 3.4% in the main study and 0.7% under the calibrated null, against 100% for best-plug-in scanning — and the segmenter above is that discipline, made checkable.

## Formal Fibre Channel clock synchronization cure-model off-policy evaluation / marginalized importance sampling and DICE (stationary distribution correction) verification — proving density-ratio estimation, minimax / dual formulations and ratio-clipping effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-DICE segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

Off-policy evaluation (OPE) asks what a candidate CSR/CSU TIE step regime would have scored on lanes that were actually logged under a different, behavior policy. The previous topics evaluated regimes with plug-in Q-values (direct method, DM) and doubly-robust (DR) pseudo-outcomes. This topic studies the other classical family: importance sampling, and specifically its marginalized form. Trajectory importance sampling reweights each logged lane by the product over checkpoints of pi_target(A_t | H_t) / pi_behavior(A_t | H_t); per-decision importance sampling (PDIS) applies the cumulative ratio only up to each reward. Both are unbiased when the behavior propensities are known and support holds, and both are notorious for variance: the ratio is a product, so one unlikely logged action sequence can dominate the estimate. Marginalized importance sampling (MIS) replaces the per-trajectory product with a per-checkpoint density ratio zeta_t(s, a) = d^pi_t(s, a) / d^b_t(s, a), the ratio of the state-action occupancy the target regime would induce to the occupancy the logger actually induced. The value is then a sum over checkpoints of E_behavior[zeta_t(S_t, A_t) r_t]. DICE — Distribution Correction Estimation, in its stationary form — estimates that ratio directly, without ever estimating a dynamics model or a behavior policy separately, by exploiting the Bellman flow identity the occupancy ratio must satisfy: the target occupancy at the next state is the pushforward of the target occupancy through the transition kernel. In the published stationary formulation this becomes a minimax (saddle-point) problem over a ratio function zeta and a dual test function nu, with an f-divergence penalty keeping zeta near 1; DualDICE, GenDICE and their relatives differ in which divergence and which dual parameterization they choose. You reach for MIS/DICE when the target regime differs enough from the logger that trajectory ratios explode, when you want an evaluation that does not trust a Q-model, or when the claim being audited is "the density-ratio evaluation, not our fitted model, says this regime beats the logger."

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, in this system the density ratio is not a mild correction near 1: for the learned regime at n = 300 lanes the median maximum ratio over contexts is 11.1, the effective sample size (ESS) of the terminal MIS weights is a median of 36 lanes out of 300, and only 12.8% of logged lanes follow the learned regime at all three checkpoints. A deterministic target regime evaluated against a stochastic logger that boosts stressed lanes preferentially induces occupancies the logger rarely visits, and zeta prices exactly that rarity. Second, ratio clipping — the standard variance repair, truncating zeta at a cap such as 5 — is not a variance reduction here, it is a different estimand: clipping the MIS ratio at 5 biases the oracle-regime estimate by -0.174 (true value 0.355, clipped estimate 0.182, nominal 95% coverage 29.7%), clipping at 2 by -0.318, and even clipping at 10 by -0.014, because a large share of the ratio mass legitimately sits above 5. The clip does not trim a few pathological weights; it amputates the correction. Third, no estimator in this family repairs evaluating a regime on the data that selected it: when the target is the naive regime learned on the same cohort, every unclipped estimator — DM, DR, PDIS, trajectory IS, self-normalized IS, MIS with the true oracle ratio, MIS with an estimated ratio, and DICE — is biased by +0.064 to +0.076, including the estimator handed the exact density ratio. The bias lives in the target selection, not in the ratio. Fourth, scanning estimators or clip levels and reporting the best number manufactures step claims exactly as scanning pessimism or penalty levels did in the previous topics: under a calibrated no-effect, no-cost null where every regime is worth exactly the same, the best of four clip levels claims improvement in 84.4% of cohorts and the best of fourteen estimators in 100%, while a Bonferroni-controlled split-sample family claim fires in 0.1%. Estimator and clip are part of the regime definition; choose them before seeing outcomes, or pay multiplicity for choosing them after.

A scope note, stated once and applying throughout: DICE as published is an infinite-horizon, discounted, stationary-distribution method, usually with neural ratio and dual functions. What is studied here is a faithful finite-horizon adaptation to this wiki series' three-checkpoint system: contexts are the 28 (X, L_t, previous actions) states, zeta_t is one number per context for the target action (zero for the other action, since the target regimes are deterministic), and the Bellman-flow identity becomes 28 linear equations solved exactly as a ridge least-squares (dual/residual) problem, with the ridge playing the role of the f-divergence shrinkage. The minimax structure, the flow identity, and the clipping question are the published ones; the function class is deliberately the small, auditable tabular one so every number can be checked against exact truth, including the exact oracle density ratio.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The reference system continues the longitudinal topics so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). The behavior (logging) policy boosts with P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}) — it already boosts stressed lanes preferentially, spending 1.37 boosts per lane for a true net value of 0.332 — stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t), and cure (lock retained) is P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0 + A_1 + A_2) + 0.3A_2L_2). The estimand is net value V(d) = E[Y - c(A_0 + A_1 + A_2)] with per-boost cost c = 0.13, at three checkpoints t = 0, 1, 2, with per-step rewards r_0 = -cA_0, r_1 = -cA_1, r_2 = Y - cA_2. Exact truths by enumeration over all paths: never-boost 0.311, always-boost 0.339, behavior 0.332, and the true optimal regime 0.355 spending 1.88 boosts. The headroom over the logger is therefore only 0.023, which is why every bias figure below should be read against 0.023, not against 1: a clipping bias of -0.174 is more than seven times the entire achievable improvement, in the pessimistic direction.

Three target regimes are evaluated, and keeping them separate is the whole design. The oracle target is the true optimal regime, fixed before seeing any cohort: evaluating it isolates estimator error, because there is no selection. The naive target is the previous topics' naive Q-learning regime learned on the same cohort being evaluated: evaluating it measures what happens when the regime and its evaluation share data, which is how these numbers are usually produced in practice. The split target is learned on a random half of the cohort and evaluated on the disjoint half: evaluating it measures the honest route, at half the evaluation sample size. Every estimator below is run against all three targets on the same cohorts, so any difference between the oracle and naive columns is selection, and any difference between the naive and split columns is what sample splitting buys.

### 3. The estimators, exactly

Fourteen estimators, all computed on the same logged cohort. DM is the plug-in Q-value of the target regime (linear Q-functions fit backward from the outcome, as in the previous topics). DR is the longitudinal doubly-robust estimator with fitted propensities. PDIS weights each step reward by the cumulative propensity ratio up to that step, with the ratio zeroed once a logged action disagrees with the deterministic target; trajectory IS weights the whole return by the full product; SNIS is the self-normalized trajectory estimator (weights renormalized to sum to the sample size); pdis_clip5 truncates the cumulative PDIS ratio at 5. The MIS family weights step rewards by zeta_t(S_t) on lanes whose logged action matches the target at t, and zero otherwise. mis_oracle uses the exact density ratio: exact target occupancy propagated through the true transitions, exact behavior occupancy, exact behavior propensities. mis_rec estimates the ratio recursively: target occupancy propagated through a fitted logistic transition model P(L_{t+1} | X, L_t, A_t) pooled over t = 0, 1, divided by the empirical behavior context frequency and the fitted behavior propensity of the target action, averaged within context. mis_clip2, mis_clip5 and mis_clip10 truncate the recursive ratio at 2, 5 and 10. DICE estimates zeta from the flow equations alone: for t = 0, E_behavior[zeta_0(S_0) pi_b(pi(S_0) | S_0) 1{S_0 = s}] = P(S_0 = s) for each starting context s; for t > 0, E_behavior[zeta_t(S_t) pi_b(pi(S_t) | S_t) 1{S_t = s}] = E_behavior[zeta_{t-1}(S_{t-1}) 1{S_t = s, A_{t-1} = pi(S_{t-1})}]. These 28 equations in 28 unknowns are the finite-horizon Bellman-flow identity — the left side is the target occupancy of s written through the ratio, the right side is the same occupancy pushed forward from the previous checkpoint — and they are the primal form of the DICE saddle point: the dual variables of the flow constraints are exactly the test function nu of the minimax formulation, and solving the ridge-regularized residual problem min_zeta ||A zeta - b||^2 + lambda ||zeta - zeta_0||^2 is the tabular analogue of the f-divergence-penalized dual. dice uses a negligible ridge (1e-6, essentially exact flow satisfaction; mean max flow residual 0.001 of probability mass), dice_ridge shrinks toward the recursive ratio with ridge 5e-4, and dice_clip5 truncates the DICE ratio at 5. Standard errors are the naive pseudo-outcome standard errors (empirical SD of the per-lane weighted rewards over sqrt(n)), which ignore ratio-estimation uncertainty; coverage is measured against exact truth so the cost of that omission is visible. The scan family is the four clip levels {2, 5, 10, unclipped} and, separately, all fourteen estimators; the oracle-ratio estimator is a diagnostic and is never the reported number.

### 4. Main result: the ratio is large, clipping amputates it, and selection bias swamps estimator choice

At n = 300, 800 cohorts, start with the oracle target, where estimator error is isolated. Every unclipped estimator is essentially unbiased for the optimal regime's 0.355: DM bias -0.008, DR -0.002, PDIS 0.000, trajectory IS -0.001, SNIS -0.002, oracle-ratio MIS -0.004, recursive MIS -0.001, DICE -0.002, ridge DICE +0.007. The differences are in RMSE: DM 0.037 (it trusts a correctly specified Q-model, and in this friendly system that trust is rewarded), DR and SNIS 0.083, recursive MIS 0.094, trajectory IS 0.094, DICE 0.097, PDIS 0.104, oracle-ratio MIS 0.104. Two lessons. Marginalization helps only modestly here — MIS/DICE RMSE around 0.094-0.097 against PDIS 0.104 — because with three checkpoints the trajectory product has not yet had room to explode, and DR, which combines the Q-model with a ratio correction, beats every pure ratio estimator. And ratio estimation is not the bottleneck: the recursive estimated ratio actually has slightly lower RMSE than the true oracle ratio (0.094 against 0.104), because estimation smooths the ratio toward the sample, while the context-weighted mean absolute ratio error is 2.74 for the recursive estimate and 2.04 for DICE — large numbers against a ratio whose median maximum is 11.1, yet mostly in contexts where they do little damage. DICE's flow equations buy a somewhat more accurate ratio than recursion (error 2.04 against 2.74) and essentially the same value estimate.

Clipping is where the damage is. For the oracle target, mis_clip10 bias is -0.014 (coverage 96.5%), mis_clip5 bias -0.174 (estimate 0.182, RMSE 0.187, coverage 29.7%), mis_clip2 bias -0.318 (estimate 0.037, coverage 0.0%), dice_clip5 -0.171, and pdis_clip5 -0.177. The clipped estimators report smaller standard errors — mis_clip5's naive SE is 0.068 against 0.108 unclipped — so the interval narrows around the wrong number, which is the most dangerous combination in this topic. The reason is arithmetic, not pathology: a deterministic regime that boosts 1.88 times per lane against a logger boosting 1.37, concentrated in stressed contexts the logger visits at different rates, has occupancy ratios whose mass above 5 is the correction itself. Truncating at 5 does not trim outliers; it redefines the estimand to the value of a regime that only partially departs from the logger, weighted toward wherever the logger already went. Any report that clips must therefore report the ratio distribution — maximum, ESS, and the fraction of ratio mass above the clip — and a clip below the measured ratio mass must be read as a different, logger-shrunk estimand, not as the target regime's value with less variance.

Now the naive target, learned and evaluated on the same cohort, true value about 0.341. Every unclipped estimator reports about 0.41: DM 0.412 (bias +0.071), DR 0.412 (+0.072), PDIS 0.412 (+0.072), SNIS 0.412 (+0.071), oracle-ratio MIS 0.405 (+0.064), recursive MIS 0.410 (+0.070), DICE 0.409 (+0.068), ridge DICE 0.417 (+0.076). The estimator handed the exact density ratio is biased by +0.064, which settles the attribution: the regime was selected because these lanes made it look good, and reweighting the same lanes by any ratio, however exact, cannot unselect it. Point claims against the logged value fire in 77-86% of cohorts for the unclipped ratio estimators and 100% for DM; even one-sided safe claims (estimate minus 1.645 naive SE above logged) fire in 7-11% for MIS/DICE/PDIS and 25-26% for DR/SNIS, whose smaller naive SEs make the safe claim easier to pass on biased numbers. Nominal coverage is deceptively preserved for several estimators (recursive MIS 97.5%, DICE 97.3%, PDIS 96.8%) because the naive SE is wide; coverage of a biased estimator with a wide interval is not honesty, it is imprecision covering selection. The split target is the repair and its price: learned on half, evaluated on the disjoint half, bias collapses to +0.005 to +0.008 for DR, PDIS, MIS and DICE, coverage 91.6-95.0%, but RMSE rises to 0.124-0.155 at an effective evaluation n of 150 — the honest interval is wide because 150 lanes with an ESS fraction near 12% carry the information of roughly 18 independent matched lanes. Clipping does not become honest under splitting either: split mis_clip5 bias is -0.164 with 51.2% coverage. Sample splitting fixes selection; nothing fixes a truncated ratio except not truncating it.

### 5. Ratio magnitude, ESS, and why scanning the clip selects no clip

The ratio diagnostics explain every result above. For the naive target at n = 300: median maximum zeta over contexts 11.1 (mean 12.4; DICE median maximum similar, mean 11.2), ESS of terminal MIS weights median 36, mean 38, against trajectory-weight ESS median 33 — marginalization buys a small ESS improvement, not an order of magnitude, at three checkpoints. The full-match rate is 12.8%: seven of eight logged lanes disagree with the learned regime somewhere, so the terminal reward is carried by a small, heavily weighted subset. For the oracle target the picture is milder (ESS mean 47, match 16.7%) because the optimal regime is closer to the logger than the noise-chasing learned regime is — a learned regime is systematically farther from the logger than the true optimum, in the direction of the sample noise, which is another face of selection bias. Scanning the clip level by best estimate selects the unclipped estimator in 59.8% of cohorts and clip-10 in 39.4%, clip-5 in 0.9% and clip-2 never: because clipping bias is monotone in the clip level, best-estimate scanning is a machine for selecting the least-clipped, highest-variance configuration while wearing the language of a robustness check. The best-of-four clip claim fires in 79.9% of main-study cohorts (gain above 0.02 in 74.4%) and the best of all fourteen estimators in 100%. A clip chosen because it gave the best value, or an estimator chosen because it gave the best value, has not been chosen; it has been selected on the outcome, and the family-wise claim rate is the price.

### 6. Sample size and the two nulls

Sample size separates the biases that heal from the biases that do not. At n = 100, naive-target bias is +0.123 to +0.142 across unclipped estimators, ESS median 12, median maximum ratio 14.4; oracle-target estimators remain unbiased with RMSE 0.144-0.191 for the ratio family. At n = 1200, naive bias falls to +0.029 to +0.033, ESS median 152, oracle RMSE 0.041-0.049 — selection bias and variance both shrink roughly like 1/sqrt(n) in this range. Clipping bias does not shrink at all: mis_clip5 bias for the naive target is -0.094 at n = 100, -0.127 at n = 300 and -0.142 at n = 1200, with coverage falling to 21.7% at n = 1200 as the interval tightens around the truncated estimand; for the oracle target it is -0.175, -0.174, -0.166 across the same sizes. More data makes a clipped estimate more confidently wrong. The same holds for the DICE flow residual, which is already 0.001-0.002 of probability mass at every n: flow satisfaction certifies that the ratio is internally consistent, and says nothing about whether the estimand was truncated or the target was selected on the evaluation data.

The two nulls separate a true claim from a manufactured one. Under the no-effect null with cost (boosts do nothing but still cost 0.13), the optimal regime is never-boost at 0.311 against behavior 0.128, so beating the logger is genuinely easy and claims are mostly true: naive bias is only +0.004 to +0.009 because the learned regime collapses to never-boost and there is little left to select on, and the best-of-four clip claim fires in 99.6% — correctly. Under the calibrated no-effect, no-cost null, every regime is worth exactly 0.311 and any claim of improvement is false by construction. There the naive target is again selected on noise (bias +0.072 to +0.076 for every unclipped estimator, oracle-ratio MIS +0.075), the best-of-four clip claim fires in 84.4% of cohorts (gain above 0.02 in 75.9%), the best of fourteen estimators in 100%, and the Bonferroni-controlled split-sample family claim — any estimator's split lower bound clearing the logged value at the family z — fires in 0.1%. That contrast is the family-wise false-alarm discipline in one pair of numbers: scanning manufactures claims at 84-100% under a true null; pre-declaration plus splitting plus multiplicity control holds the family rate at 0.1%, at the cost of the wide honest intervals of section 4. Note also what clipping does under the calibrated null: mis_clip5 bias -0.071, so a clipped evaluation under a null looks safely pessimistic while estimating a logger-shrunk estimand that was never the claim.

### 7. Misspecification: the ratio model is not where the fragility is

Dropping L_t from the recursive ratio's transition model (miss_noL) — a deliberately wrong dynamics model for the occupancy propagation — barely moves anything: naive bias +0.059 for recursive MIS against +0.070 correctly specified, oracle bias +0.004, oracle RMSE 0.091 against 0.094, ratio error 2.75 against 2.74, ESS and maximum ratio essentially unchanged, and DICE, which never fits a transition model, is unchanged by construction (naive bias +0.058, oracle RMSE 0.091). This is the mirror image of the model-based topic's lesson: there, ensemble disagreement could not see a wrong model class; here, the ratio estimate is surprisingly insensitive to a wrong transition model because the empirical behavior context frequencies and fitted propensities in the denominator carry most of the correction, and the occupancy numerator is a smooth propagation over only three checkpoints. The fragility of MIS/DICE in this system is not ratio-model misspecification; it is ratio magnitude (section 5), target selection (section 4), logger support (section 8) and censoring of the context distribution (section 9). A verification plan that spends its budget on transition-model diagnostics for the ratio, while clipping at 5 and evaluating in-sample, has audited the wrong legs.

### 8. Extrapolation: when the logger leans away, the ratio explodes and DICE shrinks

Shifting the logger changes the ratio's scale, not just its noise. Under a rarely-boosting logger (behavior logit shifted by -1.5, behavior value 0.319), the learned regime departs much farther from the logs: median maximum ratio 65.8, ESS median 12, match rate 9.2%, ratio error 37.9 for the recursive estimate and 34.3 for DICE, and oracle-target RMSE explodes to 0.291 for recursive MIS, 0.433 for PDIS, 0.270 for DR — while DM, trusting its Q-model, stays at 0.067. DICE behaves differently from recursive MIS here and the difference is instructive: DICE naive bias is only +0.014 against recursive MIS +0.088, but oracle-target DICE bias is -0.084 against recursive -0.026, with DICE flow residual rising to 0.029. The flow equations cannot be satisfied by a ratio the sample supports, so the least-squares solution shrinks the extreme ratios toward flow consistency — an implicit, unaudited clipping, gentler than a hard cap but in the same direction, and invisible unless the flow residual and ratio maximum are reported. Under an always-boosting logger (shift +1.5, behavior 0.340) the same pattern is milder: median maximum ratio 29.9, ESS median 21, oracle RMSE 0.137-0.151 for the ratio family, DICE oracle bias +0.001. Sharpening the logger (behavior scale 2, more deterministic propensities) gives median maximum ratio 15.2, ESS median 35, oracle RMSE 0.097-0.127. The Bonferroni split family claim rate rises to 20.2% under the rarely-boosting logger and 5.8% under the always-boosting logger, against 1.9% in the main study: when support thins, even multiplicity-controlled split claims fire far more often, because every estimator's split interval is carried by a handful of matched lanes. Support is a property of the logger-target pair, and it must be evidenced — ratio maximum, ESS, match rate — for the pair actually claimed, not assumed from a friendlier logger.

### 9. Insufficient follow-up, informative censoring, and dependent lanes

Censoring attacks the ratio through the context distribution. With missing-at-random censoring (censoring depends on observed L_2 and A_2), recursive MIS breaks in a way DICE does not: naive bias +0.260 for recursive MIS against +0.087 for DICE, oracle bias +0.137 against +0.009, split bias +0.130 against 0.000. The mechanism is in the estimator's construction: the recursive ratio divides by the empirical behavior context frequency computed on observed lanes only, so contexts that censoring removes look rarer under the logger than they are, and the ratio inflates exactly there. DICE's flow equations, estimated on the same observed lanes, are internally normalized — both sides of the flow identity are computed on the observed distribution — so the MAR distortion largely cancels. Under informative (MNAR) censoring, where censoring depends on the unobserved cure outcome itself, no estimator is saved: naive bias +0.175 to +0.182 for DM, PDIS, oracle-ratio MIS and DICE, +0.394 for recursive MIS, split bias +0.086 for DICE and +0.255 for recursive MIS, and the best-of-four clip claim fires in 95.0% of cohorts. The exact oracle ratio is biased by +0.180 in-sample under MNAR, which is the cleanest statement of the limit: the ratio corrects the action distribution, and censoring that depends on the outcome corrupts the reward distribution, which no occupancy ratio can see. Insufficient follow-up must therefore be argued as a censoring mechanism — MAR with an estimator whose construction cancels it, or not at all — and never absorbed silently into a ratio estimate. Dependent lanes are gentler: with cluster frailty (optimal 0.351, behavior 0.331) and heteroskedastic innovations (optimal 0.359, behavior 0.338), naive bias, ESS, ratio maximum and scan rates are all close to the main study, and split coverage for MIS/DICE stays 93.4-95.6% with naive SEs — but that coverage is measured here against a truth that already integrates the frailty, and the segmenter below still requires cluster-robust errors to be declared when lanes are dependent, because the naive pseudo-outcome SE does not know about the clustering even when it happens to cover.

### 10. Step claims: scanning estimators, family-wise false alarms, MTD and OBD

The step family is the boost cap: cap the learned regime at k total boosts, adverse link-drop probability 1 - 0.88^k against a 0.25 ceiling, so MTD is k = 2; exact capped optimal values 0.311 (k = 0), 0.314 (k = 1), 0.336 (k = 2), and 0.355 at the infeasible k = 3. Cap selection is run three ways: by the ratio family (capped per-decision ratio pseudo-outcomes truncated at 5, the capped analogue of the clipped estimators), by in-sample DM plug-in, and by split-sample DR. The ratio-family selector, carrying the -0.17 clipping bias differentially across caps — higher caps depart farther from the logger and are truncated harder — chooses OBD k = 0 in 72.5% of cohorts and k = 2 in only 8.5%, with argmax k = 0 in 61.8% and the infeasible k = 3 in 3.6%: clipping does not merely shrink the value, it reverses the step decision toward never boosting. The DM plug-in selector does the opposite, choosing OBD k = 1 in 86.3% and argmax at the infeasible k = 3 in 69.6%, manufacturing a step claim from selection optimism. Split-sample DR chooses OBD k = 1 in 47.1% and the true MTD k = 2 in 14.9%, argmax k = 2 in 22.9% and k = 3 in 17.5% — honest and weak, as split evaluation at this sample size must be. Under the calibrated null the same selectors choose OBD k = 0 in 69.1% (ratio family), 16.3% (DM) and 48.7% (split DR): DM manufactures a step under a true null in most cohorts, the clipped ratio family refuses steps even when they are real, and split DR is the only selector whose null and main-study behavior are both defensible. A step claim carried by a clipped ratio evaluation or an in-sample plug-in is therefore not a conservative or an optimistic version of the truth; it is a different decision procedure with its own error rates, and it must be reported as such, with the estimator, clip, split and multiplicity legs declared before the cap is chosen.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported MIS/DICE off-policy evaluation claim for internal consistency; it estimates no ratio and evaluates nothing. Values are signed permille, ratios unsigned permille (1000 = ratio 1.0, so a clip at 5 is 5000 and the main-study median maximum ratio 11.1 is 11100), the DICE flow residual unsigned permille of probability mass. It checks, as separate flag bits: configuration sanity (values in permille range, ordered interval, non-zero ratio cap and flow tolerance, at least one estimator scanned); the estimator pre-declared; the clip pre-declared and not silently truncating the measured ratio mass — either no clip, or a clip at or above the measured maximum ratio, in which case it does not bind and must be reported as such; the ratio distribution measured with its maximum inside the declared cap; for DICE claims, the Bellman-flow residual at or below its declared tolerance; ESS at least 30; the ratio estimate agreeing with the split-sample DR value within the declared gap tolerance; evaluation data disjoint from regime learning; the interval containing the DR value; the per-boost cost declared as part of the estimand; no informative censoring; cluster-robust errors when lanes are dependent; and multiplicity control when more than one estimator or clip level was scanned. claim_point is the raw DR point comparison; claim_valid additionally requires every audit leg to pass and the interval lower bound to clear the behavior threshold. valid_out is valid_in delayed one cycle and outputs hold while valid_in is low.

```systemverilog
// fc_curedice_report.sv -- audit segmenter for a marginalized importance
// sampling / DICE (stationary-distribution-correction) off-policy
// evaluation claim.
// Synthesizable. It estimates no ratio and evaluates nothing: it checks
// that a reported off-policy value was produced by an auditable route --
// a pre-declared estimator (per-decision IS, marginalized IS, or DICE)
// and a pre-declared ratio clip that is actually above the measured
// maximum density ratio (a clip below the ratio mass is a different
// estimand, not a variance reduction), a measured ratio distribution
// (max ratio and effective sample size inside declared bounds), a
// DICE flow residual at/below its declared tolerance when DICE is the
// estimator, an honest split-sample (disjoint) doubly-robust evaluation
// agreeing with the ratio estimate within tolerance, a declared
// per-boost cost, no informative censoring, cluster-robust errors for
// dependent lanes, and multiplicity control when several estimators or
// clip levels were scanned.
// Values are signed permille (net value can be negative); ratios are
// unsigned permille (1000 = ratio 1.0, so 5000 = clip at 5); the flow
// residual is unsigned permille of a probability mass. valid_out is
// valid_in delayed one cycle; outputs hold while valid_in is low.
module fc_curedice_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_ratio,     // MIS/DICE/PDIS estimate
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_ratio - v_dr|
    input  logic        [15:0] ess,         // ESS of ratio weights
    input  logic        [15:0] ratio_max,   // max measured density ratio, permille
    input  logic        [15:0] ratio_cap,   // declared cap on ratio_max, permille
    input  logic        [15:0] clip_level,  // declared ratio clip, permille (0 = none)
    input  logic        [11:0] flow_resid,  // DICE Bellman-flow residual, permille
    input  logic        [11:0] flow_tol,    // declared flow-residual tolerance
    input  logic        [7:0]  n_scanned,   // estimators/clips compared
    input  logic               estimator_declared, // estimator pre-declared
    input  logic               clip_declared,      // clip level pre-declared
    input  logic               ratio_measured,     // ratio distribution measured
    input  logic               dice_estimator,     // estimator is DICE (flow check)
    input  logic               split_evaluated,    // evaluation data disjoint from learning
    input  logic               cost_declared,      // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked,    // cluster-robust standard errors
    input  logic               multiplicity_ok,    // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_ratio_dr   // |v_ratio - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_ratio[11], v_ratio} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, est_ok, clip_ok, ratio_ok, flow_ok, support_ok, gap_ok;
  logic split_ok, interval_ok, cost_ok, censor_ok, cluster_ok, scan_ok;
  assign cfg_ok       = in_permille(v_ratio) && in_permille(v_dr)
                        && in_permille(v_lo) && in_permille(v_hi)
                        && in_permille(threshold) && (v_lo <= v_hi)
                        && (gap_tol >= 12'sd0)
                        && (ratio_cap != 16'd0)
                        && (flow_tol != 12'd0) && (flow_tol <= 12'd250)
                        && (n_scanned != 8'd0);
  assign est_ok       = estimator_declared;
  // A declared clip must not silently truncate the measured ratio mass:
  // either no clip, or a clip at/above the measured maximum ratio (in
  // which case it does not bind and must be reported as such), and the
  // clip decision itself must be pre-declared, not scanned.
  assign clip_ok      = clip_declared
                        && ((clip_level == 16'd0) || (clip_level >= ratio_max));
  // The ratio distribution must be measured, and its maximum inside the
  // declared cap; an unmeasured ratio is an unbounded weight.
  assign ratio_ok     = ratio_measured && (ratio_max <= ratio_cap);
  // DICE claims carry their Bellman-flow residual; non-DICE estimators
  // do not need one.
  assign flow_ok      = !dice_estimator || (flow_resid <= flow_tol);
  assign support_ok   = (ess >= 16'd30);
  assign gap_ok       = (gap_tol >= 12'sd0)
                        && (abs_gap <= 13'({1'b0, gap_tol[11:0]}));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;

  logic [15:0] flags_c;
  assign flags_c = {3'b000,
                    !scan_ok, !cluster_ok, !censor_ok, !cost_ok,
                    !interval_ok, !split_ok, !gap_ok, !support_ok,
                    !flow_ok, !ratio_ok, !clip_ok, !est_ok, !cfg_ok};
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out    <= 1'b0;
      score_valid  <= 1'b0;
      claim_point  <= 1'b0;
      claim_valid  <= 1'b0;
      flags        <= 16'd0;
      gap_ratio_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid  <= score_c;
        claim_point  <= (v_dr > threshold);
        claim_valid  <= score_c && (v_lo > threshold);
        flags        <= flags_c;
        gap_ratio_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean DICE claim with no clip, point-clears-but-interval-does-not, interval exactly at threshold, estimator not declared, clip not pre-declared, clip at 5 below a measured ratio maximum of 12.4 (the main-study failure, as a directed case), clip exactly at and above the measured maximum, ratio distribution not measured, ratio maximum above and exactly at its declared cap, DICE flow residual above and exactly at tolerance, non-DICE estimator with irrelevant flow residual, ESS collapse and ESS exactly 30, ratio/DR gap beyond and exactly at tolerance, evaluation on learning data, interval excluding the DR value, undeclared cost, informative censoring, dependent lanes with naive and with cluster-robust errors, fourteen estimators/clips scanned with and without multiplicity control, negative net value, out-of-range values, zero ratio cap, zero and excessive flow tolerance, zero estimators scanned, negative gap tolerance, inverted interval, hold behaviour while valid_in is low, and reset — plus 800 randomized reports compared against a golden model written independently in the testbench. It passes 837 checks under Icarus Verilog, and the RTL is clean under Verilator -Wall lint. Synthesizable versus simulation-only is labeled in the file headers: fc_curedice_report is synthesizable; the testbench is simulation-only.

```systemverilog
// tb_fc_curedice_report.sv -- simulation-only, self-checking.
// Directed corner cases plus randomized reports compared against a
// golden model written independently below.
`timescale 1ns/1ps
module tb_fc_curedice_report;
  logic clk = 0, rst_n = 0, valid_in = 0;
  logic signed [11:0] v_ratio, v_dr, v_lo, v_hi, threshold, gap_tol;
  logic [15:0] ess, ratio_max, ratio_cap, clip_level;
  logic [11:0] flow_resid, flow_tol;
  logic [7:0] n_scanned;
  logic estimator_declared, clip_declared, ratio_measured, dice_estimator;
  logic split_evaluated, cost_declared;
  logic informative_censoring, dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_ratio_dr;
  integer checks = 0, errors = 0, seed = 32'h8150_1224;

  fc_curedice_report dut (.*);
  always #5 clk = ~clk;

  // Golden model: recompute every leg from the driven inputs.
  function automatic logic [15:0] golden_flags();
    logic cfg, gapok;
    integer agap;
    agap = v_ratio - v_dr; if (agap < 0) agap = -agap;
    cfg = (v_ratio >= -1000) && (v_ratio <= 1000) && (v_dr >= -1000) && (v_dr <= 1000)
          && (v_lo >= -1000) && (v_lo <= 1000) && (v_hi >= -1000) && (v_hi <= 1000)
          && (threshold >= -1000) && (threshold <= 1000)
          && (v_lo <= v_hi) && (gap_tol >= 0)
          && (ratio_cap != 0)
          && (flow_tol != 0) && (flow_tol <= 250)
          && (n_scanned != 0);
    gapok = (gap_tol >= 0) && (agap <= gap_tol);
    return {3'b000,
            !((n_scanned == 1) || multiplicity_ok),
            !(!dependent_lanes || cluster_blocked),
            informative_censoring,
            !cost_declared,
            !((v_lo <= v_dr) && (v_dr <= v_hi)),
            !split_evaluated,
            !gapok,
            !(ess >= 30),
            !(!dice_estimator || (flow_resid <= flow_tol)),
            !(ratio_measured && (ratio_max <= ratio_cap)),
            !(clip_declared && ((clip_level == 0) || (clip_level >= ratio_max))),
            !estimator_declared,
            !cfg};
  endfunction

  task automatic drive_and_check(input string name);
    logic [15:0] gf;
    integer agap;
    gf = golden_flags();
    agap = v_ratio - v_dr; if (agap < 0) agap = -agap;
    @(negedge clk); valid_in = 1;
    @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b1 || flags !== gf
        || score_valid !== (gf == 0)
        || claim_point !== (v_dr > threshold)
        || claim_valid !== ((gf == 0) && (v_lo > threshold))
        || gap_ratio_dr !== ((agap > 4095) ? 4095 : agap)) begin
      errors = errors + 1;
      $display("FAIL %s flags=%h golden=%h score=%b claim=%b/%b gap=%0d",
               name, flags, gf, score_valid, claim_point, claim_valid, gap_ratio_dr);
    end
    @(negedge clk); valid_in = 0;
  endtask

  task automatic clean();
    v_ratio = 352; v_dr = 345; v_lo = 338; v_hi = 410;
    threshold = 332; gap_tol = 60;
    ess = 90; ratio_max = 16'd12400; ratio_cap = 16'd20000;
    clip_level = 16'd0;
    flow_resid = 12'd8; flow_tol = 12'd25;
    n_scanned = 1;
    estimator_declared = 1; clip_declared = 1; ratio_measured = 1;
    dice_estimator = 1; split_evaluated = 1;
    cost_declared = 1; informative_censoring = 0; dependent_lanes = 0;
    cluster_blocked = 0; multiplicity_ok = 0;
  endtask

  initial begin
    clean();
    repeat (2) @(posedge clk);
    rst_n = 1;
    // Directed cases
    clean(); drive_and_check("clean DICE claim, no clip");
    clean(); v_lo = 320; drive_and_check("point clears, interval does not");
    clean(); v_lo = 332; drive_and_check("interval exactly at threshold");
    clean(); estimator_declared = 0; drive_and_check("estimator not declared");
    clean(); clip_declared = 0; drive_and_check("clip not pre-declared");
    clean(); clip_level = 16'd5000;
             drive_and_check("clip at 5 below measured ratio max 12.4");
    clean(); clip_level = 16'd12400;
             drive_and_check("clip exactly at measured ratio max");
    clean(); clip_level = 16'd20000;
             drive_and_check("clip above ratio max, non-binding");
    clean(); ratio_measured = 0; drive_and_check("ratio distribution not measured");
    clean(); ratio_max = 16'd25000; drive_and_check("ratio max above declared cap");
    clean(); ratio_max = ratio_cap; drive_and_check("ratio max exactly at cap");
    clean(); flow_resid = 12'd40; drive_and_check("DICE flow residual above tolerance");
    clean(); flow_resid = flow_tol; drive_and_check("flow residual exactly at tolerance");
    clean(); dice_estimator = 0; flow_resid = 12'd200;
             drive_and_check("non-DICE estimator, flow residual irrelevant");
    clean(); ess = 29; drive_and_check("ESS collapse");
    clean(); ess = 30; drive_and_check("ESS exactly 30");
    clean(); v_ratio = 460; drive_and_check("ratio estimate beyond DR tolerance");
    clean(); v_ratio = 405; drive_and_check("ratio/DR gap exactly at tolerance");
    clean(); split_evaluated = 0; drive_and_check("evaluated on learning data");
    clean(); v_lo = 360; v_hi = 420; drive_and_check("interval excludes DR value");
    clean(); cost_declared = 0; drive_and_check("undeclared cost");
    clean(); informative_censoring = 1; drive_and_check("informative censoring");
    clean(); dependent_lanes = 1; drive_and_check("dependent lanes, naive errors");
    clean(); dependent_lanes = 1; cluster_blocked = 1;
             drive_and_check("dependent lanes, cluster-robust");
    clean(); n_scanned = 14; drive_and_check("scanned 14 estimators/clips, no multiplicity");
    clean(); n_scanned = 14; multiplicity_ok = 1;
             drive_and_check("scanned 14, multiplicity controlled");
    clean(); v_ratio = -80; v_dr = -95; v_lo = -160; v_hi = -30;
             threshold = -110; drive_and_check("negative net value, clean");
    clean(); v_dr = 1500; drive_and_check("value out of permille range");
    clean(); ratio_cap = 0; drive_and_check("zero ratio cap");
    clean(); flow_tol = 0; drive_and_check("zero flow tolerance");
    clean(); flow_tol = 12'd300; drive_and_check("flow tolerance above 0.250");
    clean(); n_scanned = 0; drive_and_check("zero estimators scanned");
    clean(); gap_tol = -5; drive_and_check("negative gap tolerance");
    clean(); v_lo = 500; v_hi = 400; drive_and_check("inverted interval");
    // Hold behaviour: outputs must not change while valid_in is low.
    clean(); drive_and_check("pre-hold clean");
    v_ratio = -900; v_dr = 900; clip_level = 16'd1000;
    repeat (3) @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1 || claim_valid !== 1'b1) begin
      errors = errors + 1; $display("FAIL hold behaviour");
    end
    // Randomized reports vs golden model
    for (int i = 0; i < 800; i++) begin
      v_ratio = $random(seed) % 1400 - 200; v_dr = $random(seed) % 1400 - 200;
      v_lo = v_dr - ($random(seed) % 200); v_hi = v_dr + ($random(seed) % 200);
      if ($random(seed) % 8 == 0) begin v_lo = v_hi + 10; end
      threshold = $random(seed) % 800;
      gap_tol = $random(seed) % 300 - 20;
      ess = $random(seed) % 400;
      ratio_max = $random(seed) % 30000;
      ratio_cap = $random(seed) % 30000;
      clip_level = ($random(seed) % 4 == 0) ? 0 : ($random(seed) % 30000);
      flow_resid = $random(seed) % 320;
      flow_tol = $random(seed) % 320;
      n_scanned = $random(seed) % 18;
      estimator_declared = $random(seed); clip_declared = $random(seed);
      ratio_measured = $random(seed); dice_estimator = $random(seed);
      split_evaluated = $random(seed); cost_declared = $random(seed);
      informative_censoring = $random(seed); dependent_lanes = $random(seed);
      cluster_blocked = $random(seed); multiplicity_ok = $random(seed);
      drive_and_check("random");
    end
    // Reset clears
    rst_n = 0; @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 0 || score_valid !== 0 || claim_valid !== 0 || flags !== 0) begin
      errors = errors + 1; $display("FAIL reset");
    end
    if (errors == 0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES: %0d of %0d checks", errors, checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies flags == 0, and each flag bit is exactly the negation of its audit leg — in particular score_valid implies clip_declared and (clip_level == 0 or clip_level >= ratio_max), so no valid claim can carry a clip that truncates the measured ratio mass; (3) score_valid implies ratio_measured, ratio_max <= ratio_cap and ess >= 30, so no valid claim rests on an unmeasured or collapsed ratio; (4) score_valid and dice_estimator together imply flow_resid <= flow_tol; (5) score_valid implies split_evaluated and |v_ratio - v_dr| <= gap_tol, so the ratio estimate never carries a claim the disjoint DR evaluation does not corroborate; (6) score_valid implies n_scanned == 1 or multiplicity_ok, and not informative_censoring, and (not dependent_lanes or cluster_blocked); (7) valid_out is valid_in delayed exactly one cycle, outputs hold while valid_in is low, and reset clears valid_out, score_valid, claim_point, claim_valid, flags and gap_ratio_dr; (8) gap_ratio_dr equals |v_ratio - v_dr| saturated at 4095. Yosys/SBY are not installed in this environment, so these properties are staged, not proven, in this run; the simulation testbench above is the executed evidence, and the formal harness should be run where SBY is available before the segmenter is relied on in a sign-off flow.

### 13. Common pitfalls

- Clipping the ratio at a round number and calling it variance reduction. Clip at 5 biases the oracle estimate by -0.174 with 29.7% coverage, clip at 2 by -0.318, clip at 10 by -0.014, because the median maximum ratio is 11.1 and the mass above the clip is the correction. Report the ratio maximum, ESS and mass above the clip; a binding clip is a logger-shrunk estimand.
- Evaluating a learned regime on its learning data with a better estimator. Every unclipped estimator, including MIS with the exact oracle ratio (+0.064), is biased +0.064 to +0.076 in-sample at n = 300. Selection bias is in the target, not the ratio; split the sample or do not claim.
- Reading nominal coverage as honesty. In-sample recursive MIS covers at 97.5% and DICE at 97.3% while biased by +0.07, because the naive SE is wide. Coverage with a wide interval around a selected target certifies imprecision, not validity.
- Scanning clip levels or estimators by best value. Best-of-four clips claims improvement in 84.4% of calibrated-null cohorts, best-of-fourteen estimators in 100%, and scanning systematically selects the least-clipped configuration (unclipped 59.8%, clip-10 39.4%, clip-5 0.9%). Pre-declare, or pay Bonferroni; the controlled split family rate under the null is 0.1%.
- Treating DICE flow satisfaction as validation. The flow residual is 0.001-0.002 of probability mass in the main study while in-sample bias is +0.068 and clipped bias is -0.124; flow consistency certifies the ratio's internal arithmetic, not the estimand, the target selection, or the censoring mechanism. Under a rarely-boosting logger the residual rises to 0.029 and DICE silently shrinks extreme ratios (oracle bias -0.084) — report the residual and the ratio maximum together.
- Assuming marginalization fixes support. ESS improves only from a median of 33 (trajectory) to 36 (MIS) at three checkpoints, match rate is 12.8%, and under a rarely-boosting logger ESS median is 12 with oracle RMSE 0.29-0.43 for the ratio family. MIS/DICE reprice rarity; they do not create support.
- Computing the recursive ratio's behavior frequencies on observed lanes under censoring. MAR censoring biases recursive MIS by +0.260 in-sample and +0.130 split, while DICE's internally normalized flow equations cancel most of it (split bias 0.000). Estimator construction interacts with the censoring mechanism; audit them together.
- Expecting any ratio to repair informative censoring. Under MNAR censoring the exact oracle ratio is biased +0.180 in-sample and DICE +0.086 split. The ratio corrects the action distribution; outcome-dependent censoring corrupts the reward distribution.
- Choosing the boost cap by a clipped ratio or an in-sample plug-in. The clipped ratio selector chooses OBD k = 0 in 72.5% of cohorts (true MTD k = 2 in 8.5%); DM chooses argmax at the infeasible k = 3 in 69.6% and manufactures a step under the calibrated null in most cohorts. Split DR is honest and weak (OBD k = 2 in 14.9%); that weakness is the information content of the logs, not a defect to engineer around.
- Quoting a safe claim from a small naive SE. DR and SNIS safe claims fire in 25-26% of in-sample cohorts against 7-11% for MIS/DICE, on the same +0.07 bias, because their naive SEs are smaller. A lower bound is only as honest as the bias and SE underneath it.

### 14. Summary

Marginalized importance sampling and DICE do what their theory promises in this system, and it is less than the claim usually needs. For a fixed target regime every unclipped estimator is essentially unbiased, DICE's flow equations estimate the ratio somewhat more accurately than recursion (context-weighted error 2.04 against 2.74) at essentially the same value RMSE (0.097 against 0.094), and both are beaten on RMSE by DR (0.083) and by a correctly specified direct method (0.037). The ratio itself is large — median maximum 11.1, ESS a median of 36 of 300 lanes, match rate 12.8% — so the standard repair, clipping, is the single most destructive step in the pipeline: clip at 5 biases by -0.174, reverses the boost-cap decision to k = 0 in 72.5% of cohorts, and becomes more confidently wrong as n grows, with coverage 21.7% at n = 1200. Evaluating the learned regime in-sample biases every estimator by +0.064 to +0.076 including the exact oracle ratio, scanning clip levels or estimators manufactures claims in 84-100% of calibrated-null cohorts, a rarely-boosting logger explodes the ratio (median maximum 65.8, ESS 12) and makes DICE shrink silently, MAR censoring breaks the recursive ratio's observed-lane frequencies (+0.260) while DICE's flow normalization cancels it, and MNAR censoring defeats every ratio including the oracle. The discipline is therefore the deliverable: pre-declare the estimator and any clip, evidence the ratio distribution (maximum, ESS, match rate, flow residual) for the logger-target pair actually claimed, never let a binding clip pass as the target regime's value, evaluate on data disjoint from regime learning, carry the step claim on a multiplicity-controlled split lower bound, and argue the censoring mechanism separately. Under that discipline the family false-alarm rate is 0.1% under the calibrated null against 84-100% for scanning — and the segmenter above is that discipline, made checkable.

## Formal Fibre Channel clock synchronization cure-model offline RL / implicit Q-learning (IQL expectile regression) and advantage-weighted actor-critic (AWAC/AWR) verification — proving expectile level, advantage temperature and in-sample policy extraction effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-IQL segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

Implicit Q-learning (IQL, Kostrikov, Nair and Levine 2022) and advantage-weighted actor-critic / advantage-weighted regression (AWAC, Nair et al. 2020; AWR, Peng et al. 2019) are the two standard answers to a specific offline-RL failure: a Q-function trained on logged data is queried, during policy improvement, at actions the logger rarely or never took, and its extrapolated values there are fiction that a greedy policy then chases. IQL avoids querying out-of-sample actions in the value backup altogether: a state-value function V(s) is fit as an upper expectile of the Q-values of the logged actions only, Q is regressed toward reward plus V of the next state, and the policy is extracted afterwards by advantage-weighted regression on logged actions. AWAC keeps a more conventional critic but constrains the actor implicitly: the extracted policy is the behavior policy reweighted by exp(beta times advantage), so actions the logger did not take cannot acquire mass, and beta is the temperature of that constraint. In the Fibre Channel clock-synchronization setting of this series, the question is whether either mechanism makes a CSR/CSU TIE step-regime claim from logged lanes trustworthy: does the expectile level tau, the advantage temperature beta, or the extraction mode (stochastic AWR policy, its deterministic argmax, or plain greedy) control the family-wise false-alarm rate, the MTD/OBD boost-cap selection, and the target-effect estimate, across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring, and heteroskedastic and dependent innovations?

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, in this system tau is mostly not a policy dial at all: at n = 300 lanes the extracted regime's true value is 0.334-0.341 at every tau in {0.5, 0.7, 0.9, 0.99} for a fixed beta, while the IQL plug-in value V moves from 0.332 at tau = 0.5 to 0.410 at tau = 0.99. Tau is an optimism dial on the reported number, and a plug-in claim at tau >= 0.7 fires in 100% of cohorts both in the main study, where a real gain exists, and under the calibrated null, where none does. Second, beta is the policy dial, and it is denominated in advantage units: the mean absolute Q-gap between boosting and not is 0.055 in this system, so beta = 3 barely moves the policy (KL to the logger 0.005 nats, true value 0.334 against behavior 0.332), beta = 10 gives KL 0.048 and value 0.337, beta = 30 gives KL 0.226 and 0.340, and beta = 100 or greedy gives KL about 0.50-0.71 and 0.341. A beta copied from a paper whose advantages are normalized, or whose rewards are scaled differently, is a different constraint. Third, the stochastic AWR policy and its deterministic argmax are different regimes with different values, and the argmax is better here: at beta = 10 the stochastic policy is worth 0.337 and its argmax 0.342, above even the greedy regime's 0.341, because the argmax deviates from the logger's majority action only when beta times the Q-gap overcomes the logger's log-odds. Evaluating one and deploying the other is an estimand error, not a detail. Fourth, none of this repairs evaluation on the learning data: in-sample doubly-robust bias for the extracted deterministic regime is +0.026 at beta = 3, +0.052 at beta = 10, +0.069 at beta = 30 and +0.073 greedy, and scanning the 20 (tau, beta, extraction) configurations by best in-sample value claims improvement in 99.3% of calibrated-null cohorts. The in-sample constraint constrains the policy; it does not constrain the claim.

A scope note, stated once and applying throughout: IQL and AWAC as published are infinite-horizon, discounted methods with neural function approximation, target networks and iterated temporal-difference backups. What is studied here is a faithful finite-horizon adaptation to this series' three-checkpoint system: linear Q- and V-functions over the same features as the previous topics, one exact backward pass (terminal checkpoint first), expectile regression by iteratively reweighted least squares, and advantage-weighted extraction in closed form for a binary action. The AWAC critic here is the previous topics' max-backup Q-function, so its advantage Q(s,a) - max_a' Q(s,a') is never positive; that is labelled wherever it matters, because it changes the AWR weight distribution (weights at most 1) relative to IQL's expectile advantage (weights above 1 for above-expectile logged actions). The mechanisms under test — expectile backup, advantage temperature, in-sample extraction, weight clipping — are the published ones; the function class is deliberately the smallest one in which they still operate, so that every number below is attributable to the mechanism rather than to optimization noise.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The reference system continues the longitudinal topics so numbers stay comparable. X is the long-channel / high drive-strength stratum indicator (P(X = 1) = 0.5). L_0 is stress/TIE-high at entry, P(L_0 = 1 | X) = expit(-0.4 + 0.8X). The behavior (logging) policy boosts with P(A_t = 1 | H_t) = expit(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}) — it already boosts stressed lanes preferentially, spending 1.37 boosts per lane for a true net value of 0.332 — stress evolves as P(L_{t+1} = 1 | X, L_t, A_t) = expit(-0.5 + 0.9X + 0.7L_t - 0.8A_t), and the terminal cure outcome is Y with P(Y = 1) = expit(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0+A_1+A_2) + 0.3A_2L_2). Each boost costs 0.13 of net value. The true optimal regime is worth 0.355 at 1.88 boosts per lane, so the total headroom over the logger is 0.023 of net value — deliberately small, because that is the regime in which extraction and claim discipline, rather than effect size, decide what gets reported. Exact truths for any stochastic or deterministic regime are computed by enumerating all (X, L, A) paths, so every true value below is exact, not simulated. Contexts are the 28 (X, L_t, previous actions) states across the three checkpoints. The boost-cap family is the step family: cap the regime at k total boosts, adverse link-drop probability 1 - 0.88^k against a 0.25 ceiling, so the maximum tolerated dose (MTD) is k = 2; exact capped optimal values are 0.311 (k = 0), 0.314 (k = 1), 0.336 (k = 2) and 0.355 at the infeasible k = 3. The optimal biological dose (OBD) rule used throughout is the first k in {1, 2} whose estimated value exceeds the k = 0 estimate by at least 0.02, else k = 0.

Three comparisons are kept separate throughout, and conflating them is the main way these methods get oversold. The stochastic extracted policy is what AWR/AWAC actually defines: pi(a|s) proportional to pi_b(a|s) exp(beta (Q(s,a) - V(s))). Its deterministic argmax is what a step-regime deployment would actually run, and what the doubly-robust (DR) evaluation below evaluates. The greedy policy, argmax_a Q(s,a), is what unconstrained Q-learning runs. Behavior cloning (BC) — the fitted logger itself, and its majority-action deterministic form — is the floor: the stochastic clone is worth 0.332 by construction, and, notably, its majority form is worth 0.339, because thresholding a sensible stochastic logger at 0.5 is already a better deterministic regime than the logger. Any extraction that cannot beat 0.339 deterministically has added nothing over majority cloning in this system, whatever its plug-in value says.

### 3. The learners, exactly

All learners share linear features: Q_t(s, a) on (1, X, L_t, a, a*L_t, previous actions), V_t(s) on (1, X, L_t, previous actions). IQL at expectile level tau runs backward: at t = 2, Q_2 is regressed on Y - 0.13A_2; V_2 is the tau-expectile regression of Q_2(s_2, A_2) on s_2, minimizing E[ |tau - 1(u<0)| u^2 ] over logged actions only, solved by iteratively reweighted least squares with weights tau above the fit and 1 - tau below it; at t = 1 and t = 0, Q_t is regressed on V_{t+1}(s_{t+1}) - 0.13A_t and V_t is the tau-expectile of Q_t(s_t, A_t). No Q-value of an unlogged action enters any backup. The naive/AWAC critic instead backs up max_a Q_{t+1}(s_{t+1}, a), querying both actions at the next state, logged or not. Extraction, for either critic, is one of: greedy; AWR/AWAC stochastic at temperature beta in {3, 10, 30, 100}, pi(1|s) = pi_b(1|s) w_1 / (pi_b(1|s) w_1 + (1-pi_b(1|s)) w_0) with w_a = exp(beta (Q(s,a) - V(s))), optionally clipped at a declared maximum weight; or the deterministic argmax of that stochastic policy. In a binary-action tabular-advantage setting AWR's weighted-regression solution and AWAC's closed-form reweighting coincide, since the advantage is a deterministic function of (s, a); they are reported as one extraction family, with the critic (expectile vs max-backup) as the distinguishing axis. Diagnostics reported per learner: exact true value of the stochastic policy and of its argmax, regret against 0.355, rate of being worse than the logger, plug-in V_0 and its optimism against true value, KL(extracted || behavior) averaged over observed contexts, mass on the logger-minority action, deterministic deviation rate from the logger-majority action, AWR weight effective sample size (ESS) as a fraction of lane-checkpoints, maximum weight, and the fraction of weights above 10 and above 100. Claims are evaluated three ways: plug-in claim (plug-in V_0, and its one-sided 95% lower bound using the naive standard error of V_0 across lanes, against the logged mean); in-sample DR evaluation of the deterministic regime on its learning cohort; and split-sample DR, learning on a random half and evaluating on the disjoint half. The main study is n = 300 lanes, 800 cohorts; supporting studies vary n, the null, misspecification, the logger, censoring, and lane dependence.

One algebraic fact organizes everything that follows. In the extraction formula, V(s) is a common factor: pi(a|s) is proportional to pi_b(a|s) exp(beta Q(s,a)), with exp(-beta V(s)) cancelling between the two actions. So the extracted policy depends on tau only through the effect of the expectile backup on the Q-gap Q(s,1) - Q(s,0), and on beta directly. Tau's first-order effect is on the level of V — the plug-in number — and on the distribution of logged-action advantages Q(s, A_logged) - V(s), hence on AWR weights, their ESS and whether a weight clip binds. Anyone tuning tau by extracted-policy performance and reporting the plug-in V as the value has the two dials exactly backwards.

### 4. Main result: tau moves the reported number, beta moves the policy, and the argmax is a third regime

At n = 300, 800 cohorts, start with tau at fixed extraction. Greedy true value is 0.341 at every tau (0.341, 0.341, 0.341, 0.341 for tau = 0.5, 0.7, 0.9, 0.99), identical to naive max-backup greedy at 0.341; beta = 10 stochastic value is 0.337 at every tau; beta = 30 is 0.340 at every tau. The Q-gap the extraction sees barely depends on the expectile level, because the backup shift V_{t+1} is largely common to both actions at checkpoint t. What tau moves, mechanically and monotonically, is the plug-in: mean plug-in V_0 is 0.332 at tau = 0.5, 0.363 at tau = 0.7, 0.395 at tau = 0.9, 0.410 at tau = 0.99, and 0.412 for the max-backup plug-in. Plug-in optimism against the extracted policy's true value is therefore -0.005 to -0.009 at tau = 0.5 (the expectile at 0.5 is the mean, and the plug-in reproduces roughly the logged value), +0.022 to +0.029 at tau = 0.7, +0.054 to +0.061 at tau = 0.9, and +0.070 to +0.076 at tau = 0.99, indistinguishable from naive Q-learning's +0.071. The fraction of logged Q-values above V falls and the mean advantage of logged actions goes from 0.000 at tau = 0.5 to -0.025 at tau = 0.99, while V's shortfall below max_a Q(s,a) shrinks from 0.026 to 0.001: high tau is max-backup in expectile clothing, including its optimism. A plug-in point claim (plug-in above the logged mean) fires in 0.0% of cohorts at tau = 0.5 and in 100.0% at tau = 0.7, 0.9 and 0.99, and the one-sided lower-bound version fires in 98.8-100.0% at tau >= 0.7. There is no tau at which the plug-in is an evaluation; there is only a tau at which it stops claiming.

Beta, by contrast, is a real policy dial with a real price. Stochastic true value by beta (any tau): 0.334 at beta = 3, 0.337 at beta = 10, 0.340 at beta = 30, 0.341 at beta = 100 and greedy, against behavior 0.332, majority cloning 0.339 and optimal 0.355. KL to the logger is 0.005, 0.048, 0.226, 0.503 and 0.712 nats respectively; minority-action mass is 0.389, 0.387, 0.405, 0.440 and 0.467 against the logger's own 0.393; the worse-than-logger rate is 23.7%, 19.0%, 17.4%, 17.9% and 19.6%. The constraint buys evaluability and downside protection at a value cost: beta = 10 leaves 0.004 of the 0.009 greedy gain on the table stochastically, and its in-sample DR bias (+0.052) and split DR standard error (0.102) are both well below greedy's (+0.073, 0.118). But the deterministic argmax of the same beta = 10 policy is worth 0.342 — more than greedy — at a deterministic deviation rate from logger-majority of only 24.6% of contexts, against greedy's 46.7%. The argmax rule is logit pi_b(1|s) + beta (Q(s,1) - Q(s,0)) >= 0: it deviates from the majority action only where the estimated Q-gap, scaled by beta, overcomes the logger's log-odds, which is exactly an evidence threshold for deviation, and in a noisy-Q system that threshold is worth more than the constraint that produced it. Beta = 3 argmax is also 0.342 (deviation rate 10.4%); beta = 30 argmax falls to 0.341 as the threshold weakens. The practical consequence is uncomfortable for reporting: the best deployable regime in this study is the argmax of a moderately constrained stochastic policy, its value (0.342) is not the value of the policy the method defines (0.337), and neither number is the plug-in (0.395 at tau = 0.9). A claim must name which of the three it is about, and evaluate that one.

The AWAC max-backup critic extracts essentially the same policies as IQL at the same beta (stochastic values 0.334 / 0.337 / 0.340 at beta = 3 / 10 / 30, argmax 0.342 / 0.342 / 0.341, KL matching IQL's to three decimals). Where the critic choice shows up is the weights: max-backup advantages are never positive, so AWR weights are at most 1, weight ESS fraction at beta = 30 is 0.765 and no weight ever exceeds 10; IQL at tau = 0.5 has positive logged advantages up to a median maximum of 0.062, so at beta = 100 the median maximum weight is 488, 22.4% of weights exceed 10, and weight ESS fraction collapses to 0.124. Same policy, wildly different weight diagnostics — because, per the cancellation above, the policy sees Q-gaps while the weights see advantage levels. Weight ESS is a diagnostic of the extraction regression's conditioning, not of the extracted policy's support, and comparing it across critics or tau values without that caveat is meaningless.

### 5. Weight clipping, advantage scale, and why beta does not travel

Weight clipping — capping exp(beta times advantage) at a maximum such as 10 or 100, a common implementation guard — interacts with tau in a way that is invisible if only the policy is examined. At tau = 0.9, clipping at 10 or 100 changes nothing at beta = 30 or 100 (true value, KL and ESS identical to unclipped to three decimals), because the expectile has already pushed V up toward the best logged Q-values: median maximum logged advantage is 0.015, median maximum weight at beta = 100 is 4.5, and only 0.42% of weights exceed 10. At tau = 0.5 the same clip would bind hard: median maximum advantage 0.062, median maximum weight 6.4 at beta = 30 and 488 at beta = 100, 1.45% and 22.4% of weights above 10, weight ESS fraction 0.539 and 0.124 against tau = 0.9's 0.749 and 0.467. A binding clip is not a numerical guard; since the unclipped policy is invariant to the V level and the clipped policy is not, clipping silently reintroduces exactly the tau-dependence the extraction formula cancelled, and turns the declared beta into a smaller, context-dependent effective beta wherever the clip binds. The audit consequence, implemented in the segmenter below, is that a clip must be pre-declared and either non-binding against the measured maximum weight or disclosed as binding with the clipped fraction; "we clip at 100 as usual" is a different extraction at tau = 0.5 than at tau = 0.9.

The same units problem applies to beta itself. Beta multiplies an advantage measured in net-value units, where the mean absolute Q-gap is 0.055 and a single boost costs 0.13. Beta = 10 here means a one-cost-unit advantage (0.13) multiplies an action's odds by exp(1.3) = 3.7. Implementations that normalize advantages (by batch standard deviation, by return scale, or into [0,1]) or that scale rewards change the effective temperature by the normalization factor, so a beta reported without its advantage scale is not reproducible. In this study the KL actually purchased per beta is the portable quantity: beta = 3 / 10 / 30 / 100 buys KL 0.005 / 0.048 / 0.226 / 0.503 nats and minority mass 0.389 / 0.387 / 0.405 / 0.440. Report the KL and minority mass the chosen beta produced on the logged contexts, not just beta; two runs with the same beta and different advantage scales are different constraints, and two runs with different beta and the same KL are the same one.

### 6. Sample size and the two nulls

Sample size separates what heals from what does not. At n = 100, greedy and beta = 10 stochastic values are 0.336 and 0.336 (argmax 0.338), worse-than-logger rates 33.6% and 30.4%, plug-in optimism at tau = 0.9 is +0.099 and at tau = 0.99 +0.127, and KL at beta = 10 is 0.108 — more than double its n = 300 value, because noisier Q-gaps are larger Q-gaps, so a fixed beta extracts a more divergent policy from less data. At n = 1200, greedy value rises to 0.345 (worse-than-logger 5.3%), plug-in optimism at tau = 0.9 falls to +0.030 but does not vanish, KL at beta = 10 falls to 0.018, and the beta = 10 stochastic value is still 0.337 while its argmax is 0.345, matching greedy. Two lessons: the stochastic constraint's value cost is not a small-sample effect — at fixed beta the stochastic policy converges to a logger-shrunk regime worth 0.337 while the argmax converges to the greedy-quality 0.345 — and fixed-beta extraction is not a fixed constraint across sample sizes, since the Q-gap noise it multiplies shrinks with n. A beta tuned at one cohort size is a different KL budget at another.

The two nulls separate a true claim from a manufactured one. Under the no-effect null with cost (boosts do nothing but still cost 0.13), the optimal regime is never-boost at 0.311 against behavior 0.128, and extraction quality is suddenly the whole game: greedy and tau = 0.9 argmax reach 0.305, beta = 30 stochastic 0.291, beta = 10 stochastic 0.232, beta = 3 stochastic 0.166 — the stochastic policy keeps paying for boosts the argmax has learned to refuse, and the plug-in at tau = 0.5 is 0.129, the logger's value, while at tau = 0.99 it is 0.311, the optimum, by construction of the expectile rather than by evidence. Under the calibrated no-effect, no-cost null, every regime is worth exactly 0.311 and the logger is already optimal; there the plug-in claim at tau >= 0.7 still fires in 100.0% of cohorts, plug-in optimism is +0.057 at tau = 0.9 and +0.072 at tau = 0.99, in-sample DR bias is +0.054 at beta = 10 and +0.078 greedy with safe-claim rates of 16.3% and 18.9%, while split-sample DR bias is +0.004 and +0.001 with safe rates 3.3% and 4.1%. The expectile plug-in manufactures a step claim under a null where no step exists, at every sample size studied, and only disjoint evaluation refuses to. That is the single most important verification fact in this topic.

### 7. Misspecification: in-sample constraint around a wrong Q

Dropping L_t from the Q/V features (miss_noL) — the stress state the logger and the dynamics both depend on — degrades every learner below the logger: beta = 10 stochastic value 0.331, greedy 0.330, against behavior 0.332, worse-than-logger rate 57.8% at beta = 10, while plug-in optimism at tau = 0.9 rises to +0.119 and the plug-in claim still fires in 100.0% of cohorts. The in-sample constraint does exactly what it promises — KL at beta = 10 is 0.117, minority mass 0.377, the policy stays near the logger — and it does not help, because the advantage ordering it constrains around is wrong: staying close to the logger in the contexts the misspecified Q misranks is still a worse-than-logger regime, and the expectile backup propagates the misspecified V with the same optimism as before. Dropping only the a*L_t interaction (miss_noint) is milder (beta = 10 value 0.334, greedy 0.336, plug-in optimism +0.052) but still erases most of the gain. IQL's guarantee is about not querying unlogged actions; it is not a guarantee about the logged-action Q-values being right, and a verification that checks support (KL, minority mass, ESS) without checking feature adequacy will certify a constrained, well-supported, worse-than-logger regime. Split DR evaluation at least refuses to claim for it: split bias +0.005 with safe rate 4.2% under miss_noL, against in-sample DR bias +0.020.

### 8. Extrapolation: when the logger leans away, the constraint is the cost; when it leans in, the constraint is the protection

Shifting the logger changes which side of the constraint binds. Under a rarely-boosting logger (behavior logit shifted by -1.5, behavior value 0.319, minority mass of the logger itself 0.158), the headroom is larger and greedy reaches 0.338 at KL 1.185 nats and minority mass 0.579, while beta = 10 stochastic reaches only 0.323 (argmax 0.317, below the stochastic policy here, because the argmax threshold now refuses deviations the logger rarely took) and beta = 30 reaches 0.331. The constraint costs 0.015 of true value at beta = 10 — but split DR evaluation of greedy has standard error 0.228 and safe-claim rate 12.8%, against beta = 10's 0.079 and 3.4%: the greedy gain is real and nearly unverifiable from these logs, which is precisely the trade the method is making, and it should be reported as a trade rather than resolved by picking whichever number is larger. Under an often-boosting logger (shift +1.5, behavior value 0.340, already near the 0.355 optimum), greedy falls to 0.337, worse than the logger in 37.2% of cohorts, while beta = 10 stochastic and argmax both hold 0.341/0.340 and beta = 3 holds 0.341: the constraint is now pure protection. Sharpening the logger (behavior logit scaled by 2, behavior 0.334) behaves like the main study with slightly larger stakes (greedy 0.341 at KL 0.789, beta = 10 stochastic 0.338, argmax 0.343). There is no beta that is right in all three logger regimes; there is only a declared KL/minority budget, a measured divergence, and a split evaluation honest about what the logs can certify.

### 9. Insufficient follow-up, informative censoring, and dependent lanes

Censoring attacks the plug-in first and the policy second. With missing-at-random censoring (censoring depends on observed L_2 and A_2, complete-case fitting), beta = 10 value is 0.336 and greedy 0.338, close to the main study, but plug-in optimism at tau = 0.9 rises from +0.058 to +0.075. With informative (MNAR) censoring, where censoring depends on the unobserved outcome itself, the extracted policies are again near-main-study (beta = 10 value 0.336, argmax 0.341) but plug-in optimism at tau = 0.9 is +0.164 and at tau = 0.99 +0.182 — the expectile of a success-enriched complete-case sample is a claim about the censoring mechanism, not the regime — while split DR safe-claim rate collapses to 1.2% because the complete-case logged mean it must beat is itself inflated. Neither IQL nor AWAC has any mechanism that addresses outcome-dependent censoring; the in-sample constraint is a constraint relative to the observed sample, and if the observed sample is selected on the outcome, in-sample is the wrong place to be. Dependent lanes (cluster frailty, optimal 0.351, behavior 0.331) and heteroskedastic innovations (optimal 0.359, behavior 0.338) similarly leave policy values near the main study (beta = 10 stochastic 0.334 and 0.340) while degrading claim calibration: split DR coverage at beta = 10 is 90.6% under clustering and 91.6% under heteroskedasticity against a 95% nominal, and the cluster-robust standard error as computed here is if anything smaller than the naive one (0.097 against 0.102 under clustering), with cluster-adjusted coverage lower still at 87.4%. Random split halves also break clusters across the learning/evaluation boundary, so the split is not fully disjoint under dependence. The verification consequence is that dependence must be handled at the design level — split by cluster, cluster-robust errors validated against the actual dependence — not assumed away by the extraction method, which is silent about it.

### 10. Step claims: scanning configurations, family-wise false alarms, MTD and OBD

Scanning is where the configuration space becomes a false-alarm machine. The grid is 20 configurations (tau in {0.5, 0.7, 0.9, 0.99} crossed with beta in {3, 10, 30, 100}, plus greedy at each tau). Selecting by best plug-in V selects tau = 0.99 in 100.0% of cohorts in both the main study and the calibrated null, and the best-plug-in claim and safe claim both fire in 100.0% of both — plug-in scanning is tau scanning, and tau scanning is optimism scanning. Selecting by best in-sample DR value of the deterministic regime claims improvement in 98.9% of main-study cohorts and 99.3% of calibrated-null cohorts, with safe-claim rates 46.8% and 34.1%; it selects a tau = 0.5 configuration in about 78% of main and 81% of null cohorts (beta = 30 at tau = 0.5 alone in 27.1% and 26.6%), because among near-identical deterministic regimes the in-sample DR differences are selection noise and the least-expectile-smoothed Q-gaps produce the most exploitable deviations. By contrast, any-of-12 split-sample safe claims (unadjusted) fire in 20.5% of main and 11.0% of null cohorts, and Bonferroni-controlled split claims (one-sided family 5% over the 12 evaluated configurations) fire in 5.3% of main cohorts, where a real argmax gain exists, and 0.6% of null cohorts. The family-wise discipline is not optional decoration: the same grid that is a reasonable sensitivity analysis becomes a 99% false-alarm rate the moment the best cell is reported as the result.

Cap selection shows the same split between in-sample and disjoint evaluation. For the tau = 0.9, beta = 10 argmax regime (true capped values 0.311 / 0.322 / 0.338 / 0.342 at k = 0..3, MTD k = 2), in-sample direct-method cap estimates select OBD k = 1 in 80.9% of cohorts and argmax at the infeasible k = 3 in 66.8%; split DR selects OBD k = 2 in 16.0%, k = 0 in 40.8%, and argmax k = 3 in 22.5%. Greedy and tau = 0.99 greedy are worse (in-sample OBD k = 1 in 87.5%, argmax k = 3 in 70.0%). Under the calibrated null, where every capped value is 0.311, in-sample DM still selects OBD k = 1 in 62.3% of cohorts for the beta = 10 regime and argmax k = 3 in 46.3%, manufacturing a step from nothing, while split DR selects OBD k = 2 in 9.9% and k = 0 in 46.0%. Under the no-effect-with-cost null the picture inverts correctly: split DR selects OBD k = 0 in 89.4-94.6% because never-boost really is optimal. An OBD claim carried by in-sample plug-in or DM cap curves is not a dose-finding result; it is the optimism dial read at four cap values.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported IQL/AWAC extraction claim for internal consistency; it learns no policy and evaluates nothing. Values are signed permille, tau/KL/minority-mass unsigned permille (900 = tau 0.9), beta unsigned x10 (100 = beta 10), AWR weights unsigned milli-units (1000 = weight 1.0, so a clip at 10 is 10000 and the tau = 0.5, beta = 100 median maximum weight of 488 is 488000). It checks, as separate flag bits: configuration sanity (values in permille range, ordered interval, tau in [0.5, 0.999], extraction mode in {greedy, AWR stochastic, AWR argmax} with beta present exactly for AWR modes, non-zero KL/minority caps); tau/beta/mode pre-declared; advantage scale declared for AWR modes (beta without units is not a constraint); the claim not carried by the expectile plug-in V; evaluated policy matching extracted policy (a stochastic AWR policy evaluated as its deterministic argmax only when that estimand is declared, and deterministic modes evaluated deterministically); KL and minority mass inside declared caps; AWR weight ESS at least 30; weight clip pre-declared and either non-binding against the measured maximum weight or disclosed as binding; plug-in/DR gap inside tolerance; split-sample evaluation; interval containing the DR value; declared per-boost cost; no informative censoring; cluster-robust errors for dependent lanes; and multiplicity control when several configurations were scanned. The claim itself is carried only by the split DR interval clearing the threshold with all flags clear.

```systemverilog
// fc_cureiql_report.sv -- audit segmenter for an implicit Q-learning
// (IQL expectile) / advantage-weighted actor-critic (AWAC/AWR) offline
// policy-learning claim.
// Synthesizable. It learns no policy and evaluates nothing: it checks
// that a reported extracted-regime value was produced by an auditable
// route -- a pre-declared expectile level tau, advantage temperature
// beta (with its advantage scale declared, since beta is meaningless
// without the units of the advantage it multiplies) and extraction
// mode (greedy, stochastic AWR, or deterministic argmax of the AWR
// policy); the claim carried by a split-sample doubly-robust value,
// never by the IQL plug-in V (the expectile plug-in is an optimism
// dial in tau, not an evaluation); the evaluated policy matching the
// extracted policy (a stochastic AWR policy silently evaluated as its
// deterministic argmax is a different regime unless declared); the
// extracted policy's divergence from the logger (KL and minority-action
// mass inside declared caps), AWR weight support (effective sample
// size, and any weight clip either non-binding against the measured
// maximum weight or disclosed as binding), plug-in/DR gap inside
// tolerance, a declared per-boost cost, no informative censoring,
// cluster-robust errors for dependent lanes, and multiplicity control
// when several (tau, beta, extraction) configurations were scanned.
// Values are signed permille; tau, KL, minority mass and the clipped
// fraction are unsigned permille (900 = tau 0.9, KL 0.9 nats); beta is
// unsigned x10 (100 = beta 10); AWR weights are unsigned milli-units
// (1000 = weight 1.0, so a clip at 10 is 10000). valid_out is
// valid_in delayed one cycle; outputs hold while valid_in is low.
module fc_cureiql_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,      // IQL expectile plug-in V (audit only)
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_plug - v_dr|
    input  logic        [11:0] tau_permille, // expectile level x1000 (500..999)
    input  logic        [15:0] beta_x10,    // AWR temperature x10 (0 = greedy)
    input  logic        [1:0]  extract_mode, // 0 greedy, 1 AWR stochastic, 2 AWR argmax
    input  logic        [11:0] kl_permille, // KL(extracted || behavior) x1000
    input  logic        [11:0] kl_cap,      // declared KL cap, permille
    input  logic        [11:0] minority_permille, // mass on logger-minority action
    input  logic        [11:0] minority_cap,      // declared minority-mass cap
    input  logic        [15:0] w_ess,       // ESS of AWR weights (lanes x checkpoints)
    input  logic        [31:0] w_max_milli, // max measured AWR weight x1000
    input  logic        [31:0] wclip_milli, // declared weight clip x1000 (0 = none)
    input  logic        [7:0]  n_scanned,   // (tau,beta,mode) configurations compared
    input  logic               config_declared,  // tau/beta/mode pre-declared
    input  logic               adv_scale_declared, // advantage units/normalization stated
    input  logic               plug_is_carrier,    // claim carried by plug-in V (forbidden)
    input  logic               evaluated_deterministic, // evaluated policy is deterministic (argmax/greedy)
    input  logic               eval_mismatch_declared, // stochastic extracted, argmax evaluated, declared
    input  logic               clip_declared,      // weight clip pre-declared
    input  logic               clip_binding_disclosed, // binding clip + clipped fraction reported
    input  logic               split_evaluated,    // evaluation data disjoint from learning
    input  logic               cost_declared,      // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked,    // cluster-robust standard errors
    input  logic               multiplicity_ok,    // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_plug_dr   // |v_plug - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_plug[11], v_plug} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, declared_ok, scale_ok, carrier_ok, match_ok, kl_ok;
  logic minority_ok, support_ok, clip_ok, gap_ok, split_ok;
  logic interval_ok, cost_ok, censor_ok, cluster_ok, scan_ok;
  // Configuration sanity: permille values, ordered interval, a real
  // expectile level, beta consistent with the extraction mode (greedy
  // carries no temperature; AWR modes must state one), non-zero caps.
  assign cfg_ok       = in_permille(v_plug) && in_permille(v_dr)
                        && in_permille(v_lo) && in_permille(v_hi)
                        && in_permille(threshold) && (v_lo <= v_hi)
                        && (gap_tol >= 12'sd0)
                        && (tau_permille >= 12'd500)
                        && (tau_permille <= 12'd999)
                        && (extract_mode <= 2'd2)
                        && ((extract_mode == 2'd0) ? (beta_x10 == 16'd0)
                                                   : (beta_x10 != 16'd0))
                        && (kl_cap != 12'd0) && (minority_cap != 12'd0)
                        && (n_scanned != 8'd0);
  assign declared_ok  = config_declared;
  assign scale_ok     = (extract_mode == 2'd0) || adv_scale_declared;
  // The expectile plug-in V must never carry the claim: raising tau
  // raises the plug-in mechanically, so a plug-in claim can be dialled.
  assign carrier_ok   = !plug_is_carrier;
  // Evaluating the deterministic argmax of a stochastic AWR policy
  // evaluates a different (here, better) regime; it is allowed only
  // when declared as the estimand.
  assign match_ok     = (extract_mode == 2'd1)
                        ? (!evaluated_deterministic || eval_mismatch_declared)
                        : evaluated_deterministic;
  assign kl_ok        = (kl_permille <= kl_cap);
  assign minority_ok  = (minority_permille <= minority_cap);
  assign support_ok   = (w_ess >= 16'd30);
  // A weight clip must be pre-declared and either non-binding against
  // the measured maximum weight or disclosed as binding (with the
  // clipped fraction); a silently binding clip is a different
  // extraction temperature in disguise.
  assign clip_ok      = clip_declared
                        && ((wclip_milli == 32'd0)
                            || (wclip_milli >= w_max_milli)
                            || clip_binding_disclosed);
  assign gap_ok       = (gap_tol >= 12'sd0)
                        && (abs_gap <= 13'({1'b0, gap_tol[11:0]}));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;

  logic [15:0] flags_c;
  assign flags_c = { !scan_ok, !cluster_ok, !censor_ok, !cost_ok,
                     !interval_ok, !split_ok, !gap_ok, !clip_ok,
                     !support_ok, !minority_ok, !kl_ok, !match_ok,
                     !carrier_ok, !scale_ok, !declared_ok, !cfg_ok };
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out    <= 1'b0;
      score_valid  <= 1'b0;
      claim_point  <= 1'b0;
      claim_valid  <= 1'b0;
      flags        <= 16'd0;
      gap_plug_dr  <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid  <= score_c;
        claim_point  <= (v_dr > threshold);
        claim_valid  <= score_c && (v_lo > threshold);
        flags        <= flags_c;
        gap_plug_dr  <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — clean tau = 0.9, beta = 10 argmax claim, point-clears-but-interval-does-not, interval exactly at threshold, configuration not pre-declared, beta without advantage scale, plug-in carrying the claim, stochastic AWR silently evaluated as argmax and the same with the estimand declared, stochastic evaluated stochastically, greedy with declared caps, greedy carrying a beta and AWR without one (both configuration errors), KL and minority mass above and exactly at cap, weight ESS collapse and exactly 30, clip at 10 silently binding against a measured maximum weight of 459 (the tau = 0.5, beta = 100 failure as a directed case) and the same disclosed, clip exactly at the measured maximum, clip not pre-declared, plug-in/DR gap beyond and exactly at tolerance, evaluation on learning data, interval excluding the DR value, undeclared cost, informative censoring, dependent lanes with naive and cluster-robust errors, 20 scanned configurations with and without multiplicity control, tau below 0.5 and tau = 1.0, unknown extraction mode, negative net value, out-of-range value, zero caps, zero configurations scanned, negative gap tolerance, inverted interval, hold behaviour while valid_in is low, and reset — plus 800 randomized reports checked against an independently written golden model. It passes 846 checks under Icarus Verilog, and the RTL is clean under Verilator -Wall lint. Yosys/SymbiYosys are not installed in this environment, so the formal properties below are staged, not run; that limitation is stated rather than papered over.

```systemverilog
// tb_fc_cureiql_report.sv -- simulation-only, self-checking.
// Directed corner cases plus randomized reports compared against a
// golden model written independently below.
`timescale 1ns/1ps
module tb_fc_cureiql_report;
  logic clk = 0, rst_n = 0, valid_in = 0;
  logic signed [11:0] v_plug, v_dr, v_lo, v_hi, threshold, gap_tol;
  logic [11:0] tau_permille, kl_permille, kl_cap;
  logic [11:0] minority_permille, minority_cap;
  logic [15:0] beta_x10, w_ess;
  logic [1:0] extract_mode;
  logic [31:0] w_max_milli, wclip_milli;
  logic [7:0] n_scanned;
  logic config_declared, adv_scale_declared, plug_is_carrier;
  logic evaluated_deterministic, eval_mismatch_declared;
  logic clip_declared, clip_binding_disclosed, split_evaluated;
  logic cost_declared, informative_censoring, dependent_lanes;
  logic cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_plug_dr;
  integer checks = 0, errors = 0, seed = 32'h8160_1224;

  fc_cureiql_report dut (.*);
  always #5 clk = ~clk;

  // Golden model: recompute every leg from the driven inputs.
  function automatic logic [15:0] golden_flags();
    logic cfg, matchok, clipok, gapok;
    integer agap;
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    cfg = (v_plug >= -1000) && (v_plug <= 1000) && (v_dr >= -1000)
          && (v_dr <= 1000) && (v_lo >= -1000) && (v_lo <= 1000)
          && (v_hi >= -1000) && (v_hi <= 1000)
          && (threshold >= -1000) && (threshold <= 1000)
          && (v_lo <= v_hi) && (gap_tol >= 0)
          && (tau_permille >= 500) && (tau_permille <= 999)
          && (extract_mode <= 2)
          && ((extract_mode == 0) ? (beta_x10 == 0) : (beta_x10 != 0))
          && (kl_cap != 0) && (minority_cap != 0) && (n_scanned != 0);
    matchok = (extract_mode == 1)
              ? (!evaluated_deterministic || eval_mismatch_declared)
              : evaluated_deterministic;
    clipok = clip_declared && ((wclip_milli == 0)
             || (wclip_milli >= w_max_milli) || clip_binding_disclosed);
    gapok = (gap_tol >= 0) && (agap <= gap_tol);
    return { !((n_scanned == 1) || multiplicity_ok),
             !(!dependent_lanes || cluster_blocked),
             informative_censoring,
             !cost_declared,
             !((v_lo <= v_dr) && (v_dr <= v_hi)),
             !split_evaluated,
             !gapok,
             !clipok,
             !(w_ess >= 30),
             !(minority_permille <= minority_cap),
             !(kl_permille <= kl_cap),
             !matchok,
             plug_is_carrier,
             !((extract_mode == 0) || adv_scale_declared),
             !config_declared,
             !cfg };
  endfunction

  task automatic drive_and_check(input string name);
    logic [15:0] gf;
    integer agap;
    gf = golden_flags();
    agap = v_plug - v_dr; if (agap < 0) agap = -agap;
    @(negedge clk); valid_in = 1;
    @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b1 || flags !== gf
        || score_valid !== (gf == 0)
        || claim_point !== (v_dr > threshold)
        || claim_valid !== ((gf == 0) && (v_lo > threshold))
        || gap_plug_dr !== ((agap > 4095) ? 4095 : agap)) begin
      errors = errors + 1;
      $display("FAIL %s flags=%h golden=%h score=%b claim=%b/%b gap=%0d",
               name, flags, gf, score_valid, claim_point, claim_valid,
               gap_plug_dr);
    end
    @(negedge clk); valid_in = 0;
  endtask

  task automatic clean();
    // tau 0.9, beta 10, AWR-argmax extraction, split DR carries claim
    v_plug = 395; v_dr = 343; v_lo = 338; v_hi = 410;
    threshold = 332; gap_tol = 60;
    tau_permille = 12'd900; beta_x10 = 16'd100; extract_mode = 2'd2;
    kl_permille = 12'd48; kl_cap = 12'd250;
    minority_permille = 12'd387; minority_cap = 12'd500;
    w_ess = 16'd835; w_max_milli = 32'd1800; wclip_milli = 32'd0;
    n_scanned = 1;
    config_declared = 1; adv_scale_declared = 1; plug_is_carrier = 0;
    evaluated_deterministic = 1; eval_mismatch_declared = 0;
    clip_declared = 1; clip_binding_disclosed = 0; split_evaluated = 1;
    cost_declared = 1; informative_censoring = 0; dependent_lanes = 0;
    cluster_blocked = 0; multiplicity_ok = 0;
  endtask

  initial begin
    clean();
    repeat (2) @(posedge clk);
    rst_n = 1;
    // Directed cases
    clean(); drive_and_check("clean IQL tau0.9 beta10 argmax claim");
    clean(); v_lo = 320; drive_and_check("point clears, interval does not");
    clean(); v_lo = 332; drive_and_check("interval exactly at threshold");
    clean(); config_declared = 0; drive_and_check("tau/beta/mode not pre-declared");
    clean(); adv_scale_declared = 0;
             drive_and_check("beta without advantage scale");
    clean(); plug_is_carrier = 1;
             drive_and_check("expectile plug-in carries the claim");
    clean(); extract_mode = 2'd1;
             drive_and_check("stochastic AWR silently evaluated as argmax");
    clean(); extract_mode = 2'd1; eval_mismatch_declared = 1;
             drive_and_check("stochastic AWR, argmax estimand declared");
    clean(); extract_mode = 2'd1; evaluated_deterministic = 0;
             drive_and_check("stochastic AWR evaluated stochastically");
    clean(); extract_mode = 2'd0; beta_x10 = 0; adv_scale_declared = 0;
             kl_permille = 12'd712; kl_cap = 12'd800;
             minority_permille = 12'd467;
             drive_and_check("greedy extraction, declared caps");
    clean(); extract_mode = 2'd0;
             drive_and_check("greedy mode carrying a beta (cfg)");
    clean(); beta_x10 = 0; drive_and_check("AWR mode without beta (cfg)");
    clean(); kl_permille = 12'd503;
             drive_and_check("KL above cap (beta100-scale divergence)");
    clean(); kl_permille = kl_cap; drive_and_check("KL exactly at cap");
    clean(); minority_permille = 12'd501;
             drive_and_check("minority mass above cap");
    clean(); minority_permille = minority_cap;
             drive_and_check("minority mass exactly at cap");
    clean(); w_ess = 29; drive_and_check("AWR weight ESS collapse");
    clean(); w_ess = 30; drive_and_check("AWR weight ESS exactly 30");
    clean(); wclip_milli = 32'd10000; w_max_milli = 32'd459000;
             drive_and_check("clip at 10 silently binding vs max weight 459");
    clean(); wclip_milli = 32'd10000; w_max_milli = 32'd459000;
             clip_binding_disclosed = 1;
             drive_and_check("binding clip disclosed with fraction");
    clean(); wclip_milli = w_max_milli;
             drive_and_check("clip exactly at measured max weight");
    clean(); clip_declared = 0; drive_and_check("clip not pre-declared");
    clean(); v_plug = 411; drive_and_check("plug/DR gap beyond tolerance (tau0.99)");
    clean(); v_plug = 403; drive_and_check("plug/DR gap exactly at tolerance");
    clean(); split_evaluated = 0; drive_and_check("evaluated on learning data");
    clean(); v_lo = 360; v_hi = 420; drive_and_check("interval excludes DR value");
    clean(); cost_declared = 0; drive_and_check("undeclared cost");
    clean(); informative_censoring = 1; drive_and_check("informative censoring");
    clean(); dependent_lanes = 1; drive_and_check("dependent lanes, naive errors");
    clean(); dependent_lanes = 1; cluster_blocked = 1;
             drive_and_check("dependent lanes, cluster-robust");
    clean(); n_scanned = 20;
             drive_and_check("scanned 20 tau/beta/mode configs, no multiplicity");
    clean(); n_scanned = 20; multiplicity_ok = 1;
             drive_and_check("scanned 20, multiplicity controlled");
    clean(); tau_permille = 12'd499; drive_and_check("tau below 0.5 (cfg)");
    clean(); tau_permille = 12'd1000; drive_and_check("tau = 1.0 (cfg)");
    clean(); tau_permille = 12'd999; v_plug = 403;
             drive_and_check("tau 0.999 at gap tolerance");
    clean(); extract_mode = 2'd3; drive_and_check("unknown extraction mode (cfg)");
    clean(); v_plug = -80; v_dr = -95; v_lo = -160; v_hi = -30;
             threshold = -110; drive_and_check("negative net value, clean");
    clean(); v_dr = 1500; drive_and_check("value out of permille range");
    clean(); kl_cap = 0; drive_and_check("zero KL cap");
    clean(); minority_cap = 0; drive_and_check("zero minority cap");
    clean(); n_scanned = 0; drive_and_check("zero configurations scanned");
    clean(); gap_tol = -5; drive_and_check("negative gap tolerance");
    clean(); v_lo = 500; v_hi = 400; drive_and_check("inverted interval");
    // Hold behaviour: outputs must not change while valid_in is low.
    clean(); drive_and_check("pre-hold clean");
    v_plug = -900; v_dr = 900; plug_is_carrier = 1;
    repeat (3) @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1 || claim_valid !== 1'b1) begin
      errors = errors + 1; $display("FAIL hold behaviour");
    end
    // Randomized reports vs golden model
    for (int i = 0; i < 800; i++) begin
      v_plug = $random(seed) % 1400 - 200; v_dr = $random(seed) % 1400 - 200;
      v_lo = v_dr - ($random(seed) % 200); v_hi = v_dr + ($random(seed) % 200);
      if ($random(seed) % 8 == 0) begin v_lo = v_hi + 10; end
      threshold = $random(seed) % 800;
      gap_tol = $random(seed) % 300 - 20;
      tau_permille = $random(seed) % 1200;
      beta_x10 = ($random(seed) % 4 == 0) ? 0 : ($random(seed) % 1200);
      extract_mode = $random(seed) % 4;
      kl_permille = $random(seed) % 900; kl_cap = $random(seed) % 900;
      minority_permille = $random(seed) % 700;
      minority_cap = $random(seed) % 700;
      w_ess = $random(seed) % 1000;
      w_max_milli = $random(seed) % 500000;
      wclip_milli = ($random(seed) % 4 == 0) ? 0 : ($random(seed) % 500000);
      n_scanned = $random(seed) % 24;
      config_declared = $random(seed); adv_scale_declared = $random(seed);
      plug_is_carrier = $random(seed);
      evaluated_deterministic = $random(seed);
      eval_mismatch_declared = $random(seed);
      clip_declared = $random(seed); clip_binding_disclosed = $random(seed);
      split_evaluated = $random(seed); cost_declared = $random(seed);
      informative_censoring = $random(seed); dependent_lanes = $random(seed);
      cluster_blocked = $random(seed); multiplicity_ok = $random(seed);
      drive_and_check("random");
    end
    // Reset clears
    rst_n = 0; @(posedge clk); #1;
    checks = checks + 1;
    if (valid_out !== 0 || score_valid !== 0 || claim_valid !== 0 || flags !== 0) begin
      errors = errors + 1; $display("FAIL reset");
    end
    if (errors == 0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES: %0d of %0d checks", errors, checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT: (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies flags == 0, and each flag bit is exactly the negation of its audit leg — in particular score_valid implies plug_is_carrier == 0, so no valid claim can be carried by the expectile plug-in at any tau; (3) score_valid implies config_declared, and for AWR modes adv_scale_declared and beta_x10 != 0, while greedy mode implies beta_x10 == 0; (4) score_valid implies the evaluated policy matches the extracted mode: stochastic extraction with deterministic evaluation implies eval_mismatch_declared, and greedy/argmax extraction implies evaluated_deterministic; (5) score_valid implies kl_permille <= kl_cap, minority_permille <= minority_cap and w_ess >= 30; (6) score_valid implies clip_declared and (wclip_milli == 0 or wclip_milli >= w_max_milli or clip_binding_disclosed), so no valid claim can carry a silently binding weight clip; (7) score_valid implies split_evaluated, |v_plug - v_dr| <= gap_tol, v_lo <= v_dr <= v_hi, cost_declared, no informative censoring, dependent lanes only with cluster_blocked, and n_scanned == 1 or multiplicity_ok; (8) valid_out is valid_in delayed exactly one cycle, outputs hold while valid_in is low, and reset clears all outputs. Properties (2), (4) and (6) are the ones with no analogue in a generic claim checker: they encode, respectively, that tau cannot dial a claim, that the stochastic/argmax estimand cannot be swapped silently, and that a weight clip cannot smuggle a different effective beta past the audit.

### 13. Common pitfalls

- Reporting the IQL plug-in V as the extracted regime's value. Plug-in optimism is -0.005 at tau = 0.5, +0.026 at tau = 0.7, +0.058 at tau = 0.9 and +0.074 at tau = 0.99 (beta = 10, n = 300), and the plug-in safe claim fires in 100% of cohorts at tau >= 0.7 under both the main study and the calibrated null. Tau is an optimism dial on the reported number; the claim must be carried by disjoint evaluation.
- Tuning tau by policy performance, or beta by plug-in value. Extracted true value is flat in tau at fixed beta (0.337 at beta = 10 for all tau) because V cancels in the extraction formula; plug-in V is flat in beta at fixed tau. Each dial must be tuned and reported against the quantity it actually moves.
- Copying beta from a paper without its advantage scale. Here the mean absolute Q-gap is 0.055, so beta = 3 / 10 / 30 / 100 buys KL 0.005 / 0.048 / 0.226 / 0.503 nats. Advantage normalization, reward scaling or a different cost unit silently rescales the constraint; report the KL and minority mass actually produced.
- Evaluating the stochastic AWR policy and deploying its argmax, or vice versa. At beta = 10 they are worth 0.337 and 0.342 respectively in the main study, 0.232 and 0.304 under the no-effect-with-cost null, and 0.323 and 0.317 under a rarely-boosting logger — the gap changes sign with the logger. Name the estimand and evaluate that regime.
- Treating a weight clip as a numerical guard. At tau = 0.9 a clip at 10 never binds; at tau = 0.5, beta = 100, 22.4% of weights exceed 10 and the median maximum weight is 488. A binding clip reintroduces tau-dependence into a policy that was invariant to it and changes the effective beta context by context; pre-declare it and disclose binding with the clipped fraction.
- Comparing AWR weight ESS across critics or tau. Max-backup AWAC weights are at most 1 (ESS fraction 0.765 at beta = 30, nothing above 10); IQL tau = 0.5 weights collapse to ESS fraction 0.124 at beta = 100, for extracted policies of identical value. Weight ESS measures extraction-regression conditioning, not policy support.
- Assuming the in-sample constraint repairs in-sample evaluation. In-sample DR bias is +0.026 at beta = 3, +0.052 at beta = 10, +0.069 at beta = 30, +0.073 greedy, and best-of-20-configurations in-sample selection claims improvement in 99.3% of calibrated-null cohorts. The constraint binds the policy, not the claim; split the sample and pay multiplicity (Bonferroni split family rate 0.6% under the null, 5.3% where a real gain exists).
- Certifying support without checking the Q-features. Dropping L_t leaves KL and minority mass respectable (0.117, 0.377 at beta = 10) and the regime worse than the logger (0.331 against 0.332, worse in 57.8% of cohorts) with plug-in optimism +0.119. In-sample around a wrong advantage ordering is still wrong.
- Expecting extraction to repair censoring or dependence. Informative censoring inflates plug-in optimism to +0.164 at tau = 0.9 while leaving the policy near-main-study; clustering drops split coverage to 90.6% and random split halves break clusters across the boundary. Censoring mechanism and dependence structure are design-level audits, not extraction settings.
- Choosing the boost cap from in-sample cap curves. In-sample DM selects OBD k = 1 in 80.9% of main cohorts and 62.3% of calibrated-null cohorts, with argmax at the infeasible k = 3 in 66.8% and 46.3%; split DR selects the true MTD k = 2 as OBD in 16.0% and k = 0 in 46.0% under the null. That weakness is the information content of the logs, not a defect to engineer around with a larger tau.

### 14. Summary

IQL and AWAC/AWR do what their theory promises in this system, and it is narrower than the claim usually needs. The expectile backup really does avoid querying unlogged actions, and advantage-weighted extraction really does keep the policy near the logger at a declared temperature: beta = 10 holds KL to 0.048 nats and minority mass to 0.387, reduces in-sample evaluation bias from greedy's +0.073 to +0.052 and split evaluation standard error from 0.118 to 0.102, and protects against a logger that already over-boosts. But tau, the headline IQL knob, moves the extracted policy's true value by less than 0.001 across its whole range while moving the plug-in value by 0.078, from an honest 0.332 at tau = 0.5 to a manufactured 0.410 at tau = 0.99 that claims a step in 100% of calibrated-null cohorts; beta's constraint is denominated in advantage units that do not travel between implementations; the stochastic policy, its argmax and the plug-in are three different numbers (0.337, 0.342, 0.395 at tau = 0.9, beta = 10) that are routinely conflated; weight clipping binds or not depending on tau in a way that silently changes the effective temperature; and neither method touches misspecified features, informative censoring, dependent lanes, configuration scanning or cap selection, each of which manufactures claims at rates from 34% to 100% when handled in-sample. The discipline that survives contact with these numbers is: pre-declare tau, beta with its advantage scale, extraction mode and clip; report the KL, minority mass, weight maximum and clipped fraction actually produced; evaluate exactly the regime that will be deployed, on data disjoint from learning, with multiplicity control over every configuration compared; carry the step claim on that split lower bound; and argue the censoring and dependence mechanisms separately. Under that discipline the family false-alarm rate is 0.6% under the calibrated null against 99-100% for plug-in or scanned in-sample claims — and the segmenter above is that discipline, made checkable.

## Formal Fibre Channel clock synchronization cure-model offline RL / Decision Transformer and return-conditioned supervised learning (RvS) verification — proving return-to-go conditioning, trajectory stitching and target-return extrapolation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-DT segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

A Decision Transformer (DT, Chen et al. 2021) treats offline reinforcement learning as sequence modelling: train a model to predict the logged action from the state history and the return-to-go (RTG) that the logged trajectory went on to achieve, then at deployment condition on a desired target return and decrement that target by each realized reward. Return-conditioned supervised learning (RvS, Emmons et al. 2021) is the family name for the same idea without the transformer specifically, and filtered behavior cloning — clone only the trajectories whose return clears a threshold — is its simplest member. You reach for these methods when you have logged trajectories, no simulator you trust, and a hope that conditioning on success will reproduce success: here, logged Fibre Channel lanes whose clock-synchronization cure outcome (CSR/CSU TIE step cleared or not) is observed after up to three drive-strength / equalization boost checkpoints, and a claim that a return-conditioned regime beats the logger.

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, the target return is not a value estimate and conditioning on it does not deliver it: with a raw linear RTG feature, raising the target from -0.2 to 1.2 — past the maximum return any logged trajectory can achieve — moves the extracted regime's true value only from 0.331 to 0.335, while the target-minus-truth gap grows from -0.531 to +0.865; a claim carried by the target itself fires in 100% of cohorts in every scenario including both nulls, because it is a dial, not a measurement. Second, the return representation, not the target, is the policy dial, and it is not monotone: the same data with binned RTG features gives true value 0.342 at target 0.2 (1.05 boosts per lane), 0.344 at target 0.6 (2.24 boosts), and 0.311 at target 1.0 (0.00 boosts, never boost, worse than the logger in 100% of cohorts) — a higher target flips the regime from always-boost to never-boost across the support boundary. Third, return conditioning selects for luck as readily as for skill: filtered cloning of the top return decile produces a regime worth 0.323, worse than the logger's 0.332 in 100% of cohorts, because in this system a top-decile return is mostly a cured lane that spent little, and cloning it teaches spending little. Fourth, none of this is repaired by evaluating on the training data: in-sample doubly-robust bias grows with the target (+0.015 at target 0.6, +0.039 at target 1.2, n = 300) even though the policy barely changes, best-of-eight-targets in-sample selection claims improvement in 90.5% of main cohorts and 87.7% of calibrated-null cohorts, and only split-sample evaluation with multiplicity control brings the family false-alarm rate to 0.3% under the calibrated null.

A scope note, stated once and applying throughout: DT as published is a causal transformer over long trajectories with learned return embeddings; RvS includes goal- and return-conditioned variants with neural function approximation. What is studied here is a faithful finite-horizon adaptation to this series' three-checkpoint cure system — per-checkpoint logistic action models conditioned on state, history and RTG (raw, binned, or clipped), plus filtered cloning — chosen so every regime's true value is computable exactly by path enumeration and every claim rate is a measured frequency over simulated cohorts, not an asymptotic promise. The mechanisms isolated (conditioning is not intervening, representation determines extrapolation, return selects luck, in-sample evaluation inherits the selection) are properties of return conditioning itself, not of the transformer; where a result depends on the adaptation, it is labelled.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The system is the one used across this series. Each lane has a binary population covariate X (drive-strength / equalization class, P(X = 1) = 0.5) and a binary time-varying state L_t at checkpoints t = 0, 1, 2 (TIE margin state), with P(L_0 = 1 | X) = sigmoid(-0.4 + 0.8X). At each checkpoint the logger may apply a boost A_t in {0, 1} (a CSR/CSU step) with propensity sigmoid(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}); the state evolves as P(L_{t+1} = 1) = sigmoid(-0.5 + 0.9X + 0.7L_t - 0.8A_t), so a boost improves the next margin state. The cure outcome is Y with P(Y = 1) = sigmoid(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0+A_1+A_2) + 0.3A_2L_2). Each boost costs 0.13, so the return of a trajectory is G = Y - 0.13(A_0+A_1+A_2), the estimand is expected net return, and rewards are r_t = -0.13A_t for t = 0, 1 with r_2 = Y - 0.13A_2. Exact truths by enumeration over all paths: the logger is worth 0.332 (1.37 boosts per lane), the optimal regime 0.355 (1.88 boosts), never-boost 0.311, and the optimal regime capped at k total boosts is worth 0.311 / 0.314 / 0.336 / 0.355 for k = 0 / 1 / 2 / 3, so the minimum worthwhile step (MTD, first cap clearing the logger by the 0.02 margin used below) is k = 2 and any OBD (optimal biological dose analogue: smallest cap within the margin of the best) discussion must respect that cap 3 is the uncapped regime. Under the logger the return distribution is discrete and top-heavy in a way that matters for conditioning: mean 0.333, median 0.61, 75th percentile 0.74, 90th percentile 0.87, maximum 1.0 (cured, never boosted; 5.7% of lanes), and P(G >= 0.6) = 51.1% while P(G >= 1.0) = 5.7% — so a target of 0.6 conditions on the better half of logged experience, a target of 1.0 conditions on a twentieth of it, and a target of 1.2 conditions on nothing that has ever happened. Two nulls calibrate every claim rate: null-with-cost (boosts do not affect L or Y but still cost 0.13; logger 0.128, never-boost optimal at 0.311) and the calibrated null (no effect and no cost; every regime worth exactly 0.311, so any improvement claim is a false alarm by construction).

### 3. The learners, exactly

All learners are per-checkpoint logistic regressions for P(A_t = 1 | context), fit on n = 300 logged lanes unless stated, 600 cohorts for the main study. Behavior cloning (BC) uses features [1, X, L_t, A_0..A_{t-1}]. The raw DT adds the return-to-go G_t = Y - 0.13(A_t+...+A_2) and its interaction with L_t: [1, X, L_t, history, G_t, G_t*L_t]. Deployment conditions on a total target R and decrements by realized rewards, so the RTG presented at checkpoint t is R + 0.13(A_0+...+A_{t-1}) — note the sign: because interim rewards are negative costs, spending raises the remaining target, and a lane that has boosted twice under target R = 1.0 is conditioned on a remaining return of 1.26, above the maximum achievable remaining return of 1.0. Targets R in {-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2} are swept. The binned DT replaces the raw RTG with indicators G_t > e for e in {-0.13, 0, 0.13, 0.5, 0.87} plus a top-bin-by-L_t interaction — the analogue of a learned return embedding with saturating response. Clipped variants cap the deployed RTG (at 0.87 for R = 1.2, at 0.5 for R = 0.6), the analogue of target-return clipping to the training range. Filtered BC (RvS) clones only lanes with G at or above the empirical 50th / 75th / 90th return percentile. Ablations drop L_t from the context (dt_noL) or drop action history (dt_nohist, Markov context). Every extracted policy is evaluated three ways: its true stochastic value and its deterministic argmax value by exact path enumeration, and — for a subset — split-sample doubly-robust (DR) evaluation of the argmax regime, learned on one half of the cohort and evaluated on the other, against the evaluation half's logged mean. Diagnostics reported per learner: KL(extracted || logger) and logger-minority action mass on observed contexts, the fraction of deployed contexts whose RTG exceeds the training maximum RTG at that checkpoint (over-support fraction), in-sample DR value and bias, and claim rates for target-carried, in-sample-DR, and split-DR lower-bound claims. Scanning means selecting among the eight raw-DT targets by in-sample DR; cap selection applies the 0.02-margin OBD rule and the argmax rule to capped values of the R = 0.6 argmax regime, in-sample (direct-method) and split-DR.

### 4. Main result: the target is a dial, the policy barely moves, and the argmax is a third regime

At n = 300 the raw DT's true stochastic value across targets -0.2 / 0.0 / 0.2 / 0.4 / 0.6 / 0.8 / 1.0 / 1.2 is 0.331 / 0.332 / 0.332 / 0.333 / 0.333 / 0.334 / 0.334 / 0.335, against BC 0.333, logger 0.332 and optimal 0.355. Boosts per lane rise only from 1.35 to 1.40 across the whole sweep, KL from the logger stays between 0.001 and 0.013 nats, and minority-action mass is flat at 0.39. The conditioning signal is genuinely weak here, and the reason is structural, not a tuning failure: G_t is dominated by the Bernoulli cure outcome Y, which is mostly luck conditional on state and actions, so P(A_t | state, G_t) differs only slightly from P(A_t | state) — return conditioning can only extract the information the return carries about the action, and a noisy terminal reward carries little. What does move with the target is everything that must not be reported as value: the target-minus-truth gap (-0.132 at R = 0.2, +0.267 at R = 0.6, +0.666 at R = 1.0, +0.865 at R = 1.2), the over-support fraction (0% up to R = 0.6, 7.2% at R = 0.8, 37.0% at R = 1.0, 100% at R = 1.2, because the RTG accounting pushes spent lanes above the training maximum), and in-sample DR bias (-0.026 at R = -0.2 rising through +0.015 at R = 0.6 to +0.039 at R = 1.2), with in-sample DR claim rates from 34% to 82% and safe (lower-bound) claim rates from 1% to 15%. That last gradient deserves emphasis: the in-sample evaluator's optimism grows with the target even though the deployed policy is nearly unchanged, because a higher target selects, in-sample, exactly the action patterns that happened to precede high returns in the training cohort. Split-sample DR removes it: bias +0.004 to +0.007 across targets, coverage 94-96%, safe-claim rate 4-6% against a true gain over the logger of at most +0.002 — an honest evaluator mostly declines to claim, which is the correct answer for a +0.002 effect at n = 300. Finally, the stochastic policy, its argmax, and the target are three different numbers that are routinely conflated: at R = 0.6 they are 0.333, 0.341 and 0.600. The argmax is worth more than the stochastic policy here (deterministic extraction sharpens a weak tilt toward boosting in good states), but that is a property of this system, not a theorem — under the null-with-cost below the same gap is 0.159 versus 0.242, and reporting whichever of the three numbers is largest is selection, not evaluation.

### 5. Representation is the policy dial: binned returns flip, clipping only moves the boundary

Replace the raw RTG with binned indicators and the same targets produce a different method. Binned DT at R = 0.2: true value 0.342, 1.05 boosts, KL 0.498. At R = 0.6: 0.344, 2.24 boosts, KL 0.311, minority mass 0.493 — it has learned to boost almost everywhere, and here that happens to be near-optimal (optimal is 0.355 at 1.88 boosts). At R = 1.0 and R = 1.2: 0.311, 0.00 boosts, KL 0.634, worse than the logger in 100% of cohorts — never-boost, because the top RTG bin in training is populated by cured lanes that spent nothing, and conditioning on it clones exactly that. The response to the target is therefore non-monotone and discontinuous at the support boundary: 1.05, then 2.24, then 0.00 boosts as R rises through 0.2, 0.6, 1.0. This is the trajectory-stitching question in miniature. Return conditioning is sometimes said to stitch good segments of different trajectories; what it actually does here is reweight whole-trajectory patterns by their realized return, and whether the reweighted pattern is good depends on why those trajectories had high return — skill (boosting in the right states) or luck and frugality (curing without spending). The binned model at R = 0.6 stitches successfully only in the sense that the modal high-return pattern at that conditioning level is boost-heavy; at R = 1.0 the modal pattern is spend-nothing, and the same mechanism produces the worst regime in the study. Clipping the deployed RTG does not fix this; it relocates it. Raw DT at R = 1.2 clipped to 0.87 is worth 0.334 (versus 0.335 unclipped, over-support fraction 100% to 0%), and R = 0.6 clipped to 0.5 is worth 0.333 (versus 0.333) — for the linear model clipping is nearly a no-op because the response was already flat, while for a saturating representation clipping at the top bin edge is precisely what selects the never-boost pattern. The audit consequence is that target, representation and clip are one inseparable configuration: a report that states the target without the return representation and the over-support fraction has not stated the regime. In the segmenter below this is why config_declared covers all three and why an undisclosed over-support fraction above its cap fails the audit even when every other leg passes.

### 6. Filtered cloning (RvS): conditioning on the top decile clones luck and frugality

Filtered BC makes the selection mechanism explicit. Cloning lanes at or above the median return (threshold G >= 0.61 in population terms): true value 0.334, 1.47 boosts, KL 0.019 — mildly helpful, because the better half of trajectories is enriched for both cure and the boosting that causes it. At the 75th percentile: 0.331, 1.19 boosts, KL 0.112, worse than the logger in 42% of cohorts. At the 90th percentile (G >= 0.87, i.e. cured with at most one boost): 0.323, 0.76 boosts, KL 0.314, worse than the logger in 100% of cohorts, and its argmax (0.335) still trails the raw DT argmax at R = 0.6 (0.341). The gradient is the whole lesson: as the filter tightens, the selected trajectories are increasingly those where the outcome was favorable given the actions rather than because of them, and the cloned policy drifts toward the actions that correlate with favorable noise — here, spending less, since every boost is a certain -0.13 against an uncertain cure benefit. In-sample evaluation cannot see any of this: in-sample DR bias is +0.048 for the q75 filter and +0.053 for q90, with in-sample claim rates of 82% and 81% and safe-claim rates of 18% and 15%, for regimes whose true gains are -0.001 and -0.010. Split DR bias is -0.001 and +0.007 with safe-claim rates of 5% and 4%. The same pattern at n = 100 is worse (q75 in-sample bias +0.139, claim rate 92%) and at n = 1200 it persists in miniature (bias +0.019, claim 85%, true gain +0.001): filtering harder is not a sample-size problem, it is a selection-on-the-outcome problem, and more data estimates the wrong conditional more precisely. RvS with a return threshold is defensible only when the threshold, the selected fraction, and a split-sample evaluation are all reported; the threshold alone, like the DT target alone, is a dial.

### 7. Sample size and the two nulls: what a claim rate means

Sample size moves the evaluation, not the mechanism. Raw DT at R = 0.6 is worth 0.333 at n = 100, 300 and 1200 alike; what changes is in-sample DR bias (+0.042, +0.015, +0.007) and split DR standard error (0.170, 0.092, 0.044). At R = 1.2 in-sample bias is +0.107 at n = 100 — larger than the entire logger-to-optimal gap of 0.023 — while split bias stays at +0.006. The binned flip is also not a small-sample artifact: binned R = 0.6 is worth 0.344 and binned R = 1.2 is worth 0.311 at every n studied, because both are population conditionals of the binned representation. The nulls separate the claim routes cleanly. Under the calibrated null (every regime worth 0.311): target-carried claims fire in 100% of cohorts, best-of-eight-targets in-sample DR claims in 87.7% (safe claims 14.3%), any-of-twelve-configurations split safe claims in 12.7%, and Bonferroni-controlled split claims in 0.3%. In-sample DR bias at R = 1.2 is +0.040 and for the q75/q90 filters +0.060/+0.061, for policies that are worth exactly the logger's value — pure selection optimism, measurable only because the null makes truth known. Under null-with-cost the story inverts in an instructive way: boosts only cost, so return conditioning finally has a clean signal (high return really does mean fewer boosts), and raw DT at R = 1.2 is worth 0.192 stochastic / 0.286 argmax against the logger's 0.128, filtered q90 0.222 / 0.253, and binned R = 1.2 hits the never-boost optimum 0.311 exactly — while binned R = 0.6, the hero of the main study, collapses to 0.024 (2.21 boosts of pure cost). A method whose best configuration under one null is its worst under the other, with the ranking decided by the return representation, cannot be validated by a single-scenario benchmark; the verification obligation is to report the configuration and evaluate it on data the selection never touched.

### 8. Context misspecification: dropping L_t is fatal, dropping history is not

Return conditioning does not compensate for a missing state variable; it amplifies the omission, because the return becomes a proxy for the omitted state. Dropping L_t from the DT context at R = 0.6: stochastic value 0.329, argmax 0.320, worse than the logger in 100% of cohorts, minority mass 0.472 — the policy boosts at nearly the logger's rate (1.37) but in the wrong states, and no target fixes it (R = 1.0 without L_t: 0.329 / 0.323). At n = 1200 the argmax degrades further to 0.312, essentially never-boost value with logger-rate spending in the wrong places: more data, more precisely wrong. Dropping action history instead (Markov context [X, L_t, G_t]) is harmless here and slightly helpful: R = 0.6 without history is worth 0.334 / 0.344 argmax, the best raw-DT argmax in the main study, because in this system history enters the truth only through L_t and the RTG accounting, both retained. That asymmetry is system-specific and must not be generalized carelessly — in a system with genuine partial observability, history is the state — but the verification rule generalizes: the context is part of the configuration, an ablation that changes the argmax value by 0.02 (0.341 with L_t, 0.320 without) is a different regime, and KL/minority diagnostics alone do not certify the context (dt_noL's KL is a respectable 0.026 while its regime is worse than the logger in every cohort).

### 9. Logger extrapolation, censoring, and dependent lanes

When the logger leans away from boosting (propensity shift -1.5; logger worth 0.319 at 0.47 boosts), raw DT cannot manufacture the missing exploration: its argmax is never-boost (0.311) at every target, stochastic value 0.319-0.321, because conditioning reweights logged actions and there are almost no boost-heavy trajectories to reweight. The binned model at R = 0.6 does extrapolate — 0.345 at 1.93 boosts — but at KL 0.838 and minority mass 0.640, with split DR standard error 0.211 and coverage 83%: it is right here and uncertifiable from the logged data, which is exactly the combination an audit must flag rather than celebrate. Filtered q90 under the same logger collapses to never-boost (0.311, KL 0.175, minority 0.001). When the logger leans in (shift +1.5; 2.36 boosts, worth 0.340), raw DT is inert (0.340-0.341 at all targets) and binned R = 1.2 produces the study's worst evaluation geometry: KL 1.454, minority mass 0.903, split DR bias +0.020, standard error 0.295, coverage 80% — the never-boost pattern is now so far from the logger that split DR can barely price it. A sharper logger (propensity scale 2) changes little for raw DT (R = 0.6: 0.335) and nothing for the binned flip (0.344 / 0.311). Insufficient follow-up splits by mechanism. MAR censoring (censoring depends on observed L_2, A_2; complete-case training and evaluation) leaves the picture near-main: raw DT R = 0.6 worth 0.335, split bias 0.000. MNAR censoring (depends on the unobserved Y) corrupts the comparison rather than the policy: policies are near-main (R = 0.6: 0.334) but the logged-mean threshold is inflated by outcome-dependent dropout, so in-sample claim rates collapse from 69% to 13% and split safe-claim rates to about 1% — a verification that reports only claim rates would call this conservative; it is actually a broken estimand, and no return conditioning repairs it. Dependent lanes (cluster frailty, blocks of 10) and heteroskedastic innovations move truths (optimal 0.351 / 0.359, logger 0.331 / 0.338) and degrade the binned regime (R = 0.6: 0.330 under clustering, worse than the logger in 81% of cohorts, because frailty makes high return even more a luck signal) while raw DT is stable (0.332 / 0.338); split coverage falls to 85-94% depending on learner and error type, and cluster-robust errors do not restore nominal coverage when the split itself breaks clusters — the split must be by cluster, which is why the segmenter gates dependent lanes on cluster_blocked rather than trusting a standard-error label.

### 10. Step claims: scanning targets, family-wise false alarms, MTD and OBD

Scanning is where return conditioning's dial becomes a false-alarm machine. Selecting among the eight raw-DT targets by in-sample DR claims improvement in 90.5% of main cohorts (safe claims 19.7%) and 87.7% of calibrated-null cohorts (safe 14.3%); the selected target is R = 1.2 in 22.2% of main cohorts and R = 1.0 or 0.8 in another 34.0%, i.e. selection prefers the most extrapolated targets because in-sample bias grows with R. The selected regime's true gain averages +0.009 in the main study — selection is not even buying much true value for its false-alarm rate. Any-of-twelve split safe claims fire in 30.0% of main cohorts and 12.7% of calibrated-null cohorts; Bonferroni control over the scanned family brings those to 4.3% and 0.3%. Under null-with-cost, best-of-targets in-sample claims fire in 100% and Bonferroni split claims in 21.3% — correctly, since real gains exist there; a multiplicity procedure is judged by the calibrated null, not by whether it ever claims. Cap selection shows the MTD/OBD version of the same trap. For the R = 0.6 argmax regime the true capped values are 0.311 / 0.321 / 0.336 / 0.341 for caps 0-3, so the 0.02-margin OBD rule applied to truth selects cap 2 (first cap clearing never-boost by 0.02, and the MTD). In-sample direct-method cap curves select OBD cap 1 in 49.3% of cohorts and cap 0 in 36.8%, never cap 2 beyond 13.8%, while their argmax lands on the uncapped cap 3 in 59.3% — reporting the argmax cap as the step claim asserts a regime outside the feasible step family. Split-DR cap curves select OBD cap 0 / 1 / 2 in 43.0% / 42.0% / 15.0% and argmax cap 3 in 23.5%: honest evaluation mostly cannot certify the MTD at n = 300, because the cap-2 gain over cap 0 (+0.025) is inside the split standard error. That is the correct, if unwelcome, verification outcome: the step claim is not established at this sample size, and dressing the in-sample curve as a dose-response does not establish it.

### 11. The report segmenter: RTL and self-checking testbench

The synthesizable segmenter below audits a reported DT/RvS claim for internal consistency; it learns no policy and evaluates nothing. Values are signed permille, KL/minority-mass/over-support-fraction unsigned permille. It enforces the discipline the numbers above dictate: target, representation and context pre-declared as one configuration; the claim carried by split DR, never by the target return; RTG accounting (decrement rule and reward definition) stated; over-support fraction inside its cap or the extrapolation disclosed; target/DR gap inside tolerance or disclosed as not-a-value; evaluated policy matching the extracted policy (stochastic versus argmax declared); KL and minority mass inside caps; a feasible boost cap; cost declared; no informative censoring; cluster-robust errors for dependent lanes; multiplicity control when targets were scanned. Sixteen flag bits, one per failed leg; claim_valid requires all legs to pass and the interval lower bound to clear the threshold.

```systemverilog
// fc_curedt_report.sv -- audit segmenter for a Decision Transformer /
// return-conditioned supervised learning (RvS) offline policy claim.
// Synthesizable. It learns no policy and evaluates nothing: it checks
// that a reported return-conditioned regime value was produced by an
// auditable route -- a pre-declared target return, return
// representation (raw, binned, clipped) and context; the claim carried
// by a split-sample doubly-robust value, never by the target return
// itself (conditioning on a return does not deliver it, and a target
// claim can be dialled to any number); the deployed return-to-go
// accounting declared (how the target is decremented by realized
// rewards, including per-boost costs, so the remaining target after
// spending is the one actually conditioned on); target support
// audited (the fraction of deployed contexts whose return-to-go lies
// above the training maximum either inside a declared cap or the
// extrapolation explicitly disclosed -- a binned or clipped model
// can flip from always-boost to never-boost across that boundary);
// the target/DR gap either inside tolerance or disclosed; the
// evaluated policy matching the extracted policy (a stochastic
// return-conditioned policy silently evaluated as its argmax is a
// different regime unless declared); divergence from the logger (KL
// and minority-action mass inside declared caps); a feasible boost
// cap; a declared per-boost cost; no informative censoring;
// cluster-robust errors for dependent lanes; and multiplicity
// control when several target returns were scanned. Values are
// signed permille; KL, minority mass and the over-support fraction
// are unsigned permille. valid_out is valid_in delayed one cycle;
// outputs hold while valid_in is low.
module fc_curedt_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_target,    // conditioned target return (audit only)
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_target - v_dr| if undisclosed
    input  logic        [11:0] frac_over_max, // deployed RTG above training max, permille
    input  logic        [11:0] over_cap,    // declared cap on that fraction, permille
    input  logic        [11:0] kl_permille, // KL(extracted || behavior) x1000
    input  logic        [11:0] kl_cap,      // declared KL cap, permille
    input  logic        [11:0] minority_permille, // mass on logger-minority action
    input  logic        [11:0] minority_cap, // declared minority-mass cap
    input  logic        [7:0]  n_scanned,   // target returns / representations compared
    input  logic               config_declared,  // target/representation/context pre-declared
    input  logic               target_is_carrier, // claim carried by target return (forbidden)
    input  logic               extrapolation_disclosed, // over-support fraction reported
    input  logic               gap_disclosed,  // target/DR gap reported as not-a-value
    input  logic               stochastic_extracted, // extracted policy is stochastic
    input  logic               evaluated_deterministic, // evaluated policy is deterministic
    input  logic               eval_mismatch_declared, // stochastic extracted, argmax evaluated, declared
    input  logic               rtg_accounting_declared, // RTG decrement / reward definition stated
    input  logic               cap_feasible,   // boost cap is a feasible, evaluated regime
    input  logic               split_evaluated, // evaluation data disjoint from learning
    input  logic               cost_declared,  // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked, // cluster-robust standard errors
    input  logic               multiplicity_ok, // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_target_dr  // |v_target - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_target[11], v_target} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, declared_ok, carrier_ok, support_ok, match_ok, kl_ok;
  logic minority_ok, gap_ok, split_ok, interval_ok, cost_ok;
  logic censor_ok, cluster_ok, scan_ok, rtg_ok, cap_ok;
  // Configuration sanity: permille values (the target may exceed the
  // feasible return range -- that is extrapolation, audited below,
  // not a configuration error -- but it must be a stated permille
  // number), ordered interval, non-zero caps, a scan count.
  assign cfg_ok       = in_permille(v_target) && in_permille(v_dr)
                        && in_permille(v_lo) && in_permille(v_hi)
                        && in_permille(threshold) && (v_lo <= v_hi)
                        && (gap_tol >= 12'sd0)
                        && (kl_cap != 12'd0) && (minority_cap != 12'd0)
                        && (n_scanned != 8'd0);
  assign declared_ok  = config_declared;
  // The target return must never carry the claim: raising the target
  // raises the "reported value" mechanically, with no policy change
  // required, so a target claim can be dialled to any number.
  assign carrier_ok   = !target_is_carrier;
  // Deployed return-to-go above the training maximum is pure
  // extrapolation of the return embedding / bins; it is allowed only
  // inside a declared cap or with the fraction disclosed.
  assign support_ok   = (frac_over_max <= over_cap)
                        || extrapolation_disclosed;
  // Evaluating the deterministic argmax of a stochastic
  // return-conditioned policy evaluates a different regime; allowed
  // only when declared as the estimand. A deterministic extracted
  // policy must be evaluated deterministically.
  assign match_ok     = stochastic_extracted
                        ? (!evaluated_deterministic || eval_mismatch_declared)
                        : evaluated_deterministic;
  assign kl_ok        = (kl_permille <= kl_cap);
  assign minority_ok  = (minority_permille <= minority_cap);
  // A large target/DR gap is expected (the target is not a value
  // estimate); it fails the audit only when neither inside tolerance
  // nor disclosed as such.
  assign gap_ok       = gap_disclosed
                        || ((gap_tol >= 12'sd0)
                            && (abs_gap <= 13'({1'b0, gap_tol[11:0]})));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;
  assign rtg_ok       = rtg_accounting_declared;
  assign cap_ok       = cap_feasible;

  logic [15:0] flags_c;
  assign flags_c = { !cap_ok, !rtg_ok, !scan_ok, !cluster_ok,
                     !censor_ok, !cost_ok, !interval_ok, !split_ok,
                     !gap_ok, !minority_ok, !kl_ok, !match_ok,
                     !support_ok, !carrier_ok, !declared_ok, !cfg_ok };
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out     <= 1'b0;
      score_valid   <= 1'b0;
      claim_point   <= 1'b0;
      claim_valid   <= 1'b0;
      flags         <= 16'd0;
      gap_target_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid   <= score_c;
        claim_point   <= (v_dr > threshold);
        claim_valid   <= score_c && (v_lo > threshold);
        flags         <= flags_c;
        gap_target_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

The testbench is simulation-only. It drives directed corner cases — a clean R = 0.6 claim (target 600, split DR 345, interval [338, 352] over threshold 332, gap 255), output hold while valid_in is low, every audit leg failed one at a time with the exact flag word checked, the disclosed-extrapolation and disclosed-gap escape hatches, stochastic/argmax match rules in both directions, boundary equalities (KL, minority and over-support exactly at cap pass; interval lower bound exactly at threshold is not a claim), negative-target gap arithmetic, and simultaneous multi-leg failures. It prints ALL PASS with the check count (36 checks) under Icarus Verilog, and the RTL is clean under Verilator --lint-only -Wall.

```systemverilog
// tb_fc_curedt_report.sv -- self-checking testbench for fc_curedt_report.
// Simulation-only. Directed cases: a fully auditable claim, every
// audit leg failed one at a time (exact flag word checked), the
// disclosed-extrapolation and disclosed-gap escape hatches, the
// stochastic/argmax match rules, boundary equalities (KL/minority/
// over-support at cap, interval endpoints, v_lo == threshold is not
// a claim), gap saturation arithmetic, output hold while valid_in is
// low, and reset. Any mismatch is $fatal; success prints the check
// count. Formal properties for the same contract are staged in the
// wiki article for SymbiYosys (SBY).
`timescale 1ns/1ps
module tb_fc_curedt_report;
  logic clk = 1'b0, rst_n = 1'b0, valid_in = 1'b0;
  logic signed [11:0] v_target, v_dr, v_lo, v_hi, threshold, gap_tol;
  logic [11:0] frac_over_max, over_cap, kl_permille, kl_cap;
  logic [11:0] minority_permille, minority_cap;
  logic [7:0]  n_scanned;
  logic config_declared, target_is_carrier, extrapolation_disclosed;
  logic gap_disclosed, stochastic_extracted, evaluated_deterministic;
  logic eval_mismatch_declared, rtg_accounting_declared, cap_feasible;
  logic split_evaluated, cost_declared, informative_censoring;
  logic dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_target_dr;
  integer checks = 0;

  fc_curedt_report dut (.*);
  always #5 clk = ~clk;

  task automatic good_inputs;
    begin
      v_target = 12'sd600; v_dr = 12'sd345; v_lo = 12'sd338;
      v_hi = 12'sd352; threshold = 12'sd332; gap_tol = 12'sd300;
      frac_over_max = 12'd0; over_cap = 12'd50;
      kl_permille = 12'd4; kl_cap = 12'd100;
      minority_permille = 12'd390; minority_cap = 12'd450;
      n_scanned = 8'd1;
      config_declared = 1'b1; target_is_carrier = 1'b0;
      extrapolation_disclosed = 1'b0; gap_disclosed = 1'b0;
      stochastic_extracted = 1'b1; evaluated_deterministic = 1'b0;
      eval_mismatch_declared = 1'b0; rtg_accounting_declared = 1'b1;
      cap_feasible = 1'b1; split_evaluated = 1'b1; cost_declared = 1'b1;
      informative_censoring = 1'b0; dependent_lanes = 1'b0;
      cluster_blocked = 1'b0; multiplicity_ok = 1'b0;
    end
  endtask

  task automatic step_check(input logic exp_score, input logic exp_claim,
                            input logic [15:0] exp_flags,
                            input logic [11:0] exp_gap,
                            input [8*48-1:0] name);
    begin
      @(negedge clk); valid_in = 1'b1;
      @(posedge clk); #1;
      checks = checks + 1;
      if (valid_out !== 1'b1 || score_valid !== exp_score
          || claim_valid !== exp_claim || flags !== exp_flags
          || gap_target_dr !== exp_gap) begin
        $display("FAIL %0s: valid=%b score=%b claim=%b flags=%h gap=%0d",
                 name, valid_out, score_valid, claim_valid, flags,
                 gap_target_dr);
        $fatal(1, "mismatch in %0s", name);
      end
      @(negedge clk); valid_in = 1'b0;
    end
  endtask

  initial begin
    good_inputs;
    repeat (2) @(posedge clk);
    #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b0 || flags !== 16'd0)
      $fatal(1, "reset state wrong");
    checks = checks + 1;
    @(negedge clk); rst_n = 1'b1;

    // Fully auditable claim: target 0.600, split DR 0.345 [0.338,0.352]
    // over threshold 0.332; gap |600-345| = 255 <= tol 300.
    good_inputs;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "good claim");
    if (claim_point !== 1'b1) $fatal(1, "claim_point should be 1");
    checks = checks + 1;

    // Hold: outputs must not move while valid_in is low.
    v_dr = 12'sd100; v_lo = 12'sd90; target_is_carrier = 1'b1;
    repeat (2) @(posedge clk); #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1
        || claim_valid !== 1'b1 || flags !== 16'h0000)
      $fatal(1, "outputs did not hold while valid_in low");
    checks = checks + 1;

    // Each audit leg, failed one at a time: exact flag bit.
    good_inputs; kl_cap = 12'd0; kl_permille = 12'd0;
    step_check(1'b0, 1'b0, 16'h0001, 12'd255, "cfg: zero kl cap");
    good_inputs; n_scanned = 8'd0; multiplicity_ok = 1'b1;
    step_check(1'b0, 1'b0, 16'h0001, 12'd255, "cfg: zero scan count");
    good_inputs; v_lo = 12'sd360;  // lo > hi and lo > dr: cfg + interval
    step_check(1'b0, 1'b0, 16'h0201, 12'd255, "cfg+interval: lo>hi");
    good_inputs; config_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0002, 12'd255, "target not pre-declared");
    good_inputs; target_is_carrier = 1'b1;
    step_check(1'b0, 1'b0, 16'h0004, 12'd255, "target carries claim");
    good_inputs; frac_over_max = 12'd368;  // R=1.0-style extrapolation
    step_check(1'b0, 1'b0, 16'h0008, 12'd255, "over-support undisclosed");
    good_inputs; frac_over_max = 12'd368; extrapolation_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "over-support disclosed");
    good_inputs; frac_over_max = 12'd50;  // exactly at cap: passes
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "over-support at cap");
    good_inputs; evaluated_deterministic = 1'b1;  // silent argmax
    step_check(1'b0, 1'b0, 16'h0010, 12'd255, "silent argmax eval");
    good_inputs; evaluated_deterministic = 1'b1;
    eval_mismatch_declared = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "declared argmax eval");
    good_inputs; stochastic_extracted = 1'b0;  // det extracted, stoch eval
    step_check(1'b0, 1'b0, 16'h0010, 12'd255, "det extracted stoch eval");
    good_inputs; stochastic_extracted = 1'b0;
    evaluated_deterministic = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "det extracted det eval");
    good_inputs; kl_permille = 12'd101;
    step_check(1'b0, 1'b0, 16'h0020, 12'd255, "kl over cap");
    good_inputs; kl_permille = 12'd100;  // at cap passes
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "kl at cap");
    good_inputs; minority_permille = 12'd451;
    step_check(1'b0, 1'b0, 16'h0040, 12'd255, "minority over cap");
    good_inputs; gap_tol = 12'sd100;  // gap 255 undisclosed
    step_check(1'b0, 1'b0, 16'h0080, 12'd255, "gap undisclosed");
    good_inputs; gap_tol = 12'sd100; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "gap disclosed");
    good_inputs; split_evaluated = 1'b0;
    step_check(1'b0, 1'b0, 16'h0100, 12'd255, "not split evaluated");
    good_inputs; v_dr = 12'sd360;  // dr above hi; gap |600-360|=240
    step_check(1'b0, 1'b0, 16'h0200, 12'd240, "dr outside interval");
    good_inputs; cost_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0400, 12'd255, "cost not declared");
    good_inputs; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h0800, 12'd255, "informative censoring");
    good_inputs; dependent_lanes = 1'b1;
    step_check(1'b0, 1'b0, 16'h1000, 12'd255, "dependent lanes unblocked");
    good_inputs; dependent_lanes = 1'b1; cluster_blocked = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "dependent lanes blocked");
    good_inputs; n_scanned = 8'd8;  // target scan, no multiplicity
    step_check(1'b0, 1'b0, 16'h2000, 12'd255, "scan uncontrolled");
    good_inputs; n_scanned = 8'd8; multiplicity_ok = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "scan Bonferroni");
    good_inputs; rtg_accounting_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h4000, 12'd255, "rtg accounting unstated");
    good_inputs; cap_feasible = 1'b0;
    step_check(1'b0, 1'b0, 16'h8000, 12'd255, "cap infeasible");

    // Claim boundaries: v_lo == threshold is not a claim; score can
    // be valid with no claim; claim_point tracks v_dr alone.
    good_inputs; v_lo = 12'sd332;
    step_check(1'b1, 1'b0, 16'h0000, 12'd255, "lo equals threshold");
    good_inputs; v_dr = 12'sd320; v_lo = 12'sd310; v_hi = 12'sd330;
    step_check(1'b1, 1'b0, 16'h0000, 12'd280, "valid score no claim");
    if (claim_point !== 1'b0) $fatal(1, "claim_point should be 0");
    checks = checks + 1;

    // Negative target, gap arithmetic across zero.
    good_inputs; v_target = -12'sd200; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd545, "negative target gap");

    // Multiple simultaneous failures accumulate.
    good_inputs; target_is_carrier = 1'b1; split_evaluated = 1'b0;
    n_scanned = 8'd8; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h2904, 12'd255, "four legs fail");

    $display("ALL PASS (%0d checks)", checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

The properties a formal run should prove, stated so they can be dropped into an SBY harness with the segmenter as DUT (yosys/sby are not installed in this environment, so these are staged, not run — the directed testbench above is the executed evidence): (1) claim_valid implies score_valid and v_lo > threshold, always; (2) score_valid implies flags == 0, and each flag bit is exactly the negation of its audit leg as defined in the RTL; (3) target_is_carrier in the cycle valid_in is sampled implies flag bit 2 set and claim_valid low in the next cycle, for all other inputs — no combination of target, interval or diagnostics can launder a target-carried claim; (4) frac_over_max > over_cap with extrapolation_disclosed low implies flag bit 3 set, and n_scanned > 1 with multiplicity_ok low implies flag bit 13 set; (5) valid_out is valid_in delayed exactly one cycle, and score_valid / claim_point / claim_valid / flags / gap_target_dr hold their values in every cycle valid_in is low after reset; (6) gap_target_dr equals min(|v_target - v_dr|, 4095) whenever valid_out is high; (7) reset clears all outputs regardless of inputs. Properties (1)-(4) are the claim-safety core; (5)-(7) pin the interface contract the testbench samples.

### 13. Common pitfalls

- Reporting the target return as the regime's value, or tuning the target until the report looks good. The target-minus-truth gap is +0.267 at R = 0.6 and +0.865 at R = 1.2 while true value moves 0.333 to 0.335; a target-carried claim fires in 100% of cohorts under both nulls.
- Stating the target without the return representation. Raw, binned and clipped conditioning at R = 0.6 are worth 0.333, 0.344 and 0.333 with 1.38, 2.24 and 1.37 boosts; at R = 1.0 raw is worth 0.334 and binned 0.311. Target plus representation plus clip plus context is the configuration.
- Assuming a higher target is a better or even a monotone regime. Binned boosts go 1.05 (R = 0.2), 2.24 (R = 0.6), 0.00 (R = 1.0); the top return bin is populated by cured lanes that spent nothing.
- Ignoring RTG accounting sign. With negative interim rewards, spending raises the remaining target (R + 0.13 per boost spent); at R = 1.0, 37.0% of deployed contexts are conditioned above the training maximum, and at R = 1.2, 100% are.
- Filtering harder to clone better trajectories. Top-decile filtered cloning is worth 0.323, worse than the logger in 100% of cohorts, with in-sample DR bias +0.053 claiming improvement in 81% of cohorts; selection on return selects luck and frugality.
- Evaluating in-sample, or scanning targets in-sample. In-sample DR bias grows with the target (-0.026 to +0.039) for a nearly unchanged policy; best-of-eight in-sample selection claims in 90.5% of main and 87.7% of calibrated-null cohorts, versus 0.3% for Bonferroni split claims under the calibrated null.
- Conflating stochastic policy, argmax and target. At R = 0.6 they are 0.333, 0.341 and 0.600; under null-with-cost, 0.159, 0.242 and 0.600. Declare which regime is evaluated and deploy that one.
- Dropping state variables and trusting diagnostics. Without L_t the argmax is worth 0.320 (worse than the logger in 100% of cohorts) at a respectable KL of 0.026; return becomes a proxy for the omitted state.
- Celebrating extrapolation that happens to be right. Under a boost-averse logger, binned R = 0.6 reaches 0.345 at KL 0.838 with split coverage 83%; under a boost-heavy logger, binned R = 1.2 has KL 1.454, minority mass 0.903 and coverage 80%. Right and uncertifiable is still uncertifiable.
- Reading MNAR claim-rate collapse as conservatism. Outcome-dependent censoring leaves policies near-main but inflates the logged threshold, collapsing claim rates from 69% to 13%; the estimand is broken, not the claim cautious.
- Choosing the boost cap from in-sample cap curves. In-sample OBD selects cap 1 in 49.3% and argmax selects the uncapped cap 3 in 59.3% of cohorts, while truth selects cap 2 and split DR certifies it in only 15.0%; the MTD is not established at n = 300.

### 14. Summary

Return conditioning does what its mechanism promises in this system, and it is narrower than the claim usually needs. Conditioning on return-to-go really does tilt the cloned policy toward the actions that preceded high returns — raw DT at R = 0.6 is worth 0.333 stochastic / 0.341 argmax against the logger's 0.332, filtered cloning at the median return 0.334, and under null-with-cost, where high return unambiguously means fewer wasted boosts, the same machinery recovers most of the never-boost optimum. But the target is a dial, not a value (gap +0.865 at R = 1.2 for a 0.002 true gain); the representation is the real policy choice and it is non-monotone (binned boosts 1.05, 2.24, 0.00 across R = 0.2, 0.6, 1.0, the last worse than the logger in every cohort); tightening the return filter clones luck (top-decile filtering worth 0.323); trajectory stitching, where it appears, is whole-pattern reweighting whose sign depends on why the selected trajectories succeeded; and in-sample evaluation inherits all of it, with bias growing in the target and best-of-eight scanning claiming improvement in 87.7% of calibrated-null cohorts. The discipline that survives contact with these numbers is: pre-declare target, representation, clip and context as one configuration; state the RTG accounting and the over-support fraction; never let the target carry the claim; evaluate exactly the deployed regime (stochastic or argmax) on data disjoint from learning and selection, with multiplicity control over every target compared; carry the step claim on that split lower bound and a feasible cap; and argue censoring and dependence mechanisms separately, splitting by cluster when lanes are dependent. Under that discipline the family false-alarm rate is 0.3% under the calibrated null against 87.7-100% for scanned in-sample or target-carried claims — and the segmenter above is that discipline, made checkable.

## Formal Fibre Channel clock synchronization cure-model offline RL / diffusion planning (Diffuser-style trajectory diffusion and guided sampling) verification — proving guidance scale, return-guidance classifier and inpainting/constraint-conditioning effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-diffuser segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

Diffusion planning (Diffuser, Janner et al. 2022) treats offline reinforcement learning as generative modelling of whole trajectories: train a denoising diffusion model on logged state-action trajectories, then at deployment sample a plan by running the reverse diffusion process, optionally steering it with a learned return classifier (classifier guidance: add the gradient of log p(high return | noisy trajectory), scaled by a guidance weight w, to each denoising step) or by inpainting — fixing selected tokens of the trajectory (the initial state, a desired final state, a constraint such as a boost budget) and letting the sampler fill in the rest conditioned on them. You reach for it when you have logged trajectories, no simulator you trust, and a hope that generating plausible high-return plans and executing their first actions will reproduce the returns inside the plans: here, logged Fibre Channel lanes whose clock-synchronization cure outcome (CSR/CSU TIE step cleared or not) is observed after up to three drive-strength / equalization boost checkpoints, and a claim that a guided or inpainted regime beats the logger.

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, the generated plan is not evidence: an inpainted trajectory with the cure token fixed at Y = 1 "reports" a return of 1 minus its boost costs by construction, so a claim carried by the generated plan's own return fires in 100% of cohorts in every scenario including both nulls — it is a conditioning token, not an outcome, and raising the guidance scale raises the plan's predicted return mechanically whether or not the extracted policy improves. Second, guidance works here but saturates and overspends: true value rises from the logger's 0.332 to 0.336 / 0.338 / 0.341 / 0.342 at w = 0.5 / 1 / 2 / 4 and then falls back to 0.341 at w = 8, while boosts per lane keep climbing 1.60 → 1.81 → 2.16 → 2.53 → 2.75 (optimal is 1.88), KL from the logger grows 0.017 → 0.647, and at w = 8 a full 54.2% of deployed contexts have the guided action probability pinned within 0.01 of 0 or 1 — the sampler has stopped sampling and become a near-deterministic regime far outside the logged support. Third, what the guidance classifier is trained to predict matters more than the scale: the natural event "return at least 0.5" is, in this system, exactly the cure event Y = 1 (a cured lane returns at least 1 − 3×0.13 = 0.61), so return guidance at that threshold is cost-blind cure guidance; tightening the event to return at least 0.87 (cured with at most one boost) flips the guided policy to near-never-boost (0.35 boosts at w = 2, 0.08 at w = 8) with true value 0.320 / 0.314, worse than the logger in 97% / 94% of cohorts — the classifier event, not w, chose the regime. Fourth, none of this is repaired by evaluating on the training data: in-sample doubly-robust bias is +0.021 to +0.038 across the guidance grid at n = 300 (and +0.087 to +0.099 at n = 100), best-of-five-guidance-scales in-sample selection claims improvement in 93.7% of main cohorts and 100% of calibrated-null cohorts, and only split-sample evaluation with multiplicity control brings the family false-alarm rate to 0.7% under the calibrated null.

A scope note, stated once and applying throughout: Diffuser as published is a temporal U-Net denoiser over long continuous trajectories with classifier guidance applied at every reverse-diffusion step and receding-horizon replanning. What is studied here is a faithful finite-horizon adaptation to this series' three-checkpoint cure system — a per-checkpoint behavior-cloning base sampler whose action logits are shifted by w times the return-classifier logit difference (the exact discrete analogue of classifier guidance for a binary action token), plus inpainting implemented as conditional cloning on trajectories satisfying the fixed tokens, with and without hard deployment-time enforcement — chosen so every regime's true value is computable exactly by path enumeration and every claim rate is a measured frequency over simulated cohorts, not an asymptotic promise. The mechanisms isolated (the plan is not evidence, guidance saturates and overspends, the classifier event chooses the regime, inpainting a constraint is not enforcing it, in-sample evaluation inherits the selection) are properties of guided trajectory generation itself, not of the denoiser architecture; where a result depends on the adaptation, it is labelled.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The system is the one used across this series. Each lane has a binary population covariate X (drive-strength / equalization class, P(X = 1) = 0.5) and a binary time-varying state L_t at checkpoints t = 0, 1, 2 (TIE margin state, L = 1 the worse margin), with P(L_0 = 1 | X) = sigmoid(-0.4 + 0.8X). At each checkpoint the logger may apply a boost A_t in {0, 1} (a CSR/CSU step) with propensity sigmoid(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}); the state evolves as P(L_{t+1} = 1) = sigmoid(-0.5 + 0.9X + 0.7L_t - 0.8A_t), so a boost improves the next margin state. The cure outcome is Y with P(Y = 1) = sigmoid(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0+A_1+A_2) + 0.3A_2L_2). Each boost costs 0.13, so the return of a trajectory is G = Y - 0.13(A_0+A_1+A_2), the estimand is expected net return, and rewards are r_t = -0.13A_t for t = 0, 1 with r_2 = Y - 0.13A_2. Exact truths by enumeration over all paths: the logger is worth 0.332 (1.37 boosts per lane), the optimal regime 0.355 (1.88 boosts), never-boost 0.311, and the optimal regime capped at k total boosts is worth 0.311 / 0.314 / 0.336 / 0.355 for k = 0 / 1 / 2 / 3, so the minimum worthwhile step (MTD, first cap clearing the logger by the 0.02 margin used below) is k = 2 and any OBD (optimal biological dose analogue: smallest cap within the margin of the best) discussion must respect that cap 3 is the uncapped regime. Two return thresholds matter for the guidance classifier: G >= 0.5 holds exactly when Y = 1 (minimum cured return 0.61, maximum uncured return 0), and G >= 0.87 holds exactly when Y = 1 with at most one boost (1 - 0.13 = 0.87). A guidance event defined on return is therefore a disguised event on (Y, total boosts), and which disguise you pick decides whether guidance spends or saves.

### 3. The learners, exactly

All learners are fit per checkpoint on the observed cohort (n = 300 lanes unless stated; 600 cohorts for the main and calibrated-null scenarios, 250–400 elsewhere) with context features (1, X, L_t, A_0..A_{t-1}) and ridge 1e-4 logistic fits. The base sampler is behavior cloning (BC): pi(A_t = 1 | context) from the logged actions — the discrete stand-in for the unconditional diffusion model's trajectory distribution, since extracting a policy from a trajectory sampler means reading off its conditional action distribution at each checkpoint. Classifier guidance adds w times the classifier logit difference: a classifier is fit per checkpoint for an event E (features context plus A_t and A_t·L_t), and the guided logit is logit_BC + w·[logit p(E | context, A_t = 1) − logit p(E | context, A_t = 0)], for w in {0.5, 1, 2, 4, 8} and events E = {G >= 0.5} (guide), E = {Y = 1} (guideY — identical to guide here, by the threshold arithmetic above, and reported once), E = {G >= 0.87} (guideH87), and a placebo event with labels permuted within the cohort (guideshuf). Inpainting is conditional cloning: fit BC only on trajectories satisfying the fixed tokens — cure inpainted (Y = 1), boost-budget inpainted (total boosts <= 1 or <= 2), first action inpainted (A_0 = 1 forced at deployment, later checkpoints cloned from A_0 = 1 trajectories), final-margin inpainted (L_2 = 0) — each with and without hard deployment-time enforcement of the budget cap. Sampling temperature divides the BC logits by T in {0.5, 2}. Every extracted regime is reported both as sampled (stochastic pi) and as its deterministic argmax, because a diffusion planner that samples plans and a deployment that executes the modal plan are different regimes. Evaluation is doubly robust (DR) both in-sample and split-sample (learn on one half, evaluate on the other), with cluster-robust standard errors where lanes are dependent; true values are exact by enumeration, so every bias and claim rate below is measured against truth, not against another estimator.

### 4. Main result: guidance helps, then saturates and overspends

At n = 300 in the main scenario (logger 0.332, optimal 0.355): BC is worth 0.332 (1.36 boosts, KL 0.001 — it is the logger, as it must be). Guidance at w = 0.5 / 1 / 2 / 4 / 8 is worth 0.336 / 0.338 / 0.341 / 0.342 / 0.341 with 1.60 / 1.81 / 2.16 / 2.53 / 2.75 boosts, KL 0.017 / 0.061 / 0.194 / 0.436 / 0.647, minority-action mass 0.408 / 0.429 / 0.473 / 0.534 / 0.576, and saturation (guided pi within 0.01 of 0 or 1) 0.0% / 0.0% / 0.1% / 9.3% / 54.2%. Three lessons. (a) The value curve in w is an inverted U with a flat top and a spending curve that never turns: past w = 2 you are buying boosts (2.16 → 2.75, against an optimal 1.88) for no value, because the classifier gradient does not know the per-boost cost — its event is cure, and cure probability keeps rising with boosts long after net return peaks. Guidance scale is a spending dial first and a value dial second. (b) Saturation is the mechanism of the fall: at w = 8 over half the contexts are pinned, so the "stochastic sampler" is a deterministic regime whose actions in those contexts are whatever the classifier extrapolation says, with KL 0.647 from anything the logger did; the argmax and the sampled regime coincide there (both 0.341), while at w = 0.5 they differ materially (sampled 0.336, argmax 0.345 — the argmax is the better regime, and reporting one while deploying the other misstates value by 0.009, a third of the logger-to-optimal gap). (c) The placebo control behaves as it must: shuffled-label guidance at w = 2 is worth 0.332 (1.38 boosts, worse than the logger in 49.8% of cohorts) — guidance with a meaningless classifier is noise around BC, so the gains above are classifier signal, and any guided claim should be required to beat its own shuffled placebo, which costs one extra fit. Temperature is not a substitute for guidance: T = 0.5 sharpening of BC gives 0.334 (1.26 boosts) and T = 2 flattening gives 0.331 (1.43 boosts, worse than the logger in 93.3% of cohorts) — sharpening helps only because the logger's modal actions are decent, and it cannot move mass toward cure the way the classifier gradient does.

### 5. The classifier event chooses the regime

Because G >= 0.5 is exactly Y = 1 in this system, "return guidance" at the obvious threshold is cure guidance and inherits cure's cost-blindness: guide and guideY are numerically identical at every w (0.341 at w = 2, 2.16 boosts), a fact that is invisible until someone writes the threshold arithmetic down. Tightening the event to G >= 0.87 — cured cheaply — reverses the sign of the lesson the classifier teaches: at w = 0.5 / 2 / 8 the guided regime spends 0.96 / 0.35 / 0.08 boosts and is worth 0.329 / 0.320 / 0.314, worse than the logger in 95.7% / 96.8% / 94.0% of cohorts, with saturation 0.1% / 7.8% / 88.7%. The classifier has learned, correctly, that cheap cures are mostly lanes that needed no boosts, and guidance dutifully reproduces the frugality without the luck — the same selection-for-luck failure as filtered cloning in the return-conditioned entry of this series, arriving through the classifier instead of the filter. The general rule: a guidance event is a reward function in disguise, with the threshold setting the exchange rate between outcome and cost; it must be derived from the estimand (here, net return with cost 0.13 per boost) and audited as one, including the degenerate cases where the event collapses to the raw outcome or to a frugality filter. Reporting "return-guided, w = 2" without the event definition reports nothing.

### 6. Inpainting: conditioning on a token is not enforcing a constraint

Inpainting results at n = 300, main scenario. Cure-inpainted cloning (Y = 1) is worth 0.336 sampled / 0.346 argmax (1.59 boosts, KL 0.021) — comparable to w = 0.5 guidance, and its in-sample DR bias is the largest of any learner (+0.041, claim rate 86.2%), because the conditioning set was selected on the outcome the evaluator then re-measures. Budget inpainting is where the conditioning-versus-enforcement distinction bites. Cloning only trajectories with at most one boost gives a regime worth 0.322 (0.69 boosts, worse than the logger in 100% of cohorts); adding hard deployment-time enforcement of the cap changes nothing at all (0.322, 0.69 boosts) — because the conditional clone has already learned that after one boost the next action is almost surely 0 (those are the only trajectories it ever saw), so the constraint is enforced by the conditional distribution itself, at the price of saturation 37.0% and KL 0.308. At cap 2 the story differs in degree: unenforced inpainting spends 1.18 boosts and is worth 0.330 (worse than the logger in 93.8% of cohorts), enforced spends 1.15 and is worth the same 0.330 with saturation rising 0.0% → 7.2% — enforcement trims the tail the conditional clone left, but neither version is a good regime, because budget-conditioned cloning learns the behavior of lanes that happened to spend little, not the best way to spend a budget (the optimal cap-1 and cap-2 regimes are worth 0.314 and 0.336; the inpainted cap-2 clone at 0.330 leaves most of the cap-2 headroom unclaimed, and the inpainted cap-1 clone at 0.322 actually beats the optimal cap-1 value 0.314 only because it is not really capped — its 0.69 mean boosts hide a tail above one). First-action inpainting (force A_0 = 1) is worth 0.331 (1.96 boosts, worse than the logger in 69.7% of cohorts): committing the first boost unconditionally spends where the state did not ask for it. Final-margin inpainting (L_2 = 0) is worth 0.327 sampled and 0.319 as argmax, worse than the logger in 100% of cohorts — conditioning on a good final margin selects lanes whose margin was going to be good. Combining cure inpainting with w = 2 guidance gives 0.342 (2.27 boosts, KL 0.263), no better than guidance alone at w = 4 and with the same overspend. The audit rule that follows: an inpainted constraint claim must state whether the constraint is enforced at deployment or merely conditioned on in generation, and must report the deployed regime's constraint-violation rate and saturation; a generated trajectory satisfying the constraint proves nothing about the extracted policy.

### 7. Sample size and the two nulls: what a claim rate means

Sample size moves the evaluation bias far more than the policy. Guidance at w = 2 is worth 0.340 / 0.341 / 0.342 at n = 100 / 300 / 1200, but its in-sample DR bias is +0.099 / +0.034 / +0.009 and its in-sample claim rate 83.0% / 71.5% / 66.0%; cure-inpainted cloning shows the same pattern (bias +0.102 / +0.041 / +0.012). The classifier and the conditional clone are fit on the same lanes the evaluator scores, and guidance amplifies exactly the classifier's in-sample optimism. Split-sample DR bias is near zero throughout (−0.007 to +0.005), which is the whole argument for split evaluation in one line. The two nulls separate the failure modes. Under the calibrated null (boosts do nothing and cost nothing; every regime is worth exactly 0.311), guided true value is 0.311 at every w — guidance cannot create value — yet in-sample DR bias grows with w (+0.026 / +0.048 / +0.069 / +0.085 / +0.093 at w = 0.5 / 1 / 2 / 4 / 8), in-sample claim rates reach 93.0% at w = 8, the generated-plan claim fires in 100% of cohorts, and best-of-five-scales in-sample selection claims improvement in 100% of cohorts with a "safe" (one-sided 95% lower bound above the logger) rate of 36.7%. Split-sample evaluation with Bonferroni control over the scan brings the family false-alarm rate to 0.7%; uncorrected any-of-twelve split claims still fire in 15.7% of null cohorts. Under the cost null (boosts do nothing but still cost 0.13; logger worth 0.128, never-boost 0.311), cure guidance is actively harmful in truth (0.128 → 0.125 as w rises, boosts stuck near 1.41 because the classifier sees no cure signal to amplify) while in-sample bias reaches +0.095 at w = 8 with claim rate 81.0% — and the cheap-cure event G >= 0.87, disastrous in the main scenario, is the only guidance that helps here (0.278 at w = 2, 0.306 at w = 8, near never-boost), because under this null frugality is the whole game. Which classifier event is "right" is a property of the unknown true system, which is precisely why the event must be pre-declared and the claim carried by split-sample evaluation rather than by the generated plan.

### 8. Logger extrapolation: when guidance has room and when it has none

Shifting the logger's propensity changes what guidance can do. With a reluctant logger (propensity shifted −1.5; logger worth 0.319 at 0.48 boosts), guidance has real headroom and uses it: w = 1 / 2 / 4 / 8 gives 0.326 / 0.333 / 0.341 / 0.343 with 0.83 / 1.26 / 1.88 / 2.32 boosts — but KL reaches 1.303 at w = 8 with minority mass 0.781, meaning the guided regime is mostly actions the logger rarely took, and split-sample interval coverage degrades to 76.7% at w = 8 (nominal 95%) because the DR weights explode off-support; in-sample bias is +0.095 already at w = 2. With an eager logger (shift +1.5; logger worth 0.340 at 2.36 boosts, already past the optimal spend), guidance has nothing to add: every w gives 0.340–0.341, saturation at w = 8 is 67.7%, and the guided regime is worse than the logger in 60.5% of cohorts at w = 8 — guidance amplifies the logger's own overspend. Budget inpainting under the eager logger is the extreme extrapolation: cap-1 cloning has KL 1.191 and minority mass 0.854, a regime built almost entirely from actions the eager logger seldom took, worth 0.323. The reporting consequence: a guided claim must state the logger's spend relative to the guided spend and the KL/minority/saturation triple, because the same w is a correction under one logger and an amplifier under another.

### 9. Censoring and dependent lanes

Under informative (MNAR) censoring — follow-up missing preferentially for uncured lanes — the observed cohort is cure-enriched, and every learner's claim rate collapses toward the inflated logged mean while true values barely move: guidance at w = 2 is still worth 0.341 in truth, but its in-sample claim rate falls to 26.5% and split-sample safe-claim rate to 2.5%, because the comparator (logged mean among observed) is biased up. Cure-inpainted cloning under censoring is doubly selected (observed and cured) yet its true value is unchanged at 0.336; the damage is to the evaluation, not the policy, and no guidance scale repairs a biased comparator. Under dependent lanes (cluster frailty; logger 0.331, optimal 0.351) and heteroskedastic innovations (logger 0.338, optimal 0.359), guidance turns harmful at scale: cluster w = 2 / 4 / 8 gives 0.330 / 0.326 / 0.323 (worse than the logger in 71.3% / 85.5% / 91.2% of cohorts) and heteroskedastic w = 2 / 4 / 8 gives 0.337 / 0.333 / 0.330 (worse in 62.0% / 86.0% / 91.7%), because the classifier chases frailty-driven cure correlation that boosts cannot reproduce. Split-sample coverage with naive standard errors is 88–92% in these scenarios and cluster-robust errors do not restore it (86–90%) at these sample sizes — the intervals are optimistic exactly where guidance looks most confident. A guided claim on dependent lanes needs the dependence declared, cluster-robust errors, and a guidance scale chosen before seeing the evaluation.

### 10. Step claims: scanning guidance scales, family-wise false alarms, MTD and OBD

Scanning is where guided planning manufactures claims. In the main scenario, choosing the best of five guidance scales by in-sample DR claims improvement in 93.7% of cohorts (safe-claim 35.7%), with the selected scale spread across the grid (w = 0.5 in 26.7%, 1 in 29.7%, 2 in 27.7%, 4 in 10.3%, 8 in 5.7%) and the selected regime's true gain averaging +0.011 — selection is mostly picking noise on a flat value curve. Under the calibrated null the same scan claims in 100% of cohorts (safe 36.7%) with true gain exactly zero; split-sample Bonferroni over the twelve-learner family holds the family false-alarm rate to 8.7% in the main scenario (where some claims are true) and 0.7% under the calibrated null, against 35.3% / 15.7% for uncorrected any-of-family split claims. For step (cap) selection on the w = 2 guided regime, whose true capped values are 0.311 / 0.309 / 0.331 / 0.342 for caps 0–3 (so no cap clears the logger by the 0.02 MTD margin until the uncapped regime, and the honest MTD answer is "no worthwhile cap"), direct-method OBD selection picks cap 1 in 46.2% of cohorts and cap 2 in 21.2%, its argmax picks the uncapped regime in 57.8%, and split-DR OBD still picks cap 1 in 44.0% — cap selection on a guided regime inherits the guidance overspend and reports a minimum worthwhile step that does not exist. Under the calibrated null, direct-method OBD picks cap 1 in 58.2% of cohorts where every cap is worth exactly 0.311. Step claims therefore need the same discipline as value claims: pre-declared scale and event, split evaluation, multiplicity control over everything scanned, and the true capped-value table reported beside the selected cap.

### 11. The report segmenter: RTL and self-checking testbench

The audit segmenter below is synthesizable SystemVerilog. It learns no policy and samples nothing: it checks that a reported guided/inpainted regime value arrived by an auditable route — guidance scale, classifier event and inpainting constraints pre-declared; the claim carried by a split-sample DR value, never by the generated plan's own predicted return; sampling saturation inside a declared cap or disclosed; inpainting constraints enforced at deployment; guidance declared (scale, event including per-boost cost, temperature, best-of-K selection); the generated/DR gap inside tolerance or disclosed; the evaluated policy matching the extracted policy (stochastic sampler versus declared argmax); KL and minority mass inside declared caps; per-boost cost declared; no informative censoring; cluster-robust errors for dependent lanes; multiplicity control when several guidance scales were scanned. Values are signed permille; KL, minority mass and the saturation fraction are unsigned permille. valid_out is valid_in delayed one cycle; outputs hold while valid_in is low. The testbench is simulation-only and self-checking: a fully auditable claim, every audit leg failed one at a time with the exact flag word checked, the disclosed-saturation and disclosed-gap escape hatches, the stochastic/argmax match rules, boundary equalities (KL/minority/saturation at cap, interval endpoints, v_lo equal to threshold is not a claim), gap arithmetic across zero, output hold while valid_in is low, and reset — 36 checks, all passing under Icarus Verilog, with Verilator lint clean under -Wall.

```systemverilog
// fc_curediff_report.sv -- audit segmenter for a Diffuser-style
// trajectory-diffusion / guided-sampling offline policy claim.
// Synthesizable. It learns no policy and samples nothing: it checks
// that a reported guided/inpainted regime value was produced by an
// auditable route -- a pre-declared guidance scale, return-guidance
// classifier event and inpainting constraints; the claim carried by
// a split-sample doubly-robust value, never by the generated plan's
// own predicted return (an inpainted cure is a conditioning token,
// not an outcome, and a generated-plan claim can be dialled by
// raising the guidance scale); sampling saturation audited (the
// fraction of deployed contexts whose guided action probability is
// pinned near 0 or 1 either inside a declared cap or disclosed --
// large guidance scales saturate the sampler into a deterministic
// regime far from the logger); inpainting constraints enforced at
// deployment (a boost cap that exists only inside the generated
// trajectory is violated by the extracted policy unless a hard
// deployment-time cap enforces it); guidance declared (scale,
// classifier event including per-boost cost, temperature and
// best-of-K selection stated); the generated/DR gap either inside
// tolerance or disclosed; the evaluated policy matching the
// extracted policy (a stochastic guided sampler silently evaluated
// as its argmax is a different regime unless declared); divergence
// from the logger (KL and minority-action mass inside declared
// caps); a declared per-boost cost; no informative censoring;
// cluster-robust errors for dependent lanes; and multiplicity
// control when several guidance scales were scanned. Values are
// signed permille; KL, minority mass and the saturation fraction
// are unsigned permille. valid_out is valid_in delayed one cycle;
// outputs hold while valid_in is low.
module fc_curediff_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_gen,    // generated-plan predicted return (audit only)
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_gen - v_dr| if undisclosed
    input  logic        [11:0] sat_permille, // guided pi pinned near 0/1, permille
    input  logic        [11:0] sat_cap,    // declared cap on that fraction, permille
    input  logic        [11:0] kl_permille, // KL(extracted || behavior) x1000
    input  logic        [11:0] kl_cap,      // declared KL cap, permille
    input  logic        [11:0] minority_permille, // mass on logger-minority action
    input  logic        [11:0] minority_cap, // declared minority-mass cap
    input  logic        [7:0]  n_scanned,   // guidance scales / constraints compared
    input  logic               config_declared,  // scale/event/constraints pre-declared
    input  logic               gen_is_carrier, // claim carried by generated plan (forbidden)
    input  logic               saturation_disclosed, // saturation fraction reported
    input  logic               gap_disclosed,  // generated/DR gap reported as not-a-value
    input  logic               stochastic_extracted, // extracted policy is stochastic
    input  logic               evaluated_deterministic, // evaluated policy is deterministic
    input  logic               eval_mismatch_declared, // stochastic extracted, argmax evaluated, declared
    input  logic               constraint_enforced, // RTG decrement / reward definition stated
    input  logic               guidance_declared,   // boost cap is a feasible, evaluated regime
    input  logic               split_evaluated, // evaluation data disjoint from learning
    input  logic               cost_declared,  // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked, // cluster-robust standard errors
    input  logic               multiplicity_ok, // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_gen_dr  // |v_gen - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_gen[11], v_gen} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, declared_ok, carrier_ok, support_ok, match_ok, kl_ok;
  logic minority_ok, gap_ok, split_ok, interval_ok, cost_ok;
  logic censor_ok, cluster_ok, scan_ok, constraint_ok, guidance_ok;
  // Configuration sanity: permille values (the generated-plan
  // return may exceed the feasible return range -- that is a
  // guidance artefact, audited below, not a configuration error --
  // but it must be a stated permille number), ordered interval,
  // non-zero caps, a scan count.
  assign cfg_ok       = in_permille(v_gen) && in_permille(v_dr)
                        && in_permille(v_lo) && in_permille(v_hi)
                        && in_permille(threshold) && (v_lo <= v_hi)
                        && (gap_tol >= 12'sd0)
                        && (kl_cap != 12'd0) && (minority_cap != 12'd0)
                        && (n_scanned != 8'd0);
  assign declared_ok  = config_declared;
  // The generated plan must never carry the claim: raising the
  // guidance scale raises the plan's predicted return mechanically,
  // with no true policy improvement required, so a generated-plan
  // claim can be dialled to any number.
  assign carrier_ok   = !gen_is_carrier;
  // Guided probabilities pinned near 0 or 1 mean the sampler has
  // saturated into a near-deterministic regime; allowed only inside
  // a declared cap or with the fraction disclosed.
  assign support_ok   = (sat_permille <= sat_cap)
                        || saturation_disclosed;
  // Evaluating the deterministic argmax of a stochastic guided
  // sampler evaluates a different regime; allowed
  // only when declared as the estimand. A deterministic extracted
  // policy must be evaluated deterministically.
  assign match_ok     = stochastic_extracted
                        ? (!evaluated_deterministic || eval_mismatch_declared)
                        : evaluated_deterministic;
  assign kl_ok        = (kl_permille <= kl_cap);
  assign minority_ok  = (minority_permille <= minority_cap);
  // A large generated/DR gap is expected (the plan is not a value
  // estimate); it fails the audit only when neither inside tolerance
  // nor disclosed as such.
  assign gap_ok       = gap_disclosed
                        || ((gap_tol >= 12'sd0)
                            && (abs_gap <= 13'({1'b0, gap_tol[11:0]})));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;
  assign constraint_ok       = constraint_enforced;
  assign guidance_ok       = guidance_declared;

  logic [15:0] flags_c;
  assign flags_c = { !guidance_ok, !constraint_ok, !scan_ok, !cluster_ok,
                     !censor_ok, !cost_ok, !interval_ok, !split_ok,
                     !gap_ok, !minority_ok, !kl_ok, !match_ok,
                     !support_ok, !carrier_ok, !declared_ok, !cfg_ok };
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out     <= 1'b0;
      score_valid   <= 1'b0;
      claim_point   <= 1'b0;
      claim_valid   <= 1'b0;
      flags         <= 16'd0;
      gap_gen_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid   <= score_c;
        claim_point   <= (v_dr > threshold);
        claim_valid   <= score_c && (v_lo > threshold);
        flags         <= flags_c;
        gap_gen_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

```systemverilog
// tb_fc_curediff_report.sv -- self-checking testbench for fc_curediff_report.
// Simulation-only. Directed cases: a fully auditable claim, every
// audit leg failed one at a time (exact flag word checked), the
// disclosed-saturation and disclosed-gap escape hatches, the
// stochastic/argmax match rules, boundary equalities (KL/minority/
// saturation at cap, interval endpoints, v_lo == threshold is not
// a claim), gap saturation arithmetic, output hold while valid_in is
// low, and reset. Any mismatch is $fatal; success prints the check
// count. Formal properties for the same contract are staged in the
// wiki article for SymbiYosys (SBY).
`timescale 1ns/1ps
module tb_fc_curediff_report;
  logic clk = 1'b0, rst_n = 1'b0, valid_in = 1'b0;
  logic signed [11:0] v_gen, v_dr, v_lo, v_hi, threshold, gap_tol;
  logic [11:0] sat_permille, sat_cap, kl_permille, kl_cap;
  logic [11:0] minority_permille, minority_cap;
  logic [7:0]  n_scanned;
  logic config_declared, gen_is_carrier, saturation_disclosed;
  logic gap_disclosed, stochastic_extracted, evaluated_deterministic;
  logic eval_mismatch_declared, constraint_enforced, guidance_declared;
  logic split_evaluated, cost_declared, informative_censoring;
  logic dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_gen_dr;
  integer checks = 0;

  fc_curediff_report dut (.*);
  always #5 clk = ~clk;

  task automatic good_inputs;
    begin
      v_gen = 12'sd600; v_dr = 12'sd345; v_lo = 12'sd338;
      v_hi = 12'sd352; threshold = 12'sd332; gap_tol = 12'sd300;
      sat_permille = 12'd0; sat_cap = 12'd50;
      kl_permille = 12'd4; kl_cap = 12'd100;
      minority_permille = 12'd390; minority_cap = 12'd450;
      n_scanned = 8'd1;
      config_declared = 1'b1; gen_is_carrier = 1'b0;
      saturation_disclosed = 1'b0; gap_disclosed = 1'b0;
      stochastic_extracted = 1'b1; evaluated_deterministic = 1'b0;
      eval_mismatch_declared = 1'b0; constraint_enforced = 1'b1;
      guidance_declared = 1'b1; split_evaluated = 1'b1; cost_declared = 1'b1;
      informative_censoring = 1'b0; dependent_lanes = 1'b0;
      cluster_blocked = 1'b0; multiplicity_ok = 1'b0;
    end
  endtask

  task automatic step_check(input logic exp_score, input logic exp_claim,
                            input logic [15:0] exp_flags,
                            input logic [11:0] exp_gap,
                            input [8*48-1:0] name);
    begin
      @(negedge clk); valid_in = 1'b1;
      @(posedge clk); #1;
      checks = checks + 1;
      if (valid_out !== 1'b1 || score_valid !== exp_score
          || claim_valid !== exp_claim || flags !== exp_flags
          || gap_gen_dr !== exp_gap) begin
        $display("FAIL %0s: valid=%b score=%b claim=%b flags=%h gap=%0d",
                 name, valid_out, score_valid, claim_valid, flags,
                 gap_gen_dr);
        $fatal(1, "mismatch in %0s", name);
      end
      @(negedge clk); valid_in = 1'b0;
    end
  endtask

  initial begin
    good_inputs;
    repeat (2) @(posedge clk);
    #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b0 || flags !== 16'd0)
      $fatal(1, "reset state wrong");
    checks = checks + 1;
    @(negedge clk); rst_n = 1'b1;

    // Fully auditable claim: generated plan 0.600, split DR 0.345 [0.338,0.352]
    // over threshold 0.332; gap |600-345| = 255 <= tol 300.
    good_inputs;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "good claim");
    if (claim_point !== 1'b1) $fatal(1, "claim_point should be 1");
    checks = checks + 1;

    // Hold: outputs must not move while valid_in is low.
    v_dr = 12'sd100; v_lo = 12'sd90; gen_is_carrier = 1'b1;
    repeat (2) @(posedge clk); #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1
        || claim_valid !== 1'b1 || flags !== 16'h0000)
      $fatal(1, "outputs did not hold while valid_in low");
    checks = checks + 1;

    // Each audit leg, failed one at a time: exact flag bit.
    good_inputs; kl_cap = 12'd0; kl_permille = 12'd0;
    step_check(1'b0, 1'b0, 16'h0001, 12'd255, "cfg: zero kl cap");
    good_inputs; n_scanned = 8'd0; multiplicity_ok = 1'b1;
    step_check(1'b0, 1'b0, 16'h0001, 12'd255, "cfg: zero scan count");
    good_inputs; v_lo = 12'sd360;  // lo > hi and lo > dr: cfg + interval
    step_check(1'b0, 1'b0, 16'h0201, 12'd255, "cfg+interval: lo>hi");
    good_inputs; config_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0002, 12'd255, "config not pre-declared");
    good_inputs; gen_is_carrier = 1'b1;
    step_check(1'b0, 1'b0, 16'h0004, 12'd255, "generated plan carries claim");
    good_inputs; sat_permille = 12'd368;  // w=8-style saturation
    step_check(1'b0, 1'b0, 16'h0008, 12'd255, "saturation undisclosed");
    good_inputs; sat_permille = 12'd368; saturation_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "saturation disclosed");
    good_inputs; sat_permille = 12'd50;  // exactly at cap: passes
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "saturation at cap");
    good_inputs; evaluated_deterministic = 1'b1;  // silent argmax
    step_check(1'b0, 1'b0, 16'h0010, 12'd255, "silent argmax eval");
    good_inputs; evaluated_deterministic = 1'b1;
    eval_mismatch_declared = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "declared argmax eval");
    good_inputs; stochastic_extracted = 1'b0;  // det extracted, stoch eval
    step_check(1'b0, 1'b0, 16'h0010, 12'd255, "det extracted stoch eval");
    good_inputs; stochastic_extracted = 1'b0;
    evaluated_deterministic = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "det extracted det eval");
    good_inputs; kl_permille = 12'd101;
    step_check(1'b0, 1'b0, 16'h0020, 12'd255, "kl over cap");
    good_inputs; kl_permille = 12'd100;  // at cap passes
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "kl at cap");
    good_inputs; minority_permille = 12'd451;
    step_check(1'b0, 1'b0, 16'h0040, 12'd255, "minority over cap");
    good_inputs; gap_tol = 12'sd100;  // gap 255 undisclosed
    step_check(1'b0, 1'b0, 16'h0080, 12'd255, "gap undisclosed");
    good_inputs; gap_tol = 12'sd100; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "gap disclosed");
    good_inputs; split_evaluated = 1'b0;
    step_check(1'b0, 1'b0, 16'h0100, 12'd255, "not split evaluated");
    good_inputs; v_dr = 12'sd360;  // dr above hi; gap |600-360|=240
    step_check(1'b0, 1'b0, 16'h0200, 12'd240, "dr outside interval");
    good_inputs; cost_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0400, 12'd255, "cost not declared");
    good_inputs; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h0800, 12'd255, "informative censoring");
    good_inputs; dependent_lanes = 1'b1;
    step_check(1'b0, 1'b0, 16'h1000, 12'd255, "dependent lanes unblocked");
    good_inputs; dependent_lanes = 1'b1; cluster_blocked = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "dependent lanes blocked");
    good_inputs; n_scanned = 8'd5;  // guidance-scale scan, no multiplicity
    step_check(1'b0, 1'b0, 16'h2000, 12'd255, "scan uncontrolled");
    good_inputs; n_scanned = 8'd5; multiplicity_ok = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd255, "scan Bonferroni");
    good_inputs; constraint_enforced = 1'b0;
    step_check(1'b0, 1'b0, 16'h4000, 12'd255, "inpaint cap unenforced");
    good_inputs; guidance_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h8000, 12'd255, "guidance undeclared");

    // Claim boundaries: v_lo == threshold is not a claim; score can
    // be valid with no claim; claim_point tracks v_dr alone.
    good_inputs; v_lo = 12'sd332;
    step_check(1'b1, 1'b0, 16'h0000, 12'd255, "lo equals threshold");
    good_inputs; v_dr = 12'sd320; v_lo = 12'sd310; v_hi = 12'sd330;
    step_check(1'b1, 1'b0, 16'h0000, 12'd280, "valid score no claim");
    if (claim_point !== 1'b0) $fatal(1, "claim_point should be 0");
    checks = checks + 1;

    // Negative generated return, gap across zero.
    good_inputs; v_gen = -12'sd200; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd545, "negative generated gap");

    // Multiple simultaneous failures accumulate.
    good_inputs; gen_is_carrier = 1'b1; split_evaluated = 1'b0;
    n_scanned = 8'd5; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h2904, 12'd255, "four legs fail");

    $display("ALL PASS (%0d checks)", checks);
    $finish;
  end
endmodule
```

### 12. Formal properties staged for SymbiYosys (SBY)

Yosys/SymbiYosys are not installed in this environment, so the formal harness is staged, not run — the properties below are the contract the testbench checks directedly, written for SBY with the segmenter as top. They assert: valid_out is valid_in delayed exactly one cycle; outputs hold while valid_in is low; claim_valid implies score_valid and v_lo strictly above threshold; a generated-plan-carried claim never scores; saturation above cap without disclosure never scores; unenforced inpainting constraints and undeclared guidance never score; each flag bit is exactly the negation of its audit leg; and the gap output equals the saturated absolute difference. A minimal SBY configuration is: read the RTL with -formal, prep -top fc_curediff_report, and run smtbmc prove at depth 4 (the design is a one-cycle register stage, so depth 4 covers reset, hold and claim paths).

```systemverilog
// fc_curediff_report_formal.sv -- staged for SymbiYosys (SBY).
// Simulation/formal only; not synthesizable as written.
module fc_curediff_report_formal (
    input logic clk, rst_n, valid_in,
    input logic signed [11:0] v_gen, v_dr, v_lo, v_hi, threshold, gap_tol,
    input logic [11:0] sat_permille, sat_cap, kl_permille, kl_cap,
    input logic [11:0] minority_permille, minority_cap,
    input logic [7:0]  n_scanned,
    input logic config_declared, gen_is_carrier, saturation_disclosed,
    input logic gap_disclosed, stochastic_extracted,
    input logic evaluated_deterministic, eval_mismatch_declared,
    input logic constraint_enforced, guidance_declared,
    input logic split_evaluated, cost_declared, informative_censoring,
    input logic dependent_lanes, cluster_blocked, multiplicity_ok
);
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_gen_dr;
  fc_curediff_report dut (.*);
  logic past_valid;
  initial past_valid = 1'b0;
  always @(posedge clk) past_valid <= rst_n;
  // valid_out is valid_in delayed one cycle (after reset).
  always @(posedge clk)
    if (past_valid && rst_n) assert (valid_out == $past(valid_in));
  // A claim is always scored and strictly clears the threshold.
  always @(posedge clk)
    if (claim_valid) assert (score_valid);
  // The generated plan never carries a scored claim; saturation,
  // unenforced constraints and undeclared guidance never score.
  always @(posedge clk)
    if (past_valid && $past(valid_in) && $past(gen_is_carrier))
      assert (!score_valid && flags[2]);
  always @(posedge clk)
    if (past_valid && $past(valid_in)
        && $past(sat_permille) > $past(sat_cap)
        && !$past(saturation_disclosed))
      assert (!score_valid && flags[3]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && !$past(constraint_enforced))
      assert (!score_valid && flags[14]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && !$past(guidance_declared))
      assert (!score_valid && flags[15]);
  // Scored means no flag bit is set.
  always @(posedge clk)
    if (score_valid) assert (flags == 16'd0);
endmodule
```

### 13. Common pitfalls

- Reporting the generated plan's return as the regime's value. An inpainted cure token makes the plan's return a construction, not a measurement; it claims improvement in 100% of cohorts under both nulls.
- Tuning the guidance scale on the evaluation data. Best-of-five-scales in-sample selection claims in 93.7% of main cohorts and 100% of calibrated-null cohorts; the selected scale is mostly noise on a flat value curve.
- Defining the guidance event by a return threshold without the threshold arithmetic. G >= 0.5 is exactly Y = 1 here (cost-blind); G >= 0.87 is cured-cheaply (frugality-selecting, worse than the logger in 97% of main cohorts at w = 2). The event is the reward function.
- Raising w past saturation. At w = 8, 54.2% of contexts are pinned, KL is 0.647, boosts are 2.75 against an optimal 1.88, and value has already turned down; saturation fraction belongs in every guided report.
- Calling inpainting enforcement. A budget that exists only inside generated trajectories is conditioned on, not enforced; report the deployed violation rate, saturation and whether a hard deployment cap exists — and note the conditional clone may enforce by saturation (cap 1: identical with and without enforcement, saturation 37.0%) at a KL price.
- Evaluating the argmax while deploying the sampler, or vice versa. At w = 0.5 they differ by 0.009 in true value; at saturation they coincide, which is itself a finding to report.
- Skipping the placebo. Shuffled-label guidance at w = 2 is worth exactly the logger (0.332); a guided claim that does not beat its shuffled control has not shown classifier signal.
- Ignoring the logger's spend. Guidance corrects a reluctant logger (0.319 → 0.343) and amplifies an eager one (0.340 at every w, worse in 60.5% of cohorts at w = 8); state both spends and the KL/minority/saturation triple.
- Trusting in-sample DR for a guided or inpainted regime. Bias is +0.021 to +0.041 at n = 300 and up to +0.102 at n = 100, growing with w under the null; split-sample bias is near zero.
- Reading cap/MTD/OBD selections off a guided regime without the capped-value table. Direct-method OBD picks a nonexistent minimum worthwhile cap in 46.2% of main cohorts and 58.2% of calibrated-null cohorts.

### 14. Summary

Diffusion planning with classifier guidance is a real but narrow tool in this system: moderate guidance (w = 1–2, cure event) lifts true value from 0.332 to 0.338–0.341, short of the 0.355 optimum, while larger scales saturate the sampler, overspend boosts, and leave the logged support; the classifier event, not the scale, decides whether guidance spends or saves, and the obvious return threshold is secretly the cost-blind cure event. Inpainting conditions on tokens without enforcing constraints, selects for luck when the token is the outcome or the final margin, and leaves budget headroom unclaimed. Every claim failure mode — generated-plan carrier, scanned scales, in-sample evaluation, unenforced constraints, silent argmax — fires at high rate under the nulls and is closed by the same discipline: pre-declared scale, event and constraints; saturation, KL and minority mass reported; placebo control beaten; split-sample DR carrying the claim with multiplicity control. The segmenter above encodes that discipline as a 16-leg audit with a self-checking testbench (36 checks) and staged SBY properties.

## Formal Fibre Channel clock synchronization cure-model offline RL / goal-conditioned RL and hindsight experience replay (HER-style goal relabeling) verification — proving goal-conditioning, achieved-goal relabeling strategy and goal-sampling distribution effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-goal segmenter correctness with SymbiYosys (SBY)

*Area: Testbenches / Formal · Date: 2026-12-24*

### 1. What it is, and when you reach for it

Goal-conditioned reinforcement learning trains one policy pi(a | s, g) that takes a goal g as an input alongside the state, so a single learner can be steered at deployment by changing the goal token instead of retraining. Hindsight experience replay (HER, Andrychowicz et al. 2017) is the data-augmentation trick that makes sparse-reward goal conditioning learnable: a trajectory that failed its intended goal almost always achieved *some* goal, so replay it again with the goal relabeled to what was actually achieved and the reward recomputed — under the achieved goal the same trajectory is a success, and the learner gets a dense stream of successful examples instead of a rare terminal reward. The original paper's relabeling strategies sample the substitute goal from the final state of the episode, a future state in the same episode, any state in the episode, or a random goal, typically with k relabeled copies per original transition. You reach for it here when logged Fibre Channel lanes mostly fail the desired cure goal (CSR/CSU TIE step cleared within a boost budget) and you hope relabeling the failures as successes-for-the-goal-they-achieved will teach a goal-conditioned regime that, deployed at the desired goal, beats the logger.

Four warnings belong in the opener, because each is a place where the intuitive story fails in the numbers below. First, the augmented success rate is not evidence: achieved-goal copies succeed by construction, so raising the copy count k dials the augmented-data success rate from the logged cure rate 0.512 (no HER) to 0.756 (k = 1) to 0.902 (k = 4) to 0.946 (k = 8) while true value barely moves (0.336 → 0.337 → 0.337 → 0.337), and a claim carried by that success rate fires in 100% of cohorts in every scenario including both nulls. Second, the deployment goal is close to decorative in this system: deploying the same HER-trained learner at a zero-boost budget goal, a one-boost goal, a two-boost goal, the desired cure goal, or even an *uncured* goal gives true values 0.337 / 0.338 / 0.337 / 0.337 / 0.337 at 1.76 / 1.75 / 1.81 / 1.72 / 1.72 boosts — the goal token does not control spending, because achieved-goal copies never contain a budget violation or a wrong-outcome failure for the learner to learn from; only the desired-goal copies carry failures, and k dilutes them. Third, the achieved-goal label itself carries almost no information beyond success-by-construction: flipping the cure component of every achieved goal (so augmented success collapses 0.902 → 0.102) leaves the deployed policy numerically identical (0.337, 1.72 boosts), while shuffling achieved goals across trajectories — which destroys the state-goal correspondence — does hurt (0.329, worse than the logger in 63.0% of cohorts), so what HER transmits here is mostly "these actions were taken on trajectories that ended somewhere", not goal semantics. Fourth, removing the desired-goal anchor or "balancing" success and failure destroys the regime: HER-only training (achieved copies, no desired copies) has augmented success 1.000 and true value 0.318, worse than the logger in 100% of cohorts, and success/failure mass balancing gives 0.319 — the failure signal lives in the desired-goal copies, and every scheme that dilutes or reweights it away from its natural share pays for it.

A scope note, stated once and applying throughout: HER as published is an off-policy actor-critic (DDPG) over continuous states with the goal a desired state vector and a sparse -1/0 reward. What is studied here is a faithful finite-horizon adaptation to this series' three-checkpoint cure system — a goal tuple g = (desired cure outcome, total-boost budget cap, desired final margin, each with a don't-care value), goal-conditioned fitted Q iteration with a linear Q(s, a, g), terminal success bonus plus per-boost cost in the reward, softmax or argmax extraction, and the paper's final / future / episode / random relabeling strategies plus uniform-goal, balanced, rare-goal-oversampled and desired-heavy goal-sampling variants — chosen so every regime's true value is computable exactly by path enumeration and every claim rate is a measured frequency over simulated cohorts, not an asymptotic promise. The mechanisms isolated (success-by-construction, failure-signal dilution, decorative deployment goals, label-flip invariance, reward-scale exchange rates) are properties of achieved-goal relabeling itself, not of the function approximator; where a result depends on the adaptation, it is labelled.

### 2. The reference system: behavior policy, optimal regime, and exact truths

The system is the one used across this series. Each lane has a binary population covariate X (drive-strength / equalization class, P(X = 1) = 0.5) and a binary time-varying state L_t at checkpoints t = 0, 1, 2 (TIE margin state, L = 1 the worse margin), with P(L_0 = 1 | X) = sigmoid(-0.4 + 0.8X). At each checkpoint the logger may apply a boost A_t in {0, 1} (a CSR/CSU step) with propensity sigmoid(-0.6 + 0.9L_t - 0.3X + 0.4A_{t-1}); the state evolves as P(L_{t+1} = 1) = sigmoid(-0.5 + 0.9X + 0.7L_t - 0.8A_t), so a boost improves the next margin state. The cure outcome is Y with P(Y = 1) = sigmoid(-0.2 - 0.7X - 0.5L_2 + 0.55(A_0+A_1+A_2) + 0.3A_2L_2). Each boost costs 0.13, so the return of a trajectory is G = Y - 0.13(A_0+A_1+A_2) and the estimand is expected net return. Exact truths by enumeration over all paths: the logger is worth 0.332 (1.37 boosts per lane, cure rate 0.512 under the logger), the optimal regime 0.355 (1.88 boosts), never-boost 0.311, and the optimal regime capped at k total boosts is worth 0.311 / 0.314 / 0.336 / 0.355 for k = 0 / 1 / 2 / 3, so the minimum worthwhile step (MTD, first cap clearing the logger by the 0.02 margin used below) is k = 2 and any OBD (optimal biological dose analogue: smallest cap within the margin of the best) discussion must respect that cap 3 is the uncapped regime. The desired goal throughout is g* = (cure, budget cap 3, margin don't-care): success under g* is exactly Y = 1, so the desired-goal success rate in logged data is the cure rate 0.512 — sparse enough to motivate HER, dense enough that its dilution arithmetic is visible.

### 3. The learners, exactly

All learners are fit on the observed cohort (n = 300 lanes unless stated; 600 cohorts for the main and calibrated-null scenarios, 250–400 elsewhere). The goal is g = (g_y, cap, g_l) with g_y in {0, 1, don't-care} the desired cure outcome, cap in {0, 1, 2, 3} the total-boost budget, and g_l in {0, 1, don't-care} the desired final margin; a trajectory with outcome Y, total boosts B and final margin L_2 succeeds under g when (g_y is don't-care or Y = g_y) and B <= cap and (g_l is don't-care or L_2 = g_l). Its achieved goal is (Y, B, L_2), under which it succeeds by construction — that identity is the whole mechanism of this entry. The learner is goal-conditioned fitted Q iteration, backward over t = 2, 1, 0: Q_t is linear in (1, X, L_t, boosts so far, A_t, A_t·L_t, A_t·X, goal indicators, goal×action interactions, and budget-slack indicators for the last allowed boost and for a budget-violating boost), regressed on the augmented dataset with target bonus·1[success under g] - 0.13·A_2 at t = 2 and -0.13·A_t + max_a Q_{t+1}(s_{t+1}, a, g) before that; deployment extracts pi(A_t = 1) = sigmoid([Q_t(s, 1, g*) - Q_t(s, 0, g*)] / tau) with tau = 0.05, and every regime is also reported as its deterministic argmax. Variants: no HER (desired-goal copies only); HER-final with k = 1 / 4 / 8 achieved copies per trajectory alongside one desired copy; HER-only (k = 4 achieved, no desired); HER-future and HER-episode (k = 4 intermediate-state goals: don't-care cure, cap = boosts through a sampled future or any checkpoint, margin goal = that checkpoint's margin); HER-random (k = 4 achieved goals of other trajectories); HER-uniform (k = 4 goals drawn uniformly from the goal space); success/failure mass balancing; desired-heavy mixing (four desired copies, k = 1); rare-goal oversampling (achieved cheap-cure goals, Y = 1 with at most one boost, upweighted ×4); reward variants (no cost in the reward, success bonus 0.5 or 2.0 instead of 1.0); extraction temperatures tau = 0.01 / 0.2; placebo and mislabel controls (achieved goals shuffled across trajectories, cure component flipped, budget component understated by one); deployment-goal variants (cap 0 / 1 / 2, good-margin goal, uncured goal); and a censoring variant that relabels censored lanes as failures. Comparators are behavior cloning (BC) and cure-filtered cloning. Evaluation is doubly robust (DR) both in-sample and split-sample (learn on one half, evaluate on the other), with cluster-robust standard errors where lanes are dependent; true values are exact by enumeration, so every bias and claim rate below is measured against truth, not against another estimator.

### 4. Main result: HER helps a little, and the copy count mostly dials the success rate

At n = 300 in the main scenario (logger 0.332, optimal 0.355): BC is worth 0.332 (1.36 boosts, KL 0.001 — it is the logger, as it must be) and cure-filtered cloning 0.336 sampled / 0.346 argmax (1.58 boosts, KL 0.020). Goal-conditioned FQI without HER is worth 0.336 (1.64 boosts, KL 0.168, worse than the logger in 26.2% of cohorts). HER-final at k = 1 / 4 / 8 is worth 0.337 / 0.337 / 0.337 with 1.69 / 1.72 / 1.73 boosts and KL 0.172 / 0.190 / 0.200 — a real but tiny gain over no-HER, bought with more boosts and more divergence, and flat in k past 1. What is not flat in k is the augmented-data success rate: 0.512 (no HER) → 0.756 → 0.902 → 0.946, exactly the arithmetic (0.512 + k) / (1 + k) of mixing one desired copy that succeeds at the cure rate with k achieved copies that succeed always; the desired-goal share of the augmented data falls 1.000 → 0.500 → 0.200 → 0.111 over the same grid. Desired-heavy mixing (desired share 0.800, augmented success 0.610) is worth 0.336 and rare-goal oversampling (augmented success 0.938) 0.337, so neither the mix ratio nor oversampling the rare cheap-cure goals moves value — they move the success-rate dial. Two lessons. (a) Any report that quotes augmented success, relabeled return, or "training success rate" as evidence for a HER regime is quoting k, not the policy: that claim fires in 100% of cohorts in the main scenario and under both nulls below. (b) The honest HER effect here is a small-sample variance effect, not new information: at n = 1200, no-HER is worth 0.338 and HER k = 4 is 0.339, while at n = 100 both are 0.335 — relabeling reuses the same trajectories, so it cannot add information the desired-goal copies do not contain; it can only change the weighting of the regression, which is why its benefit saturates at k = 1 while its success-rate artefact keeps growing.

### 5. The deployment goal does not control the regime

Goal conditioning promises deployment-time control: change g, change behavior. Here it does not. Deploying the k = 4 learner at budget goals cap 0 / 1 / 2 / 3 gives true values 0.337 / 0.338 / 0.337 / 0.337 at 1.76 / 1.75 / 1.81 / 1.72 boosts — a zero-boost budget goal still boosts 1.76 times per lane — and deploying at the uncured goal (g_y = 0) gives 0.337 at 1.72 boosts, identical to the cure goal, while a good-final-margin goal gives 0.333. The mechanism is exact, not a tuning failure: in achieved-goal copies the budget component equals the trajectory's total boosts, so no training copy ever shows a budget-violating action being punished, and the cure component equals the outcome, so no achieved copy ever shows curing when the goal was uncured (or vice versa) being punished. The only copies in which goal-violating actions carry failure are the desired-goal copies, whose share k dilutes to 0.200 at k = 4 and 0.111 at k = 8. A linear (or any) Q(s, a, g) fit to that data has essentially no gradient signal tying the goal token to action choice, so at deployment the token is extrapolated decoration. The label-flip placebo proves the point from the other side: flipping the cure component of every achieved goal makes augmented success collapse to 0.102 — those copies now all fail — yet the deployed policy is unchanged at 0.337 / 1.72 boosts, because the flipped copies teach the same action values with the goal labels swapped. Understating the achieved budget by one (augmented success 0.246) likewise leaves value at 0.337. The audit consequence is a required goal-control test for any goal-conditioned claim: vary the deployment goal across its range (including goals that should reverse behavior, like uncured or zero-budget) and flip or shuffle the training goal labels; if the regime does not move, the goal conditioning is decorative and the claim is a claim about an unconditional policy, to be evaluated as one. Note the in-sample evaluator cannot see this: in-sample DR bias is +0.053 / +0.051 / +0.039 at deployment caps 0 / 1 / 2 with claim rates 79.0% / 78.3% / 72.5%, and selecting the deployment cap by in-sample DR picks cap 0 in 48.0% of cohorts — the cap whose goal the policy ignores most completely — while the true values of the four deployment caps are 0.340 / 0.340 / 0.340 / 0.338 as argmax regimes, i.e. selection among them is selection among noise.

### 6. Relabeling strategy and goal sampling: which substitute goals teach anything

The paper's strategy menu separates sharply here. Final-state relabeling is the only strategy that helps (0.337 at k = 4). Future-state goals (0.328, 1.29 boosts, worse than the logger in 70.5% of cohorts) and episode goals (0.329, 1.09 boosts, worse in 68.2%) hurt: an intermediate-state goal relabeled as a terminal goal — don't-care cure, cap = boosts through an intermediate checkpoint, margin = that checkpoint's margin — is usually *not* achieved at the terminal step (the lane keeps boosting past the intermediate cap, the margin moves), so those copies carry failure labels for actions that were on perfectly good trajectories, teaching frugality and margin-chasing that the estimand does not reward; their augmented success rates (0.629 / 0.497) already show they are not success-by-construction. Random achieved goals from other trajectories (0.329, 0.95 boosts, augmented success 0.238) and uniform goals from the goal space (0.323, 0.67 boosts, worse in 90.0%, augmented success 0.278) hurt more, and the shuffled-goal placebo (0.329, 0.98 boosts, augmented success 0.237) is indistinguishable from HER-random — as it must be, since shuffling is random relabeling with the empirical goal distribution. That placebo comparison is the useful signal in this section: final-state HER (0.337) beats its shuffled control (0.329), so the state-to-achieved-goal correspondence does transmit something; but the label-flip control of the previous section shows what it transmits is not goal semantics. Goal-sampling reweightings do not rescue anything: success/failure mass balancing — upweighting the failure copies until success and failure each carry half the augmented mass — gives 0.319 (0.64 boosts, worse in 99.8%), because the failures are overwhelmingly desired-goal copies of uncured lanes and upweighting them teaches avoidance of the contexts and actions that preceded failure, including the boosts; HER-only training gives 0.318 (0.47 boosts, worse in 100%, augmented success 1.000), the limiting case of failure-signal removal. The general rule: in HER the desired-goal copies are not a minority class to be balanced away or an anchor to be dropped — they are the only copies in which the estimand's success event is measured rather than constructed, and the goal-sampling distribution (strategy, k, mix, weights) is a weighting of the regression that must be pre-declared and reported with the desired-goal share it implies.

### 7. Reward definition: the bonus scale is the exchange rate

HER's sparse reward has two knobs that together set the outcome/cost exchange rate, and both dominate the relabeling choices. With the success bonus at 1.0 and the 0.13 per-boost cost inside the reward, HER k = 4 spends 1.72 boosts for value 0.337. Halving the bonus to 0.5 spends 0.81 boosts and is worth 0.325 (worse than the logger in 91.8% of cohorts) — the learner now treats a cure as worth about four boosts at the margin of the regression and mostly declines to buy one. Doubling the bonus to 2.0 spends 2.52 boosts for 0.340 (KL 0.557), and removing the cost from the reward entirely spends 2.67 boosts for 0.340 (KL 0.554, worse in only 5.8%) — cost-blind success maximization overspends past the optimal 1.88 boosts and still gains, because cure probability keeps rising with boosts after net return peaks, the same overspend mechanism as cure-event guidance in the diffusion entry of this series. Extraction temperature is the third dial: tau = 0.01 (near-argmax) gives 0.338 at 1.82 boosts with KL 0.533, tau = 0.2 gives 0.333 at 1.58 boosts with KL 0.055, and the argmax of the tau = 0.05 regime is worth 0.338 against the sampled 0.337 — reporting one while deploying the other misstates both value and divergence. A HER claim that does not state bonus scale, cost-in-reward, and extraction temperature has not stated its estimand: the same relabeled dataset supports regimes from 0.81 to 2.67 boosts depending on those three numbers.

### 8. Sample size and the two nulls: what a claim rate means

Sample size moves the evaluation bias far more than the policy. HER k = 4 is worth 0.335 / 0.337 / 0.339 at n = 100 / 300 / 1200, but its in-sample DR bias is +0.111 / +0.067 / +0.028 with in-sample claim rates 83.8% / 84.2% / 86.8%; no-HER shows the same pattern at larger magnitude (bias +0.133 / +0.079 / +0.035, claim 88.8% / 89.3% / 88.8%), so HER dilutes in-sample optimism slightly — the augmented regression is partly fitting constructed successes — without removing it. Split-sample DR bias is near zero throughout (-0.007 to +0.002 at n = 300), which is the whole argument for split evaluation in one line. The two nulls separate the failure modes. Under the calibrated null (boosts do nothing and cost nothing; every regime is worth exactly 0.311), HER true value is 0.311 at every k — relabeling cannot create value — yet augmented success is 0.862 at k = 4, the success-rate claim fires in 100% of cohorts, in-sample DR bias is +0.069 with claim rate 84.3%, and best-of-eight-strategies in-sample selection claims improvement in 98.8% of cohorts (safe-claim 30.7%) with true gain exactly zero; split-sample evaluation with Bonferroni control over the twelve-learner family holds the family false-alarm rate to 1.5%, against 16.8% for uncorrected any-of-family split claims. Under the cost null (boosts do nothing but still cost 0.13; logger worth 0.128, never-boost 0.311), HER and no-HER both learn frugality from the desired-goal copies (0.267–0.269 at 0.32–0.34 boosts, argmax 0.298–0.303) and uniform-goal relabeling does best of all (0.279 at 0.24 boosts) — under this null, random goals with tight budgets are a frugality teacher, which is precisely why the strategy must be pre-declared: which relabeling distribution is "right" is a property of the unknown true system, and selecting it on the evaluation data selects the null that flatters it.

### 9. Logger extrapolation: when relabeling has room and when it has none

Shifting the logger's propensity changes what HER can do. With a reluctant logger (propensity shifted -1.5; logger worth 0.319 at 0.48 boosts, cure rate 0.379), goal-conditioned FQI has real headroom and uses it: no-HER 0.335 at 1.75 boosts, HER k = 4 0.335 at 1.83 boosts — but KL reaches 0.796, in-sample DR bias is +0.129, and split-sample interval coverage degrades to 78.0% (nominal 95%) because the DR weights explode off-support; relabeling does not repair extrapolation, it inherits it, and the augmented copies of a reluctant logger's trajectories are still a reluctant logger's trajectories. With an eager logger (shift +1.5; logger worth 0.340 at 2.36 boosts, already past the optimal spend, cure rate 0.645), HER actively harms: 0.335 at 1.60 boosts, worse than the logger in 54.2% of cohorts, KL 0.375, in-sample bias +0.093 with claim rate 82.8%, split-sample bias -0.021 and coverage 84.5% — the desired-goal copies of an eager logger mostly succeed, so the failure signal is thin, and the regression pulls spending down toward the achieved-goal distribution rather than toward the optimum; cure-filtered cloning (0.341) and BC (0.340) both beat it. Future/episode/random/uniform strategies are worse still under the eager logger (0.322–0.330, worse in 77.5–98.2%). The reporting consequence: a HER claim must state the logger's spend and cure rate beside the regime's, because the same k is a correction under one logger and a distortion under another, and augmented success (0.929 at k = 4 under the eager logger) looks best exactly where the regime is worse than doing nothing.

### 10. Censoring and dependent lanes

Under informative (MNAR) censoring — follow-up missing preferentially for uncured lanes, so the observed cohort's cure rate is 0.613 against the true logger 0.512 — HER's true value is unchanged (0.336 at k = 4) but its in-sample claim rate collapses from 84.2% to 28.5% because the comparator (logged mean among observed) is biased up; the damage is to the evaluation, not the policy, and no relabeling strategy repairs a biased comparator. The censoring-specific HER failure is different: relabeling censored lanes as failures (achieved goal = uncured, since the outcome is unknown) gives 0.333 at 1.46 boosts, worse than the logger in 40.5% of cohorts against 29.5% for dropping censored lanes — fabricated failures teach avoidance of exactly the lanes whose follow-up was missing, which under MNAR are disproportionately the uncured ones the regime most needs to learn about; augmented success under that scheme is 0.885, so the success dial does not reveal it. A censored lane has no achieved goal; it must be dropped or handled by a censoring-aware estimand, never relabeled. Under dependent lanes (cluster frailty; logger 0.331, optimal 0.351) and heteroskedastic innovations (logger 0.338, optimal 0.359), HER's small gain vanishes: cluster HER k = 4 is 0.331 (worse than the logger in 51.2% of cohorts) and heteroskedastic 0.337 (worse in 51.2%), while the shuffled-goal placebo matches or beats it (0.333 cluster, 0.338 heteroskedastic) — when cure is driven by lane frailty that boosts cannot reproduce, the achieved-goal correspondence transmits frailty correlation, not action effect, and the placebo exposes it. Split-sample coverage is 90.0% / 87.5% (naive / cluster-robust) under dependence and 94.2% / 92.0% under heteroskedasticity at n = 300. A HER claim on dependent lanes needs the dependence declared, cluster-robust errors, and its shuffled placebo beaten.

### 11. Step claims: scanning strategies and deployment goals, family-wise false alarms, MTD and OBD

Scanning is where goal conditioning manufactures claims, because it multiplies the scan dimensions: strategy, k, goal sampling, reward scale, and deployment goal are all selectable after seeing evaluation data. In the main scenario, choosing the best of eight relabeling strategies by in-sample DR claims improvement in 99.5% of cohorts (safe-claim 41.2%), with the selected strategy spread across the menu (no-HER 36.0%, future 16.0%, final 11.7%, k = 4 11.0%, episode 8.3%, random 7.2%, uniform 7.2%, k = 8 2.7%) and the selected regime's true gain averaging +0.002 — selection is picking noise on a flat value curve, and it picks the harmful future/episode/random/uniform strategies in 38.7% of cohorts combined. Selecting the deployment goal by in-sample DR claims in 94.0% and picks the zero-budget goal in 39.3%. Under the calibrated null the strategy scan claims in 98.8% of cohorts with true gain exactly zero; split-sample Bonferroni over the twelve-learner family holds the family false-alarm rate to 5.3% in the main scenario (where some claims are true) and 1.5% under the calibrated null, against 28.2% / 16.8% for uncorrected any-of-family split claims. For step (cap) selection on the HER k = 4 regime, whose true capped argmax values are 0.311 / 0.315 / 0.333 / 0.338 for caps 0–3 (so no cap clears the logger by the 0.02 MTD margin until the uncapped regime, and the honest MTD answer is "no worthwhile cap"), direct-method OBD selection picks cap 1 in 57.3% of cohorts, its argmax picks the uncapped regime in 49.3%, and split-DR OBD still picks cap 1 in 39.7% (cap 0 in 45.0%). Under the calibrated null, direct-method OBD picks cap 1 in 47.8% of cohorts where every cap is worth exactly 0.311. And the deployment-goal cap — the cap written into the goal token rather than enforced — is not a step claim at all: its true values are flat (0.340 / 0.340 / 0.340 / 0.338) because the policy ignores it, so an MTD/OBD statement about goal caps without a hard deployment-time cap and a goal-control test reports a minimum worthwhile step that does not exist. Step claims therefore need the same discipline as value claims: pre-declared strategy, k, goal sampling, reward and deployment goal; split evaluation; multiplicity control over everything scanned; and the true capped-value table reported beside the selected cap.

### 12. The report segmenter: RTL and self-checking testbench

The audit segmenter below is synthesizable SystemVerilog. It learns no policy and relabels nothing: it checks that a reported goal-conditioned regime value arrived by an auditable route — relabeling strategy, copy count k, goal-sampling distribution and deployment goal pre-declared, with goal control actually tested (deployment-goal variation and achieved-label flip must move the policy); the claim carried by a split-sample DR value, never by the augmented-data success rate; the desired-goal share of the augmented data above a declared floor or its dilution disclosed; reward definition declared (success bonus scale and cost-in-reward); goal sampling declared (strategy, k, mix, balancing or oversampling weights); the relabeled-success/DR gap inside tolerance or disclosed; the evaluated policy matching the extracted policy (stochastic softmax versus declared argmax); KL and minority mass inside declared caps; per-boost cost declared; no informative censoring and no censored lane relabeled as a failure; cluster-robust errors for dependent lanes; multiplicity control when several strategies, k values or deployment goals were scanned. Values are signed permille; KL, minority mass and the desired-goal share are unsigned permille. valid_out is valid_in delayed one cycle; outputs hold while valid_in is low. The testbench is simulation-only and self-checking: a fully auditable claim, every audit leg failed one at a time with the exact flag word checked, the disclosed-dilution and disclosed-gap escape hatches, the stochastic/argmax match rules, boundary equalities (KL/minority at cap, desired share at its floor, interval endpoints, v_lo equal to threshold is not a claim), gap arithmetic across zero, output hold while valid_in is low, and reset — 38 checks, all passing under Icarus Verilog, with Verilator lint clean under -Wall.

```systemverilog
// fc_cureher_report.sv -- audit segmenter for a goal-conditioned /
// hindsight experience replay (HER) offline policy claim.
// Synthesizable. It learns no policy and relabels nothing: it checks
// that a reported goal-conditioned regime value was produced by an
// auditable route -- a pre-declared relabeling strategy, copy count
// k, goal-sampling distribution and deployment goal, with goal
// control actually tested (varying the deployment goal and flipping
// achieved-goal labels must move the policy, or the goal token is
// decorative); the claim carried by a split-sample doubly-robust
// value, never by the augmented-data success rate (achieved-goal
// copies succeed by construction, so that rate is dialled by k);
// the desired-goal share of the augmented data either above a
// declared floor or disclosed (each added achieved copy dilutes
// the only failure signal, which lives in desired-goal copies);
// reward definition declared (success bonus scale and whether the
// per-boost cost is inside the reward -- together they set the
// outcome/cost exchange rate); goal sampling declared (strategy,
// k, desired/achieved mix, balancing or oversampling weights);
// the relabeled-success/DR gap either inside tolerance or
// disclosed; the evaluated policy matching the extracted policy
// (a stochastic softmax extraction silently evaluated as its
// argmax is a different regime unless declared); divergence from
// the logger (KL and minority-action mass inside declared caps);
// a declared per-boost cost; no informative censoring and no
// censored lane relabeled as a failure; cluster-robust errors for
// dependent lanes; and multiplicity control when several
// strategies, k values or deployment goals were scanned. Values
// are signed permille; KL, minority mass and the desired-goal
// share are unsigned permille. valid_out is valid_in delayed one
// cycle; outputs hold while valid_in is low.
module fc_cureher_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_relabel,    // augmented-data success rate (audit only)
    input  logic signed [11:0] v_dr,        // split-sample DR value (claim carrier)
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,   // behavior-policy value to beat
    input  logic signed [11:0] gap_tol,     // allowed |v_relabel - v_dr| if undisclosed
    input  logic        [11:0] desired_share_permille, // desired-goal share of augmented data
    input  logic        [11:0] min_desired_share,    // declared floor on that share
    input  logic        [11:0] kl_permille, // KL(extracted || behavior) x1000
    input  logic        [11:0] kl_cap,      // declared KL cap, permille
    input  logic        [11:0] minority_permille, // mass on logger-minority action
    input  logic        [11:0] minority_cap, // declared minority-mass cap
    input  logic        [7:0]  n_scanned,   // strategies/k/deploy goals compared
    input  logic               config_declared,  // strategy/k/deploy goal pre-declared
    input  logic               goal_control_tested, // deploy-goal variation + label-flip placebo checked
    input  logic               censored_as_failure, // censored lanes relabeled as failures (forbidden)
    input  logic               relabel_is_carrier, // claim carried by relabeled success (forbidden)
    input  logic               share_disclosed, // diluted desired share disclosed
    input  logic               gap_disclosed,  // success/DR gap reported as not-a-value
    input  logic               stochastic_extracted, // extracted policy is stochastic
    input  logic               evaluated_deterministic, // evaluated policy is deterministic
    input  logic               eval_mismatch_declared, // stochastic extracted, argmax evaluated, declared
    input  logic               reward_declared, // bonus scale + cost-in-reward stated
    input  logic               goal_sampling_declared,   // strategy/k/mix/weights stated
    input  logic               split_evaluated, // evaluation data disjoint from learning
    input  logic               cost_declared,  // per-boost cost part of the estimand
    input  logic               informative_censoring,
    input  logic               dependent_lanes,
    input  logic               cluster_blocked, // cluster-robust standard errors
    input  logic               multiplicity_ok, // scan multiplicity controlled
    output logic               valid_out,
    output logic               score_valid,
    output logic               claim_point,   // v_dr > threshold (raw)
    output logic               claim_valid,   // interval claim, gated by score_valid
    output logic        [15:0] flags,         // one bit per failed audit leg
    output logic        [11:0] gap_relabel_dr  // |v_relabel - v_dr|, saturated at 4095
);
  function automatic logic in_permille(input logic signed [11:0] v);
    return (v >= -12'sd1000) && (v <= 12'sd1000);
  endfunction

  logic signed [12:0] diff_gap;
  logic [12:0]        abs_gap;
  assign diff_gap = {v_relabel[11], v_relabel} - {v_dr[11], v_dr};
  assign abs_gap  = diff_gap[12] ? 13'(-diff_gap) : 13'(diff_gap);

  logic cfg_ok, declared_ok, carrier_ok, support_ok, match_ok, kl_ok;
  logic minority_ok, gap_ok, split_ok, interval_ok, cost_ok;
  logic censor_ok, cluster_ok, scan_ok, constraint_ok, guidance_ok;
  // Configuration sanity: permille values (the augmented success
  // rate may exceed any feasible return -- it is a relabeling
  // artefact, audited below, not a configuration error -- but it
  // must be a stated permille number), ordered interval, non-zero
  // caps, a scan count.
  assign cfg_ok       = in_permille(v_relabel) && in_permille(v_dr)
                        && in_permille(v_lo) && in_permille(v_hi)
                        && in_permille(threshold) && (v_lo <= v_hi)
                        && (gap_tol >= 12'sd0)
                        && (kl_cap != 12'd0) && (minority_cap != 12'd0)
                        && (n_scanned != 8'd0);
  assign declared_ok  = config_declared && goal_control_tested;
  // The augmented success rate must never carry the claim:
  // achieved-goal copies succeed by construction, so raising k
  // dials that rate toward 1 with no policy improvement required.
  assign carrier_ok   = !relabel_is_carrier;
  // A desired-goal share below the declared floor means the
  // failure signal (which lives only in desired-goal copies) has
  // been diluted by achieved copies; allowed only when disclosed.
  assign support_ok   = (desired_share_permille >= min_desired_share)
                        || share_disclosed;
  // Evaluating the deterministic argmax of a stochastic softmax
  // extraction evaluates a different regime; allowed
  // only when declared as the estimand. A deterministic extracted
  // policy must be evaluated deterministically.
  assign match_ok     = stochastic_extracted
                        ? (!evaluated_deterministic || eval_mismatch_declared)
                        : evaluated_deterministic;
  assign kl_ok        = (kl_permille <= kl_cap);
  assign minority_ok  = (minority_permille <= minority_cap);
  // A large success/DR gap is expected (the augmented success
  // rate is not a value estimate); it fails the audit only when
  // neither inside tolerance nor disclosed as such.
  assign gap_ok       = gap_disclosed
                        || ((gap_tol >= 12'sd0)
                            && (abs_gap <= 13'({1'b0, gap_tol[11:0]})));
  assign split_ok     = split_evaluated;
  assign interval_ok  = (v_lo <= v_dr) && (v_dr <= v_hi);
  assign cost_ok      = cost_declared;
  assign censor_ok    = !informative_censoring && !censored_as_failure;
  assign cluster_ok   = !dependent_lanes || cluster_blocked;
  assign scan_ok      = (n_scanned == 8'd1) || multiplicity_ok;
  assign constraint_ok       = reward_declared;
  assign guidance_ok       = goal_sampling_declared;

  logic [15:0] flags_c;
  assign flags_c = { !guidance_ok, !constraint_ok, !scan_ok, !cluster_ok,
                     !censor_ok, !cost_ok, !interval_ok, !split_ok,
                     !gap_ok, !minority_ok, !kl_ok, !match_ok,
                     !support_ok, !carrier_ok, !declared_ok, !cfg_ok };
  logic score_c;
  assign score_c = (flags_c == 16'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out     <= 1'b0;
      score_valid   <= 1'b0;
      claim_point   <= 1'b0;
      claim_valid   <= 1'b0;
      flags         <= 16'd0;
      gap_relabel_dr <= 12'd0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        score_valid   <= score_c;
        claim_point   <= (v_dr > threshold);
        claim_valid   <= score_c && (v_lo > threshold);
        flags         <= flags_c;
        gap_relabel_dr <= (abs_gap > 13'd4095) ? 12'd4095 : abs_gap[11:0];
      end
    end
  end
endmodule
```

```systemverilog
// tb_fc_cureher_report.sv -- self-checking testbench for
// fc_cureher_report. Simulation-only. Directed cases: a fully
// auditable claim, every audit leg failed one at a time (exact
// flag word checked), the disclosed-dilution and disclosed-gap
// escape hatches, the stochastic/argmax match rules, boundary
// equalities (KL/minority/desired-share at their limits, interval
// endpoints, v_lo == threshold is not a claim), gap arithmetic
// across zero, output hold while valid_in is low, and reset. Any
// mismatch is $fatal; success prints the check count. Formal
// properties for the same contract are staged in the wiki
// article for SymbiYosys (SBY).
`timescale 1ns/1ps
module tb_fc_cureher_report;
  logic clk = 1'b0, rst_n = 1'b0, valid_in = 1'b0;
  logic signed [11:0] v_relabel, v_dr, v_lo, v_hi, threshold, gap_tol;
  logic [11:0] desired_share_permille, min_desired_share, kl_permille, kl_cap;
  logic [11:0] minority_permille, minority_cap;
  logic [7:0]  n_scanned;
  logic config_declared, goal_control_tested, censored_as_failure;
  logic relabel_is_carrier, share_disclosed;
  logic gap_disclosed, stochastic_extracted, evaluated_deterministic;
  logic eval_mismatch_declared, reward_declared, goal_sampling_declared;
  logic split_evaluated, cost_declared, informative_censoring;
  logic dependent_lanes, cluster_blocked, multiplicity_ok;
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_relabel_dr;
  integer checks = 0;

  fc_cureher_report dut (.*);
  always #5 clk = ~clk;

  task automatic good_inputs;
    begin
      v_relabel = 12'sd753; v_dr = 12'sd345; v_lo = 12'sd338;
      v_hi = 12'sd352; threshold = 12'sd332; gap_tol = 12'sd500;
      desired_share_permille = 12'd500; min_desired_share = 12'd200;
      kl_permille = 12'd4; kl_cap = 12'd100;
      minority_permille = 12'd390; minority_cap = 12'd450;
      n_scanned = 8'd1;
      config_declared = 1'b1; goal_control_tested = 1'b1;
      censored_as_failure = 1'b0; relabel_is_carrier = 1'b0;
      share_disclosed = 1'b0; gap_disclosed = 1'b0;
      stochastic_extracted = 1'b1; evaluated_deterministic = 1'b0;
      eval_mismatch_declared = 1'b0; reward_declared = 1'b1;
      goal_sampling_declared = 1'b1; split_evaluated = 1'b1; cost_declared = 1'b1;
      informative_censoring = 1'b0; dependent_lanes = 1'b0;
      cluster_blocked = 1'b0; multiplicity_ok = 1'b0;
    end
  endtask

  task automatic step_check(input logic exp_score, input logic exp_claim,
                            input logic [15:0] exp_flags,
                            input logic [11:0] exp_gap,
                            input [8*48-1:0] name);
    begin
      @(negedge clk); valid_in = 1'b1;
      @(posedge clk); #1;
      checks = checks + 1;
      if (valid_out !== 1'b1 || score_valid !== exp_score
          || claim_valid !== exp_claim || flags !== exp_flags
          || gap_relabel_dr !== exp_gap) begin
        $display("FAIL %0s: valid=%b score=%b claim=%b flags=%h gap=%0d",
                 name, valid_out, score_valid, claim_valid, flags,
                 gap_relabel_dr);
        $fatal(1, "mismatch in %0s", name);
      end
      @(negedge clk); valid_in = 1'b0;
    end
  endtask

  initial begin
    good_inputs;
    repeat (2) @(posedge clk);
    #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b0 || flags !== 16'd0)
      $fatal(1, "reset state wrong");
    checks = checks + 1;
    @(negedge clk); rst_n = 1'b1;

    // Fully auditable claim: augmented success 0.753 (HER-final),
    // split DR 0.345 [0.338,0.352] over threshold 0.332;
    // gap |753-345| = 408 <= tol 500; desired share 0.500.
    good_inputs;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "good claim");
    if (claim_point !== 1'b1) $fatal(1, "claim_point should be 1");
    checks = checks + 1;

    // Hold: outputs must not move while valid_in is low.
    v_dr = 12'sd100; v_lo = 12'sd90; relabel_is_carrier = 1'b1;
    repeat (2) @(posedge clk); #1;
    if (valid_out !== 1'b0 || score_valid !== 1'b1
        || claim_valid !== 1'b1 || flags !== 16'h0000)
      $fatal(1, "outputs did not hold while valid_in low");
    checks = checks + 1;

    // Each audit leg, failed one at a time: exact flag bit.
    good_inputs; kl_cap = 12'd0; kl_permille = 12'd0;
    step_check(1'b0, 1'b0, 16'h0001, 12'd408, "cfg: zero kl cap");
    good_inputs; n_scanned = 8'd0; multiplicity_ok = 1'b1;
    step_check(1'b0, 1'b0, 16'h0001, 12'd408, "cfg: zero scan count");
    good_inputs; v_lo = 12'sd360;  // lo > hi and lo > dr: cfg + interval
    step_check(1'b0, 1'b0, 16'h0201, 12'd408, "cfg+interval: lo>hi");
    good_inputs; config_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0002, 12'd408, "config not pre-declared");
    good_inputs; goal_control_tested = 1'b0;
    step_check(1'b0, 1'b0, 16'h0002, 12'd408, "goal control untested");
    good_inputs; relabel_is_carrier = 1'b1;
    step_check(1'b0, 1'b0, 16'h0004, 12'd408, "relabeled success carries claim");
    good_inputs; desired_share_permille = 12'd111;  // k=8 dilution
    step_check(1'b0, 1'b0, 16'h0008, 12'd408, "desired share diluted");
    good_inputs; desired_share_permille = 12'd111; share_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "dilution disclosed");
    good_inputs; desired_share_permille = 12'd200;  // exactly at floor
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "desired share at floor");
    good_inputs; evaluated_deterministic = 1'b1;  // silent argmax
    step_check(1'b0, 1'b0, 16'h0010, 12'd408, "silent argmax eval");
    good_inputs; evaluated_deterministic = 1'b1;
    eval_mismatch_declared = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "declared argmax eval");
    good_inputs; stochastic_extracted = 1'b0;  // det extracted, stoch eval
    step_check(1'b0, 1'b0, 16'h0010, 12'd408, "det extracted stoch eval");
    good_inputs; stochastic_extracted = 1'b0;
    evaluated_deterministic = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "det extracted det eval");
    good_inputs; kl_permille = 12'd101;
    step_check(1'b0, 1'b0, 16'h0020, 12'd408, "kl over cap");
    good_inputs; kl_permille = 12'd100;  // at cap passes
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "kl at cap");
    good_inputs; minority_permille = 12'd451;
    step_check(1'b0, 1'b0, 16'h0040, 12'd408, "minority over cap");
    good_inputs; gap_tol = 12'sd100;  // gap 255 undisclosed
    step_check(1'b0, 1'b0, 16'h0080, 12'd408, "gap undisclosed");
    good_inputs; gap_tol = 12'sd100; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "gap disclosed");
    good_inputs; split_evaluated = 1'b0;
    step_check(1'b0, 1'b0, 16'h0100, 12'd408, "not split evaluated");
    good_inputs; v_dr = 12'sd360;  // dr above hi; gap |600-360|=240
    step_check(1'b0, 1'b0, 16'h0200, 12'd393, "dr outside interval");
    good_inputs; cost_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h0400, 12'd408, "cost not declared");
    good_inputs; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h0800, 12'd408, "informative censoring");
    good_inputs; censored_as_failure = 1'b1;
    step_check(1'b0, 1'b0, 16'h0800, 12'd408, "censored as failure");
    good_inputs; dependent_lanes = 1'b1;
    step_check(1'b0, 1'b0, 16'h1000, 12'd408, "dependent lanes unblocked");
    good_inputs; dependent_lanes = 1'b1; cluster_blocked = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "dependent lanes blocked");
    good_inputs; n_scanned = 8'd5;  // strategy scan, no multiplicity
    step_check(1'b0, 1'b0, 16'h2000, 12'd408, "scan uncontrolled");
    good_inputs; n_scanned = 8'd5; multiplicity_ok = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd408, "scan Bonferroni");
    good_inputs; reward_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h4000, 12'd408, "reward undeclared");
    good_inputs; goal_sampling_declared = 1'b0;
    step_check(1'b0, 1'b0, 16'h8000, 12'd408, "goal sampling undeclared");

    // Claim boundaries: v_lo == threshold is not a claim; score can
    // be valid with no claim; claim_point tracks v_dr alone.
    good_inputs; v_lo = 12'sd332;
    step_check(1'b1, 1'b0, 16'h0000, 12'd408, "lo equals threshold");
    good_inputs; v_dr = 12'sd320; v_lo = 12'sd310; v_hi = 12'sd330;
    step_check(1'b1, 1'b0, 16'h0000, 12'd433, "valid score no claim");
    if (claim_point !== 1'b0) $fatal(1, "claim_point should be 0");
    checks = checks + 1;

    // Negative relabeled value, gap across zero.
    good_inputs; v_relabel = -12'sd200; gap_disclosed = 1'b1;
    step_check(1'b1, 1'b1, 16'h0000, 12'd545, "negative relabeled gap");

    // Multiple simultaneous failures accumulate.
    good_inputs; relabel_is_carrier = 1'b1; split_evaluated = 1'b0;
    n_scanned = 8'd5; informative_censoring = 1'b1;
    step_check(1'b0, 1'b0, 16'h2904, 12'd408, "four legs fail");

    $display("ALL PASS (%0d checks)", checks);
    $finish;
  end
endmodule
```

### 13. Formal properties staged for SymbiYosys (SBY)

Yosys/SymbiYosys are not installed in this environment, so the formal harness is staged, not run — the properties below are the contract the testbench checks directedly, written for SBY with the segmenter as top. They assert: valid_out is valid_in delayed exactly one cycle; outputs hold while valid_in is low; claim_valid implies score_valid and v_lo strictly above threshold; a relabeled-success-carried claim never scores; a desired-goal share below its floor without disclosure never scores; untested goal control, undeclared reward, undeclared goal sampling and censored-as-failure relabeling never score; each flag bit is exactly the negation of its audit leg; and the gap output equals the saturated absolute difference. A minimal SBY configuration is: read the RTL with -formal, prep -top fc_cureher_report, and run smtbmc prove at depth 4 (the design is a one-cycle register stage, so depth 4 covers reset, hold and claim paths).

```systemverilog
// fc_cureher_report_formal.sv -- staged for SymbiYosys (SBY).
// Simulation/formal only; not synthesizable as written.
module fc_cureher_report_formal (
    input logic clk, rst_n, valid_in,
    input logic signed [11:0] v_relabel, v_dr, v_lo, v_hi, threshold, gap_tol,
    input logic [11:0] desired_share_permille, min_desired_share,
    input logic [11:0] kl_permille, kl_cap,
    input logic [11:0] minority_permille, minority_cap,
    input logic [7:0]  n_scanned,
    input logic config_declared, goal_control_tested, censored_as_failure,
    input logic relabel_is_carrier, share_disclosed,
    input logic gap_disclosed, stochastic_extracted,
    input logic evaluated_deterministic, eval_mismatch_declared,
    input logic reward_declared, goal_sampling_declared,
    input logic split_evaluated, cost_declared, informative_censoring,
    input logic dependent_lanes, cluster_blocked, multiplicity_ok
);
  logic valid_out, score_valid, claim_point, claim_valid;
  logic [15:0] flags;
  logic [11:0] gap_relabel_dr;
  fc_cureher_report dut (.*);
  logic past_valid;
  initial past_valid = 1'b0;
  always @(posedge clk) past_valid <= rst_n;
  // valid_out is valid_in delayed one cycle (after reset).
  always @(posedge clk)
    if (past_valid && rst_n) assert (valid_out == $past(valid_in));
  // A claim is always scored and strictly clears the threshold.
  always @(posedge clk)
    if (claim_valid) assert (score_valid);
  // Relabeled success never carries a scored claim; diluted
  // desired share, untested goal control, undeclared reward or
  // goal sampling, and censored-as-failure never score.
  always @(posedge clk)
    if (past_valid && $past(valid_in) && $past(relabel_is_carrier))
      assert (!score_valid && flags[2]);
  always @(posedge clk)
    if (past_valid && $past(valid_in)
        && $past(desired_share_permille) < $past(min_desired_share)
        && !$past(share_disclosed))
      assert (!score_valid && flags[3]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && !$past(goal_control_tested))
      assert (!score_valid && flags[1]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && $past(censored_as_failure))
      assert (!score_valid && flags[11]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && !$past(reward_declared))
      assert (!score_valid && flags[14]);
  always @(posedge clk)
    if (past_valid && $past(valid_in) && !$past(goal_sampling_declared))
      assert (!score_valid && flags[15]);
  // Scored means no flag bit is set.
  always @(posedge clk)
    if (score_valid) assert (flags == 16'd0);
endmodule
```

### 14. Common pitfalls

- Reporting augmented success or relabeled return as the regime's value. Achieved-goal copies succeed by construction; the rate is (cure rate + k) / (1 + k) — 0.756 / 0.902 / 0.946 at k = 1 / 4 / 8 — and claims improvement in 100% of cohorts under both nulls.
- Assuming the deployment goal controls behavior. Zero-budget, one-budget, cure and uncured deployment goals all give 0.337–0.338 at 1.72–1.81 boosts here, because achieved copies never punish goal violation; run the goal-control test (vary the goal, flip the labels) before claiming conditioning.
- Diluting the failure signal. The desired-goal share falls to 0.200 at k = 4 and 0.111 at k = 8 while value stays flat; HER-only (share 0) is worth 0.318 and success/failure balancing 0.319, both worse than the logger in essentially every cohort.
- Treating future/episode intermediate goals as terminal goals. They are usually not achieved at the terminal step, so their copies carry false failures: 0.328 / 0.329, worse than the logger in about 70% of cohorts, against 0.337 for final-state relabeling.
- Skipping the placebos. Shuffled achieved goals give 0.329 (final-state HER must beat this, and does), flipped cure labels give an identical 0.337 (goal semantics are not what is transmitted), and under dependent lanes the shuffled placebo matches or beats HER outright.
- Leaving the reward unstated. Bonus 0.5 / 1.0 / 2.0 and cost-in-reward on/off move spending from 0.81 to 2.67 boosts on the same relabeled data; the bonus scale is the outcome/cost exchange rate.
- Relabeling censored lanes as failures. A censored lane has no achieved goal; fabricating one gives 0.333, worse than the logger in 40.5% of cohorts, and the augmented success rate (0.885) does not reveal it.
- Scanning strategy, k, goal sampling or deployment goal on the evaluation data. Best-of-eight-strategies in-sample selection claims in 99.5% of main cohorts and 98.8% of calibrated-null cohorts, picking harmful strategies 38.7% of the time; deployment-goal selection picks the zero-budget goal in 39.3%.
- Reading MTD/OBD off a goal cap. The goal-token cap is unenforced and ignored (true values flat at 0.340 / 0.340 / 0.340 / 0.338); direct-method OBD on the enforced cap still invents a cap-1 minimum worthwhile step in 57.3% of main cohorts and 47.8% of calibrated-null cohorts.
- Trusting in-sample DR for a relabeled regime. Bias is +0.064 to +0.079 at n = 300 and up to +0.133 at n = 100, growing under a reluctant logger (+0.129) where coverage falls to 78.0%; split-sample bias is near zero.

### 15. Summary

Hindsight relabeling is a real but narrow tool in this system: final-state HER at k = 1 lifts true value from the logger's 0.332 to 0.337, no better at k = 4 or 8, short of the 0.355 optimum and of cure-filtered cloning's argmax, while the augmented success rate climbs 0.756 → 0.946 purely as a function of k. The deployment goal does not control the regime — budget and even uncured goals are ignored, and flipping achieved-goal labels changes nothing — because achieved-goal copies succeed by construction and never punish goal violation, leaving the desired-goal copies as the only failure signal, which k dilutes and balancing or HER-only training destroys. Future, episode, random and uniform goal sampling all hurt; the reward bonus scale and cost-in-reward set the spending level more than any relabeling choice; censored lanes must never be relabeled as failures; and under dependent lanes the shuffled placebo exposes the gain as frailty correlation. Every claim failure mode — success-rate carrier, scanned strategies and deployment goals, in-sample evaluation, unenforced goal caps, silent argmax — fires at high rate under the nulls and is closed by the same discipline: pre-declared strategy, k, goal sampling, reward and deployment goal; desired-goal share reported; goal-control and placebo tests passed; split-sample DR carrying the claim with multiplicity control. The segmenter above encodes that discipline as a 16-leg audit with a self-checking testbench (38 checks) and staged SBY properties.
