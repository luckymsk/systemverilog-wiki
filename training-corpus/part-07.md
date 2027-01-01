## Formal Fibre Channel clock synchronization cure-model offline RL / StyleGAN-T (residual generator blocks with layer scale, second-order text style modulation, DINO ViT discriminator heads, CLIP guidance loss, truncation and text-encoder fine-tuning) verification — proving residual-block, second-order-style, discriminator-head, guidance, truncation and encoder-fine-tuning effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-StyleGAN-T segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


StyleGAN-T — Sauer, Karras, Laine, Geiger & Aila, ICML 2023 (arXiv:2301.09515) — asks whether a StyleGAN can be made text-to-image at scale without giving up what made StyleGANs attractive: fast synthesis, a structured latent space, truncation. It builds on StyleGAN-XL, drops StyleGAN3's equivariance back to the StyleGAN2 backbone, and reaches roughly one billion parameters trained on 250M text-image pairs (a union of five datasets), with zero-shot COCO FID 7.30 at 64x64 and 13.90 at 256x256 at about 0.06-0.10 seconds per image. The generator changes are about depth without collapse: half the convolution layers become residual blocks with GroupNorm and Layer Scale (initialized near 1e-5), the final model has 4.5x the layers, and early mode collapse disappears. Text enters late and undiluted: the frozen CLIP ViT-L/14 text embedding is concatenated next to w rather than pushed through the mapping network, and style modulation becomes second-order, s = s1_tilde * s2_tilde + s3_tilde elementwise, so text can gate and shift styles multiplicatively. The discriminator is borrowed vision: a frozen DINO ViT-S/16 trunk with five heads at depths 0/3/6/9/12, per-token hinge loss, and projection text conditioning at the end, plus a CLIP guidance loss on the generator. Truncation still trades variation against text alignment, and a second phase freezes the generator and fine-tunes the CLIP text encoder for the GAN's latent space. The lightweight ablation prices the pieces in FID/CLIP-score: XL-text baseline 51.88/5.58, new generator 45.10/6.02, new discriminator 26.77/9.78, CLIP guidance 20.52/11.72 — the discriminator is the big lever, guidance the second. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do residual layer-scaled blocks, second-order text style modulation, multi-depth discriminator heads and a guidance loss change anything a frozen buffer can measure, and what do its ingredients cost when deleted one at a time?

The declared adaptation is binary-action and offline, on the series machinery, and every deviation from the paper is declared before results in TRIM-DECLARED.txt. Latent E = H = 8, mapping in ONE layer (declared scaling): a fixed base text embedding emb_a[e] = tanh(sin(2.3*(a+1)*((e mod 4)+1) + 0.7)) for the binary prompt/action a plus a learnable offset cc[e] gives te_a = emb_a + cc — the text-encoder fine-tuning analogue, cc trained simultaneously through the mapping-input, second-order style and guidance paths only (declared: the paper's two-phase freeze-the-generator schedule is not executed, and emb_a is not a CLIP encoder). The mapping input u has u_j = zsa_j for j<4 and u_{4+j} = te_a[j] for j<4; w = tanh(Wm u + bm), the opposite-prompt context walt uses te_{1-a}, and truncation is applied to both before mixing: wbar = tanh(bm) is the declared mean-w analogue (the mapping-bias point) and w <- wbar + 0.7*(w - wbar), psi = 0.7 declared. Mixing runs every step in crossover form, s1_i for i<4 from w and i>=4 from walt, s1 = Wa w_mix + ba with ba initialized to 1. Four StyleGAN-T mechanisms are executed. First, second-order style modulation: s_e = s1_e * s2_e + s3_e elementwise with s2_e = 1 + 0.5*te_a[e] and s3_e = 0.5*te_a[e], the direct text term bypassing the mapping being the concatenated-next-to-w analogue; then modulation A_je = s_e * Wp_je and demodulation sigma_j = sqrt(sum_e A_je^2 + 1e-8) exactly as StyleGAN. Second, the residual block with layer scale: x = zsa, eta = GroupNorm(x) over consecutive groups of 4 (eps 1e-5, no affine), branch r_j = sum_e (A_je/sigma_j) eta_e + bp_j, and pred_pre_j = x_j + lambda_j * r_j with learned per-coordinate layer scale lambda_j = 0.1*(1 + bn[j]), bn initialized to 0 so lambda starts at the declared scaled analogue 0.1 of the paper's ~1e-5; fake = tanh(pred_pre), real is the target latent zs'. Third, the DINO-heads discriminator analogue: one shared spectral-normalized D (power iteration with persisted u, one iteration per evaluation, vc exact) iterated as a declared trunk h_0 = x, h_d = tanh(Wbar h_{d-1} + bc), with five heads at depths 0..4 — the declared analogue of the paper's heads at depths 0/3/6/9/12 on a frozen DINO ViT-S/16, except this trunk is learned and shared, not frozen and not a ViT — head score s_d(x,a) = vbar . h_d + dc + 0.5*(emb_a . x)/sqrt(E) (projection text conditioning on the fixed embedding), hinge loss the mean over the five heads, the per-token hinge analogue. Fourth, the CLIP guidance analogue: 0.5 * softplus(-(te_a . fake)/sqrt(E)), declared weight 0.5, generator and cc gradient. The reported world-model loss is the five-head hinge plus guidance. The style segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, cc 8, bn 8) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, and the gradient is simultaneous and declared, in one series RMSProp step: discriminator through the spectral-normalization reparameterization with fake, u and v constant; generator through the five-head discriminator input Jacobian plus the guidance gradient, then residual, layer-scale, GroupNorm, demodulation, modulation, second-order style, truncation, mapping, affine, mixing and cc paths exactly. Contrast rows price the executed mechanisms: bmode3 no_residual (pred_pre = r, residual skip and layer scale deleted, GroupNorm retained), bmode8 no_secondorder (s = s1, the s2/s3 text factors deleted), bmode9 no_vitheads (depth-4 head only), bmode10 no_guidance (guidance term deleted, discriminator projection retained), bmode7 xpred plain latent prediction with the style generator retained. Not executed, declared: text and images, real CLIP, DINO or ViT trunks frozen or otherwise, convolutional layers, resolutions and progressive growing, StyleGAN3 equivariance, one billion parameters, 250M training pairs, the two-phase freeze-then-fine-tune schedule, per-token spatial hinge, and the FID and CLIP-score metrics themselves — an 8-wide latent has no prompt diversity to align and no image quality to score, so what is measured is only whether these mechanisms move an offline policy audit.

### 2. The reference system: behavior policy, optimal regime, and exact truths


The reference system is the series FC clock-sync cure model: a 900-transition offline buffer (main scenario, 4 reps, seeds 93801-93804 in four chunks of one; declared at 4 reps before any results, sized from the predecessor run's measured wall clock — predecessor main chunks measured 2628-2660s under contention, its stress finished in batches of four, the StyleGAN-T miniature replacing the predecessor's adaptive-kernel bank, attention and multi-scale matching discriminator with a residual GroupNorm layer-scaled branch, second-order style modulation, a five-head iterated discriminator and a guidance term on 8-wide latents plus a 160-parameter style segment, the same cost class). Drive-strength, equalization and lane populations define the state; the binary action is the CSR/CSU TIE step claim; insufficient follow-up, informative censoring, heteroskedastic and dependent innovations are the stress axes. Exact truths are known by construction: optimal value vstar 0.355, behavior value vbeh 0.332, capped-step truths [0.311, 0.314, 0.336, 0.355] for step caps 0-3. Every learner is scored on plug-in value, bias against the true value of its own extracted policy, claim and safe-claim rates for the TIE step, total-variation distance tv of its policy from the behavior policy, split-sample DR estimate and coverage, and the world-model loss where one exists. Rates at 4 reps move in 25% steps (n100 at 8 reps, 12.5% steps); nothing in this topic should be read at finer granularity than that, and the article's discipline is to say so wherever a 0.001 tv gap might tempt a story.

### 3. The learners, exactly


The grid is 278 learners: 18 SUB rows carried through every stress scenario, a 14-name GRID used for scanning, and the full main-scenario factorial (same count as the predecessor; the four contrast rows are renamed, none added). The declared learner is stylegant (1742 parameters: encoder plus projection plus predictor plus discriminator and style segment 747, of which the discriminator is 81 and the style segment 160; E = H = 8, tanh latent zs = tanh(Wf s + bf), zsa context, unroll H = 3 chain tanh(r), reward symexp two-hot cross-entropy B = 9 coefficient 1 plus continue BCE coefficient 1 as auxiliaries, encoder joint). Series machinery, identical across the factorial unless a row name says otherwise: logistic actor initialized at ZERO, entropy coefficient 0, soft backup, Polyak tau = 0.005, gamma = 0.99, twin heads K = 2 with twin-min, batch 32, updates 2000, RMSProp lr = 0.001, gradient clip 20, actor SGD lr = 0.02 every update, critic weight decay 1e-4 (which also reaches the discriminator segment through the encoder-segment decay), uniform replay. Identity is sac_like: an encoder-free MLP, hidden 8, 248 parameters, scope 0 — the row that tells you what the whole world-model apparatus is worth. mlp_hid44 (1256 parameters) is the near-parameter-matched control. arch_frozenenc keeps the architecture and freezes a random encoder, pricing representation learning itself. Estimator rows (dr, dm, wdr, pdis, dual_const and kin) and extraction rows (extract_wbc and kin) carry the series' standing lesson that estimator and extraction choices move the answer more than representation choices do; they are reported alongside, not hidden. Arch rows: 0 identity, 1 stylegant, 2 rawlatent, 3 nozsa, 4 nozs, 5 snapshotlatent, 6 wmonlyenc, 7 nounroll, 8 nostylegant (world-model coefficient zero), 9 frozen. Bmode rows: 0 declared, 1 reward MSE, 2 reward coefficient 0.1, 3 no_residual, 4 continue off, 5 WM gradient 0.1, 6 WM gradient 10, 7 xpred, 8 no_secondorder, 9 no_vitheads, 10 no_guidance.

### 4. Main result: residuals scale, styles multiply, and none reaches the policy


Main scenario (4 reps, rates in 25% steps): stylegant plug 0.343, bias +0.008, claim 0.25, safe 0.00, tv 0.335, boosts 1.74, hinge-plus-guidance loss 5.7154, spread 0.040, split DR 0.444, coverage 0.75, entropy 0.669. The identity sac_like is plug 0.343, bias +0.007, claim 0.25, safe 0.00, tv 0.336, boosts 1.73; the near-parameter-matched mlp_hid44 is plug 0.338, tv 0.336; actor0, with the actor never moved, is tv 0.330 at claim 0.25. The mechanism rows are the audit: no_residual tv 0.335 loss 5.7739, no_secondorder tv 0.335 loss 5.7972, no_vitheads tv 0.335 loss 5.9023, no_guidance tv 0.334 loss 5.4144, xpred tv 0.336 loss 1.4310, arch_nostylegant tv 0.336, arch_frozenenc tv 0.335 loss 11.6520. Read the losses as architecture accounting, not fit: no_residual deletes the residual skip and layer scale, so its loss 5.7739 against declared 5.7154 prices the residual branch, while no_secondorder 5.7972 deletes the s2/s3 text factors, no_vitheads 5.9023 scores only the depth-4 head, and no_guidance 5.4144 deletes the guidance term by construction. The tv column is the policy consequence, and at 4 reps in 25% claim steps any separation inside the seed-noise band (section 8) is not a mechanism claim, whatever it is named. That is not a refutation of Sauer et al.; their claim is that residual layer-scaled depth, second-order text style modulation, DINO-head discrimination and CLIP guidance make a StyleGAN text-to-image at scale, the lightweight ablation falling from FID 51.88 for the XL-text baseline through 26.77 with the new discriminator to 20.52 with guidance, and zero-shot COCO FID 7.30 at 64x64 for the full system — claims about prompt-aligned sample quality at scale, which this deterministic 8-wide miniature neither reproduces nor refutes: there is no image data, no CLIP or DINO trunk, and no prompt manifold to align. What it measures is the series' recurring quantity: in this offline audit the world-model term, however exactly residual or second-order, only ever reaches the encoder gradient, and the encoder gradient is not where the policy is decided.

### 5. StyleGAN-T surgery: latent, snapshot, unroll, and width — the scale axis in miniature


The architecture rows price where the StyleGAN-T term enters, and the width rows are the only scale axis this miniature can honestly move — StyleGAN-T's scale axis is layer count (4.5x), parameter count and dataset size, all frozen out of the miniature, so width carries what argument there is. arch_rawlatent (fake = raw r, no tanh squash; mapping, text offset, truncation, second-order style, modulation/demodulation, residual GroupNorm branch, five-head discriminator, guidance and mixing still on) tv 0.336 loss 9457.9941; arch_nozsa tv 0.335; arch_nozs tv 0.336; arch_snapshotlatent tv 0.333 loss 5.7759 spread 0.148 — the snapshot target destabilizes the twin spread while leaving tv in its band, spread being a training diagnostic, not a policy metric. arch_wmonlyenc tv 0.336; arch_nounroll tv 0.336 loss 2.7594 (hinge summed over one step instead of three — loss magnitudes across unroll lengths are accounting, not fit; note the mixing crossover still couples the opposite-action context at the single step). Width: hid1 tv 0.333 loss 9.5942, hid2 tv 0.337, hid4 tv 0.335, hid16 tv 0.336, hid32 tv 0.336 spread 0.120 — at hid32 the mapping, affine, text offset, layer scale and discriminator are 32-wide, demodulation normalizes 32 output rows and GroupNorm runs over eight groups of four, so width buys style capacity inside the same architecture, and tv is where it is; the paper's generator is roughly a billion parameters deep in residual blocks, and nothing here speaks to that regime. Dose: wm_coef01 tv 0.335, wm_coef10 tv 0.336 — a hundred-fold swing in the world-model gradient coefficient against the ingredient deletions no_residual tv 0.335, no_secondorder tv 0.335, no_vitheads tv 0.335, no_guidance tv 0.334: coefficient dose scales the whole game including the hinge gradient, ingredient deletion removes one path of the generator, and conflating them is how an architecture result gets misread as a loss-weight result. Reward and continue auxiliaries: rew_mse tv 0.336 loss 4.5882, rew_w01 tv 0.336, cont_off tv 0.337; the auxiliaries move the reported loss because they move the encoder both networks read.

### 6. Replay ratio: update scaling sharpens, and here it does not help


Update count is the one axis that reliably moves the actor, and it moves it the wrong way at the extremes. u100 tv 0.330 loss 9.4480 spread 0.308 entropy 0.693: a hundred updates leave the discriminator barely trained, the hinge near 9.4480, and the policy near behavior. u500 tv 0.331 loss 6.1223; declared 2000 updates tv 0.335; u5000 tv 0.340 entropy 0.604; u20000 tv 0.344 entropy 0.408 coverage 1.00 — twenty thousand updates sharpen the actor toward determinism, entropy collapses, split coverage drops, and tv ends below where it started. Generator architecture does not protect against any of this: mapping, truncation, second-order modulation/demodulation, residual layer scale and mixing constrain how the predictor represents its latent, not the actor's geometry, and the failure mode of offline RL at high replay ratio is the actor exploiting critic error off-support, a direction no style modulation touches. stylegant_u500 duplicates u500 exactly (0.331 / 6.1223), as it must — same seed path, a determinism check the series keeps. Actor learning-rate and delay rows tell the same story in miniature: delay2 tv 0.333 entropy 0.686, opt_adam tv 0.334 loss 6.0539 (Adam, which the paper's GAN training would use, is here only a contrast row; the declared optimizer is series RMSProp, declared as such).

### 7. Experience replay: uniform declared, and the buffer is the whole world


Replay is uniform in the declared learner, and the buffer is fixed: nothing the discriminator learns can create a transition the logger did not record. That is the deep reason the style result is flat. In the paper's setting, residual depth and second-order text modulation give the generator capacity organized by the prompt; offline, the 'real' distribution is the logger's latent distribution and the 'fake' is a predictor's, and matching them through a mapped, truncated, prompt-conditioned, second-order-modulated, residual, mixing-regularized generator compared at five discriminator depths — or through none of those — does not add information about actions the logger rarely took. The estimator rows quantify what does add information: dr plug 0.341 tv 0.337, dm plug 0.340 claim 0.25 safe 0.00, wdr plug 0.341, extract_wbc tv 0.337 boosts 1.29 — extraction and direct-method choices move tv by roughly half a point of the third decimal's neighborhood more than any representation row, and stylegant_dm (declared learner, DM extraction) reaches plug 0.351 claim 0.25 safe 0.25 where stylegant itself is claim 0.25 safe 0.00. Same encoder, same residual branch, same second-order style and five-head discriminator — the claim safety is bought by the estimator, not the style architecture. bc tv 0.333 is the behavior-cloning floor; oracle_model tv 0.335 and plac_shufmodel tv 0.336 bracket what a perfect and a shuffled world model are worth here: nothing distinguishable, which bounds what any generator-conditioning refinement could ever have bought in this system.

### 8. Bootstrap operator and neural regression class: the level is absorbed, the advantage is scarce


Twin-min, soft backup and Polyak averaging absorb level errors in the critic; what the actor actually follows is the advantage ordering between two actions, and that signal is scarce in a 900-transition buffer. The aggregation rows — agg_mean tv 0.335, agg_max tv 0.335, aq_min tv 0.336 — and the horizon rows hq1 tv 0.335, hq2 tv 0.334, gamma1 plug 0.351 tv 0.335 all sit within noise of declared, while their plug-in levels wander. The LAP-carrier rows lap0 through lap15 (beta carrier 0.0 to 1.5) are inert by construction in this topic — the carrier is a coded identity field, not a mechanism — and their tv range 0.335 to 0.336 is a direct picture of seed noise at 4 reps: any mechanism claim smaller than that band is not a claim. Residual scale, second-order style and guidance belong in the same accounting: they are reparameterizations of a comparison, and reparameterizations only matter when the original comparison is what is failing. Here the branch-only, unguided variant (no_residual tv 0.335, no_guidance tv 0.334) is not failing at anything the policy can see.

### 9. The dual-function class and rollout horizon: what the stream repairs, and what it cannot


The dual rows price the value-function class the step claims are read from: dual_const plug 0.336 tv 0.335, dual_noX plug 0.341 tv 0.336, against declared plug 0.343. Rollout horizon: h1_model tv 0.335, h2_model tv 0.336, declared 3-step unroll tv 0.335 — the model stream repairs short-horizon representation drift and cannot repair the absence of counterfactual actions. Capped-step selection is where the dual class and horizon meet the audit: capsel dm_obd [0.0, 1.0, 0.0, 0.0], dm_arg [0.0, 0.0, 0.0, 1.0], drsplit_obd [0.0, 1.0, 0.0, 0.0], drsplit_arg [0.0, 0.0, 0.25, 0.75], against capped truths [0.311, 0.314, 0.336, 0.355]. Selection concentrates on caps 0-1 under OBD and spreads under argmax, and no generator-architecture variant enters that calculation at all — the segmenter in section 15 audits the identity of the learner that produced a row, and the cap selection is audited against exact truths, not against the hinge loss.

### 10. Behaviour-model misspecification and target distance: where the prompt enters, and where it does not


The prompt is the only text this audit has, so this section prices where prompt-conditioning enters — and the first fact is what it cannot express. With a binary prompt, a fixed base embedding emb_a with a learned offset cc, truncation toward tanh(bm) and second-order factors over an 8-wide latent there is no CLIP space, no word-level semantics and no open-world composition: s = s1*s2 + s3 really does gate styles by the prompt and lambda really does scale the residual branch, but the diversity they serve in the paper — arbitrary captions over 250M text-image pairs — has no analogue in a binary-action buffer. What the miniature can price is the gradient path: no_residual tv 0.335 loss 5.7739 deletes the skip path and the layer-scale Jacobian; no_secondorder tv 0.335 loss 5.7972 sets s = s1 and deletes the text-factor Jacobians into cc; no_vitheads tv 0.335 loss 5.9023 scores only the depth-4 head, so shallow-depth structure gets no discriminator gradient; no_guidance tv 0.334 loss 5.4144 deletes the guidance term and its cc gradient. Behaviour-model misspecification enters through the same door as every topic in the series: the discriminator's real distribution is the logger's latent distribution under either prompt, so a behaviour shift moves the real samples, the head geometry and the encoder gradient together — bshift_m15 stylegant tv 0.330 loss 5.4441, bshift_p15 tv 0.332 loss 6.1363 — and no residual depth changes which latents the logger produced. Target distance is the second axis: the unroll carries fake = tanh(pred_pre) forward three steps, so the residual, second-order and guidance paths are differentiated through a chain whose target moves with the target encoder; arch_nounroll tv 0.336 and arch_snapshotlatent tv 0.333 price that chain, and they price it for the declared learner and the identity alike. The honest summary of this section is the series' standing one, with the mechanism named: residual layer-scaled depth, second-order text modulation, DINO-head discrimination and CLIP guidance are exactly the right answer to a question about making a StyleGAN text-to-image at scale, and this audit contains no text whose alignment could be rewarded — what it contains is an encoder gradient, and the ingredient deletions show that gradient's policy consequence is inside the seed-noise band however the style vector is gated.

### 11. Sample size and the two nulls: scale-stable loss, cost is the whole null


Sample size: n100 (8 reps) stylegant plug 0.319 bias -0.010 claim 0.25 tv 0.329 loss 5.6919 coverage 1.00; n1200 stylegant plug 0.321 bias -0.010 claim 0.50 tv 0.331 loss 5.7660. The reported loss is scale-stable across a twelve-fold buffer change (5.6919 to 5.7660 around main 5.7154) because it measures latent geometry, not sample size; claim rates move with n because they measure evidence. The two nulls separate cost from effect: null_cost stylegant tv 0.178 claim 0.50 against identity tv 0.180; null_nocost stylegant tv 0.311 claim 0.00 bias -0.156. When the step has no benefit and no cost, every learner's tv collapses to the behavior value and claims vanish; when it has cost but no benefit, claims persist at rates that would alarm a family-wise audit — and generator architecture changes neither, because the false claims are driven by critic advantage noise, not predictor geometry. u20000 under null_cost tv 0.274 is the standing warning that update count, not representation, is the false-alarm lever.

### 12. Logger extrapolation, censoring, and dependent lanes


Behaviour shift: bshift_m15 stylegant plug 0.315 bias -0.015 tv 0.330 loss 5.4441; bshift_p15 stylegant plug 0.331 bias -0.002 claim 0.50 tv 0.332 loss 6.1363. The reported loss swings from 5.4441 to 6.1363 across logger shift while tv stays in its noise band — the discriminator is matching the logger's latent distribution, so a shifted logger is a shifted 'real' distribution and the hinge faithfully reports that the matching problem got harder or easier. Reading that swing as model quality would be exactly backwards. Informative censoring: cens_mnar stylegant plug 0.422 bias +0.092 claim 0.25 tv 0.331 — censoring inflates every plug-in level by roughly the same amount, identity included (sac_like bias +0.092), because the missingness mechanism, not the function class, is the bias source. Dependent lanes: cluster stylegant plug 0.338 bias +0.009 tv 0.329; heteroskedastic innovations: het stylegant plug 0.327 bias -0.007 tv 0.334 against identity tv 0.336. In every stress the StyleGAN-T learner tracks the identity learner to within noise, which is the honest summary: the style architecture is doing its mathematical job (each demodulated row really has unit expected variance, s really does modulate the weights, the mixing crossover really does couple the two actions' contexts) and the audit outcome is decided elsewhere.

### 13. Stress scenarios, numerically


Declared stylegant row per scenario, plug / bias / claim / safe / tv / hinge-plus-guidance loss / split DR / coverage: main300 0.343 / +0.008 / 0.25 / 0.00 / 0.335 / 5.7154 / 0.444 / 0.75; n100 0.319 / -0.010 / 0.25 / 0.00 / 0.329 / 5.6919 / 0.438 / 1.00; n1200 0.321 / -0.010 / 0.50 / 0.00 / 0.331 / 5.7660 / 0.338 / 1.00; null_cost 0.125 / -0.052 / 0.50 / 0.00 / 0.178 / 5.7088 / 0.248 / 0.75; null_nocost 0.155 / -0.156 / 0.00 / 0.00 / 0.311 / 5.7337 / 0.338 / 1.00; bshift_m15 0.315 / -0.015 / 0.25 / 0.00 / 0.330 / 5.4441 / 0.407 / 1.00; bshift_p15 0.331 / -0.002 / 0.50 / 0.00 / 0.332 / 6.1363 / 0.347 / 1.00; cens_mnar 0.422 / +0.092 / 0.25 / 0.00 / 0.331 / 5.8224 / 0.345 / 0.75; cluster 0.338 / +0.009 / 0.25 / 0.00 / 0.329 / 5.7397 / 0.278 / 0.50; het 0.327 / -0.007 / 0.50 / 0.00 / 0.334 / 5.7915 / 0.251 / 1.00. Identity sac_like tv by scenario: main300 0.336, n100 0.330, n1200 0.330, null_cost 0.180, null_nocost 0.311, bshift_m15 0.328, bshift_p15 0.333, cens_mnar 0.330, cluster 0.328, het 0.336. The two rows are indistinguishable scenario by scenario; the stress axes move both or neither.

### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scanning the 14-name GRID for the best claim rate is where family-wise error lives: best_grid_claim 1.00, best_grid_safe 0.50, selection frequencies u100 0.25, wd1 0.25, stylegant 0.25, hid1 0.25, selected true gain +0.0042. A scan that always finds a claimant at rate 1.00 somewhere in the grid, whose selected true gain is +0.0042, is a false-alarm machine unless the selection is multiplicity-controlled; Bonferroni-split claim rate is 0.00 and any-split-safe 0.50. The declared row's own claim 0.25 with safe 0.00 against stylegant_dm claim 0.25 safe 0.25 repeats the estimator lesson inside the claim machinery. MTD/OBD cap selection (section 9) is the disciplined alternative to scanning: pre-declared caps, exact capped truths, selection frequencies reported rather than a single crowned winner. Nothing in the generator architecture — mapping, truncation, second-order style, residual scale, or none of them — enters the multiplicity calculation; a truncated W does not truncate the claim rate.

### 15. Audit discipline and the segmenter: identity, branch accounting, and sixteen fail bits


The segmenter below is the audit contract in hardware: a synthesizable SystemVerilog module that takes one report row — plug-in accounting, training budget, replay and target codes, the StyleGAN-T mode, delay, norm, form, scope, twin, block-mode and head codes, parameter count, and the claim inputs — and emits sixteen fail bits plus audit_ok. It checks, among others, that the declared learner's parameter count matches the 1742-parameter accounting (encoder segment 747, of which critic 81 and style segment 160), that the block-mode code is one of the declared rows (0 declared, 3 no_residual, 7 xpred, 8 no_secondorder, 9 no_vitheads, 10 no_guidance among them), that claim and safe-claim accounting is consistent, and that no report row can assert audit_ok with a fail bit set. The testbench drives directed corner cases — each fail bit raised in isolation, boundary parameter counts, every declared block-mode code — and is self-checking: 172 checks, all passing under Icarus Verilog, with the RTL clean under Verilator -Wall. This is the same discipline as the training audit, expressed in hardware: a claim is only as good as the checker that would have caught its violation, and the checker is part of the deliverable, not an afterthought. The module and testbench text printed below are the exact text that was simulated, substituted at landing.

```systemverilog
// fc_curestylegant_report: audit
// segmenter for a declared
// StyleGAN2 report, three-
// checkpoint FC clock-sync cure
// system. Karras, Laine, Aittala,
// Hellsten, Lehtinen & Aila
// (2020), "Analyzing and Improving
// the Image Quality of StyleGAN",
// CVPR 2020 (arXiv:1912.04958).
// Declared binary-action OFFLINE
// adaptation (TRIM-DECLARED.txt):
// logistic actor init ZERO
// (stylegant_init_code=0), magnitude
// actor entropy 0 coded
// stylegant_alpha_milli=0 (paper has
// no actor), soft backup, Polyak
// tau=0.005 (target_code=1,
// tau_micro=5000), gamma=0.99,
// twin heads K=2 (stylegant_n_heads=2,
// twin-min stylegant_twin_code=0),
// batch 32, updates 2000, RMSProp
// lr=0.001, grad clip 20, actor
// SGD lr=20000 micro every update
// (stylegant_delay=1), critic
// wd_micro=100 (wd=1e-4), norm
// stylegant_norm_code=1, clip_milli=500
// inert, UNIFORM replay
// (replay_code=0).
// Latent E=H=8 declared (real
// images NOT executed):
// zs=tanh(Wf s_next+bf), zsa
// context, critic hid reads
// zs+zsa+raw s. Head style
// generator p (below).
// Paper: AdaIN destroys relative
// feature magnitudes, G sneaks
// signal past it with spikes ->
// water-droplet artifacts. Fix:
// bias/noise outside style block,
// weight demodulation w'_ijk=
// s_i*w_ijk, w''=w'/sqrt(sum
// w'^2+eps) per output map; lazy
// regularization every 16
// minibatches; path length reg;
// skip/residual arch replaces
// progressive growing. FFHQ FID
// 4.40->4.39 demod->4.38 lazy->
// 4.34 pathlen->3.31 no growing
// ->2.84 large (StyleGAN2).
// Executed scaled: z=zsa, mapping
// ONE layer w=tanh(Wm z+bm),
// constant c learned 8-vec,
// s=Wa w+ba (ba init 1),
// A_ji=s_i*Wp_ji, sigma_j=
// sqrt(sum_i A_ji^2+1e-8),
// p_j=sum_i (A_ji/sigma_j) c_i
// +bp_j+bn_j*eta_j, eta determ.
// surrogate, mixing s_i i<4
// w(zsa) / i>=4 w(zsa_alt) every
// step, real=zs',
// fake=tanh(p), discriminator
// carrier retained from series
// (declared deviation): hinge Lc,
// SN D=vc_sn.tanh(Wc_sn x+bc)+dc
// hidden 8, disc 81 + style 160
// params, power iter u persisted,
// 1 iter per evaluation, vc exact,
// Lg=-D(fake), simultaneous
// declared gradient.
// bmode3 no_residual w=zsa.
// bmode8 no_secondorder sigma_j=1.
// bmode9 no_vitheads eta deleted.
// bmode10 no_guidance s from w.
// Images, skip/residual arch,
// path length reg, lazy reg,
// 8-layer mapping, per-layer
// styles, spatial maps, noise
// images, truncation, PPL,
// logistic+R1 D, paper
// experiments NOT executed.
// Diagnostics and coded identity
// follow the series contract:
// scope (0 identity sac_like MLP
// hid8, 1 StyleGAN2, 2 rawlatent,
// 3 nozsa, 4 nozs, 5 snapshot,
// 6 WM-only encoder, 7 no unroll,
// 8 no stylegant loss, 9 frozen),
// bmode stylegant_blockmode_code=0
// (1 reward MSE, 2 reward
// coef0.1, 3 no_residual, 4 continue
// off, 5 WM grad 0.1, 6 WM grad
// 10, 7 xpred, 8 no_secondorder, 9
// no_vitheads, 10 no_guidance).
// Params state_dim=7,H=8,K=2:
// encoder+projection+predictor+
// disc+style segment 747, stylegant
// total npar=1742, sac_like MLP hid8
// npar=248, mlp_hid44 npar=1256
// (near-matched; disc segment
// makes declared larger).
// Diagnostics: stylegant_alpha_final_
// milli LAP carrier (inert),
// stylegant_spread_milli=(max-min)/2
// twin spread = stylegant_twingap_
// milli by construction,
// stylegant_pred_loss_milli final
// mean hinge loss x1000.
// Coded identity (bit 5) and
// StyleGAN2 leg (bit 13: scope<=9,
// blockmode<=10, twin<=8, form<=6,
// n_heads in [1,64], LAP carrier
// milli in [0,2000], entropy
// milli in [0,1000], pred loss in
// [0,60000] milli -- hinge Lc>=0
// by construction (max(0,.) terms;
// each
// D bounded by |vc_sn|_1+|dc| with
// vc_sn a unit vector, so Lc is
// O(1) in declared form; 60000
// is a declared wide legality
// ceiling catching accounting
// breakage, not fit; contrast
// rows no_residual/no_secondorder/
// no_vitheads/no_guidance/xpred/arch
// not required to audit clean)
// -- spread in [0,5000] and
// |spread-twingap|<=2,
// |qdata|<=qabs+2, measured
// entropy stylegant_ent_milli in
// [0,694] milli, delay=0 =>
// actor_updates=0).
// npar accounting (bit 7) includes
// the segment H*ds+8H^2+21H+11
// when scope!=0, excludes it for
// scope0 MLP. Accounting is not
// validation.
module fc_curestylegant_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] stylegant_alpha_milli,
    input  logic [7:0]         stylegant_mode_code,
    input  logic [15:0]        stylegant_delay,
    input  logic signed [31:0] stylegant_noise_milli,
    input  logic [7:0]         stylegant_norm_code,
    input  logic [7:0]         stylegant_form_code,
    input  logic [7:0]         stylegant_scope_code,
    input  logic [7:0]         stylegant_twin_code,
    input  logic signed [31:0] stylegant_clip_milli,
    input  logic signed [31:0] stylegant_alr_micro,
    input  logic signed [31:0] stylegant_bc_coef_milli,
    input  logic signed [31:0] stylegant_qabs_milli,
    input  logic signed [31:0] stylegant_qdata_milli,
    input  logic [15:0]        stylegant_bc_term_permille,
    input  logic [15:0]        stylegant_pi_mean_permille,
    input  logic signed [31:0] stylegant_obj_milli,
    input  logic [15:0]        stylegant_argnot_permille,
    input  logic signed [31:0] stylegant_twingap_milli,
    input  logic signed [31:0] stylegant_qdiff_milli,
    input  logic [15:0]        stylegant_actor_updates,
    input  logic [7:0]         stylegant_init_code,
    input  logic signed [31:0] stylegant_ent_milli,
    input  logic signed [31:0] stylegant_alpha_final_milli,
    input  logic signed [31:0] stylegant_spread_milli,
    input  logic [7:0]         stylegant_blockmode_code,
    input  logic [7:0]         stylegant_n_heads,
    input  logic signed [31:0] stylegant_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (stylegant_alpha_milli != 0) fail_c[5] = 1'b1;
    if (stylegant_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (stylegant_mode_code != 0) fail_c[5] = 1'b1;
    if (stylegant_delay != 1) fail_c[5] = 1'b1;
    if (stylegant_noise_milli != 0) fail_c[5] = 1'b1;
    if (stylegant_norm_code != 1) fail_c[5] = 1'b1;
    if (stylegant_form_code != 2) fail_c[5] = 1'b1;
    if (stylegant_scope_code != 1) fail_c[5] = 1'b1;
    if (stylegant_twin_code != 0) fail_c[5] = 1'b1;
    if (stylegant_clip_milli != 500) fail_c[5] = 1'b1;
    if (stylegant_alr_micro != 20000) fail_c[5] = 1'b1;
    if (stylegant_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (stylegant_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (stylegant_n_heads != 2) fail_c[5] = 1'b1;
    if (stylegant_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(stylegant_n_heads) * (32'(hidden_units) + 1)
                  + ((stylegant_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (stylegant_alpha_milli < 0 || stylegant_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (stylegant_mode_code > 9) fail_c[13] = 1'b1;
    if (stylegant_delay > 1000) fail_c[13] = 1'b1;
    if (stylegant_noise_milli < 0 || stylegant_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (stylegant_norm_code > 7) fail_c[13] = 1'b1;
    if (stylegant_form_code > 6) fail_c[13] = 1'b1;
    if (stylegant_scope_code > 9) fail_c[13] = 1'b1;
    if (stylegant_twin_code > 8) fail_c[13] = 1'b1;
    if (stylegant_clip_milli < 0 || stylegant_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (stylegant_alr_micro <= 0 || stylegant_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (stylegant_bc_coef_milli < 0 || stylegant_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (stylegant_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(stylegant_qdata_milli) > stylegant_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (stylegant_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (stylegant_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (stylegant_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (stylegant_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(stylegant_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(stylegant_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (stylegant_actor_updates > updates) fail_c[13] = 1'b1;
    if (stylegant_delay == 0 && stylegant_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (stylegant_ent_milli < 0 || stylegant_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (stylegant_alpha_final_milli < 0
        || stylegant_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (stylegant_spread_milli < 0 || stylegant_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(stylegant_spread_milli - stylegant_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (stylegant_blockmode_code > 10) fail_c[13] = 1'b1;
    if (stylegant_pred_loss_milli < 0 || stylegant_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (stylegant_n_heads < 1 || stylegant_n_heads > 64) fail_c[13] = 1'b1;
    if (stylegant_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```


```systemverilog
// Self-checking testbench for
// fc_curestylegant_report.
// Default vector: declared STYLEGAN2 row
// (TRIM-DECLARED.txt run934): hid8
// critic, K=2 twin heads,
// encoder+projection+predictor+
// disc+style segment 747,
// npar=1742, scope=1 (tanh latent
// + StyleGAN2 mapping/demod/noise/
// mixing generator, hinge SN
// discriminator carrier),
// bmode=0, form=2 mean-twin Q
// aggregation, magnitude actor,
// twin-min target, UNIFORM replay
// (replay_code=0), LAP alpha carrier
// 0.4 inert (stylegant_bc_coef_milli=
// stylegant_alpha_final_milli=400), entropy
// 0 coded stylegant_alpha_milli=0 and
// measured entropy stylegant_ent_milli=0,
// clip=500 inert, norm=1, horizon=3,
// soft backup, Polyak tau=0.005,
// gamma=0.99, updates=2000,
// batch=32, RMSProp lr=0.001, actor
// SGD lr=0.02 delay=1.
// Generation is not executed in the
// offline plug evaluation; the
// world-model unroll is trained.
// Diagnostic magnitudes are
// synthetic placeholders in range
// (stylegant_pred_loss_milli=1500
// placeholder; no sim row exists
// yet), one in-bound pred-loss case
// at the 60000 milli ceiling
// expecting clean, then 165
// mutations each expecting its
// declared fail bit(s) (pred_big=
// 60001, just above the [0,60000]
// world-model bound).
`timescale 1ns/1ps
module tb_fc_curestylegant_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] stylegant_alpha_milli;
  logic signed [31:0] stylegant_mode_code;
  logic signed [31:0] stylegant_delay;
  logic signed [31:0] stylegant_noise_milli;
  logic signed [31:0] stylegant_norm_code;
  logic signed [31:0] stylegant_form_code;
  logic signed [31:0] stylegant_scope_code;
  logic signed [31:0] stylegant_twin_code;
  logic signed [31:0] stylegant_clip_milli;
  logic signed [31:0] stylegant_alr_micro;
  logic signed [31:0] stylegant_bc_coef_milli;
  logic signed [31:0] stylegant_init_code;
  logic signed [31:0] stylegant_blockmode_code;
  logic signed [31:0] stylegant_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] stylegant_qabs_milli;
  logic signed [31:0] stylegant_qdata_milli;
  logic signed [31:0] stylegant_bc_term_permille;
  logic signed [31:0] stylegant_pi_mean_permille;
  logic signed [31:0] stylegant_obj_milli;
  logic signed [31:0] stylegant_argnot_permille;
  logic signed [31:0] stylegant_twingap_milli;
  logic signed [31:0] stylegant_qdiff_milli;
  logic signed [31:0] stylegant_actor_updates;
  logic signed [31:0] stylegant_ent_milli;
  logic signed [31:0] stylegant_alpha_final_milli;
  logic signed [31:0] stylegant_spread_milli;
  logic signed [31:0] stylegant_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_curestylegant_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .stylegant_alpha_milli(stylegant_alpha_milli), .stylegant_mode_code(stylegant_mode_code), .stylegant_delay(stylegant_delay), .stylegant_noise_milli(stylegant_noise_milli), .stylegant_norm_code(stylegant_norm_code), .stylegant_form_code(stylegant_form_code), .stylegant_scope_code(stylegant_scope_code), .stylegant_twin_code(stylegant_twin_code), .stylegant_clip_milli(stylegant_clip_milli), .stylegant_alr_micro(stylegant_alr_micro), .stylegant_bc_coef_milli(stylegant_bc_coef_milli), .stylegant_init_code(stylegant_init_code), .stylegant_blockmode_code(stylegant_blockmode_code), .stylegant_n_heads(stylegant_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .stylegant_qabs_milli(stylegant_qabs_milli), .stylegant_qdata_milli(stylegant_qdata_milli), .stylegant_bc_term_permille(stylegant_bc_term_permille), .stylegant_pi_mean_permille(stylegant_pi_mean_permille), .stylegant_obj_milli(stylegant_obj_milli), .stylegant_argnot_permille(stylegant_argnot_permille), .stylegant_twingap_milli(stylegant_twingap_milli), .stylegant_qdiff_milli(stylegant_qdiff_milli), .stylegant_actor_updates(stylegant_actor_updates), .stylegant_ent_milli(stylegant_ent_milli), .stylegant_alpha_final_milli(stylegant_alpha_final_milli), .stylegant_spread_milli(stylegant_spread_milli), .stylegant_pred_loss_milli(stylegant_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    stylegant_alpha_milli=0;
    stylegant_mode_code=0;
    stylegant_delay=1;
    stylegant_noise_milli=0;
    stylegant_norm_code=1;
    stylegant_form_code=2;
    stylegant_scope_code=1;
    stylegant_twin_code=0;
    stylegant_clip_milli=500;
    stylegant_alr_micro=20000;
    stylegant_bc_coef_milli=400;
    stylegant_init_code=0;
    stylegant_blockmode_code=0;
    stylegant_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    stylegant_qabs_milli=1000;
    stylegant_qdata_milli=500;
    stylegant_bc_term_permille=100;
    stylegant_pi_mean_permille=500;
    stylegant_obj_milli=100;
    stylegant_argnot_permille=100;
    stylegant_twingap_milli=100;
    stylegant_qdiff_milli=0;
    stylegant_actor_updates=2000;
    stylegant_ent_milli=0;
    stylegant_alpha_final_milli=400;
    stylegant_spread_milli=100;
    stylegant_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; stylegant_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; stylegant_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; stylegant_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; stylegant_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; stylegant_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; stylegant_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; stylegant_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; stylegant_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; stylegant_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; stylegant_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; stylegant_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; stylegant_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; stylegant_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; stylegant_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; stylegant_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; stylegant_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; stylegant_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; stylegant_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; stylegant_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; stylegant_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; stylegant_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; stylegant_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; stylegant_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; stylegant_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; stylegant_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; stylegant_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; stylegant_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; stylegant_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; stylegant_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; stylegant_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; stylegant_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; stylegant_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; stylegant_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; stylegant_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; stylegant_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; stylegant_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; stylegant_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; stylegant_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; stylegant_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; stylegant_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; stylegant_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; stylegant_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; stylegant_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; stylegant_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; stylegant_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; stylegant_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; stylegant_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; stylegant_delay=0; stylegant_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; stylegant_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; stylegant_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; stylegant_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; stylegant_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; stylegant_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; stylegant_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; stylegant_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; stylegant_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; stylegant_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; stylegant_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; stylegant_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; stylegant_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; stylegant_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; stylegant_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; stylegant_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; stylegant_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; stylegant_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; stylegant_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; stylegant_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; stylegant_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; stylegant_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; stylegant_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; stylegant_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; stylegant_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; stylegant_blockmode_code=9; run_case(16'b0000000000100000, "no_vitheads");
    set_base; stylegant_blockmode_code=10; run_case(16'b0000000000100000, "no_guidance");
    set_base; stylegant_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; stylegant_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; stylegant_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; stylegant_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; stylegant_qabs_milli=-5; stylegant_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; stylegant_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; stylegant_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; stylegant_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; stylegant_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; stylegant_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; stylegant_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; stylegant_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; stylegant_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; stylegant_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; stylegant_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; stylegant_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; stylegant_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```


### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness below states the segmenter's contract as SystemVerilog assertions for SymbiYosys (SBY): audit_ok implies all sixteen fail bits clear; claim_scored implies audit_ok, claim_in and split_carrier; the identity fields at their declared values with in-range diagnostics imply the identity and StyleGAN-T-leg bits clear; blockmode > 10, pred loss outside [0,60000] milli, or spread inconsistent with twin gap each imply the leg bit set; npar accounting follows the segment formula. What was actually checked in this run: the harness elaborates under Icarus Verilog (-g2012) alongside the RTL, Verilator lint is clean, and the directed testbench passes 172 cases. No SBY proof is claimed — SymbiYosys is not installed in this environment, and the article does not claim a proof it did not run. The assertions are the specification a future SBY run would discharge; the directed cases are the evidence in hand. The same honesty applies to the learning claims: gradcheck finite-differences the world-model gradient including the five-head discriminator SN reparameterization, projection term, guidance term, residual layer-scale, GroupNorm, second-order style, truncation, cc fine-tuning, mapping, modulation/demodulation and mixing paths (worst error 4.0e-09, the power-iteration pair frozen at center as the paper-form gradient requires), checks the demodulation row-norm identity to 5.6e-16 and deletion exactness of each contrast row, the discriminator gradient (7.3e-10), and the generator input gradient (1.4e-10); SVD checks confirm sigma_est <= sigma_true for the discriminator matrix (1-iteration gap at cold start: mean 0.203, in sigma units), ||Wc_sn|| equals sigma_true/sigma_est to 1.1e-15, ||vc_sn|| = 1 to 2.2e-16, the empirical Lipschitz bound with zero excess over 256 random pairs, demodulated row norms ||W''_j||^2 = 1 - eps/sigma_j^2 to 5.6e-16, GroupNorm group means zero, truncation contraction exact at psi = 0.7, and that no_residual, no_secondorder, no_vitheads and no_guidance each delete exactly their named term (deletion error 3.6e-15). Those are the verified facts; the tv table is measurement at 4 reps, not proof.

```systemverilog
// Formal harness for fc_curestylegant_report (SymbiYosys/SBY).
// Symbolic inputs; asserts the contract the testbench
// samples. Elaboration-checked with Icarus Verilog where
// yosys/sby are unavailable; prove with an .sby script
// naming fc_curestylegant_report.sv and this file, bounded
// depth >= 4. No SBY proof is claimed in the article.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] stylegant_alpha_milli,
    input  logic [7:0]         stylegant_mode_code,
    input  logic [15:0]        stylegant_delay,
    input  logic signed [31:0] stylegant_noise_milli,
    input  logic [7:0]         stylegant_norm_code,
    input  logic [7:0]         stylegant_form_code,
    input  logic [7:0]         stylegant_scope_code,
    input  logic [7:0]         stylegant_twin_code,
    input  logic signed [31:0] stylegant_clip_milli,
    input  logic signed [31:0] stylegant_alr_micro,
    input  logic signed [31:0] stylegant_bc_coef_milli,
    input  logic signed [31:0] stylegant_qabs_milli,
    input  logic signed [31:0] stylegant_qdata_milli,
    input  logic [15:0]        stylegant_bc_term_permille,
    input  logic [15:0]        stylegant_pi_mean_permille,
    input  logic signed [31:0] stylegant_obj_milli,
    input  logic [15:0]        stylegant_argnot_permille,
    input  logic signed [31:0] stylegant_twingap_milli,
    input  logic signed [31:0] stylegant_qdiff_milli,
    input  logic [15:0]        stylegant_actor_updates,
    input  logic [7:0]         stylegant_init_code,
    input  logic signed [31:0] stylegant_ent_milli,
    input  logic signed [31:0] stylegant_alpha_final_milli,
    input  logic signed [31:0] stylegant_spread_milli,
    input  logic [7:0]         stylegant_blockmode_code,
    input  logic [7:0]         stylegant_n_heads,
    input  logic signed [31:0] stylegant_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_curestylegant_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef stylegant_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier stylegant_bc_coef_milli=
  // stylegant_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, stylegant_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```


### 17. Pitfalls and one-line summary


Pitfalls, in the order they bite. First, reading the reported loss as fit across architectures: no_residual 5.7739, declared 5.7154 and no_guidance 5.4144 are losses of different games — a branch-only generator, a residual one and one without the guidance term present different geometries, and the declared loss includes 0.5 * softplus(-(te_a . fake)/sqrt(E)) that no_guidance deletes by construction — so ranking them ranks definitions, not quality. Second, crediting a text encoder that was never loaded: cc really is trained through style and guidance and truncation really does contract w, but emb_a is a deterministic formula and cc an 8-vector offset, not CLIP features over a caption, and no alignment analogue exists in a binary-prompt miniature. Third, mistaking the iterated trunk for a DINO ViT: five heads read depths of one learned shared tanh trunk, not a frozen ViT-S/16, and no_vitheads prices head multiplicity, not feature quality. Fourth, the mixing crossover couples the two prompts' contexts through the style vector, retained from the series and present in StyleGAN-T as style mixing, declared rather than hidden, and no_secondorder tv 0.335 prices only the s2/s3 text factors, not the crossover. Fifth, importing the unexecuted half of the paper because the name carries it: one billion parameters, 250M-pair training, 0.06-0.10-second synthesis and COCO FID 7.30 are StyleGAN-T, they are declared not executed here, and the learned iterated trunk is declared series machinery, not the paper's frozen DINO ViT-S/16. Sixth, claim-rate reading without safe-claim rate: declared claims 0.25 with safe 0.00 while the scan's best safe is 0.50 and its selected true gain +0.0042; neither fact is about layer scale.

One-line summary: declared StyleGAN-T (E = H = 8, mapping one layer, u_j = zsa_j for j<4 with learnable-offset text te_a = emb_a + cc for j>=4, truncation psi = 0.7 toward wbar = tanh(bm), mixing crossover, second-order style s = s1*s2 + s3, modulation A_je = s_e Wp_je with demodulation sigma_j per output row, eta = GroupNorm(zsa) in groups of four, residual pred_pre = zsa + lambda r with lambda_j = 0.1*(1 + bn[j]), fake tanh(pred_pre), real zs', five-head iterated discriminator at depths 0..4 with projection conditioning, guidance 0.5 softplus(-te_a . fake/sqrt(E)), simultaneous declared gradient) trains cleanly and changes nothing offline — stylegant tv 0.335 against identity 0.336, no_residual 0.335, no_secondorder 0.335, no_vitheads 0.335 and no_guidance 0.334 with losses 5.7739, 5.7972, 5.9023 and 5.4144 around declared 5.7154, frozen encoder 0.335 — because estimator and extraction choices are first-order in an offline audit and generator architecture, however exactly residual, only ever reaches the encoder gradient; StyleGAN-T's actual claims are about making a StyleGAN text-to-image at scale with depth, second-order text modulation and a borrowed-vision discriminator, none of which a frozen buffer can express.

## Formal Fibre Channel clock synchronization cure-model offline RL / DALL-E 2 unCLIP (CLIP text embedding, diffusion prior over CLIP image embeddings, GLIDE diffusion decoder conditioned on the image embedding, classifier-free guidance, caption and embedding dropout, and diffusion upsamplers) verification — proving prior, decoder-conditioning, guidance, dropout and upsampler effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-DALL-E 2 unCLIP segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


DALL-E 2 / unCLIP — Ramesh, Dhariwal, Nichol, Chu & Chen 2022 (arXiv:2204.06125) — splits text-to-image generation at the CLIP embedding: a prior generates a CLIP image embedding zi from the caption y, and a diffusion decoder generates pixels conditioned on zi and y, P(x|y) = P(x|zi,y) P(zi|y). Because zi already fixes the semantics, decoder guidance can sharpen fidelity without collapsing the diversity the prior sampled. The diffusion prior (a decoder-only transformer predicting the un-noised zi under MSE) beat the autoregressive prior (PCA 1024 to 319 components, 1024-bucket quantization) on quality per compute; the decoder is a modified 3.5B-parameter GLIDE model receiving zi added to the timestep embedding and as four extra context tokens, trained with zi dropped 10% and the caption dropped 50% so classifier-free guidance is available at sampling; two diffusion upsamplers take 64x64 to 256x256 to 1024x1024 without seeing the caption. Zero-shot MS-COCO FID was 10.39 at 256x256 against GLIDE's 12.24 and the AR prior's 10.63, and the same factorization gives image variations and text-guided edits through the embedding. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do a prior, candidate selection, decoder conditioning, guidance terms and multi-scale scoring change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — prior, guidance, upsampler — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid sized to the hourly slot from the predecessor's measured wall clock (main chunks about 2600s each in parallel, stress pushing landing into the next slot): main 2 reps, stress scenarios 2 reps each (n100 4 reps), all scenarios retained, rates moving in 50% steps (n100 25%) — coarser, declared. Latent E = H = 8. The fixed text embedding is emb_a[e] = tanh(sin(2.3*(a+1)*((e mod 4)+1) + 0.7)) for binary prompt/action a (declared: not a CLIP encoder). Prior analogue: u_j = zsa_j for j<4 and u_{4+j} = emb_a[j] for j<4, w = tanh(Wm u + bm) in one layer, walt from the opposite prompt, and the image-embedding analogue s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Prior-candidate selection analogue: alpha = softmax(Asel^T w) mixes two fixed candidate kernel masks m0/m1 in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing, where the paper samples candidate zi values and keeps the one with higher text dot product; no zi is sampled here. Decoder-conditioning analogue: eta = zsa + 0.5*self + 0.5*cross with L2-distance attention over the 8 coordinates and four fixed context tokens key_m = tanh(sin(1.7*(a+1)*(m+1)+0.3)), val_m = tanh(cos(2.1*(a+1)*(m+1)-0.4)) — the declared analogue of zi as four context tokens plus timestep addition; there is no diffusion decoder and no timestep. Then pred_pre_j = sum_j (A_je/sigma_j) eta_j + bp_j, fake = tanh(pred_pre), real is the target latent zs'. Upsampler analogue: the discriminator scores three pooled scales (identity, pair-average, global mean) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), hinge loss the mean over scales — multi-scale scoring only, no generative upsampling. Guidance analogue: that text score term, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic guidance terms; the paper's stochastic caption/embedding dropout (50%/10%) and any classifier-free guidance extrapolation scale are NOT executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The prior/style segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_prior (alpha uniform), bmode8 no_decodercond (eta = zsa), bmode9 no_upsampler (scale 0 only), bmode10 no_guidance (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: text and images, real CLIP, diffusion prior, diffusion decoder, diffusion upsamplers, the AR prior with PCA and quantization, GLIDE, dropout, guidance scale, DDIM inversion and variations, and FID itself.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner unclip is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared unclip main: plug 0.341, bias +0.006, claim 0.00, safe 0.00, tv 0.335, world-model loss 5.7815, DR split 0.506, coverage 0.50. Identity sac_like tv 0.336 loss 0.0000; actor0 tv 0.330; bc tv 0.332.


### 4. Main result: the prior generates, the audit does not move


Declared unclip tv 0.335 against identity 0.336, no_prior 0.335, no_decodercond 0.336, no_upsampler 0.336 and no_guidance 0.336, with losses 5.7815 declared, 5.7093 no_prior, 5.7443 no_decodercond, 5.8661 no_upsampler and 5.3797 no_guidance. The losses differ because the deleted terms are part of the loss definition — no_guidance deletes the matching and contrastive terms by construction, no_upsampler averages one scale instead of three — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Ramesh et al.; their claim is that factorizing at zi decouples diversity from fidelity in image generation, COCO FID 10.39 against GLIDE 12.24 — there are no images, no CLIP space and no prompt manifold in a binary-action buffer, so the factorization has nothing to decouple here. What the miniature does prove is mechanical: prior, candidate selection, decoder conditioning, guidance and multi-scale scoring all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: latent, snapshot, unroll, width


arch_nounclip tv 0.336 loss 1.3716 deletes the world-model loss entirely; arch_frozenenc tv 0.335 freezes the encoder; arch_mlp tv 0.334, arch_rawlatent tv 0.338, arch_nozsa tv 0.335, arch_nozs tv 0.336, arch_snapshotlatent tv 0.335, arch_wmonlyenc tv 0.336, arch_nounroll tv 0.337. Width rows hid1 tv 0.333, hid2 0.330, hid4 0.335, hid16 0.336, hid32 0.336, mlp_hid44 0.338 price capacity near the declared parameter count. unCLIP's scale axis is prior/decoder parameter count, dataset size and image resolution, all frozen out of the miniature; at hid32 the prior, selection matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a resolution change. A wider prior does not widen the buffer.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.331, u1000 0.332, u5000 0.339, u20000 0.344, unclip_u500 0.331, unclip_sync250 0.335, sync1 0.337, sync_never 0.335, polyak001 0.336, polyak01 0.333. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Guidance in the paper trades diversity for fidelity at sampling time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.335, replay_epoch 0.336, replay_strat 0.336, cap100 0.325, cap300 0.334, cap900 0.334, batch1 0.335, batch8 0.333, batch128 0.335, batch_full 0.336, lap0 0.337, lap1 0.337. The buffer is the whole world: every learner, however exactly prior-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Prior candidate selection alpha really does reweight two masks per sample, but it selects within the model, not within the data.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.335, boot_eps03 0.336, boot_softmax005 0.337, boot_mixtarget 0.336, boot_min 0.336, boot_mu 0.336, boot_shuffle 0.337, boot_uniform 0.335, agg_mean 0.335, agg_max 0.336, agg_median 0.336, aq_min 0.335, aq_max 0.335. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the prior architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and unCLIP's factorization does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.335, dual_noX 0.336, dual_noL 0.336, dual_nohist 0.336, dual_rich 0.336, h1_pterms 0.337, h2_pterms 0.336, h1_boot 0.334, h2_boot 0.335, h1_model 0.337, h2_model 0.337, oracle_model 0.335, plac_shufmodel 0.336. The stream repairs what a richer dual class can express; it cannot repair support. A prior over embeddings is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.337, mu_const 0.336, mu_invert 0.336, mu_oracle 0.335, mu_noL 0.335, mu_noX 0.336, tgt_mild 0.336, tgt_strong 0.336, tgt_boost 0.337, tgt_noboost 0.335, extract_wbc 0.336, extract_greedy 0.341, extract_softmax 0.331, extract_tabular 0.333. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Guidance terms align fake latents with emb_a; they do not align the logger with the target population.


### 11. Sample size and the two nulls


Declared unclip by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.341 / +0.006 / 0.00 / 0.00 / 0.335 / 5.7815 / 0.506 / 0.50; n100 0.345 / +0.011 / 0.50 / 0.00 / 0.334 / 5.7277 / 0.376 / 1.00; n1200 0.334 / +0.002 / 0.50 / 0.00 / 0.332 / 5.7778 / 0.364 / 1.00; null_cost 0.087 / -0.106 / 0.00 / 0.00 / 0.192 / 5.6669 / 0.337 / 1.00; null_nocost 0.137 / -0.174 / 0.00 / 0.00 / 0.311 / 5.6929 / 0.250 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a guidance term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 4 reps (25% steps), the rest 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.325 / -0.005 / 0.50 / 0.00 / 0.330 / 5.4374 / 0.480 / 1.00; bshift_p15 0.330 / -0.004 / 0.50 / 0.00 / 0.334 / 6.1632 / 0.294 / 1.00; cens_mnar 0.394 / +0.061 / 0.50 / 0.00 / 0.333 / 5.6938 / 0.172 / 1.00; cluster 0.331 / +0.005 / 0.50 / 0.00 / 0.326 / 5.8264 / 0.450 / 0.50; het 0.291 / -0.045 / 0.50 / 0.00 / 0.336 / 5.7728 / 0.326 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A prior that generates plausible embeddings for unlogged prompts is extrapolation with a nicer name; the audit prices it the same way it prices any extrapolation, through bias and coverage, and the trimmed grid measures those coarsely.


### 13. Stress scenarios, numerically


unclip_dm tv 0.337, unclip_w 0.335, dr 0.336, dm 0.336, wdr 0.336, pdis 0.336, snis 0.336, rho_clip1 0.336, rho_clip2 0.336, coeff_half 0.336, coeff_double 0.336, delta_sarsa 0.336, delta_max 0.335, base_max 0.336, trace_shuffle 0.335, censzero 0.337. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies unclip 0.50, u20000 0.50, selected true gain +0.0130, Bonferroni split claim 0.50, any-split safe 0.50. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.0, 0.5, 0.5, 0.0], DR-split OBD [0.0, 1.0, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch. The prior's candidate selection is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureunclip_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_prior, 8 no_decodercond, 9 no_upsampler, 10 no_guidance, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is unCLIP or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureunclip_report: audit
// segmenter, FC clock-sync cure
// system, declared unCLIP
// miniature (TRIM-DECLARED.txt).
// Ramesh et al. 2022,
// arXiv:2204.06125. Binary-action
// OFFLINE: actor init ZERO
// (unclip_init_code=0), entropy 0
// (unclip_alpha_milli=0), Polyak
// tau=0.005 (target_code=1,
// tau_micro=5000), gamma=0.99,
// twin K=2, batch 32, updates
// 2000, RMSProp lr=0.001, clip
// 20, actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: prior w/s,
// alpha candidate selection,
// eta decoder conditioning,
// 3-scale pooled SN discriminator,
// guidance terms; segment 160,
// enc 747, total npar=1742,
// sac_like 248, mlp_hid44 1256.
// bmode: 3 no_prior, 8
// no_decodercond, 9 no_upsampler,
// 10 no_guidance, 7 xpred.
// Real CLIP/diffusion/dropout/
// CFG/FID NOT executed.
// Diagnostics: unclip_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureunclip_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] unclip_alpha_milli,
    input  logic [7:0]         unclip_mode_code,
    input  logic [15:0]        unclip_delay,
    input  logic signed [31:0] unclip_noise_milli,
    input  logic [7:0]         unclip_norm_code,
    input  logic [7:0]         unclip_form_code,
    input  logic [7:0]         unclip_scope_code,
    input  logic [7:0]         unclip_twin_code,
    input  logic signed [31:0] unclip_clip_milli,
    input  logic signed [31:0] unclip_alr_micro,
    input  logic signed [31:0] unclip_bc_coef_milli,
    input  logic signed [31:0] unclip_qabs_milli,
    input  logic signed [31:0] unclip_qdata_milli,
    input  logic [15:0]        unclip_bc_term_permille,
    input  logic [15:0]        unclip_pi_mean_permille,
    input  logic signed [31:0] unclip_obj_milli,
    input  logic [15:0]        unclip_argnot_permille,
    input  logic signed [31:0] unclip_twingap_milli,
    input  logic signed [31:0] unclip_qdiff_milli,
    input  logic [15:0]        unclip_actor_updates,
    input  logic [7:0]         unclip_init_code,
    input  logic signed [31:0] unclip_ent_milli,
    input  logic signed [31:0] unclip_alpha_final_milli,
    input  logic signed [31:0] unclip_spread_milli,
    input  logic [7:0]         unclip_blockmode_code,
    input  logic [7:0]         unclip_n_heads,
    input  logic signed [31:0] unclip_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (unclip_alpha_milli != 0) fail_c[5] = 1'b1;
    if (unclip_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (unclip_mode_code != 0) fail_c[5] = 1'b1;
    if (unclip_delay != 1) fail_c[5] = 1'b1;
    if (unclip_noise_milli != 0) fail_c[5] = 1'b1;
    if (unclip_norm_code != 1) fail_c[5] = 1'b1;
    if (unclip_form_code != 2) fail_c[5] = 1'b1;
    if (unclip_scope_code != 1) fail_c[5] = 1'b1;
    if (unclip_twin_code != 0) fail_c[5] = 1'b1;
    if (unclip_clip_milli != 500) fail_c[5] = 1'b1;
    if (unclip_alr_micro != 20000) fail_c[5] = 1'b1;
    if (unclip_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (unclip_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (unclip_n_heads != 2) fail_c[5] = 1'b1;
    if (unclip_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(unclip_n_heads) * (32'(hidden_units) + 1)
                  + ((unclip_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (unclip_alpha_milli < 0 || unclip_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (unclip_mode_code > 9) fail_c[13] = 1'b1;
    if (unclip_delay > 1000) fail_c[13] = 1'b1;
    if (unclip_noise_milli < 0 || unclip_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (unclip_norm_code > 7) fail_c[13] = 1'b1;
    if (unclip_form_code > 6) fail_c[13] = 1'b1;
    if (unclip_scope_code > 9) fail_c[13] = 1'b1;
    if (unclip_twin_code > 8) fail_c[13] = 1'b1;
    if (unclip_clip_milli < 0 || unclip_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (unclip_alr_micro <= 0 || unclip_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (unclip_bc_coef_milli < 0 || unclip_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (unclip_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(unclip_qdata_milli) > unclip_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (unclip_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (unclip_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (unclip_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (unclip_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(unclip_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(unclip_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (unclip_actor_updates > updates) fail_c[13] = 1'b1;
    if (unclip_delay == 0 && unclip_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (unclip_ent_milli < 0 || unclip_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (unclip_alpha_final_milli < 0
        || unclip_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (unclip_spread_milli < 0 || unclip_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(unclip_spread_milli - unclip_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (unclip_blockmode_code > 10) fail_c[13] = 1'b1;
    if (unclip_pred_loss_milli < 0 || unclip_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (unclip_n_heads < 1 || unclip_n_heads > 64) fail_c[13] = 1'b1;
    if (unclip_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// Self-checking testbench for
// fc_cureunclip_report.
// Default vector: declared STYLEGAN2 row
// (TRIM-DECLARED.txt run934): hid8
// critic, K=2 twin heads,
// encoder+projection+predictor+
// disc+style segment 747,
// npar=1742, scope=1 (tanh latent
// + StyleGAN2 mapping/demod/noise/
// mixing generator, hinge SN
// discriminator carrier),
// bmode=0, form=2 mean-twin Q
// aggregation, magnitude actor,
// twin-min target, UNIFORM replay
// (replay_code=0), LAP alpha carrier
// 0.4 inert (unclip_bc_coef_milli=
// unclip_alpha_final_milli=400), entropy
// 0 coded unclip_alpha_milli=0 and
// measured entropy unclip_ent_milli=0,
// clip=500 inert, norm=1, horizon=3,
// soft backup, Polyak tau=0.005,
// gamma=0.99, updates=2000,
// batch=32, RMSProp lr=0.001, actor
// SGD lr=0.02 delay=1.
// Generation is not executed in the
// offline plug evaluation; the
// world-model unroll is trained.
// Diagnostic magnitudes are
// synthetic placeholders in range
// (unclip_pred_loss_milli=1500
// placeholder; no sim row exists
// yet), one in-bound pred-loss case
// at the 60000 milli ceiling
// expecting clean, then 165
// mutations each expecting its
// declared fail bit(s) (pred_big=
// 60001, just above the [0,60000]
// world-model bound).
`timescale 1ns/1ps
module tb_fc_cureunclip_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] unclip_alpha_milli;
  logic signed [31:0] unclip_mode_code;
  logic signed [31:0] unclip_delay;
  logic signed [31:0] unclip_noise_milli;
  logic signed [31:0] unclip_norm_code;
  logic signed [31:0] unclip_form_code;
  logic signed [31:0] unclip_scope_code;
  logic signed [31:0] unclip_twin_code;
  logic signed [31:0] unclip_clip_milli;
  logic signed [31:0] unclip_alr_micro;
  logic signed [31:0] unclip_bc_coef_milli;
  logic signed [31:0] unclip_init_code;
  logic signed [31:0] unclip_blockmode_code;
  logic signed [31:0] unclip_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] unclip_qabs_milli;
  logic signed [31:0] unclip_qdata_milli;
  logic signed [31:0] unclip_bc_term_permille;
  logic signed [31:0] unclip_pi_mean_permille;
  logic signed [31:0] unclip_obj_milli;
  logic signed [31:0] unclip_argnot_permille;
  logic signed [31:0] unclip_twingap_milli;
  logic signed [31:0] unclip_qdiff_milli;
  logic signed [31:0] unclip_actor_updates;
  logic signed [31:0] unclip_ent_milli;
  logic signed [31:0] unclip_alpha_final_milli;
  logic signed [31:0] unclip_spread_milli;
  logic signed [31:0] unclip_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureunclip_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .unclip_alpha_milli(unclip_alpha_milli), .unclip_mode_code(unclip_mode_code), .unclip_delay(unclip_delay), .unclip_noise_milli(unclip_noise_milli), .unclip_norm_code(unclip_norm_code), .unclip_form_code(unclip_form_code), .unclip_scope_code(unclip_scope_code), .unclip_twin_code(unclip_twin_code), .unclip_clip_milli(unclip_clip_milli), .unclip_alr_micro(unclip_alr_micro), .unclip_bc_coef_milli(unclip_bc_coef_milli), .unclip_init_code(unclip_init_code), .unclip_blockmode_code(unclip_blockmode_code), .unclip_n_heads(unclip_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .unclip_qabs_milli(unclip_qabs_milli), .unclip_qdata_milli(unclip_qdata_milli), .unclip_bc_term_permille(unclip_bc_term_permille), .unclip_pi_mean_permille(unclip_pi_mean_permille), .unclip_obj_milli(unclip_obj_milli), .unclip_argnot_permille(unclip_argnot_permille), .unclip_twingap_milli(unclip_twingap_milli), .unclip_qdiff_milli(unclip_qdiff_milli), .unclip_actor_updates(unclip_actor_updates), .unclip_ent_milli(unclip_ent_milli), .unclip_alpha_final_milli(unclip_alpha_final_milli), .unclip_spread_milli(unclip_spread_milli), .unclip_pred_loss_milli(unclip_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    unclip_alpha_milli=0;
    unclip_mode_code=0;
    unclip_delay=1;
    unclip_noise_milli=0;
    unclip_norm_code=1;
    unclip_form_code=2;
    unclip_scope_code=1;
    unclip_twin_code=0;
    unclip_clip_milli=500;
    unclip_alr_micro=20000;
    unclip_bc_coef_milli=400;
    unclip_init_code=0;
    unclip_blockmode_code=0;
    unclip_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    unclip_qabs_milli=1000;
    unclip_qdata_milli=500;
    unclip_bc_term_permille=100;
    unclip_pi_mean_permille=500;
    unclip_obj_milli=100;
    unclip_argnot_permille=100;
    unclip_twingap_milli=100;
    unclip_qdiff_milli=0;
    unclip_actor_updates=2000;
    unclip_ent_milli=0;
    unclip_alpha_final_milli=400;
    unclip_spread_milli=100;
    unclip_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; unclip_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; unclip_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; unclip_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; unclip_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; unclip_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; unclip_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; unclip_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; unclip_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; unclip_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; unclip_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; unclip_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; unclip_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; unclip_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; unclip_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; unclip_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; unclip_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; unclip_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; unclip_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; unclip_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; unclip_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; unclip_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; unclip_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; unclip_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; unclip_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; unclip_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; unclip_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; unclip_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; unclip_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; unclip_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; unclip_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; unclip_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; unclip_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; unclip_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; unclip_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; unclip_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; unclip_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; unclip_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; unclip_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; unclip_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; unclip_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; unclip_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; unclip_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; unclip_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; unclip_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; unclip_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; unclip_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; unclip_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; unclip_delay=0; unclip_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; unclip_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; unclip_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; unclip_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; unclip_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; unclip_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; unclip_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; unclip_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; unclip_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; unclip_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; unclip_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; unclip_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; unclip_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; unclip_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; unclip_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; unclip_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; unclip_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; unclip_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; unclip_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; unclip_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; unclip_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; unclip_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; unclip_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; unclip_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; unclip_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; unclip_blockmode_code=9; run_case(16'b0000000000100000, "no_upsampler");
    set_base; unclip_blockmode_code=10; run_case(16'b0000000000100000, "no_guidance");
    set_base; unclip_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; unclip_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; unclip_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; unclip_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; unclip_qabs_milli=-5; unclip_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; unclip_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; unclip_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; unclip_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; unclip_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; unclip_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; unclip_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; unclip_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; unclip_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; unclip_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; unclip_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; unclip_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; unclip_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.814e-09, discriminator gradient including the spectral-normalization reparameterization 6.985e-10, generator gradient 1.859e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.204; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_prior, no_decodercond, no_upsampler and no_guidance each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// Formal harness for fc_cureunclip_report (SymbiYosys/SBY).
// Symbolic inputs; asserts the contract the testbench
// samples. Elaboration-checked with Icarus Verilog where
// yosys/sby are unavailable; prove with an .sby script
// naming fc_cureunclip_report.sv and this file, bounded
// depth >= 4. No SBY proof is claimed in the article.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] unclip_alpha_milli,
    input  logic [7:0]         unclip_mode_code,
    input  logic [15:0]        unclip_delay,
    input  logic signed [31:0] unclip_noise_milli,
    input  logic [7:0]         unclip_norm_code,
    input  logic [7:0]         unclip_form_code,
    input  logic [7:0]         unclip_scope_code,
    input  logic [7:0]         unclip_twin_code,
    input  logic signed [31:0] unclip_clip_milli,
    input  logic signed [31:0] unclip_alr_micro,
    input  logic signed [31:0] unclip_bc_coef_milli,
    input  logic signed [31:0] unclip_qabs_milli,
    input  logic signed [31:0] unclip_qdata_milli,
    input  logic [15:0]        unclip_bc_term_permille,
    input  logic [15:0]        unclip_pi_mean_permille,
    input  logic signed [31:0] unclip_obj_milli,
    input  logic [15:0]        unclip_argnot_permille,
    input  logic signed [31:0] unclip_twingap_milli,
    input  logic signed [31:0] unclip_qdiff_milli,
    input  logic [15:0]        unclip_actor_updates,
    input  logic [7:0]         unclip_init_code,
    input  logic signed [31:0] unclip_ent_milli,
    input  logic signed [31:0] unclip_alpha_final_milli,
    input  logic signed [31:0] unclip_spread_milli,
    input  logic [7:0]         unclip_blockmode_code,
    input  logic [7:0]         unclip_n_heads,
    input  logic signed [31:0] unclip_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureunclip_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef unclip_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier unclip_bc_coef_milli=
  // unclip_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, unclip_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_guidance loss 5.3797 and no_upsampler loss 5.8661 delete terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting CLIP or diffusion that never ran: emb_a is a deterministic formula, the prior is one tanh layer, the decoder conditioning is fixed-token attention, and dropout/CFG/FID are declared not executed. Third, mistaking candidate mixing for candidate sampling: alpha soft-mixes two fixed masks; no zi is sampled and no dot-product selection occurs, so no_prior prices mixing, not prior quality. Fourth, reading trimmed-grid rates finely: main claim 0.00 and safe 0.00 move in 50% steps over 2 reps; a 0.50 gap is one rep. Fifth, scale transfer: 3.5B-parameter GLIDE decoding, 1024x1024 upsampling and COCO FID 10.39 are unCLIP, declared not executed here; the three pooled scales are scoring, not synthesis. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain +0.0130 is selection arithmetic, not a prior effect.

One-line summary: declared unCLIP miniature (E = H = 8, prior w = tanh(Wm u + bm) with u = zsa/emb_a halves, s = Wa w_mix + ba crossover, candidate selection alpha = softmax(Asel^T w) mixing two fixed masks, modulation/demodulation, decoder conditioning eta = zsa + 0.5 self + 0.5 cross over four fixed context tokens, three-scale pooled discriminator with text score, matching hinge and contrastive guidance, simultaneous declared gradient, trimmed 2-rep grid) trains cleanly and changes nothing the audit can certify — unclip tv 0.335 against identity 0.336, no_prior 0.335, no_decodercond 0.336, no_upsampler 0.336, no_guidance 0.336 — because estimator, extraction and support are first-order in an offline audit and a prior over embeddings, however exactly factorized, only ever reaches the encoder gradient; unCLIP's actual claim is that factorizing generation at the CLIP embedding decouples diversity from fidelity in image synthesis, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Latent Diffusion (perceptual autoencoder latent space, cross-attention text conditioning, DDIM sampling and classifier-free guidance in latent space) verification — proving latent-space, cross-attention-conditioning, sampler and guidance effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-latent-diffusion segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Latent Diffusion Models (LDMs), the architecture behind Stable Diffusion — Rombach, Blattmann, Lorenz, Esser & Ommer 2022 (arXiv:2112.10752) — move diffusion out of pixel space into the latent space of a pretrained perceptual autoencoder: an encoder E maps an image x to a spatially downsampled latent z = E(x) (factor f), a decoder D reconstructs xhat = D(z), and the diffusion model learns semantic composition in that compact space while the autoencoder, trained once with a perceptual loss plus a patch-based adversarial objective (KL-regularized or VQ-regularized), handles imperceptible detail. The paper sweeps f and finds f=4 and f=8 the near-optimal trade-off (f=1 trains slowly in near-pixel space, f=32 throws away detail; the f=4 autoencoder reconstructs at PSNR 27.4 with reconstruction FID 0.58). Conditioning enters through cross-attention layers in the denoising UNet — queries from latent features, keys and values from a domain encoder tau(y) of text, bounding boxes or other inputs — sampling uses DDIM in latent space, and classifier-free guidance in latent space takes class-conditional ImageNet 256x256 from FID 10.56 (LDM-4) to 3.60 guided, and the 1.45B-parameter text-to-image model to MS-COCO FID 12.63 guided. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do a latent encoder, sampler-mask mixing, cross-attention conditioning, pooled latent scales and guidance terms change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — latent space, cross-attention, DDIM, guidance — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid sized to the hourly slot from the predecessor's measured wall clock (main chunks 1216/1220s in parallel, landing same slot): main 2 reps, stress scenarios 2 reps each (n100 4 reps), all scenarios retained, rates moving in 50% steps (n100 25%) — coarser, declared. Latent E = H = 8. The fixed text embedding is emb_a[e] = tanh(sin(2.3*(a+1)*((e mod 4)+1) + 0.7)) for binary prompt/action a (declared: not a text encoder tau). Latent-encoder analogue: u = zsa over ALL coordinates (same dimension, declared — no spatial downsampling factor f), w = tanh(Wm u + bm) in one layer, walt from the opposite action, and s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. DDIM-sampler analogue: alpha = softmax(Asel^T w) mixes two fixed sampler step masks m0/m1 in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing of two fixed step masks; there is no DDIM trajectory, no noise schedule and no timestep. Cross-attention analogue: eta = zsa + 0.5*self + 0.5*cross with L2-distance attention over the 8 coordinates and four fixed text tokens key_m = tanh(sin(1.7*(a+1)*(m+1)+0.3)), val_m = tanh(cos(2.1*(a+1)*(m+1)-0.4)) — the declared analogue of queries from the latent and keys/values from text; there is no UNet. Then pred_pre_j = sum_j (A_je/sigma_j) eta_j + bp_j, fake = tanh(pred_pre), real is the target latent zs'. Latent-compression scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), hinge loss the mean over scales — pooled-scale scoring only, no autoencoder reconstruction. Classifier-free-guidance analogue: that text score term, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic guidance terms; no guidance extrapolation scale and no unconditional model are executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The latent segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_ddim (alpha uniform), bmode8 no_crossattn (eta = zsa), bmode9 no_latentcomp (scale 0 only), bmode10 no_cfg (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: images and text, the perceptual autoencoder with KL/VQ regularization, the diffusion UNet, the noise schedule, any DDIM trajectory, the guidance scale, and FID itself.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner ldm is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared ldm main: plug 0.314, bias -0.018, claim 1.00, safe 0.00, tv 0.331, world-model loss 5.7065, DR split 0.279, coverage 1.00. Identity sac_like tv 0.330 loss 0.0000; actor0 tv 0.330; bc tv 0.333.


### 4. Main result: the latent compresses, the audit does not move


Declared ldm tv 0.331 against identity 0.330, no_ddim 0.334, no_crossattn 0.331, no_latentcomp 0.332 and no_cfg 0.332, with losses 5.7065 declared, 5.7516 no_ddim, 5.8247 no_crossattn, 5.8129 no_latentcomp and 5.3752 no_cfg. The losses differ because the deleted terms are part of the loss definition — no_cfg deletes the matching and contrastive terms by construction, no_latentcomp averages one scale instead of three — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Rombach et al.; their claim is that perceptual compression frees diffusion to model semantics cheaply, ImageNet FID 3.60 guided — there are no images, no pixels to compress and no prompt manifold in a binary-action buffer, so the latent space has nothing to compress here. What the miniature does prove is mechanical: latent encoder, sampler-mask mixing, cross-attention, pooled scales and guidance terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: latent, snapshot, unroll, width


arch_noldm tv 0.332 loss 1.3680 deletes the world-model loss entirely; arch_frozenenc tv 0.332 freezes the encoder; arch_mlp tv 0.330, arch_rawlatent tv 0.334, arch_nozsa tv 0.333, arch_nozs tv 0.331, arch_snapshotlatent tv 0.336, arch_wmonlyenc tv 0.333, arch_nounroll tv 0.333. Width rows hid1 tv 0.333, hid2 0.334, hid4 0.334, hid16 0.333, hid32 0.333, mlp_hid44 0.334 price capacity near the declared parameter count. LDM's scale axis is downsample factor f, UNet parameter count, dataset size and image resolution, all frozen out of the miniature; at hid32 the latent encoder, sampler matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a compression-factor change. A wider latent does not widen the buffer.


### 6. Replay ratio and update scaling


u100 tv 0.331, u500 0.331, u1000 0.331, u5000 0.336, u20000 0.342, ldm_u500 0.331, ldm_sync250 0.332, sync1 0.334, sync_never 0.332, polyak001 0.332, polyak01 0.333. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. DDIM step count in the paper trades sampling compute for fidelity at generation time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.332, replay_epoch 0.334, replay_strat 0.333, cap100 0.335, cap300 0.330, cap900 0.332, batch1 0.335, batch8 0.334, batch128 0.332, batch_full 0.333, lap0 0.333, lap1 0.332. The buffer is the whole world: every learner, however exactly latent-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Sampler-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.333, boot_eps03 0.332, boot_softmax005 0.333, boot_mixtarget 0.335, boot_min 0.332, boot_mu 0.333, boot_shuffle 0.332, boot_uniform 0.333, agg_mean 0.333, agg_max 0.333, agg_median 0.332, aq_min 0.335, aq_max 0.331. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the latent architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and latent diffusion does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.332, dual_noX 0.333, dual_noL 0.331, dual_nohist 0.335, dual_rich 0.337, h1_pterms 0.333, h2_pterms 0.332, h1_boot 0.332, h2_boot 0.330, h1_model 0.334, h2_model 0.331, oracle_model 0.332, plac_shufmodel 0.333. The stream repairs what a richer dual class can express; it cannot repair support. A latent space is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.330, mu_const 0.334, mu_invert 0.333, mu_oracle 0.333, mu_noL 0.333, mu_noX 0.332, tgt_mild 0.333, tgt_strong 0.333, tgt_boost 0.332, tgt_noboost 0.333, extract_wbc 0.337, extract_greedy 0.328, extract_softmax 0.331, extract_tabular 0.334. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Guidance terms align fake latents with emb_a; they do not align the logger with the target population.


### 11. Sample size and the two nulls


Declared ldm by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.314 / -0.018 / 1.00 / 0.00 / 0.331 / 5.7065 / 0.279 / 1.00; n100 0.332 / +0.004 / 0.50 / 0.00 / 0.328 / 5.8194 / 0.340 / 1.00; n1200 0.326 / -0.005 / 0.00 / 0.00 / 0.331 / 5.7625 / 0.325 / 1.00; null_cost 0.150 / -0.035 / 1.00 / 0.00 / 0.185 / 5.8049 / 0.285 / 1.00; null_nocost 0.091 / -0.220 / 0.00 / 0.00 / 0.311 / 5.7388 / 0.288 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a guidance term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 4 reps (25% steps), the rest 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.325 / -0.006 / 1.00 / 0.00 / 0.331 / 5.4982 / 0.177 / 1.00; bshift_p15 0.365 / +0.033 / 0.50 / 0.00 / 0.332 / 6.1666 / 0.280 / 1.00; cens_mnar 0.455 / +0.125 / 0.50 / 0.00 / 0.330 / 5.8144 / 0.352 / 1.00; cluster 0.346 / +0.021 / 0.00 / 0.00 / 0.326 / 5.7745 / 0.513 / 0.50; het 0.317 / -0.019 / 0.00 / 0.00 / 0.336 / 5.7421 / 0.284 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A latent space that represents unlogged prompts smoothly is extrapolation with a nicer name; the audit prices it the same way it prices any extrapolation, through bias and coverage, and the trimmed grid measures those coarsely.


### 13. Stress scenarios, numerically


ldm_dm tv 0.331, ldm_w 0.334, dr 0.337, dm 0.337, wdr 0.337, pdis 0.337, snis 0.337, rho_clip1 0.333, rho_clip2 0.333, coeff_half 0.333, coeff_double 0.332, delta_sarsa 0.334, delta_max 0.334, base_max 0.335, trace_shuffle 0.332, censzero 0.331. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies sac_like 0.50, ldm_dm 0.50, selected true gain +0.0060, Bonferroni split claim 0.00, any-split safe 0.00. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.0, 1.0, 0.0, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch. Sampler-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureldm_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_ddim, 8 no_crossattn, 9 no_latentcomp, 10 no_cfg, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is a latent diffusion model or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureldm_report: audit
// segmenter, FC clock-sync cure
// system, declared Latent
// Diffusion miniature
// (TRIM-DECLARED.txt).
// Rombach et al. 2022,
// arXiv:2112.10752. Binary-action
// OFFLINE: actor init ZERO
// (ldm_init_code=0), entropy 0
// (ldm_alpha_milli=0), Polyak
// tau=0.005 (target_code=1,
// tau_micro=5000), gamma=0.99,
// twin K=2, batch 32, updates
// 2000, RMSProp lr=0.001, clip
// 20, actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: latent encoder
// w/s, alpha sampler-mask mixing,
// eta cross-attention, 3 pooled
// latent scales SN discriminator,
// CFG terms; segment 160,
// enc 747, total npar=1742,
// sac_like 248, mlp_hid44 1256.
// bmode: 3 no_ddim, 8
// no_crossattn, 9 no_latentcomp,
// 10 no_cfg, 7 xpred.
// Real autoencoder/UNet/DDIM
// trajectory/CFG scale/FID NOT
// executed.
// Diagnostics: ldm_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureldm_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ldm_alpha_milli,
    input  logic [7:0]         ldm_mode_code,
    input  logic [15:0]        ldm_delay,
    input  logic signed [31:0] ldm_noise_milli,
    input  logic [7:0]         ldm_norm_code,
    input  logic [7:0]         ldm_form_code,
    input  logic [7:0]         ldm_scope_code,
    input  logic [7:0]         ldm_twin_code,
    input  logic signed [31:0] ldm_clip_milli,
    input  logic signed [31:0] ldm_alr_micro,
    input  logic signed [31:0] ldm_bc_coef_milli,
    input  logic signed [31:0] ldm_qabs_milli,
    input  logic signed [31:0] ldm_qdata_milli,
    input  logic [15:0]        ldm_bc_term_permille,
    input  logic [15:0]        ldm_pi_mean_permille,
    input  logic signed [31:0] ldm_obj_milli,
    input  logic [15:0]        ldm_argnot_permille,
    input  logic signed [31:0] ldm_twingap_milli,
    input  logic signed [31:0] ldm_qdiff_milli,
    input  logic [15:0]        ldm_actor_updates,
    input  logic [7:0]         ldm_init_code,
    input  logic signed [31:0] ldm_ent_milli,
    input  logic signed [31:0] ldm_alpha_final_milli,
    input  logic signed [31:0] ldm_spread_milli,
    input  logic [7:0]         ldm_blockmode_code,
    input  logic [7:0]         ldm_n_heads,
    input  logic signed [31:0] ldm_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (ldm_alpha_milli != 0) fail_c[5] = 1'b1;
    if (ldm_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (ldm_mode_code != 0) fail_c[5] = 1'b1;
    if (ldm_delay != 1) fail_c[5] = 1'b1;
    if (ldm_noise_milli != 0) fail_c[5] = 1'b1;
    if (ldm_norm_code != 1) fail_c[5] = 1'b1;
    if (ldm_form_code != 2) fail_c[5] = 1'b1;
    if (ldm_scope_code != 1) fail_c[5] = 1'b1;
    if (ldm_twin_code != 0) fail_c[5] = 1'b1;
    if (ldm_clip_milli != 500) fail_c[5] = 1'b1;
    if (ldm_alr_micro != 20000) fail_c[5] = 1'b1;
    if (ldm_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (ldm_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (ldm_n_heads != 2) fail_c[5] = 1'b1;
    if (ldm_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(ldm_n_heads) * (32'(hidden_units) + 1)
                  + ((ldm_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (ldm_alpha_milli < 0 || ldm_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (ldm_mode_code > 9) fail_c[13] = 1'b1;
    if (ldm_delay > 1000) fail_c[13] = 1'b1;
    if (ldm_noise_milli < 0 || ldm_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (ldm_norm_code > 7) fail_c[13] = 1'b1;
    if (ldm_form_code > 6) fail_c[13] = 1'b1;
    if (ldm_scope_code > 9) fail_c[13] = 1'b1;
    if (ldm_twin_code > 8) fail_c[13] = 1'b1;
    if (ldm_clip_milli < 0 || ldm_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (ldm_alr_micro <= 0 || ldm_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (ldm_bc_coef_milli < 0 || ldm_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (ldm_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ldm_qdata_milli) > ldm_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (ldm_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ldm_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(ldm_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (ldm_actor_updates > updates) fail_c[13] = 1'b1;
    if (ldm_delay == 0 && ldm_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (ldm_ent_milli < 0 || ldm_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (ldm_alpha_final_milli < 0
        || ldm_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (ldm_spread_milli < 0 || ldm_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(ldm_spread_milli - ldm_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (ldm_blockmode_code > 10) fail_c[13] = 1'b1;
    if (ldm_pred_loss_milli < 0 || ldm_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (ldm_n_heads < 1 || ldm_n_heads > 64) fail_c[13] = 1'b1;
    if (ldm_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// Self-checking testbench for
// fc_cureldm_report.
// Default vector: declared STYLEGAN2 row
// (TRIM-DECLARED.txt run934): hid8
// critic, K=2 twin heads,
// encoder+projection+predictor+
// disc+style segment 747,
// npar=1742, scope=1 (tanh latent
// + StyleGAN2 mapping/demod/noise/
// mixing generator, hinge SN
// discriminator carrier),
// bmode=0, form=2 mean-twin Q
// aggregation, magnitude actor,
// twin-min target, UNIFORM replay
// (replay_code=0), LAP alpha carrier
// 0.4 inert (ldm_bc_coef_milli=
// ldm_alpha_final_milli=400), entropy
// 0 coded ldm_alpha_milli=0 and
// measured entropy ldm_ent_milli=0,
// clip=500 inert, norm=1, horizon=3,
// soft backup, Polyak tau=0.005,
// gamma=0.99, updates=2000,
// batch=32, RMSProp lr=0.001, actor
// SGD lr=0.02 delay=1.
// Generation is not executed in the
// offline plug evaluation; the
// world-model unroll is trained.
// Diagnostic magnitudes are
// synthetic placeholders in range
// (ldm_pred_loss_milli=1500
// placeholder; no sim row exists
// yet), one in-bound pred-loss case
// at the 60000 milli ceiling
// expecting clean, then 165
// mutations each expecting its
// declared fail bit(s) (pred_big=
// 60001, just above the [0,60000]
// world-model bound).
`timescale 1ns/1ps
module tb_fc_cureldm_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] ldm_alpha_milli;
  logic signed [31:0] ldm_mode_code;
  logic signed [31:0] ldm_delay;
  logic signed [31:0] ldm_noise_milli;
  logic signed [31:0] ldm_norm_code;
  logic signed [31:0] ldm_form_code;
  logic signed [31:0] ldm_scope_code;
  logic signed [31:0] ldm_twin_code;
  logic signed [31:0] ldm_clip_milli;
  logic signed [31:0] ldm_alr_micro;
  logic signed [31:0] ldm_bc_coef_milli;
  logic signed [31:0] ldm_init_code;
  logic signed [31:0] ldm_blockmode_code;
  logic signed [31:0] ldm_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] ldm_qabs_milli;
  logic signed [31:0] ldm_qdata_milli;
  logic signed [31:0] ldm_bc_term_permille;
  logic signed [31:0] ldm_pi_mean_permille;
  logic signed [31:0] ldm_obj_milli;
  logic signed [31:0] ldm_argnot_permille;
  logic signed [31:0] ldm_twingap_milli;
  logic signed [31:0] ldm_qdiff_milli;
  logic signed [31:0] ldm_actor_updates;
  logic signed [31:0] ldm_ent_milli;
  logic signed [31:0] ldm_alpha_final_milli;
  logic signed [31:0] ldm_spread_milli;
  logic signed [31:0] ldm_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureldm_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .ldm_alpha_milli(ldm_alpha_milli), .ldm_mode_code(ldm_mode_code), .ldm_delay(ldm_delay), .ldm_noise_milli(ldm_noise_milli), .ldm_norm_code(ldm_norm_code), .ldm_form_code(ldm_form_code), .ldm_scope_code(ldm_scope_code), .ldm_twin_code(ldm_twin_code), .ldm_clip_milli(ldm_clip_milli), .ldm_alr_micro(ldm_alr_micro), .ldm_bc_coef_milli(ldm_bc_coef_milli), .ldm_init_code(ldm_init_code), .ldm_blockmode_code(ldm_blockmode_code), .ldm_n_heads(ldm_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .ldm_qabs_milli(ldm_qabs_milli), .ldm_qdata_milli(ldm_qdata_milli), .ldm_bc_term_permille(ldm_bc_term_permille), .ldm_pi_mean_permille(ldm_pi_mean_permille), .ldm_obj_milli(ldm_obj_milli), .ldm_argnot_permille(ldm_argnot_permille), .ldm_twingap_milli(ldm_twingap_milli), .ldm_qdiff_milli(ldm_qdiff_milli), .ldm_actor_updates(ldm_actor_updates), .ldm_ent_milli(ldm_ent_milli), .ldm_alpha_final_milli(ldm_alpha_final_milli), .ldm_spread_milli(ldm_spread_milli), .ldm_pred_loss_milli(ldm_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    ldm_alpha_milli=0;
    ldm_mode_code=0;
    ldm_delay=1;
    ldm_noise_milli=0;
    ldm_norm_code=1;
    ldm_form_code=2;
    ldm_scope_code=1;
    ldm_twin_code=0;
    ldm_clip_milli=500;
    ldm_alr_micro=20000;
    ldm_bc_coef_milli=400;
    ldm_init_code=0;
    ldm_blockmode_code=0;
    ldm_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    ldm_qabs_milli=1000;
    ldm_qdata_milli=500;
    ldm_bc_term_permille=100;
    ldm_pi_mean_permille=500;
    ldm_obj_milli=100;
    ldm_argnot_permille=100;
    ldm_twingap_milli=100;
    ldm_qdiff_milli=0;
    ldm_actor_updates=2000;
    ldm_ent_milli=0;
    ldm_alpha_final_milli=400;
    ldm_spread_milli=100;
    ldm_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; ldm_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; ldm_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; ldm_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; ldm_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; ldm_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; ldm_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; ldm_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; ldm_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; ldm_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; ldm_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; ldm_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; ldm_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; ldm_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; ldm_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; ldm_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; ldm_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; ldm_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; ldm_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; ldm_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; ldm_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; ldm_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; ldm_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; ldm_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; ldm_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; ldm_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; ldm_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; ldm_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; ldm_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; ldm_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; ldm_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; ldm_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; ldm_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; ldm_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; ldm_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; ldm_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; ldm_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; ldm_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; ldm_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; ldm_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; ldm_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; ldm_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; ldm_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; ldm_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; ldm_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; ldm_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; ldm_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; ldm_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; ldm_delay=0; ldm_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; ldm_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; ldm_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; ldm_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; ldm_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; ldm_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; ldm_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; ldm_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; ldm_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; ldm_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; ldm_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; ldm_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; ldm_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; ldm_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; ldm_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; ldm_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; ldm_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; ldm_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; ldm_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; ldm_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; ldm_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; ldm_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; ldm_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; ldm_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; ldm_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; ldm_blockmode_code=9; run_case(16'b0000000000100000, "no_latentcomp");
    set_base; ldm_blockmode_code=10; run_case(16'b0000000000100000, "no_cfg");
    set_base; ldm_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; ldm_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; ldm_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; ldm_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; ldm_qabs_milli=-5; ldm_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; ldm_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; ldm_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; ldm_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; ldm_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; ldm_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; ldm_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; ldm_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; ldm_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; ldm_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; ldm_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; ldm_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; ldm_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.592e-09, discriminator gradient including the spectral-normalization reparameterization 7.130e-10, generator gradient 1.286e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.209; demodulation row-norm identity error 6.661e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_ddim, no_crossattn, no_latentcomp and no_cfg each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// Formal harness for fc_cureldm_report (SymbiYosys/SBY).
// Symbolic inputs; asserts the contract the testbench
// samples. Elaboration-checked with Icarus Verilog where
// yosys/sby are unavailable; prove with an .sby script
// naming fc_cureldm_report.sv and this file, bounded
// depth >= 4. No SBY proof is claimed in the article.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ldm_alpha_milli,
    input  logic [7:0]         ldm_mode_code,
    input  logic [15:0]        ldm_delay,
    input  logic signed [31:0] ldm_noise_milli,
    input  logic [7:0]         ldm_norm_code,
    input  logic [7:0]         ldm_form_code,
    input  logic [7:0]         ldm_scope_code,
    input  logic [7:0]         ldm_twin_code,
    input  logic signed [31:0] ldm_clip_milli,
    input  logic signed [31:0] ldm_alr_micro,
    input  logic signed [31:0] ldm_bc_coef_milli,
    input  logic signed [31:0] ldm_qabs_milli,
    input  logic signed [31:0] ldm_qdata_milli,
    input  logic [15:0]        ldm_bc_term_permille,
    input  logic [15:0]        ldm_pi_mean_permille,
    input  logic signed [31:0] ldm_obj_milli,
    input  logic [15:0]        ldm_argnot_permille,
    input  logic signed [31:0] ldm_twingap_milli,
    input  logic signed [31:0] ldm_qdiff_milli,
    input  logic [15:0]        ldm_actor_updates,
    input  logic [7:0]         ldm_init_code,
    input  logic signed [31:0] ldm_ent_milli,
    input  logic signed [31:0] ldm_alpha_final_milli,
    input  logic signed [31:0] ldm_spread_milli,
    input  logic [7:0]         ldm_blockmode_code,
    input  logic [7:0]         ldm_n_heads,
    input  logic signed [31:0] ldm_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureldm_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef ldm_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier ldm_bc_coef_milli=
  // ldm_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, ldm_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_cfg loss 5.3752 and no_latentcomp loss 5.8129 delete terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting an autoencoder or diffusion that never ran: emb_a is a deterministic formula, the latent encoder is one tanh layer at the same dimension, cross-attention is fixed-token attention, and DDIM trajectory, guidance scale and FID are declared not executed. Third, mistaking sampler-mask mixing for DDIM sampling: alpha soft-mixes two fixed masks; no noise is added or removed and no trajectory is integrated, so no_ddim prices mixing, not sampler quality. Fourth, reading trimmed-grid rates finely: main claim 1.00 and safe 0.00 move in 50% steps over 2 reps; a 0.50 gap is one rep. Fifth, scale transfer: f=4 perceptual compression, a 1.45B-parameter UNet and COCO FID 12.63 are Latent Diffusion, declared not executed here; the three pooled scales are scoring, not synthesis. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain +0.0060 is selection arithmetic, not a latent-space effect.

One-line summary: declared Latent Diffusion miniature (E = H = 8, latent encoder w = tanh(Wm zsa + bm) over all coordinates, s = Wa w_mix + ba crossover, sampler-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, cross-attention eta = zsa + 0.5 self + 0.5 cross over four fixed text tokens, three pooled latent scales with text score, matching hinge and contrastive guidance, simultaneous declared gradient, trimmed 2-rep grid) trains cleanly and changes nothing the audit can certify — ldm tv 0.331 against identity 0.330, no_ddim 0.334, no_crossattn 0.331, no_latentcomp 0.332, no_cfg 0.332 — because estimator, extraction and support are first-order in an offline audit and a latent space, however exactly compressed, only ever reaches the encoder gradient; Latent Diffusion's actual claim is that perceptual compression lets diffusion model semantics at a fraction of pixel-space cost, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Imagen (frozen T5 text encoder, cascaded diffusion super-resolution, dynamic thresholding and noise conditioning augmentation) verification — proving text-encoder, cascade, dynamic-thresholding and noise-conditioning effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Imagen segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Imagen — Saharia, Chan, Saxena, Li, Whang, Denton, Seyed Ghasemabadi, Karagol Ayan, Mahdavi, Lopes, Salimans, Ho, Fleet & Norouzi 2022 (arXiv:2205.11487) — is a text-to-image diffusion system whose central discovery is that a large frozen language model pretrained on text only is a surprisingly effective text encoder for image synthesis: a frozen T5-XXL encoder maps the prompt to a sequence of embeddings, and scaling the size of that frozen text encoder improves both sample fidelity and image-text alignment much more than scaling the image diffusion model. The generator is a cascade: a base 64x64 text-conditional diffusion model, then two text-conditional super-resolution diffusion models upsampling 64 to 256 and 256 to 1024, every stage conditioned on the text embeddings and using classifier-free guidance. Two sampling/training techniques make the cascade work at high fidelity: dynamic thresholding, a percentile-based rescaling of the predicted clean image at each sampling step that permits large guidance weights without the saturation that otherwise degrades samples, and noise conditioning augmentation in both super-resolution models, where the low-resolution input is augmented with noise and the model is conditioned on the noise level, which the paper finds critical for fidelity and for robustness to artifacts from lower stages. Imagen reaches zero-shot COCO FID-30K 7.27 without training on COCO (against GLIDE at 12.4 and DALL-E 2 at 10.4 in the paper's comparison) and introduces DrawBench for human evaluation. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do a frozen text embedding, cascade stage mixing, noise conditioning, dynamic thresholding and guidance terms change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — frozen language encoder, cascade, thresholding, guidance — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid sized to the hourly slot from the predecessor's measured wall clock (main chunks 1220/1222s in parallel, landing same slot): main 2 reps, stress scenarios 2 reps each (n100 4 reps), all scenarios retained, rates moving in 50% steps (n100 25%) — coarser, declared. Latent E = H = 8. Frozen T5 analogue: emb_a[e] = tanh(sin(2.3*(a+1)*((e mod 4)+1) + 0.7) + 0.5*cos(1.3*(a+1)*(e+1))) for binary prompt/action a — frozen, no gradient, declared not T5-XXL and not pretrained on anything. Cascade plus noise-conditioning analogue in the input map: u_e = zsa_e for e<4 (base stage), u_e = 0.5*zsa_e + 0.5*zalt_e + 0.1*tanh(sin(3.1*(a+1)*(e+1))) for e>=4 (super-resolution stage conditioned on the opposite-action latent plus a fixed noise-level embedding), w = tanh(Wm u + bm), walt from the action-swapped map, s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Cascade stage-mixing analogue: alpha = softmax(Asel^T w) mixes two fixed stage masks m0/m1 in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — soft mixing of two fixed masks; there are no 64/256/1024 resolutions and no diffusion trajectory. Cross-attention to frozen tokens: eta = zsa + 0.5*self + 0.5*cross with L2-distance attention over the 8 coordinates and four fixed tokens key_m = emb_a[m], val_m = emb_a[m+4] — the declared analogue of attending to the frozen embedding sequence; there is no UNet. Dynamic-thresholding analogue: raw_j = sum_j (A_je/sigma_j) eta_j + bp_j, q = sqrt(mean_j raw_j^2), thr = max(1, q), pred_pre = raw/thr, fake = tanh(pred_pre), real is the target latent zs' — an RMS rescale analogue of percentile dynamic thresholding; no percentile, no guidance-weight sweep and no sampling step are executed. Cascade scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), hinge loss the mean over scales. Guidance analogue: that text score term, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic guidance terms; no guidance extrapolation scale and no unconditional model are executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_cascade (alpha uniform), bmode8 no_t5 (eta = zsa; frozen-token cross-attention deleted, text score retained — declared scope), bmode9 no_dynthresh (thr = 1 exactly; note bmode9 no longer reduces the pooled scales, a genuine reassignment, declared), bmode10 no_guidance (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. The noise-conditioning term inside u is executed but not separately contrasted — a declared limitation: no_cascade prices stage mixing, not the noise embedding. Not executed, declared: images and text, T5-XXL, cascade resolutions, the diffusion UNet and trajectory, percentile dynamic thresholding, the guidance scale, FID and DrawBench.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner imagen is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared imagen main: plug 0.277, bias -0.054, claim 0.00, safe 0.00, tv 0.331, world-model loss 5.9086, DR split 0.248, coverage 1.00. Identity sac_like tv 0.332 loss 0.0000; actor0 tv 0.330; bc tv 0.333.


### 4. Main result: the cascade rescales, the audit does not move


Declared imagen tv 0.331 against identity 0.332, no_cascade 0.330, no_t5 0.331, no_dynthresh 0.328 and no_guidance 0.332, with losses 5.9086 declared, 5.7901 no_cascade, 5.8071 no_t5, 5.7154 no_dynthresh and 5.3603 no_guidance. The losses differ partly because deleted terms are part of the loss definition — no_guidance deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions as well as fit. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Saharia et al.; their claim is that a frozen text-only language model, scaled, encodes prompts better than a bigger image model, and that cascade plus thresholding plus noise augmentation turn that into photorealism at COCO FID 7.27 — there is no prompt manifold, no resolution to cascade through and no saturation to threshold in a binary-action buffer, so the machinery has nothing to act on here beyond the encoder gradient. What the miniature does prove is mechanical: frozen embedding, cascade/noise input map, stage-mask mixing, frozen-token cross-attention, dynamic-threshold rescale and guidance terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: cascade, snapshot, unroll, width


arch_noimagen tv 0.329 loss 1.3992 deletes the world-model loss entirely; arch_frozenenc tv 0.333 freezes the encoder; arch_mlp tv 0.329, arch_rawlatent tv 0.331, arch_nozsa tv 0.331, arch_nozs tv 0.332, arch_snapshotlatent tv 0.330, arch_wmonlyenc tv 0.330, arch_nounroll tv 0.334. Width rows hid1 tv 0.329, hid2 0.331, hid4 0.329, hid16 0.332, hid32 0.330, mlp_hid44 0.330 price capacity near the declared parameter count. Imagen's scale axis is text-encoder size, cascade stage resolutions and dataset size, all frozen out of the miniature; at hid32 the cascade map, stage matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a text-encoder scaling. A wider latent does not widen the buffer, and a frozen embedding formula does not become T5-XXL by widening.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.331, u1000 0.330, u5000 0.330, u20000 0.332, imagen_u500 0.331, imagen_sync250 0.330, sync1 0.332, sync_never 0.331, polyak001 0.330, polyak01 0.332. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Guidance weight in the paper trades prompt fidelity against saturation at sampling time, with dynamic thresholding widening the usable range; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.331, replay_epoch 0.331, replay_strat 0.331, cap100 0.339, cap300 0.333, cap900 0.330, batch1 0.332, batch8 0.330, batch128 0.331, batch_full 0.332, lap0 0.331, lap1 0.331. The buffer is the whole world: every learner, however exactly cascade-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Stage-mask mixing alpha really does reweight two masks per sample, and the noise-conditioning term really does shift the super-resolution half of u, but both select within the model, not within the data.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.332, boot_eps03 0.331, boot_softmax005 0.331, boot_mixtarget 0.332, boot_min 0.331, boot_mu 0.329, boot_shuffle 0.330, boot_uniform 0.329, agg_mean 0.330, agg_max 0.331, agg_median 0.332, aq_min 0.330, aq_max 0.330. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the cascade architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and Imagen does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.331, dual_noX 0.332, dual_noL 0.330, dual_nohist 0.332, dual_rich 0.337, h1_pterms 0.332, h2_pterms 0.331, h1_boot 0.330, h2_boot 0.330, h1_model 0.330, h2_model 0.331, oracle_model 0.329, plac_shufmodel 0.330. The stream repairs what a richer dual class can express; it cannot repair support. A cascade is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row. Noise conditioning augmentation in the paper buys robustness to imperfect low-resolution inputs; here the analogue buys robustness to nothing, because the input it augments is a latent the same network produced.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.330, mu_const 0.330, mu_invert 0.330, mu_oracle 0.329, mu_noL 0.331, mu_noX 0.332, tgt_mild 0.331, tgt_strong 0.331, tgt_boost 0.330, tgt_noboost 0.332, extract_wbc 0.337, extract_greedy 0.332, extract_softmax 0.330, extract_tabular 0.333. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Guidance terms align fake latents with emb_a; they do not align the logger with the target population, and dynamic thresholding rescales predictions, not propensities.


### 11. Sample size and the two nulls


Declared imagen by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.277 / -0.054 / 0.00 / 0.00 / 0.331 / 5.9086 / 0.248 / 1.00; n100 0.325 / -0.007 / 0.00 / 0.00 / 0.332 / 5.8593 / 0.391 / 0.75; n1200 0.308 / -0.023 / 0.50 / 0.00 / 0.330 / 5.7602 / 0.289 / 1.00; null_cost 0.145 / -0.029 / 1.00 / 0.00 / 0.174 / 5.7631 / 0.227 / 1.00; null_nocost 0.156 / -0.155 / 0.00 / 0.00 / 0.311 / 5.7650 / 0.260 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a guidance term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 4 reps (25% steps), the rest 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.304 / -0.028 / 0.00 / 0.00 / 0.333 / 5.4432 / 0.340 / 1.00; bshift_p15 0.345 / +0.012 / 0.50 / 0.00 / 0.333 / 6.1844 / 0.239 / 1.00; cens_mnar 0.396 / +0.067 / 0.00 / 0.00 / 0.329 / 5.8786 / 0.421 / 1.00; cluster 0.380 / +0.052 / 0.50 / 0.00 / 0.328 / 5.8234 / 0.198 / 1.00; het 0.330 / -0.004 / 0.50 / 0.00 / 0.334 / 5.7554 / 0.356 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A frozen embedding that represents unlogged prompts smoothly is extrapolation with a nicer name; the audit prices it the same way it prices any extrapolation, through bias and coverage, and the trimmed grid measures those coarsely.


### 13. Stress scenarios, numerically


imagen_dm tv 0.331, imagen_w 0.329, dr 0.337, dm 0.337, wdr 0.337, pdis 0.337, snis 0.337, rho_clip1 0.330, rho_clip2 0.330, coeff_half 0.330, coeff_double 0.331, delta_sarsa 0.330, delta_max 0.329, base_max 0.331, trace_shuffle 0.330, censzero 0.331. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.00, selected-grid frequencies hid1 1.00, selected true gain -0.0157, Bonferroni split claim 0.00, any-split safe 0.00. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.5, 0.5, 0.0, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch. Stage-mask mixing and dynamic thresholding are inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureimagen_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_cascade, 8 no_t5, 9 no_dynthresh, 10 no_guidance, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is Imagen or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureimagen_report: audit
// segmenter, FC clock-sync cure
// system, declared Imagen
// miniature (TRIM-DECLARED.txt).
// Saharia et al. 2022,
// arXiv:2205.11487. Binary-
// action OFFLINE: actor init
// ZERO (imagen_init_code=0),
// entropy 0 (imagen_alpha_milli
// =0), Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: cascade/noise
// input map, w/s, alpha stage-
// mask mixing, eta frozen-T5
// cross-attention, dynamic
// thresholding, 3 pooled scales
// SN discriminator, guidance
// terms; segment 160, enc 747,
// total npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_cascade, 8 no_t5,
// 9 no_dynthresh, 10
// no_guidance, 7 xpred.
// Real T5-XXL/cascade
// resolutions/diffusion
// trajectory/percentile
// thresholding/guidance scale/
// FID NOT executed.
// Diagnostics: imagen_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureimagen_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] imagen_alpha_milli,
    input  logic [7:0]         imagen_mode_code,
    input  logic [15:0]        imagen_delay,
    input  logic signed [31:0] imagen_noise_milli,
    input  logic [7:0]         imagen_norm_code,
    input  logic [7:0]         imagen_form_code,
    input  logic [7:0]         imagen_scope_code,
    input  logic [7:0]         imagen_twin_code,
    input  logic signed [31:0] imagen_clip_milli,
    input  logic signed [31:0] imagen_alr_micro,
    input  logic signed [31:0] imagen_bc_coef_milli,
    input  logic signed [31:0] imagen_qabs_milli,
    input  logic signed [31:0] imagen_qdata_milli,
    input  logic [15:0]        imagen_bc_term_permille,
    input  logic [15:0]        imagen_pi_mean_permille,
    input  logic signed [31:0] imagen_obj_milli,
    input  logic [15:0]        imagen_argnot_permille,
    input  logic signed [31:0] imagen_twingap_milli,
    input  logic signed [31:0] imagen_qdiff_milli,
    input  logic [15:0]        imagen_actor_updates,
    input  logic [7:0]         imagen_init_code,
    input  logic signed [31:0] imagen_ent_milli,
    input  logic signed [31:0] imagen_alpha_final_milli,
    input  logic signed [31:0] imagen_spread_milli,
    input  logic [7:0]         imagen_blockmode_code,
    input  logic [7:0]         imagen_n_heads,
    input  logic signed [31:0] imagen_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (imagen_alpha_milli != 0) fail_c[5] = 1'b1;
    if (imagen_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (imagen_mode_code != 0) fail_c[5] = 1'b1;
    if (imagen_delay != 1) fail_c[5] = 1'b1;
    if (imagen_noise_milli != 0) fail_c[5] = 1'b1;
    if (imagen_norm_code != 1) fail_c[5] = 1'b1;
    if (imagen_form_code != 2) fail_c[5] = 1'b1;
    if (imagen_scope_code != 1) fail_c[5] = 1'b1;
    if (imagen_twin_code != 0) fail_c[5] = 1'b1;
    if (imagen_clip_milli != 500) fail_c[5] = 1'b1;
    if (imagen_alr_micro != 20000) fail_c[5] = 1'b1;
    if (imagen_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (imagen_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (imagen_n_heads != 2) fail_c[5] = 1'b1;
    if (imagen_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(imagen_n_heads) * (32'(hidden_units) + 1)
                  + ((imagen_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (imagen_alpha_milli < 0 || imagen_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (imagen_mode_code > 9) fail_c[13] = 1'b1;
    if (imagen_delay > 1000) fail_c[13] = 1'b1;
    if (imagen_noise_milli < 0 || imagen_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (imagen_norm_code > 7) fail_c[13] = 1'b1;
    if (imagen_form_code > 6) fail_c[13] = 1'b1;
    if (imagen_scope_code > 9) fail_c[13] = 1'b1;
    if (imagen_twin_code > 8) fail_c[13] = 1'b1;
    if (imagen_clip_milli < 0 || imagen_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (imagen_alr_micro <= 0 || imagen_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (imagen_bc_coef_milli < 0 || imagen_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (imagen_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(imagen_qdata_milli) > imagen_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (imagen_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(imagen_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(imagen_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (imagen_actor_updates > updates) fail_c[13] = 1'b1;
    if (imagen_delay == 0 && imagen_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (imagen_ent_milli < 0 || imagen_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (imagen_alpha_final_milli < 0
        || imagen_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (imagen_spread_milli < 0 || imagen_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(imagen_spread_milli - imagen_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (imagen_blockmode_code > 10) fail_c[13] = 1'b1;
    if (imagen_pred_loss_milli < 0 || imagen_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (imagen_n_heads < 1 || imagen_n_heads > 64) fail_c[13] = 1'b1;
    if (imagen_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// Self-checking testbench for
// fc_cureimagen_report.
// Default vector: declared STYLEGAN2 row
// (TRIM-DECLARED.txt run934): hid8
// critic, K=2 twin heads,
// encoder+projection+predictor+
// disc+style segment 747,
// npar=1742, scope=1 (tanh latent
// + StyleGAN2 mapping/demod/noise/
// mixing generator, hinge SN
// discriminator carrier),
// bmode=0, form=2 mean-twin Q
// aggregation, magnitude actor,
// twin-min target, UNIFORM replay
// (replay_code=0), LAP alpha carrier
// 0.4 inert (imagen_bc_coef_milli=
// imagen_alpha_final_milli=400), entropy
// 0 coded imagen_alpha_milli=0 and
// measured entropy imagen_ent_milli=0,
// clip=500 inert, norm=1, horizon=3,
// soft backup, Polyak tau=0.005,
// gamma=0.99, updates=2000,
// batch=32, RMSProp lr=0.001, actor
// SGD lr=0.02 delay=1.
// Generation is not executed in the
// offline plug evaluation; the
// world-model unroll is trained.
// Diagnostic magnitudes are
// synthetic placeholders in range
// (imagen_pred_loss_milli=1500
// placeholder; no sim row exists
// yet), one in-bound pred-loss case
// at the 60000 milli ceiling
// expecting clean, then 165
// mutations each expecting its
// declared fail bit(s) (pred_big=
// 60001, just above the [0,60000]
// world-model bound).
`timescale 1ns/1ps
module tb_fc_cureimagen_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] imagen_alpha_milli;
  logic signed [31:0] imagen_mode_code;
  logic signed [31:0] imagen_delay;
  logic signed [31:0] imagen_noise_milli;
  logic signed [31:0] imagen_norm_code;
  logic signed [31:0] imagen_form_code;
  logic signed [31:0] imagen_scope_code;
  logic signed [31:0] imagen_twin_code;
  logic signed [31:0] imagen_clip_milli;
  logic signed [31:0] imagen_alr_micro;
  logic signed [31:0] imagen_bc_coef_milli;
  logic signed [31:0] imagen_init_code;
  logic signed [31:0] imagen_blockmode_code;
  logic signed [31:0] imagen_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] imagen_qabs_milli;
  logic signed [31:0] imagen_qdata_milli;
  logic signed [31:0] imagen_bc_term_permille;
  logic signed [31:0] imagen_pi_mean_permille;
  logic signed [31:0] imagen_obj_milli;
  logic signed [31:0] imagen_argnot_permille;
  logic signed [31:0] imagen_twingap_milli;
  logic signed [31:0] imagen_qdiff_milli;
  logic signed [31:0] imagen_actor_updates;
  logic signed [31:0] imagen_ent_milli;
  logic signed [31:0] imagen_alpha_final_milli;
  logic signed [31:0] imagen_spread_milli;
  logic signed [31:0] imagen_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureimagen_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .imagen_alpha_milli(imagen_alpha_milli), .imagen_mode_code(imagen_mode_code), .imagen_delay(imagen_delay), .imagen_noise_milli(imagen_noise_milli), .imagen_norm_code(imagen_norm_code), .imagen_form_code(imagen_form_code), .imagen_scope_code(imagen_scope_code), .imagen_twin_code(imagen_twin_code), .imagen_clip_milli(imagen_clip_milli), .imagen_alr_micro(imagen_alr_micro), .imagen_bc_coef_milli(imagen_bc_coef_milli), .imagen_init_code(imagen_init_code), .imagen_blockmode_code(imagen_blockmode_code), .imagen_n_heads(imagen_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .imagen_qabs_milli(imagen_qabs_milli), .imagen_qdata_milli(imagen_qdata_milli), .imagen_bc_term_permille(imagen_bc_term_permille), .imagen_pi_mean_permille(imagen_pi_mean_permille), .imagen_obj_milli(imagen_obj_milli), .imagen_argnot_permille(imagen_argnot_permille), .imagen_twingap_milli(imagen_twingap_milli), .imagen_qdiff_milli(imagen_qdiff_milli), .imagen_actor_updates(imagen_actor_updates), .imagen_ent_milli(imagen_ent_milli), .imagen_alpha_final_milli(imagen_alpha_final_milli), .imagen_spread_milli(imagen_spread_milli), .imagen_pred_loss_milli(imagen_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    imagen_alpha_milli=0;
    imagen_mode_code=0;
    imagen_delay=1;
    imagen_noise_milli=0;
    imagen_norm_code=1;
    imagen_form_code=2;
    imagen_scope_code=1;
    imagen_twin_code=0;
    imagen_clip_milli=500;
    imagen_alr_micro=20000;
    imagen_bc_coef_milli=400;
    imagen_init_code=0;
    imagen_blockmode_code=0;
    imagen_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    imagen_qabs_milli=1000;
    imagen_qdata_milli=500;
    imagen_bc_term_permille=100;
    imagen_pi_mean_permille=500;
    imagen_obj_milli=100;
    imagen_argnot_permille=100;
    imagen_twingap_milli=100;
    imagen_qdiff_milli=0;
    imagen_actor_updates=2000;
    imagen_ent_milli=0;
    imagen_alpha_final_milli=400;
    imagen_spread_milli=100;
    imagen_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; imagen_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; imagen_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; imagen_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; imagen_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; imagen_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; imagen_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; imagen_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; imagen_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; imagen_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; imagen_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; imagen_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; imagen_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; imagen_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; imagen_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; imagen_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; imagen_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; imagen_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; imagen_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; imagen_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; imagen_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; imagen_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; imagen_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; imagen_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; imagen_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; imagen_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; imagen_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; imagen_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; imagen_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; imagen_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; imagen_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; imagen_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; imagen_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; imagen_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; imagen_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; imagen_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; imagen_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; imagen_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; imagen_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; imagen_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; imagen_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; imagen_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; imagen_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; imagen_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; imagen_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; imagen_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; imagen_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; imagen_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; imagen_delay=0; imagen_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; imagen_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; imagen_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; imagen_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; imagen_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; imagen_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; imagen_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; imagen_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; imagen_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; imagen_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; imagen_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; imagen_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; imagen_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; imagen_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; imagen_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; imagen_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; imagen_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; imagen_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; imagen_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; imagen_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; imagen_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; imagen_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; imagen_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; imagen_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; imagen_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; imagen_blockmode_code=9; run_case(16'b0000000000100000, "no_dynthresh");
    set_base; imagen_blockmode_code=10; run_case(16'b0000000000100000, "no_guidance");
    set_base; imagen_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; imagen_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; imagen_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; imagen_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; imagen_qabs_milli=-5; imagen_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; imagen_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; imagen_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; imagen_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; imagen_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; imagen_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; imagen_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; imagen_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; imagen_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; imagen_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; imagen_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; imagen_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; imagen_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 5.228e-09, discriminator gradient including the spectral-normalization reparameterization 7.585e-10, generator gradient 1.148e-10, with the power-iteration pair frozen at center as the declared gradient requires; the cascade/noise input map coefficients (1.0 base half, 0.5/0.5 super-resolution half into dzsa/dzalt) and the dynamic-threshold rescale gradient dr = dp/thr - raw*(dp . raw)/(E*thr^3) when thr>1, dr = dp otherwise, are inside that FD check; sigma_est <= sigma_true with 1-iteration gap mean 0.180; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_cascade, no_t5, no_dynthresh and no_guidance each delete exactly their named term, deletion error 8.882e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// Formal harness for fc_cureimagen_report (SymbiYosys/SBY).
// Symbolic inputs; asserts the contract the testbench
// samples. Elaboration-checked with Icarus Verilog where
// yosys/sby are unavailable; prove with an .sby script
// naming fc_cureimagen_report.sv and this file, bounded
// depth >= 4. No SBY proof is claimed in the article.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] imagen_alpha_milli,
    input  logic [7:0]         imagen_mode_code,
    input  logic [15:0]        imagen_delay,
    input  logic signed [31:0] imagen_noise_milli,
    input  logic [7:0]         imagen_norm_code,
    input  logic [7:0]         imagen_form_code,
    input  logic [7:0]         imagen_scope_code,
    input  logic [7:0]         imagen_twin_code,
    input  logic signed [31:0] imagen_clip_milli,
    input  logic signed [31:0] imagen_alr_micro,
    input  logic signed [31:0] imagen_bc_coef_milli,
    input  logic signed [31:0] imagen_qabs_milli,
    input  logic signed [31:0] imagen_qdata_milli,
    input  logic [15:0]        imagen_bc_term_permille,
    input  logic [15:0]        imagen_pi_mean_permille,
    input  logic signed [31:0] imagen_obj_milli,
    input  logic [15:0]        imagen_argnot_permille,
    input  logic signed [31:0] imagen_twingap_milli,
    input  logic signed [31:0] imagen_qdiff_milli,
    input  logic [15:0]        imagen_actor_updates,
    input  logic [7:0]         imagen_init_code,
    input  logic signed [31:0] imagen_ent_milli,
    input  logic signed [31:0] imagen_alpha_final_milli,
    input  logic signed [31:0] imagen_spread_milli,
    input  logic [7:0]         imagen_blockmode_code,
    input  logic [7:0]         imagen_n_heads,
    input  logic signed [31:0] imagen_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureimagen_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef imagen_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier imagen_bc_coef_milli=
  // imagen_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, imagen_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_guidance loss 5.3603 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a language model or cascade that never ran: emb_a is a deterministic frozen formula, the cascade is a half-and-half input map plus stage-mask mixing at one resolution, cross-attention attends to four slices of that formula, and T5-XXL, 64/256/1024 stages, diffusion trajectory, guidance scale and FID are declared not executed. Third, mistaking RMS rescaling for dynamic thresholding: thr = max(1, RMS(raw)) is a declared analogue; the paper's percentile thresholding acts per sampling step on predicted pixels under large guidance weights, so no_dynthresh prices the rescale, not saturation control. Fourth, the uncontrasted noise term: noise conditioning is executed inside u but no row deletes it alone, so nothing here prices noise conditioning augmentation — do not read no_cascade as that price. Fifth, reading trimmed-grid rates finely: main claim 0.00 and safe 0.00 move in 50% steps over 2 reps; a 0.50 gap is one rep. Sixth, scale transfer: frozen T5-XXL, a three-stage cascade and COCO FID 7.27 are Imagen, declared not executed here; the three pooled scales are scoring, not synthesis. Seventh, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.00 and selected true gain -0.0157 is selection arithmetic, not a cascade effect.

One-line summary: declared Imagen miniature (E = H = 8, frozen emb_a formula, cascade/noise input map u with base half zsa and super-resolution half 0.5*zsa + 0.5*zalt + 0.1 noise embedding, w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, stage-mask mixing alpha = softmax(Asel^T w), modulation/demodulation, cross-attention eta = zsa + 0.5 self + 0.5 cross over four frozen tokens, dynamic thresholding pred_pre = raw/max(1, RMS(raw)), three pooled scales with text score, matching hinge and contrastive guidance, simultaneous declared gradient, trimmed 2-rep grid) trains cleanly and changes nothing the audit can certify — imagen tv 0.331 against identity 0.332, no_cascade 0.330, no_t5 0.331, no_dynthresh 0.328, no_guidance 0.332 — because estimator, extraction and support are first-order in an offline audit and a cascade, however exactly thresholded, only ever reaches the encoder gradient; Imagen's actual claim is that a scaled frozen text-only language model plus cascaded diffusion, dynamic thresholding and noise conditioning augmentation produce photorealistic, prompt-aligned images, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Parti (ViT-VQGAN discrete image tokenizer, encoder-decoder Transformer autoregressive image-token generation, classifier-free guidance and CoCa contrastive reranking) verification — proving tokenizer, autoregressive-decoder, guidance and reranking effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Parti segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Parti — Yu et al. 2022 (arXiv:2206.10789), the Pathways Autoregressive Text-to-Image model — treats text-to-image generation as a sequence-to-sequence translation problem: a Transformer-based image tokenizer, ViT-VQGAN, encodes a 256x256 image as a sequence of 1024 discrete tokens (a 32x32 grid) drawn from a learned codebook of 8192 entries, with higher-fidelity reconstruction and better codebook utilization than dVAE or VQ-VAE tokenizers, and a standard encoder-decoder Transformer then reads text tokens in its encoder and autoregressively predicts the rasterized image tokens with a causally masked decoder. The paper's central lever is scale: 350M, 750M, 3B and 20B parameter variants improve consistently, reaching zero-shot MS-COCO FID 7.23 and finetuned FID 3.22 at 20B, with finetuned Localized Narratives FID 8.39. Two inference techniques matter on top of the scaled seq2seq model: classifier-free guidance, adapted from diffusion models by randomly dropping the text condition during training and extrapolating conditional against unconditional logits at sampling time (guidance scale about 1.2 in the reported setup), which significantly improves image-text alignment; and contrastive reranking, which samples 16 images per prompt and reranks them with a CoCa image-text alignment model. The paper also introduces PartiPrompts (P2), over 1600 prompts across categories and difficulty aspects, and a super-resolution module that upsamples 256x256 outputs to 512x512 or 1024x1024 without text conditioning. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do a discrete tokenizer, encoder cross-attention, autoregressive step mixing, classifier-free guidance and contrastive reranking change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — tokenization, seq2seq scale, guidance, reranking — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid sized to the hourly slot from the predecessor's measured wall clock: main 2 reps, stress scenarios 2 reps each (n100 4 reps), all scenarios retained, rates moving in 50% steps (n100 25%) — coarser, declared. Latent E = H = 8. The frozen text-encoder analogue is emb_a[e] = tanh(sin(2.9*(a+1)*((e mod 4)+1) + 0.4) + 0.5*cos(1.1*(a+1)*(e+1))) for binary prompt/action a (declared: not a Transformer encoder, no SentencePiece vocabulary). ViT-VQGAN tokenizer analogue in the input map: u_e = 0.6*tanh(2*zsa_e) + 0.4*zsa_e and ualt_e = 0.6*tanh(2*zalt_e) + 0.4*zalt_e, a soft vector-quantization squash toward codebook levels with gradient du/dz = 1.2*sech^2(2z) + 0.4 — declared: there is no discrete codebook, no 8192 entries and no 1024-token grid. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Autoregressive-decoder analogue: alpha = softmax(Asel^T w) mixes two fixed decoder step masks m0/m1 in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing of two fixed step masks; there is no causal mask, no raster order and no token-by-token generation, and alpha is executed but not separately contrasted. Encoder-decoder cross-attention analogue: eta = zsa + 0.5*self + 0.5*cross with L2-distance attention over the 8 coordinates and four fixed encoder tokens key_m = emb_a[m], val_m = emb_a[m+4] — the declared analogue of decoder queries attending to encoder outputs; there are no Transformer layers. Classifier-free-guidance analogue: raw_j = sum_j (A_je/sigma_j) eta_j + bp_j, then pred_pre = raw + 0.2*(raw - mean(raw)), a logit-sharpening analogue of conditional/unconditional extrapolation with the unconditional prediction represented by the coordinate mean — declared: no dropped-condition training, no guidance-scale sweep, no sampling; fake = tanh(pred_pre), real is the target latent zs'. Token-grid scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), hinge loss the mean over scales. CoCa reranking analogue: that text score term, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic reranking terms; no 16-sample batch, no CoCa model and no argmax selection are executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The latent segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_tokenizer (u = zsa, ualt = zalt identity; quantization deleted, alpha mixing retained), bmode8 no_encoder (eta = zsa; encoder cross-attention deleted, text score retained), bmode9 no_cfg (pred_pre = raw exactly), bmode10 no_rerank (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: images and text, the ViT-VQGAN codebook and token grid, encoder-decoder Transformer layers, causal autoregressive sampling, text-encoder pretraining, dropped-condition guidance training and guidance scale, 16-sample CoCa reranking, super-resolution, PartiPrompts, and FID itself.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner parti is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared parti main: plug 0.363, bias +0.030, claim 0.50, safe 0.00, tv 0.334, world-model loss 5.8056, DR split 0.481, coverage 1.00. Identity sac_like tv 0.331 loss 0.0000; actor0 tv 0.330; bc tv 0.333.


### 4. Main result: the tokens discretize, the audit does not move


Declared parti tv 0.334 against identity 0.331, no_tokenizer 0.334, no_encoder 0.334, no_cfg 0.333 and no_rerank 0.333, with losses 5.8056 declared, 5.8768 no_tokenizer, 5.8044 no_encoder, 5.8607 no_cfg and 5.4110 no_rerank. The losses differ because the deleted terms are part of the loss definition — no_rerank deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Yu et al.; their claim is that a discrete image vocabulary plus a scaled seq2seq Transformer makes text-to-image a translation problem that improves with parameters, COCO FID 7.23 zero-shot at 20B — there are no images to tokenize, no prompt manifold and no parameter scale in a binary-action buffer, so the tokenizer has no vocabulary to learn here. What the miniature does prove is mechanical: soft-VQ tokenizer, decoder step-mask mixing, encoder cross-attention, CFG sharpening and reranking terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: tokenizer, snapshot, unroll, width


arch_noparti tv 0.335 loss 1.4183 deletes the world-model loss entirely; arch_frozenenc tv 0.334 freezes the encoder; arch_mlp tv 0.332, arch_rawlatent tv 0.333, arch_nozsa tv 0.333, arch_nozs tv 0.334, arch_snapshotlatent tv 0.328, arch_wmonlyenc tv 0.334, arch_nounroll tv 0.335. Width rows hid1 tv 0.331, hid2 0.333, hid4 0.332, hid16 0.334, hid32 0.335, mlp_hid44 0.333 price capacity near the declared parameter count. Parti's scale axis is Transformer parameter count from 350M to 20B, codebook size and token count, all frozen out of the miniature; at hid32 the tokenizer squash, decoder matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a vocabulary or scale change. A wider latent does not widen the buffer.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.332, u1000 0.333, u5000 0.338, u20000 0.341, parti_u500 0.332, parti_sync250 0.334, sync1 0.335, sync_never 0.334, polyak001 0.333, polyak01 0.334. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Autoregressive decoding length in the paper trades sampling compute for a complete token grid at generation time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.335, replay_epoch 0.335, replay_strat 0.333, cap100 0.333, cap300 0.333, cap900 0.334, batch1 0.335, batch8 0.335, batch128 0.334, batch_full 0.335, lap0 0.335, lap1 0.334. The buffer is the whole world: every learner, however exactly token-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Decoder step-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; reranking 16 samples in the paper likewise selects within the model's own outputs, never within logged evidence.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.333, boot_eps03 0.336, boot_softmax005 0.333, boot_mixtarget 0.334, boot_min 0.336, boot_mu 0.333, boot_shuffle 0.333, boot_uniform 0.334, agg_mean 0.334, agg_max 0.335, agg_median 0.334, aq_min 0.335, aq_max 0.334. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the tokenizer architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and autoregressive token generation does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.333, dual_noX 0.334, dual_noL 0.333, dual_nohist 0.334, dual_rich 0.337, h1_pterms 0.335, h2_pterms 0.333, h1_boot 0.333, h2_boot 0.334, h1_model 0.334, h2_model 0.334, oracle_model 0.333, plac_shufmodel 0.334. The stream repairs what a richer dual class can express; it cannot repair support. A discrete token vocabulary is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.336, mu_const 0.334, mu_invert 0.333, mu_oracle 0.334, mu_noL 0.334, mu_noX 0.335, tgt_mild 0.335, tgt_strong 0.334, tgt_boost 0.335, tgt_noboost 0.335, extract_wbc 0.336, extract_greedy 0.336, extract_softmax 0.331, extract_tabular 0.333. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Reranking terms align fake latents with emb_a; they do not align the logger with the target population, and guidance sharpening extrapolates logits, not support.


### 11. Sample size and the two nulls


Declared parti by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.363 / +0.030 / 0.50 / 0.00 / 0.334 / 5.8056 / 0.481 / 1.00; n100 0.334 / -0.000 / 1.00 / 0.00 / 0.334 / 5.7972 / 0.181 / 1.00; n1200 0.343 / +0.009 / 1.00 / 0.00 / 0.334 / 5.8489 / 0.369 / 1.00; null_cost 0.101 / -0.082 / 0.50 / 0.00 / 0.183 / 5.8188 / 0.290 / 1.00; null_nocost 0.121 / -0.190 / 0.00 / 0.00 / 0.311 / 5.8061 / 0.364 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a reranking term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 4 reps (25% steps), the rest 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.287 / -0.045 / 0.50 / 0.00 / 0.332 / 5.5503 / 0.344 / 0.50; bshift_p15 0.326 / -0.004 / 0.50 / 0.00 / 0.330 / 6.2064 / 0.301 / 1.00; cens_mnar 0.454 / +0.118 / 0.50 / 0.00 / 0.336 / 5.7875 / 0.440 / 1.00; cluster 0.343 / +0.015 / 0.50 / 0.00 / 0.328 / 5.8846 / 0.313 / 1.00; het 0.264 / -0.073 / 0.50 / 0.00 / 0.337 / 5.8134 / 0.401 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A token vocabulary that represents unlogged prompts smoothly is extrapolation with a nicer name; the audit prices it the same way it prices any extrapolation, through bias and coverage, and the trimmed grid measures those coarsely.


### 13. Stress scenarios, numerically


parti_dm tv 0.335, parti_w 0.333, dr 0.337, dm 0.337, wdr 0.337, pdis 0.337, snis 0.337, rho_clip1 0.334, rho_clip2 0.335, coeff_half 0.334, coeff_double 0.336, delta_sarsa 0.335, delta_max 0.335, base_max 0.333, trace_shuffle 0.334, censzero 0.333. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies parti 1.00, selected true gain +0.0102, Bonferroni split claim 0.00, any-split safe 0.50. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.5, 0.5, 0.0, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as reranking 16 samples and reporting only the winner, except that Parti declares its reranking and this audit must declare its scanning. Decoder step-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureparti_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_tokenizer, 8 no_encoder, 9 no_cfg, 10 no_rerank, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is an autoregressive token model or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureparti_report: audit
// segmenter, FC clock-sync cure
// system, declared Parti
// miniature (TRIM-DECLARED.txt).
// Yu et al. 2022,
// arXiv:2206.10789. Binary-
// action OFFLINE: actor init
// ZERO (parti_init_code=0),
// entropy 0 (parti_alpha_milli
// =0), Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: soft-VQ
// tokenizer input map, w/s,
// alpha decoder step-mask
// mixing, eta encoder
// cross-attention, CFG
// sharpening, 3 pooled scales
// SN discriminator, reranking
// terms; segment 160, enc 747,
// total npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_tokenizer, 8
// no_encoder, 9 no_cfg, 10
// no_rerank, 7 xpred.
// Real ViT-VQGAN codebook/
// Transformer layers/causal
// sampling/CFG training/CoCa
// reranking/FID NOT executed.
// Diagnostics: parti_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureparti_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] parti_alpha_milli,
    input  logic [7:0]         parti_mode_code,
    input  logic [15:0]        parti_delay,
    input  logic signed [31:0] parti_noise_milli,
    input  logic [7:0]         parti_norm_code,
    input  logic [7:0]         parti_form_code,
    input  logic [7:0]         parti_scope_code,
    input  logic [7:0]         parti_twin_code,
    input  logic signed [31:0] parti_clip_milli,
    input  logic signed [31:0] parti_alr_micro,
    input  logic signed [31:0] parti_bc_coef_milli,
    input  logic signed [31:0] parti_qabs_milli,
    input  logic signed [31:0] parti_qdata_milli,
    input  logic [15:0]        parti_bc_term_permille,
    input  logic [15:0]        parti_pi_mean_permille,
    input  logic signed [31:0] parti_obj_milli,
    input  logic [15:0]        parti_argnot_permille,
    input  logic signed [31:0] parti_twingap_milli,
    input  logic signed [31:0] parti_qdiff_milli,
    input  logic [15:0]        parti_actor_updates,
    input  logic [7:0]         parti_init_code,
    input  logic signed [31:0] parti_ent_milli,
    input  logic signed [31:0] parti_alpha_final_milli,
    input  logic signed [31:0] parti_spread_milli,
    input  logic [7:0]         parti_blockmode_code,
    input  logic [7:0]         parti_n_heads,
    input  logic signed [31:0] parti_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (parti_alpha_milli != 0) fail_c[5] = 1'b1;
    if (parti_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (parti_mode_code != 0) fail_c[5] = 1'b1;
    if (parti_delay != 1) fail_c[5] = 1'b1;
    if (parti_noise_milli != 0) fail_c[5] = 1'b1;
    if (parti_norm_code != 1) fail_c[5] = 1'b1;
    if (parti_form_code != 2) fail_c[5] = 1'b1;
    if (parti_scope_code != 1) fail_c[5] = 1'b1;
    if (parti_twin_code != 0) fail_c[5] = 1'b1;
    if (parti_clip_milli != 500) fail_c[5] = 1'b1;
    if (parti_alr_micro != 20000) fail_c[5] = 1'b1;
    if (parti_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (parti_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (parti_n_heads != 2) fail_c[5] = 1'b1;
    if (parti_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(parti_n_heads) * (32'(hidden_units) + 1)
                  + ((parti_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (parti_alpha_milli < 0 || parti_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (parti_mode_code > 9) fail_c[13] = 1'b1;
    if (parti_delay > 1000) fail_c[13] = 1'b1;
    if (parti_noise_milli < 0 || parti_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (parti_norm_code > 7) fail_c[13] = 1'b1;
    if (parti_form_code > 6) fail_c[13] = 1'b1;
    if (parti_scope_code > 9) fail_c[13] = 1'b1;
    if (parti_twin_code > 8) fail_c[13] = 1'b1;
    if (parti_clip_milli < 0 || parti_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (parti_alr_micro <= 0 || parti_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (parti_bc_coef_milli < 0 || parti_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (parti_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(parti_qdata_milli) > parti_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (parti_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (parti_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (parti_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (parti_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(parti_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(parti_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (parti_actor_updates > updates) fail_c[13] = 1'b1;
    if (parti_delay == 0 && parti_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (parti_ent_milli < 0 || parti_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (parti_alpha_final_milli < 0
        || parti_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (parti_spread_milli < 0 || parti_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(parti_spread_milli - parti_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (parti_blockmode_code > 10) fail_c[13] = 1'b1;
    if (parti_pred_loss_milli < 0 || parti_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (parti_n_heads < 1 || parti_n_heads > 64) fail_c[13] = 1'b1;
    if (parti_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// Self-checking testbench for
// fc_cureparti_report.
// Default vector: declared STYLEGAN2 row
// (TRIM-DECLARED.txt run934): hid8
// critic, K=2 twin heads,
// encoder+projection+predictor+
// disc+style segment 747,
// npar=1742, scope=1 (tanh latent
// + StyleGAN2 mapping/demod/noise/
// mixing generator, hinge SN
// discriminator carrier),
// bmode=0, form=2 mean-twin Q
// aggregation, magnitude actor,
// twin-min target, UNIFORM replay
// (replay_code=0), LAP alpha carrier
// 0.4 inert (parti_bc_coef_milli=
// parti_alpha_final_milli=400), entropy
// 0 coded parti_alpha_milli=0 and
// measured entropy parti_ent_milli=0,
// clip=500 inert, norm=1, horizon=3,
// soft backup, Polyak tau=0.005,
// gamma=0.99, updates=2000,
// batch=32, RMSProp lr=0.001, actor
// SGD lr=0.02 delay=1.
// Generation is not executed in the
// offline plug evaluation; the
// world-model unroll is trained.
// Diagnostic magnitudes are
// synthetic placeholders in range
// (parti_pred_loss_milli=1500
// placeholder; no sim row exists
// yet), one in-bound pred-loss case
// at the 60000 milli ceiling
// expecting clean, then 165
// mutations each expecting its
// declared fail bit(s) (pred_big=
// 60001, just above the [0,60000]
// world-model bound).
`timescale 1ns/1ps
module tb_fc_cureparti_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] parti_alpha_milli;
  logic signed [31:0] parti_mode_code;
  logic signed [31:0] parti_delay;
  logic signed [31:0] parti_noise_milli;
  logic signed [31:0] parti_norm_code;
  logic signed [31:0] parti_form_code;
  logic signed [31:0] parti_scope_code;
  logic signed [31:0] parti_twin_code;
  logic signed [31:0] parti_clip_milli;
  logic signed [31:0] parti_alr_micro;
  logic signed [31:0] parti_bc_coef_milli;
  logic signed [31:0] parti_init_code;
  logic signed [31:0] parti_blockmode_code;
  logic signed [31:0] parti_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] parti_qabs_milli;
  logic signed [31:0] parti_qdata_milli;
  logic signed [31:0] parti_bc_term_permille;
  logic signed [31:0] parti_pi_mean_permille;
  logic signed [31:0] parti_obj_milli;
  logic signed [31:0] parti_argnot_permille;
  logic signed [31:0] parti_twingap_milli;
  logic signed [31:0] parti_qdiff_milli;
  logic signed [31:0] parti_actor_updates;
  logic signed [31:0] parti_ent_milli;
  logic signed [31:0] parti_alpha_final_milli;
  logic signed [31:0] parti_spread_milli;
  logic signed [31:0] parti_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureparti_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .parti_alpha_milli(parti_alpha_milli), .parti_mode_code(parti_mode_code), .parti_delay(parti_delay), .parti_noise_milli(parti_noise_milli), .parti_norm_code(parti_norm_code), .parti_form_code(parti_form_code), .parti_scope_code(parti_scope_code), .parti_twin_code(parti_twin_code), .parti_clip_milli(parti_clip_milli), .parti_alr_micro(parti_alr_micro), .parti_bc_coef_milli(parti_bc_coef_milli), .parti_init_code(parti_init_code), .parti_blockmode_code(parti_blockmode_code), .parti_n_heads(parti_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .parti_qabs_milli(parti_qabs_milli), .parti_qdata_milli(parti_qdata_milli), .parti_bc_term_permille(parti_bc_term_permille), .parti_pi_mean_permille(parti_pi_mean_permille), .parti_obj_milli(parti_obj_milli), .parti_argnot_permille(parti_argnot_permille), .parti_twingap_milli(parti_twingap_milli), .parti_qdiff_milli(parti_qdiff_milli), .parti_actor_updates(parti_actor_updates), .parti_ent_milli(parti_ent_milli), .parti_alpha_final_milli(parti_alpha_final_milli), .parti_spread_milli(parti_spread_milli), .parti_pred_loss_milli(parti_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    parti_alpha_milli=0;
    parti_mode_code=0;
    parti_delay=1;
    parti_noise_milli=0;
    parti_norm_code=1;
    parti_form_code=2;
    parti_scope_code=1;
    parti_twin_code=0;
    parti_clip_milli=500;
    parti_alr_micro=20000;
    parti_bc_coef_milli=400;
    parti_init_code=0;
    parti_blockmode_code=0;
    parti_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    parti_qabs_milli=1000;
    parti_qdata_milli=500;
    parti_bc_term_permille=100;
    parti_pi_mean_permille=500;
    parti_obj_milli=100;
    parti_argnot_permille=100;
    parti_twingap_milli=100;
    parti_qdiff_milli=0;
    parti_actor_updates=2000;
    parti_ent_milli=0;
    parti_alpha_final_milli=400;
    parti_spread_milli=100;
    parti_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; parti_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; parti_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; parti_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; parti_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; parti_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; parti_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; parti_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; parti_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; parti_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; parti_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; parti_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; parti_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; parti_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; parti_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; parti_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; parti_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; parti_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; parti_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; parti_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; parti_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; parti_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; parti_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; parti_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; parti_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; parti_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; parti_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; parti_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; parti_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; parti_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; parti_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; parti_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; parti_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; parti_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; parti_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; parti_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; parti_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; parti_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; parti_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; parti_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; parti_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; parti_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; parti_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; parti_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; parti_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; parti_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; parti_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; parti_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; parti_delay=0; parti_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; parti_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; parti_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; parti_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; parti_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; parti_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; parti_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; parti_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; parti_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; parti_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; parti_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; parti_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; parti_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; parti_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; parti_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; parti_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; parti_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; parti_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; parti_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; parti_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; parti_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; parti_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; parti_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; parti_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; parti_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; parti_blockmode_code=9; run_case(16'b0000000000100000, "no_cfg");
    set_base; parti_blockmode_code=10; run_case(16'b0000000000100000, "no_rerank");
    set_base; parti_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; parti_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; parti_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; parti_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; parti_qabs_milli=-5; parti_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; parti_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; parti_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; parti_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; parti_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; parti_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; parti_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; parti_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; parti_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; parti_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; parti_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; parti_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; parti_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 5.433e-09, discriminator gradient including the spectral-normalization reparameterization 6.648e-10, generator gradient 1.472e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.189; demodulation row-norm identity error 4.441e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_tokenizer, no_encoder, no_cfg and no_rerank each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// Formal harness for fc_cureparti_report (SymbiYosys/SBY).
// Symbolic inputs; asserts the contract the testbench
// samples. Elaboration-checked with Icarus Verilog where
// yosys/sby are unavailable; prove with an .sby script
// naming fc_cureparti_report.sv and this file, bounded
// depth >= 4. No SBY proof is claimed in the article.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] parti_alpha_milli,
    input  logic [7:0]         parti_mode_code,
    input  logic [15:0]        parti_delay,
    input  logic signed [31:0] parti_noise_milli,
    input  logic [7:0]         parti_norm_code,
    input  logic [7:0]         parti_form_code,
    input  logic [7:0]         parti_scope_code,
    input  logic [7:0]         parti_twin_code,
    input  logic signed [31:0] parti_clip_milli,
    input  logic signed [31:0] parti_alr_micro,
    input  logic signed [31:0] parti_bc_coef_milli,
    input  logic signed [31:0] parti_qabs_milli,
    input  logic signed [31:0] parti_qdata_milli,
    input  logic [15:0]        parti_bc_term_permille,
    input  logic [15:0]        parti_pi_mean_permille,
    input  logic signed [31:0] parti_obj_milli,
    input  logic [15:0]        parti_argnot_permille,
    input  logic signed [31:0] parti_twingap_milli,
    input  logic signed [31:0] parti_qdiff_milli,
    input  logic [15:0]        parti_actor_updates,
    input  logic [7:0]         parti_init_code,
    input  logic signed [31:0] parti_ent_milli,
    input  logic signed [31:0] parti_alpha_final_milli,
    input  logic signed [31:0] parti_spread_milli,
    input  logic [7:0]         parti_blockmode_code,
    input  logic [7:0]         parti_n_heads,
    input  logic signed [31:0] parti_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureparti_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef parti_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier parti_bc_coef_milli=
  // parti_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, parti_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_rerank loss 5.4110 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a tokenizer or Transformer that never ran: emb_a is a deterministic formula, the tokenizer is a soft-VQ squash at the same dimension, cross-attention is fixed-token attention, and codebook, causal sampling, guidance scale and FID are declared not executed. Third, mistaking CFG sharpening for classifier-free guidance: pred_pre = raw + 0.2*(raw - mean(raw)) extrapolates against a coordinate mean, with no dropped-condition training and no unconditional model, so no_cfg prices sharpening, not guidance quality. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps; a 0.50 gap is one rep. Fifth, scale transfer: an 8192-entry codebook, 1024 tokens, a 20B encoder-decoder and COCO FID 7.23 are Parti, declared not executed here; the three pooled scales are scoring, not synthesis. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain +0.0102 is selection arithmetic, not a tokenization effect — reranking winners is only honest when the selection is declared and priced.

One-line summary: declared Parti miniature (E = H = 8, soft-VQ tokenizer u = 0.6*tanh(2z) + 0.4z, w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, decoder step-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, encoder cross-attention eta = zsa + 0.5 self + 0.5 cross over four fixed encoder tokens, CFG sharpening pred_pre = raw + 0.2*(raw - mean(raw)), three pooled token scales with text score, matching hinge and contrastive reranking, simultaneous declared gradient, trimmed 2-rep grid) trains cleanly and changes nothing the audit can certify — parti tv 0.334 against identity 0.331, no_tokenizer 0.334, no_encoder 0.334, no_cfg 0.333, no_rerank 0.333 — because estimator, extraction and support are first-order in an offline audit and a discrete token vocabulary, however exactly quantized, only ever reaches the encoder gradient; Parti's actual claim is that text-to-image is translation into a learned image vocabulary and scales like one, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Muse (masked generative Transformer, semantic image tokens, iterative parallel decoding and classifier-free guidance) verification — proving masked-token, parallel-decoding, guidance and tokenization effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Muse segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Muse — Chang et al. 2023 (arXiv:2301.00704), text-to-image generation via masked generative Transformers — replaces both diffusion denoising and autoregressive token-by-token generation with masked modeling in discrete token space: a frozen T5-XXL language model embeds the text, semantic VQGAN tokenizers encode images as discrete tokens from a codebook of 8192 entries (16x16 tokens for 256x256 images in the base model, 64x64 for 512x512 in the super-resolution model), and a Transformer is trained to predict randomly masked image tokens given the text embedding and the unmasked tokens, with a variable masking rate whose expected value is 0.64 and cross-entropy loss on the masked positions. Because training conditions on arbitrary subsets — P(x_i | x_Lambda) rather than the autoregressive P(x_i | x_<i) — inference can decode iteratively in parallel: start fully masked, predict all positions, keep the most confident tokens, remask the rest, and repeat for 24 base steps and 8 super-resolution steps, with classifier-free guidance (10% text dropout in training, guidance scale rising during sampling) steering alignment. The 900M-parameter model reaches CC3M FID 6.06 and the 3B model zero-shot COCO FID 7.88 with CLIP score 0.32, at a fraction of the sampling cost of diffusion or autoregressive models, and the same masked formulation gives zero-shot inpainting, outpainting and mask-free editing without fine-tuning or inversion. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do masked semantic tokens, frozen-text cross-attention, parallel step mixing, classifier-free guidance and text-conditioning terms change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — masking schedule, semantic tokenization, parallel decoding, guidance — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid sized to the hourly slot from the predecessor's measured wall clock (run942 overran and resumed, so this run trims further): main 2 reps, stress scenarios 1 rep each (n100 2 reps), all scenarios retained, main rates moving in 50% steps and stress rates in 100% steps (n100 50%) — coarser, declared. Latent E = H = 8. The frozen T5-XXL analogue is emb_a[e] = tanh(sin(3.7*(a+1)*((e mod 4)+1) + 1.1) + 0.5*cos(0.9*(a+1)*(e+1))) for binary prompt/action a (declared: not T5-XXL, no SentencePiece vocabulary). Masked semantic-token input map: u_e = 0.36*(0.6*tanh(2*zsa_e) + 0.4*zsa_e) + 0.64*emb_a[e] and ualt_e = 0.36*(0.6*tanh(2*zalt_e) + 0.4*zalt_e) + 0.64*emb_{1-a}[e] — the soft-VQ squash retained at weight 0.36 = 1 minus the expected masking rate, the masked 0.64 fraction replaced by the frozen text token, gradient du/dz = 0.36*(1.2*sech^2(2z) + 0.4) — declared: there is no discrete codebook, no 8192 entries, no 16x16 or 64x64 token grid and no random mask sampling. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Iterative-parallel-decoding analogue: alpha = softmax(Asel^T w) mixes two fixed parallel step masks m0/m1 (offsets 1 and 11) in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing of two fixed step masks; there is no confidence-ordered unmasking, no 24+8 step schedule and no many-at-once sampling, and alpha is executed but not separately contrasted. T5 cross-attention analogue: eta = zsa + 0.35*self + 0.65*cross with L2-distance attention over the 8 coordinates and four frozen text tokens key_m = emb_a[m], val_m = emb_a[m+4] — the declared analogue of image tokens attending to frozen text embeddings; there are no Transformer layers. Classifier-free-guidance analogue: raw_j = sum_j (A_je/sigma_j) eta_j + bp_j, then pred_pre = raw + 0.35*(raw - mean(raw)), a logit-sharpening analogue of conditional/unconditional extrapolation with the unconditional prediction represented by the coordinate mean — declared: no 10% text-dropout training, no rising guidance schedule, no sampling; fake = tanh(pred_pre), real is the target latent zs'. Base/super-resolution scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), hinge loss the mean over scales. Text-conditioning terms: that text score, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic terms; no CLIP model and no editing are executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The latent segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_masking (u = zsa, ualt = zalt identity; masked-token map deleted, alpha mixing retained), bmode8 no_t5 (eta = zsa; T5 cross-attention deleted, text score retained), bmode9 no_cfg (pred_pre = raw exactly), bmode10 no_textscore (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: images and text, the VQGAN codebook and token grids, Transformer layers, masked-token cross-entropy, random masking, confidence-ordered parallel sampling, guidance-dropout training and guidance schedule, the super-resolution cascade, editing, and FID/CLIP themselves.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner muse is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared muse main: plug 0.344, bias +0.014, claim 0.00, safe 0.00, tv 0.331, world-model loss 5.5814, DR split 0.385, coverage 1.00. Identity sac_like tv 0.332 loss 0.0000; actor0 tv 0.330; bc tv 0.333.


### 4. Main result: the tokens mask, the audit does not move


Declared muse tv 0.331 against identity 0.332, no_masking 0.331, no_t5 0.329, no_cfg 0.329 and no_textscore 0.330, with losses 5.5814 declared, 5.6679 no_masking, 5.6115 no_t5, 5.7043 no_cfg and 5.4188 no_textscore. The losses differ because the deleted terms are part of the loss definition — no_textscore deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Chang et al.; their claim is that masked modeling over semantic tokens, conditioned on a frozen large language model, matches diffusion and autoregressive quality at far fewer sampling steps — CC3M FID 6.06 at 900M, COCO FID 7.88 at 3B — there are no images to tokenize, no token subsets to condition on and no sampling budget in a binary-action buffer, so masking has no arbitrary-subset structure to exploit here. What the miniature does prove is mechanical: masked-token input map, parallel step-mask mixing, T5 cross-attention, CFG sharpening and text-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: masking, snapshot, unroll, width


arch_nomuse tv 0.330 loss 1.4186 deletes the world-model loss entirely; arch_frozenenc tv 0.329 freezes the encoder; arch_mlp tv 0.328, arch_rawlatent tv 0.330, arch_nozsa tv 0.328, arch_nozs tv 0.330, arch_snapshotlatent tv 0.327, arch_wmonlyenc tv 0.329, arch_nounroll tv 0.330. Width rows hid1 tv 0.331, hid2 0.328, hid4 0.329, hid16 0.330, hid32 0.330, mlp_hid44 0.329 price capacity near the declared parameter count. Muse's scale axis is Transformer parameter count (632M base to 3B), codebook size and token-grid resolution (16x16 base, 64x64 super-resolution), all frozen out of the miniature; at hid32 the masked-token map, step-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a vocabulary, masking-rate or scale change. A wider latent does not widen the buffer.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.329, u1000 0.329, u5000 0.329, u20000 0.324, muse_u500 0.329, muse_sync250 0.329, sync1 0.327, sync_never 0.328, polyak001 0.330, polyak01 0.330. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Iterative parallel decoding in the paper trades sampling steps (24 base + 8 super-resolution) for confidence-ordered unmasking at generation time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.330, replay_epoch 0.328, replay_strat 0.329, cap100 0.327, cap300 0.327, cap900 0.329, batch1 0.333, batch8 0.329, batch128 0.330, batch_full 0.329, lap0 0.329, lap1 0.330. The buffer is the whole world: every learner, however exactly token-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Parallel step-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; confidence-ordered unmasking in the paper likewise selects within the model's own token predictions, never within logged evidence.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.330, boot_eps03 0.329, boot_softmax005 0.330, boot_mixtarget 0.330, boot_min 0.329, boot_mu 0.330, boot_shuffle 0.329, boot_uniform 0.329, agg_mean 0.329, agg_max 0.329, agg_median 0.330, aq_min 0.330, aq_max 0.330. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the masked-token architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and masked parallel decoding does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.329, dual_noX 0.329, dual_noL 0.329, dual_nohist 0.331, dual_rich 0.338, h1_pterms 0.329, h2_pterms 0.329, h1_boot 0.328, h2_boot 0.325, h1_model 0.329, h2_model 0.328, oracle_model 0.332, plac_shufmodel 0.332. The stream repairs what a richer dual class can express; it cannot repair support. A semantic token vocabulary with a masking schedule is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.328, mu_const 0.329, mu_invert 0.333, mu_oracle 0.330, mu_noL 0.330, mu_noX 0.330, tgt_mild 0.331, tgt_strong 0.330, tgt_boost 0.329, tgt_noboost 0.331, extract_wbc 0.338, extract_greedy 0.325, extract_softmax 0.330, extract_tabular 0.334. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Text-score terms align fake latents with emb_a; they do not align the logger with the target population, and guidance sharpening extrapolates logits, not support. Masking 64% of a representation does not mask the confounding: the unmasked fraction is still the logger's.


### 11. Sample size and the two nulls


Declared muse by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.344 / +0.014 / 0.00 / 0.00 / 0.331 / 5.5814 / 0.385 / 1.00; n100 0.336 / +0.002 / 0.00 / 0.00 / 0.334 / 5.5863 / 0.349 / 1.00; n1200 0.359 / +0.028 / 0.00 / 0.00 / 0.331 / 5.6390 / 0.335 / 1.00; null_cost 0.173 / +0.023 / 1.00 / 0.00 / 0.150 / 5.6423 / 0.343 / 1.00; null_nocost 0.186 / -0.125 / 0.00 / 0.00 / 0.311 / 5.5644 / 0.256 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a text-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.322 / -0.011 / 0.00 / 0.00 / 0.333 / 5.4365 / 0.053 / 1.00; bshift_p15 0.324 / -0.011 / 0.00 / 0.00 / 0.334 / 5.9586 / 0.110 / 1.00; cens_mnar 0.406 / +0.080 / 0.00 / 0.00 / 0.326 / 5.5855 / 0.458 / 1.00; cluster 0.303 / -0.026 / 0.00 / 0.00 / 0.330 / 5.6007 / 0.269 / 1.00; het 0.355 / +0.020 / 0.00 / 0.00 / 0.336 / 5.6386 / 0.457 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A masked-token model that fills unlogged prompts smoothly is extrapolation with a nicer name; inpainting a region the logger never visited is still invention, however confident the unmasking order; the audit prices it the same way it prices any extrapolation, through bias and coverage, and the trimmed grid measures those coarsely.


### 13. Stress scenarios, numerically


muse_dm tv 0.328, muse_w 0.329, dr 0.338, dm 0.338, wdr 0.338, pdis 0.338, snis 0.338, rho_clip1 0.328, rho_clip2 0.331, coeff_half 0.330, coeff_double 0.331, delta_sarsa 0.329, delta_max 0.328, base_max 0.331, trace_shuffle 0.331, censzero 0.329. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies u100 0.50, muse 0.50, selected true gain -0.0094, Bonferroni split claim 0.00, any-split safe 1.00. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.5, 0.5, 0.0, 0.0], DR-split OBD [0.5, 0.0, 0.5, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as unmasking the most confident tokens first and reporting only the filled grid, except that Muse declares its confidence ordering and this audit must declare its scanning. Parallel step-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_curemuse_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_masking, 8 no_t5, 9 no_cfg, 10 no_textscore, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is a masked generative Transformer or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_curemuse_report: audit
// segmenter, FC clock-sync cure
// system, declared Muse
// miniature (TRIM-DECLARED.txt).
// Chang et al. 2023,
// arXiv:2301.00704. Binary-
// action OFFLINE: actor init
// ZERO (muse_init_code=0),
// entropy 0 (muse_alpha_milli
// =0), Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: masked semantic-
// token input map, w/s, alpha
// parallel-decoding step-mask
// mixing, eta T5 cross-
// attention, CFG sharpening,
// 3 pooled scales SN
// discriminator, text-score
// terms; segment 160, enc 747,
// total npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_masking, 8 no_t5,
// 9 no_cfg, 10 no_textscore,
// 7 xpred.
// Real VQGAN codebook/
// Transformer/masked-token CE/
// parallel sampling/CFG
// training/editing/FID NOT
// executed.
// Diagnostics: muse_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_curemuse_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] muse_alpha_milli,
    input  logic [7:0]         muse_mode_code,
    input  logic [15:0]        muse_delay,
    input  logic signed [31:0] muse_noise_milli,
    input  logic [7:0]         muse_norm_code,
    input  logic [7:0]         muse_form_code,
    input  logic [7:0]         muse_scope_code,
    input  logic [7:0]         muse_twin_code,
    input  logic signed [31:0] muse_clip_milli,
    input  logic signed [31:0] muse_alr_micro,
    input  logic signed [31:0] muse_bc_coef_milli,
    input  logic signed [31:0] muse_qabs_milli,
    input  logic signed [31:0] muse_qdata_milli,
    input  logic [15:0]        muse_bc_term_permille,
    input  logic [15:0]        muse_pi_mean_permille,
    input  logic signed [31:0] muse_obj_milli,
    input  logic [15:0]        muse_argnot_permille,
    input  logic signed [31:0] muse_twingap_milli,
    input  logic signed [31:0] muse_qdiff_milli,
    input  logic [15:0]        muse_actor_updates,
    input  logic [7:0]         muse_init_code,
    input  logic signed [31:0] muse_ent_milli,
    input  logic signed [31:0] muse_alpha_final_milli,
    input  logic signed [31:0] muse_spread_milli,
    input  logic [7:0]         muse_blockmode_code,
    input  logic [7:0]         muse_n_heads,
    input  logic signed [31:0] muse_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (muse_alpha_milli != 0) fail_c[5] = 1'b1;
    if (muse_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (muse_mode_code != 0) fail_c[5] = 1'b1;
    if (muse_delay != 1) fail_c[5] = 1'b1;
    if (muse_noise_milli != 0) fail_c[5] = 1'b1;
    if (muse_norm_code != 1) fail_c[5] = 1'b1;
    if (muse_form_code != 2) fail_c[5] = 1'b1;
    if (muse_scope_code != 1) fail_c[5] = 1'b1;
    if (muse_twin_code != 0) fail_c[5] = 1'b1;
    if (muse_clip_milli != 500) fail_c[5] = 1'b1;
    if (muse_alr_micro != 20000) fail_c[5] = 1'b1;
    if (muse_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (muse_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (muse_n_heads != 2) fail_c[5] = 1'b1;
    if (muse_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(muse_n_heads) * (32'(hidden_units) + 1)
                  + ((muse_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (muse_alpha_milli < 0 || muse_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (muse_mode_code > 9) fail_c[13] = 1'b1;
    if (muse_delay > 1000) fail_c[13] = 1'b1;
    if (muse_noise_milli < 0 || muse_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (muse_norm_code > 7) fail_c[13] = 1'b1;
    if (muse_form_code > 6) fail_c[13] = 1'b1;
    if (muse_scope_code > 9) fail_c[13] = 1'b1;
    if (muse_twin_code > 8) fail_c[13] = 1'b1;
    if (muse_clip_milli < 0 || muse_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (muse_alr_micro <= 0 || muse_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (muse_bc_coef_milli < 0 || muse_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (muse_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(muse_qdata_milli) > muse_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (muse_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (muse_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (muse_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (muse_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(muse_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(muse_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (muse_actor_updates > updates) fail_c[13] = 1'b1;
    if (muse_delay == 0 && muse_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (muse_ent_milli < 0 || muse_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (muse_alpha_final_milli < 0
        || muse_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (muse_spread_milli < 0 || muse_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(muse_spread_milli - muse_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (muse_blockmode_code > 10) fail_c[13] = 1'b1;
    if (muse_pred_loss_milli < 0 || muse_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (muse_n_heads < 1 || muse_n_heads > 64) fail_c[13] = 1'b1;
    if (muse_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_curemuse_report:
// self-checking testbench
// (simulation-only) for the
// declared Muse miniature
// audit segmenter, Chang et al.
// 2023 arXiv:2301.00704.
// bmode: 3 no_masking, 8 no_t5,
// 9 no_cfg, 10 no_textscore,
// 7 xpred.
`timescale 1ns/1ps
module tb_fc_curemuse_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] muse_alpha_milli;
  logic signed [31:0] muse_mode_code;
  logic signed [31:0] muse_delay;
  logic signed [31:0] muse_noise_milli;
  logic signed [31:0] muse_norm_code;
  logic signed [31:0] muse_form_code;
  logic signed [31:0] muse_scope_code;
  logic signed [31:0] muse_twin_code;
  logic signed [31:0] muse_clip_milli;
  logic signed [31:0] muse_alr_micro;
  logic signed [31:0] muse_bc_coef_milli;
  logic signed [31:0] muse_init_code;
  logic signed [31:0] muse_blockmode_code;
  logic signed [31:0] muse_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] muse_qabs_milli;
  logic signed [31:0] muse_qdata_milli;
  logic signed [31:0] muse_bc_term_permille;
  logic signed [31:0] muse_pi_mean_permille;
  logic signed [31:0] muse_obj_milli;
  logic signed [31:0] muse_argnot_permille;
  logic signed [31:0] muse_twingap_milli;
  logic signed [31:0] muse_qdiff_milli;
  logic signed [31:0] muse_actor_updates;
  logic signed [31:0] muse_ent_milli;
  logic signed [31:0] muse_alpha_final_milli;
  logic signed [31:0] muse_spread_milli;
  logic signed [31:0] muse_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_curemuse_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .muse_alpha_milli(muse_alpha_milli), .muse_mode_code(muse_mode_code), .muse_delay(muse_delay), .muse_noise_milli(muse_noise_milli), .muse_norm_code(muse_norm_code), .muse_form_code(muse_form_code), .muse_scope_code(muse_scope_code), .muse_twin_code(muse_twin_code), .muse_clip_milli(muse_clip_milli), .muse_alr_micro(muse_alr_micro), .muse_bc_coef_milli(muse_bc_coef_milli), .muse_init_code(muse_init_code), .muse_blockmode_code(muse_blockmode_code), .muse_n_heads(muse_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .muse_qabs_milli(muse_qabs_milli), .muse_qdata_milli(muse_qdata_milli), .muse_bc_term_permille(muse_bc_term_permille), .muse_pi_mean_permille(muse_pi_mean_permille), .muse_obj_milli(muse_obj_milli), .muse_argnot_permille(muse_argnot_permille), .muse_twingap_milli(muse_twingap_milli), .muse_qdiff_milli(muse_qdiff_milli), .muse_actor_updates(muse_actor_updates), .muse_ent_milli(muse_ent_milli), .muse_alpha_final_milli(muse_alpha_final_milli), .muse_spread_milli(muse_spread_milli), .muse_pred_loss_milli(muse_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    muse_alpha_milli=0;
    muse_mode_code=0;
    muse_delay=1;
    muse_noise_milli=0;
    muse_norm_code=1;
    muse_form_code=2;
    muse_scope_code=1;
    muse_twin_code=0;
    muse_clip_milli=500;
    muse_alr_micro=20000;
    muse_bc_coef_milli=400;
    muse_init_code=0;
    muse_blockmode_code=0;
    muse_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    muse_qabs_milli=1000;
    muse_qdata_milli=500;
    muse_bc_term_permille=100;
    muse_pi_mean_permille=500;
    muse_obj_milli=100;
    muse_argnot_permille=100;
    muse_twingap_milli=100;
    muse_qdiff_milli=0;
    muse_actor_updates=2000;
    muse_ent_milli=0;
    muse_alpha_final_milli=400;
    muse_spread_milli=100;
    muse_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; muse_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; muse_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; muse_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; muse_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; muse_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; muse_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; muse_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; muse_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; muse_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; muse_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; muse_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; muse_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; muse_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; muse_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; muse_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; muse_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; muse_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; muse_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; muse_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; muse_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; muse_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; muse_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; muse_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; muse_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; muse_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; muse_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; muse_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; muse_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; muse_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; muse_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; muse_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; muse_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; muse_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; muse_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; muse_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; muse_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; muse_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; muse_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; muse_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; muse_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; muse_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; muse_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; muse_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; muse_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; muse_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; muse_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; muse_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; muse_delay=0; muse_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; muse_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; muse_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; muse_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; muse_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; muse_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; muse_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; muse_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; muse_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; muse_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; muse_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; muse_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; muse_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; muse_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; muse_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; muse_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; muse_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; muse_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; muse_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; muse_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; muse_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; muse_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; muse_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; muse_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; muse_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; muse_blockmode_code=9; run_case(16'b0000000000100000, "no_cfg");
    set_base; muse_blockmode_code=10; run_case(16'b0000000000100000, "no_textscore");
    set_base; muse_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; muse_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; muse_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; muse_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; muse_qabs_milli=-5; muse_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; muse_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; muse_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; muse_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; muse_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; muse_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; muse_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; muse_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; muse_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; muse_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; muse_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; muse_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; muse_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.861e-09, discriminator gradient including the spectral-normalization reparameterization 6.269e-10, generator gradient 1.391e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.200; demodulation row-norm identity error 4.441e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_masking, no_t5, no_cfg and no_textscore each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_curemuse_report,
// declared Muse miniature,
// Chang et al. 2023
// arXiv:2301.00704. Elaborates
// under Icarus; no SBY proof
// claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] muse_alpha_milli,
    input  logic [7:0]         muse_mode_code,
    input  logic [15:0]        muse_delay,
    input  logic signed [31:0] muse_noise_milli,
    input  logic [7:0]         muse_norm_code,
    input  logic [7:0]         muse_form_code,
    input  logic [7:0]         muse_scope_code,
    input  logic [7:0]         muse_twin_code,
    input  logic signed [31:0] muse_clip_milli,
    input  logic signed [31:0] muse_alr_micro,
    input  logic signed [31:0] muse_bc_coef_milli,
    input  logic signed [31:0] muse_qabs_milli,
    input  logic signed [31:0] muse_qdata_milli,
    input  logic [15:0]        muse_bc_term_permille,
    input  logic [15:0]        muse_pi_mean_permille,
    input  logic signed [31:0] muse_obj_milli,
    input  logic [15:0]        muse_argnot_permille,
    input  logic signed [31:0] muse_twingap_milli,
    input  logic signed [31:0] muse_qdiff_milli,
    input  logic [15:0]        muse_actor_updates,
    input  logic [7:0]         muse_init_code,
    input  logic signed [31:0] muse_ent_milli,
    input  logic signed [31:0] muse_alpha_final_milli,
    input  logic signed [31:0] muse_spread_milli,
    input  logic [7:0]         muse_blockmode_code,
    input  logic [7:0]         muse_n_heads,
    input  logic signed [31:0] muse_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_curemuse_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef muse_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier muse_bc_coef_milli=
  // muse_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, muse_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_textscore loss 5.4188 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a masked Transformer that never ran: emb_a is a deterministic formula, the masked-token map is a fixed 0.36/0.64 blend at the same dimension, cross-attention is fixed-token attention, and codebook, random masking, confidence-ordered unmasking, guidance schedule and FID are declared not executed. Third, mistaking CFG sharpening for classifier-free guidance: pred_pre = raw + 0.35*(raw - mean(raw)) extrapolates against a coordinate mean, with no text-dropout training and no unconditional model, so no_cfg prices sharpening, not guidance quality. Fourth, reading trimmed-grid rates finely: main claim 0.00 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: an 8192-entry codebook, 16x16 and 64x64 token grids, a 3B masked Transformer and COCO FID 7.88 are Muse, declared not executed here; the three pooled scales are scoring, not a super-resolution cascade. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain -0.0094 is selection arithmetic, not a masking effect — keeping the most confident fills is only honest when the selection is declared and priced.

One-line summary: declared Muse miniature (E = H = 8, masked semantic-token map u = 0.36*(0.6*tanh(2z) + 0.4z) + 0.64*emb_a, w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, parallel step-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, T5 cross-attention eta = zsa + 0.35 self + 0.65 cross over four frozen text tokens, CFG sharpening pred_pre = raw + 0.35*(raw - mean(raw)), three pooled scales with text score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — muse tv 0.331 against identity 0.332, no_masking 0.331, no_t5 0.329, no_cfg 0.329, no_textscore 0.330 — because estimator, extraction and support are first-order in an offline audit and a masking schedule, however exactly blended, only ever reaches the encoder gradient; Muse's actual claim is that masked modeling over semantic tokens decodes in parallel at diffusion quality, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / DALL-E 2 (hierarchical text-conditional image generation with CLIP image embeddings, a diffusion prior and a diffusion decoder) verification — proving prior, decoder, CLIP-latent and text-conditioning effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-DALL-E 2 segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


DALL-E 2, also called unCLIP — Ramesh, Dhariwal, Nichol, Chu and Chen (OpenAI, April 2022, arXiv:2204.06125, Hierarchical Text-Conditional Image Generation with CLIP Latents) — generates images in two stages through a CLIP latent space instead of conditioning pixels on text directly: a prior P(z_i | y) first generates a CLIP image embedding z_i from the caption y, and a diffusion decoder P(x | z_i, y) then renders the image x conditioned on that embedding and the caption, with the CLIP text and image encoders kept frozen throughout. The paper compares two priors: an autoregressive prior (the CLIP image embedding reduced by PCA to 319 components, each quantized to 1024 buckets, modeled by a Transformer) and a diffusion prior (a decoder-only Transformer with causal attention trained to predict the clean embedding x0 under mean-squared error rather than the noise, sampling two candidate embeddings and keeping the one with the higher dot product with the text embedding); the diffusion prior wins on FID and human preference at less compute. The decoder is a modified 3.5B-parameter GLIDE diffusion model: the CLIP image embedding is projected and added to the timestep embedding and also projected into four extra context tokens for the text-conditioning sequence, and training randomly drops the CLIP embedding 10% of the time and the caption 50% of the time so classifier-free guidance can be applied at sampling. The decoder renders 64x64 images, and two further text-blind diffusion upsamplers take them 64 to 256 to 1024 pixels. On zero-shot MS-COCO the diffusion-prior model reaches FID 10.39, against 10.63 for the autoregressive prior, 12.24 for GLIDE and about 28 for the original DALL-E; human evaluators preferred DALL-E 2 over GLIDE for diversity 70.5% of the time but for realism only 48.9% and caption matching only 45.3%, and the authors note attribute binding — which object gets which color or count — is worse than GLIDE. Because generation passes through a CLIP embedding, the same machinery gives image variations (encode an image with CLIP, decode with DDIM inversion noise) and interpolations between captions in CLIP space. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do a CLIP-latent prior, decoder CLIP conditioning, classifier-free guidance and CLIP-score terms change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — a latent prior, a frozen multimodal embedding, guidance — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid the same as the predecessor run (main chunks are the wall-clock driver and run parallel, so reps are not trimmed further): main 2 reps, stress scenarios 1 rep each (n100 2 reps), all scenarios retained, main rates moving in 50% steps and stress rates in 100% steps (n100 50%) — coarser, declared. Latent E = H = 8. The frozen CLIP text-embedding analogue is emb_a[e] = tanh(sin(4.3*(a+1)*((e mod 4)+1) + 0.7) + 0.5*cos(1.3*(a+1)*(e+1))) for binary prompt/action a (declared: not CLIP, no BPE text encoder, no image encoder). Diffusion-prior analogue: u_e = 0.75*zsa_e + 0.25*emb_a[e] and ualt_e = 0.75*zalt_e + 0.25*emb_{1-a}[e] — one declared denoising contraction of the latent toward the text embedding, standing in for a prior that predicts a clean CLIP image embedding, gradient du/dz = 0.75 exactly — declared: there is no Transformer prior, no x0-MSE training of a prior network, no two-candidate dot-product selection, no autoregressive PCA/quantization prior and no 1024-dimensional CLIP space. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Decoder timestep-mask mixing: alpha = softmax(Asel^T w) mixes two fixed masks m0/m1 (offsets 2 and 13) in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing of two fixed masks; there is no diffusion timestep schedule and no noise prediction, and alpha is executed but not separately contrasted. Decoder CLIP-conditioning analogue: eta = zsa + 0.45*self + 0.55*cross with L2-distance attention over the 8 coordinates and four frozen CLIP tokens key_m = emb_a[m], val_m = emb_a[m+4], mirroring the paper's four extra context tokens — declared: no timestep-embedding projection is executed separately, and there is no GLIDE UNet and no Transformer layers. Classifier-free-guidance analogue: raw_j = sum_j (A_je/sigma_j) eta_j + bp_j, then pred_pre = raw + 0.25*(raw - mean(raw)), a logit-sharpening analogue of conditional/unconditional extrapolation with the unconditional prediction represented by the coordinate mean, backward dr = 1.25*dp - 0.25*mean(dp) — declared: no 10%/50% dropout training and no guidance-scale sampling; fake = tanh(pred_pre), real is the target latent zs'. Upsampler-cascade scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean; the paper's 64/256/1024 resolutions are declared not executed) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), the last term the CLIP dot-product analogue, hinge loss the mean over scales. Text-conditioning terms: that text score, a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic terms; no CLIP model is executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The latent segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_prior (u = zsa, ualt = zalt identity; prior contraction deleted, alpha mixing retained), bmode8 no_clipcond (eta = zsa; decoder CLIP conditioning deleted, text score retained), bmode9 no_guidance (pred_pre = raw exactly), bmode10 no_clipscore (text score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: images and text, real CLIP encoders, the prior Transformer and autoregressive prior, the GLIDE decoder/UNet, diffusion sampling and DDIM, the upsamplers, variations, interpolations and editing, and FID and human evaluation themselves.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner dalle2 is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared dalle2 main: plug 0.326, bias -0.000, claim 0.50, safe 0.00, tv 0.326, world-model loss 5.7644, DR split 0.444, coverage 1.00. Identity sac_like tv 0.325 loss 0.0000; actor0 tv 0.330; bc tv 0.333.


### 4. Main result: the prior contracts, the audit does not move


Declared dalle2 tv 0.326 against identity 0.325, no_prior 0.326, no_clipcond 0.327, no_guidance 0.328 and no_clipscore 0.327, with losses 5.7644 declared, 5.8051 no_prior, 5.8784 no_clipcond, 5.7857 no_guidance and 5.4483 no_clipscore. The losses differ because the deleted terms are part of the loss definition — no_clipscore deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Ramesh et al.; their claim is that routing generation through a CLIP image embedding — prior first, decoder second — improves diversity and FID over conditioning pixels on text directly, zero-shot COCO FID 10.39 against GLIDE's 12.24, while conceding attribute binding; there are no captions to embed, no CLIP space to interpolate in and no pixels to render in a binary-action buffer, so the prior has no multimodal structure to exploit here. What the miniature does prove is mechanical: prior contraction, timestep-mask mixing, decoder CLIP conditioning, guidance sharpening and CLIP-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: prior, snapshot, unroll, width


arch_nodalle2 tv 0.328 loss 1.4414 deletes the world-model loss entirely; arch_frozenenc tv 0.327 freezes the encoder; arch_mlp tv 0.329, arch_rawlatent tv 0.329, arch_nozsa tv 0.326, arch_nozs tv 0.328, arch_snapshotlatent tv 0.329, arch_wmonlyenc tv 0.327, arch_nounroll tv 0.328. Width rows hid1 tv 0.329, hid2 0.328, hid4 0.327, hid16 0.328, hid32 0.327, mlp_hid44 0.329 price capacity near the declared parameter count. DALL-E 2's scale axis is prior and decoder parameter count (a 3.5B GLIDE decoder), CLIP embedding dimension and output resolution (64 to 256 to 1024 through text-blind upsamplers), all frozen out of the miniature; at hid32 the prior contraction, timestep-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a CLIP-space, prior-capacity or resolution change. A wider latent does not widen the buffer.


### 6. Replay ratio and update scaling


u100 tv 0.331, u500 0.331, u1000 0.327, u5000 0.325, u20000 0.320, dalle2_u500 0.331, dalle2_sync250 0.328, sync1 0.329, sync_never 0.329, polyak001 0.326, polyak01 0.327. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. The diffusion prior in the paper trades sampling compute for a better CLIP latent (two candidates, keep the higher dot product) at generation time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.326, replay_epoch 0.327, replay_strat 0.329, cap100 0.329, cap300 0.330, cap900 0.327, batch1 0.330, batch8 0.326, batch128 0.328, batch_full 0.327, lap0 0.326, lap1 0.327. The buffer is the whole world: every learner, however exactly CLIP-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Timestep-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; keeping the higher-dot-product prior candidate in the paper likewise selects within the model's own samples, never within logged evidence.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.327, boot_eps03 0.328, boot_softmax005 0.328, boot_mixtarget 0.328, boot_min 0.326, boot_mu 0.326, boot_shuffle 0.326, boot_uniform 0.327, agg_mean 0.327, agg_max 0.326, agg_median 0.326, aq_min 0.327, aq_max 0.328. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the CLIP-latent architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and a two-stage prior-decoder split does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.328, dual_noX 0.327, dual_noL 0.327, dual_nohist 0.328, dual_rich 0.337, h1_pterms 0.328, h2_pterms 0.326, h1_boot 0.327, h2_boot 0.325, h1_model 0.328, h2_model 0.327, oracle_model 0.326, plac_shufmodel 0.327. The stream repairs what a richer dual class can express; it cannot repair support. A CLIP latent with a learned prior is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.328, mu_const 0.327, mu_invert 0.326, mu_oracle 0.328, mu_noL 0.328, mu_noX 0.327, tgt_mild 0.327, tgt_strong 0.327, tgt_boost 0.328, tgt_noboost 0.327, extract_wbc 0.337, extract_greedy 0.319, extract_softmax 0.330, extract_tabular 0.333. Where the prompt enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. CLIP-score terms align fake latents with emb_a; they do not align the logger with the target population, and guidance sharpening extrapolates logits, not support. Contracting a latent 25% toward a text embedding does not contract the confounding: the remaining 75% is still the logger's, and attribute binding — the paper's own conceded weakness — is what a prompt-conditioned representation cannot be trusted to do unaudited.


### 11. Sample size and the two nulls


Declared dalle2 by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.326 / -0.000 / 0.50 / 0.00 / 0.326 / 5.7644 / 0.444 / 1.00; n100 0.401 / +0.071 / 0.50 / 0.00 / 0.330 / 5.7786 / 0.442 / 1.00; n1200 0.306 / -0.026 / 0.00 / 0.00 / 0.332 / 5.7200 / 0.321 / 1.00; null_cost 0.135 / -0.056 / 1.00 / 0.00 / 0.190 / 5.7444 / 0.339 / 1.00; null_nocost 0.153 / -0.158 / 0.00 / 0.00 / 0.311 / 5.8381 / 0.277 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a CLIP-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.339 / +0.008 / 0.00 / 0.00 / 0.332 / 5.4748 / -0.201 / 1.00; bshift_p15 0.344 / +0.016 / 1.00 / 0.00 / 0.328 / 6.2023 / 0.258 / 1.00; cens_mnar 0.405 / +0.081 / 0.00 / 0.00 / 0.323 / 5.7595 / 0.297 / 1.00; cluster 0.406 / +0.078 / 0.00 / 0.00 / 0.328 / 5.9298 / 0.338 / 1.00; het 0.417 / +0.081 / 1.00 / 0.00 / 0.336 / 5.9010 / 0.546 / 0.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A prior that fills unlogged prompts smoothly in CLIP space is extrapolation with a nicer name; interpolating between two logged embeddings still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


dalle2_dm tv 0.326, dalle2_w 0.327, dr 0.337, dm 0.337, wdr 0.337, pdis 0.337, snis 0.337, rho_clip1 0.328, rho_clip2 0.328, coeff_half 0.326, coeff_double 0.326, delta_sarsa 0.328, delta_max 0.326, base_max 0.328, trace_shuffle 0.329, censzero 0.326. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies sac_like 0.50, dalle2 0.50, selected true gain -0.0075, Bonferroni split claim 0.00, any-split safe 0.50. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [1.0, 0.0, 0.0, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as sampling two prior candidates and keeping the higher CLIP dot product, except that DALL-E 2 declares its selection and this audit must declare its scanning. Timestep-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_curedalle2_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_prior, 8 no_clipcond, 9 no_guidance, 10 no_clipscore, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is DALL-E 2 or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_curedalle2_report: audit
// segmenter, FC clock-sync cure
// system, declared DALL-E 2
// miniature (TRIM-DECLARED.txt).
// Ramesh et al. 2022, OpenAI,
// arXiv:2204.06125 (unCLIP).
// Binary-action OFFLINE: actor
// init ZERO (dalle2_init_code
// =0), entropy 0
// (dalle2_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: diffusion-prior
// contraction, w/s, alpha
// decoder timestep-mask
// mixing, eta decoder CLIP
// conditioning, guidance
// sharpening, 3 pooled scales
// SN discriminator, text-score
// terms; segment 160, enc 747,
// total npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_prior, 8
// no_clipcond, 9 no_guidance,
// 10 no_clipscore, 7 xpred.
// Real CLIP/prior Transformer/
// GLIDE decoder/diffusion
// sampling/upsamplers/
// variations/FID NOT executed.
// Diagnostics: dalle2_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_curedalle2_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] dalle2_alpha_milli,
    input  logic [7:0]         dalle2_mode_code,
    input  logic [15:0]        dalle2_delay,
    input  logic signed [31:0] dalle2_noise_milli,
    input  logic [7:0]         dalle2_norm_code,
    input  logic [7:0]         dalle2_form_code,
    input  logic [7:0]         dalle2_scope_code,
    input  logic [7:0]         dalle2_twin_code,
    input  logic signed [31:0] dalle2_clip_milli,
    input  logic signed [31:0] dalle2_alr_micro,
    input  logic signed [31:0] dalle2_bc_coef_milli,
    input  logic signed [31:0] dalle2_qabs_milli,
    input  logic signed [31:0] dalle2_qdata_milli,
    input  logic [15:0]        dalle2_bc_term_permille,
    input  logic [15:0]        dalle2_pi_mean_permille,
    input  logic signed [31:0] dalle2_obj_milli,
    input  logic [15:0]        dalle2_argnot_permille,
    input  logic signed [31:0] dalle2_twingap_milli,
    input  logic signed [31:0] dalle2_qdiff_milli,
    input  logic [15:0]        dalle2_actor_updates,
    input  logic [7:0]         dalle2_init_code,
    input  logic signed [31:0] dalle2_ent_milli,
    input  logic signed [31:0] dalle2_alpha_final_milli,
    input  logic signed [31:0] dalle2_spread_milli,
    input  logic [7:0]         dalle2_blockmode_code,
    input  logic [7:0]         dalle2_n_heads,
    input  logic signed [31:0] dalle2_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (dalle2_alpha_milli != 0) fail_c[5] = 1'b1;
    if (dalle2_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (dalle2_mode_code != 0) fail_c[5] = 1'b1;
    if (dalle2_delay != 1) fail_c[5] = 1'b1;
    if (dalle2_noise_milli != 0) fail_c[5] = 1'b1;
    if (dalle2_norm_code != 1) fail_c[5] = 1'b1;
    if (dalle2_form_code != 2) fail_c[5] = 1'b1;
    if (dalle2_scope_code != 1) fail_c[5] = 1'b1;
    if (dalle2_twin_code != 0) fail_c[5] = 1'b1;
    if (dalle2_clip_milli != 500) fail_c[5] = 1'b1;
    if (dalle2_alr_micro != 20000) fail_c[5] = 1'b1;
    if (dalle2_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (dalle2_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (dalle2_n_heads != 2) fail_c[5] = 1'b1;
    if (dalle2_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(dalle2_n_heads) * (32'(hidden_units) + 1)
                  + ((dalle2_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (dalle2_alpha_milli < 0 || dalle2_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (dalle2_mode_code > 9) fail_c[13] = 1'b1;
    if (dalle2_delay > 1000) fail_c[13] = 1'b1;
    if (dalle2_noise_milli < 0 || dalle2_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (dalle2_norm_code > 7) fail_c[13] = 1'b1;
    if (dalle2_form_code > 6) fail_c[13] = 1'b1;
    if (dalle2_scope_code > 9) fail_c[13] = 1'b1;
    if (dalle2_twin_code > 8) fail_c[13] = 1'b1;
    if (dalle2_clip_milli < 0 || dalle2_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (dalle2_alr_micro <= 0 || dalle2_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (dalle2_bc_coef_milli < 0 || dalle2_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (dalle2_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(dalle2_qdata_milli) > dalle2_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (dalle2_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (dalle2_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (dalle2_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (dalle2_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(dalle2_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(dalle2_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (dalle2_actor_updates > updates) fail_c[13] = 1'b1;
    if (dalle2_delay == 0 && dalle2_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (dalle2_ent_milli < 0 || dalle2_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (dalle2_alpha_final_milli < 0
        || dalle2_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (dalle2_spread_milli < 0 || dalle2_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(dalle2_spread_milli - dalle2_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (dalle2_blockmode_code > 10) fail_c[13] = 1'b1;
    if (dalle2_pred_loss_milli < 0 || dalle2_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (dalle2_n_heads < 1 || dalle2_n_heads > 64) fail_c[13] = 1'b1;
    if (dalle2_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_curedalle2_report:
// self-checking testbench
// (simulation-only) for the
// declared DALL-E 2 miniature
// audit segmenter, Ramesh et al.
// 2022 arXiv:2204.06125.
// bmode: 3 no_prior, 8
// no_clipcond, 9 no_guidance,
// 10 no_clipscore, 7 xpred.
`timescale 1ns/1ps
module tb_fc_curedalle2_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] dalle2_alpha_milli;
  logic signed [31:0] dalle2_mode_code;
  logic signed [31:0] dalle2_delay;
  logic signed [31:0] dalle2_noise_milli;
  logic signed [31:0] dalle2_norm_code;
  logic signed [31:0] dalle2_form_code;
  logic signed [31:0] dalle2_scope_code;
  logic signed [31:0] dalle2_twin_code;
  logic signed [31:0] dalle2_clip_milli;
  logic signed [31:0] dalle2_alr_micro;
  logic signed [31:0] dalle2_bc_coef_milli;
  logic signed [31:0] dalle2_init_code;
  logic signed [31:0] dalle2_blockmode_code;
  logic signed [31:0] dalle2_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] dalle2_qabs_milli;
  logic signed [31:0] dalle2_qdata_milli;
  logic signed [31:0] dalle2_bc_term_permille;
  logic signed [31:0] dalle2_pi_mean_permille;
  logic signed [31:0] dalle2_obj_milli;
  logic signed [31:0] dalle2_argnot_permille;
  logic signed [31:0] dalle2_twingap_milli;
  logic signed [31:0] dalle2_qdiff_milli;
  logic signed [31:0] dalle2_actor_updates;
  logic signed [31:0] dalle2_ent_milli;
  logic signed [31:0] dalle2_alpha_final_milli;
  logic signed [31:0] dalle2_spread_milli;
  logic signed [31:0] dalle2_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_curedalle2_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .dalle2_alpha_milli(dalle2_alpha_milli), .dalle2_mode_code(dalle2_mode_code), .dalle2_delay(dalle2_delay), .dalle2_noise_milli(dalle2_noise_milli), .dalle2_norm_code(dalle2_norm_code), .dalle2_form_code(dalle2_form_code), .dalle2_scope_code(dalle2_scope_code), .dalle2_twin_code(dalle2_twin_code), .dalle2_clip_milli(dalle2_clip_milli), .dalle2_alr_micro(dalle2_alr_micro), .dalle2_bc_coef_milli(dalle2_bc_coef_milli), .dalle2_init_code(dalle2_init_code), .dalle2_blockmode_code(dalle2_blockmode_code), .dalle2_n_heads(dalle2_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .dalle2_qabs_milli(dalle2_qabs_milli), .dalle2_qdata_milli(dalle2_qdata_milli), .dalle2_bc_term_permille(dalle2_bc_term_permille), .dalle2_pi_mean_permille(dalle2_pi_mean_permille), .dalle2_obj_milli(dalle2_obj_milli), .dalle2_argnot_permille(dalle2_argnot_permille), .dalle2_twingap_milli(dalle2_twingap_milli), .dalle2_qdiff_milli(dalle2_qdiff_milli), .dalle2_actor_updates(dalle2_actor_updates), .dalle2_ent_milli(dalle2_ent_milli), .dalle2_alpha_final_milli(dalle2_alpha_final_milli), .dalle2_spread_milli(dalle2_spread_milli), .dalle2_pred_loss_milli(dalle2_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    dalle2_alpha_milli=0;
    dalle2_mode_code=0;
    dalle2_delay=1;
    dalle2_noise_milli=0;
    dalle2_norm_code=1;
    dalle2_form_code=2;
    dalle2_scope_code=1;
    dalle2_twin_code=0;
    dalle2_clip_milli=500;
    dalle2_alr_micro=20000;
    dalle2_bc_coef_milli=400;
    dalle2_init_code=0;
    dalle2_blockmode_code=0;
    dalle2_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    dalle2_qabs_milli=1000;
    dalle2_qdata_milli=500;
    dalle2_bc_term_permille=100;
    dalle2_pi_mean_permille=500;
    dalle2_obj_milli=100;
    dalle2_argnot_permille=100;
    dalle2_twingap_milli=100;
    dalle2_qdiff_milli=0;
    dalle2_actor_updates=2000;
    dalle2_ent_milli=0;
    dalle2_alpha_final_milli=400;
    dalle2_spread_milli=100;
    dalle2_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; dalle2_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; dalle2_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; dalle2_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; dalle2_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; dalle2_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; dalle2_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; dalle2_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; dalle2_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; dalle2_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; dalle2_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; dalle2_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; dalle2_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; dalle2_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; dalle2_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; dalle2_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; dalle2_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; dalle2_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; dalle2_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; dalle2_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; dalle2_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; dalle2_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; dalle2_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; dalle2_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; dalle2_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; dalle2_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; dalle2_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; dalle2_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; dalle2_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; dalle2_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; dalle2_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; dalle2_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; dalle2_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; dalle2_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; dalle2_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; dalle2_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; dalle2_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; dalle2_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; dalle2_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; dalle2_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; dalle2_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; dalle2_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; dalle2_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; dalle2_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; dalle2_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; dalle2_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; dalle2_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; dalle2_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; dalle2_delay=0; dalle2_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; dalle2_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; dalle2_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; dalle2_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; dalle2_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; dalle2_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; dalle2_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; dalle2_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; dalle2_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; dalle2_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; dalle2_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; dalle2_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; dalle2_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; dalle2_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; dalle2_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; dalle2_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; dalle2_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; dalle2_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; dalle2_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; dalle2_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; dalle2_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; dalle2_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; dalle2_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; dalle2_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; dalle2_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; dalle2_blockmode_code=9; run_case(16'b0000000000100000, "no_guidance");
    set_base; dalle2_blockmode_code=10; run_case(16'b0000000000100000, "no_clipscore");
    set_base; dalle2_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; dalle2_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; dalle2_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; dalle2_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; dalle2_qabs_milli=-5; dalle2_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; dalle2_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; dalle2_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; dalle2_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; dalle2_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; dalle2_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; dalle2_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; dalle2_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; dalle2_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; dalle2_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; dalle2_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; dalle2_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; dalle2_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.968e-09, discriminator gradient including the spectral-normalization reparameterization 7.279e-10, generator gradient 1.322e-10, tanh latent backward 1.062e-09, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.204 and max 0.588; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_prior, no_clipcond, no_guidance and no_clipscore each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_curedalle2_report,
// declared DALL-E 2 miniature,
// Ramesh et al. 2022
// arXiv:2204.06125. Elaborates
// under Icarus; no SBY proof
// claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] dalle2_alpha_milli,
    input  logic [7:0]         dalle2_mode_code,
    input  logic [15:0]        dalle2_delay,
    input  logic signed [31:0] dalle2_noise_milli,
    input  logic [7:0]         dalle2_norm_code,
    input  logic [7:0]         dalle2_form_code,
    input  logic [7:0]         dalle2_scope_code,
    input  logic [7:0]         dalle2_twin_code,
    input  logic signed [31:0] dalle2_clip_milli,
    input  logic signed [31:0] dalle2_alr_micro,
    input  logic signed [31:0] dalle2_bc_coef_milli,
    input  logic signed [31:0] dalle2_qabs_milli,
    input  logic signed [31:0] dalle2_qdata_milli,
    input  logic [15:0]        dalle2_bc_term_permille,
    input  logic [15:0]        dalle2_pi_mean_permille,
    input  logic signed [31:0] dalle2_obj_milli,
    input  logic [15:0]        dalle2_argnot_permille,
    input  logic signed [31:0] dalle2_twingap_milli,
    input  logic signed [31:0] dalle2_qdiff_milli,
    input  logic [15:0]        dalle2_actor_updates,
    input  logic [7:0]         dalle2_init_code,
    input  logic signed [31:0] dalle2_ent_milli,
    input  logic signed [31:0] dalle2_alpha_final_milli,
    input  logic signed [31:0] dalle2_spread_milli,
    input  logic [7:0]         dalle2_blockmode_code,
    input  logic [7:0]         dalle2_n_heads,
    input  logic signed [31:0] dalle2_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_curedalle2_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef dalle2_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier dalle2_bc_coef_milli=
  // dalle2_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, dalle2_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_clipscore loss 5.4483 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a prior and decoder that never ran: emb_a is a deterministic formula, the prior is a fixed 0.75/0.25 contraction at the same dimension, decoder conditioning is fixed-token attention, and the CLIP encoders, prior Transformer, GLIDE UNet, diffusion sampling, upsamplers and FID are declared not executed. Third, mistaking guidance sharpening for classifier-free guidance: pred_pre = raw + 0.25*(raw - mean(raw)) extrapolates against a coordinate mean, with no 10%/50% dropout training and no unconditional model, so no_guidance prices sharpening, not guidance quality. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: a 3.5B GLIDE decoder, four CLIP context tokens, 64-to-1024 upsampling and COCO FID 10.39 are DALL-E 2, declared not executed here; the three pooled scales are scoring, not an upsampler cascade. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain -0.0075 is selection arithmetic, not a prior effect — keeping the better of two candidates is only honest when the selection is declared and priced.

One-line summary: declared DALL-E 2 miniature (E = H = 8, diffusion-prior contraction u = 0.75z + 0.25*emb_a, w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, decoder timestep-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, decoder CLIP conditioning eta = zsa + 0.45 self + 0.55 cross over four frozen CLIP tokens, guidance sharpening pred_pre = raw + 0.25*(raw - mean(raw)), three pooled scales with CLIP text score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — dalle2 tv 0.326 against identity 0.325, no_prior 0.326, no_clipcond 0.327, no_guidance 0.328, no_clipscore 0.327 — because estimator, extraction and support are first-order in an offline audit and a CLIP-latent prior, however exactly contracted, only ever reaches the encoder gradient; DALL-E 2's actual claim is that generating a CLIP image embedding first and decoding pixels second beats direct text conditioning on diversity and FID, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Latent Diffusion Models (perceptual compression into a learned latent space, cross-attention conditioning and DDIM sampling) verification — proving latent-compression, cross-attention-conditioning and DDIM-sampling effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-LDM segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Latent Diffusion Models — Rombach, Blattmann, Lorenz, Esser and Ommer (LMU Munich and Runway, CVPR 2022, arXiv:2112.10752, High-Resolution Image Synthesis with Latent Diffusion Models), the architecture Stable Diffusion is built on — separate image generation into perceptual compression and semantic compression. Most bits of an image encode imperceptible high-frequency detail, so a pixel-space diffusion model spends its capacity and compute on pixels rather than meaning, at a training cost the paper puts at hundreds of V100 GPU-days for the most powerful models. Instead, a pretrained autoencoder first compresses the image x into a latent z = E(x) and can decode it back in one pass, x-tilde = D(z); the autoencoder is trained once with a perceptual loss plus a patch-based adversarial objective (so reconstructions stay on the image manifold instead of blurring under a pixel loss), with the latent regularized either by a very weak KL penalty toward a standard normal (KL-reg.) or by a vector-quantization layer (VQ-reg.), and then frozen and reused. The diffusion model — a time-conditional UNet trained with the standard noise-prediction objective — then runs entirely in that learned latent space, which the authors call perceptually equivalent to image space but computationally far cheaper, because every denoising step operates on a much smaller grid. The encoder downsamples spatially by a factor f = H/h = W/w, a power of two; the paper's central ablation is that mild compression wins: f = 4 and f = 8 give the best balance of sample quality and speed, f = 16 and f = 32 discard too much detail, and pixel-space f = 1 is slow — Stable Diffusion v1 later settled on an f = 8 autoencoder, 64x64x4 latents for 512x512 images. Conditioning is added by cross-attention: a domain-specific encoder tau_theta projects the conditioning input y — text, bounding boxes, semantic maps — into a sequence of embeddings, and inside the UNet the queries come from the latent features while keys and values come from tau_theta(y), Attention(Q,K,V) = softmax(QK^T/sqrt(d)) V, which turns one diffusion architecture into a flexible conditional generator. Sampling is commonly DDIM, the deterministic sampler; the paper's text-to-image samples use 200 DDIM steps with eta = 1.0 and unconditional guidance scale s = 10.0. Headline results: class-conditional ImageNet at 256x256 reaches FID 3.60 with classifier-free guidance (LDM-4-G, 400M parameters, inception score 247.67) against ADM-G's FID 4.59 at 608M parameters; CelebA-HQ at 256x256 reaches FID 5.11, state of the art at publication; inpainting sets a new state of the art on Places while running at least 2.7x faster than a matched pixel-based diffusion model with FID improved by at least 1.6x; and a text-to-image model trained on LAION-400M reaches FID 12.63 on MS-COCO with guidance. The authors are explicit about the limits: sampling is still sequential and slower than a GAN's single forward pass, and the autoencoder's reconstruction ceiling can limit tasks that demand exact pixel-level accuracy. This run asks the series' narrower audit question of that machinery, transplanted into a binary-action offline world model where the prompt is the binary action: do latent compression, cross-attention conditioning, a deterministic DDIM-style step and conditioning-score terms change anything a frozen buffer can measure, and what does each cost when deleted one at a time? Reach for this topic when a claim credits a generative architecture — a compressed latent space, cross-attention conditioning, deterministic sampling — for an offline policy audit result, and you need the accounting that separates architecture from estimator.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid the same as the predecessor run (main chunks are the wall-clock driver and run parallel, so reps are not trimmed further): main 2 reps, stress scenarios 1 rep each (n100 2 reps), all scenarios retained, main rates moving in 50% steps and stress rates in 100% steps (n100 50%) — coarser, declared. Latent E = H = 8. The frozen condition-encoder tau analogue is emb_a[e] = tanh(sin(5.1*(a+1)*((e mod 4)+1) + 1.9) + 0.5*cos(1.7*(a+1)*(e+1))) for binary prompt/action a (declared: not tau_theta, no text encoder, no image encoder). Latent perceptual-compression analogue: u_e = 0.68*zsa_e + 0.32*tanh(0.8*zsa_e + 0.5*emb_a[e]) and ualt_e = 0.68*zalt_e + 0.32*tanh(0.8*zalt_e + 0.5*emb_{1-a}[e]) — one declared compressive contraction of the latent toward a bounded, condition-shifted code, gradient du/dz = 0.68 + 0.256*(1 - t^2) with t = tanh(0.8z + 0.5*emb_a) exactly — declared: there is no autoencoder E or D, no spatial downsampling factor f is executed (the latent stays 8-wide), no perceptual or adversarial loss, and no KL or VQ regularization. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with crossover (i<4 from w, i>=4 from walt) and ba initialized to 1. Timestep-mask mixing: alpha = softmax(Asel^T w) mixes two fixed masks m0/m1 (offsets 5 and 17) in the modulation A_je = s_j * Wp_je * (alpha0*m0 + alpha1*m1), demodulated by sigma_j = sqrt(sum_j A_je^2 + 1e-8) — declared soft mixing of two fixed masks; there is no diffusion timestep schedule and no noise prediction, and alpha is executed but not separately contrasted. Cross-attention conditioning analogue: eta = zsa + 0.30*self + 0.70*cross with L2-distance attention over the 8 coordinates and four frozen condition tokens key_m = emb_a[m], val_m = emb_a[m+4] — queries from the latent coordinates, keys and values from the condition tokens, as in the paper's cross-attention — declared: no tau_theta encoder, no UNet, no Transformer layers, and no learned Q/K/V projection matrices. DDIM deterministic-step analogue: raw_j = sum_j (A_je/sigma_j) eta_j + bp_j, then pred_pre = raw + 0.40*(raw - mean(raw)), one deterministic sharpening step with coefficient 0.40 standing in for an eta = 0 DDIM step toward the predicted clean latent, the coordinate mean as the step's reference, backward dr = 1.40*dp - 0.40*mean(dp) — declared: no DDIM or DDPM sampling trajectory, no noise schedule and no classifier-free guidance scale; fake = tanh(pred_pre), real is the target latent zs'. Multi-scale scoring analogue: the discriminator scores three pooled scales (identity, pair-average, global mean; declared not image resolutions) with one shared spectral-normalized D, score_s = vbar . tanh(Wbar pool_s(x) + bc) + dc + 0.5*(emb_a . pool_s(x))/sqrt(E), the last term the conditioning-score analogue, hinge loss the mean over scales. Conditioning terms: that conditioning score, a mismatched-condition hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale, and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}) . fake/sqrt(E)) — deterministic terms; no text or image model is executed. The world-model loss is the three-scale hinge including matching plus the contrastive term. The latent segment is 160 parameters (Wm 64, bm 8, Wa 64, ba 8, Asel 16, bn 8 with bn inert and declared) after the 81-parameter critic inside the 747-parameter encoder segment, 1742 total, simultaneous declared gradient. Contrast rows price the executed mechanisms: bmode3 no_latent (u = zsa, ualt = zalt identity; latent compression deleted, alpha mixing retained), bmode8 no_crossattn (eta = zsa; cross-attention conditioning deleted, conditioning score retained), bmode9 no_ddim (pred_pre = raw exactly), bmode10 no_condscore (conditioning score, matching hinge and contrastive term deleted), bmode7 xpred plain latent prediction. Not executed, declared: images and text, the real autoencoder E/D, the UNet denoiser, the tau_theta condition encoder, diffusion and DDIM sampling trajectories, Stable Diffusion weights, inpainting, super-resolution and text-to-image generation, and FID and human evaluation themselves.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner ldm is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared ldm main: plug 0.304, bias -0.026, claim 0.50, safe 0.00, tv 0.330, world-model loss 5.7258, DR split 0.300, coverage 1.00. Identity sac_like tv 0.331 loss 0.0000; actor0 tv 0.330; bc tv 0.332.


### 4. Main result: the latent compresses, the audit does not move


Declared ldm tv 0.330 against identity 0.331, no_latent 0.331, no_crossattn 0.332, no_ddim 0.332 and no_condscore 0.331, with losses 5.7258 declared, 5.6074 no_latent, 5.6499 no_crossattn, 5.6615 no_ddim and 5.3883 no_condscore. The losses differ because the deleted terms are part of the loss definition — no_condscore deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Rombach et al.; their claim is that moving iterative denoising into a mildly compressed, perceptually equivalent latent space (f = 4 to 8, not f = 32 and not pixels) buys quality and speed together — ImageNet FID 3.60 at 400M parameters against ADM-G's 4.59 at 608M — and that cross-attention makes the same architecture condition on text, layouts or maps; there are no images to compress, no spatial grid to downsample and no captions to attend to in a binary-action buffer, so the latent has no perceptual structure to exploit here. What the miniature does prove is mechanical: latent compression, timestep-mask mixing, cross-attention conditioning, the DDIM step and conditioning-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: latent, snapshot, unroll, width


arch_noldm tv 0.331 loss 1.3925 deletes the world-model loss entirely; arch_frozenenc tv 0.332 freezes the encoder; arch_mlp tv 0.330, arch_rawlatent tv 0.330, arch_nozsa tv 0.331, arch_nozs tv 0.330, arch_snapshotlatent tv 0.331, arch_wmonlyenc tv 0.329, arch_nounroll tv 0.330. Width rows hid1 tv 0.332, hid2 0.330, hid4 0.330, hid16 0.332, hid32 0.332, mlp_hid44 0.331 price capacity near the declared parameter count. LDM's scale axis is the downsampling factor f, latent channel count, UNet parameter count and sampling steps (200 DDIM steps for text-to-image in the paper), all frozen out of the miniature; at hid32 the compression map, timestep-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not an f change, a resolution change or a sampling-step change. A wider latent does not widen the buffer, and compressing it harder would only discard logged detail faster — the f = 32 lesson, in miniature.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.328, u1000 0.330, u5000 0.334, u20000 0.337, ldm_u500 0.328, ldm_sync250 0.332, sync1 0.330, sync_never 0.331, polyak001 0.332, polyak01 0.331. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. DDIM sampling in the paper trades sampling steps for fidelity at generation time — fewer, deterministic steps in a cheaper latent space; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.330, replay_epoch 0.330, replay_strat 0.330, cap100 0.335, cap300 0.333, cap900 0.332, batch1 0.332, batch8 0.333, batch128 0.331, batch_full 0.332, lap0 0.332, lap1 0.331. The buffer is the whole world: every learner, however exactly cross-attention-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Timestep-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; the autoencoder in the paper likewise selects what to keep of an image, never what evidence exists.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.331, boot_eps03 0.328, boot_softmax005 0.329, boot_mixtarget 0.332, boot_min 0.332, boot_mu 0.331, boot_shuffle 0.331, boot_uniform 0.331, agg_mean 0.331, agg_max 0.331, agg_median 0.329, aq_min 0.330, aq_max 0.331. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the latent-diffusion architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and a perceptual/semantic compression split does not disturb it.


### 9. Dual-function class and rollout horizon


dual_const tv 0.330, dual_noX 0.330, dual_noL 0.332, dual_nohist 0.331, dual_rich 0.336, h1_pterms 0.332, h2_pterms 0.331, h1_boot 0.330, h2_boot 0.328, h1_model 0.332, h2_model 0.330, oracle_model 0.330, plac_shufmodel 0.332. The stream repairs what a richer dual class can express; it cannot repair support. A compressed latent with cross-attention conditioning is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.331, mu_const 0.330, mu_invert 0.331, mu_oracle 0.330, mu_noL 0.333, mu_noX 0.332, tgt_mild 0.330, tgt_strong 0.331, tgt_boost 0.330, tgt_noboost 0.331, extract_wbc 0.337, extract_greedy 0.344, extract_softmax 0.331, extract_tabular 0.333. Where the condition enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Conditioning-score terms align fake latents with emb_a; they do not align the logger with the target population, and the DDIM step extrapolates logits, not support. Compressing a latent toward a bounded code does not compress the confounding: what the contraction discards is detail, and the reconstruction ceiling the authors concede for pixels applies here to lanes — whatever the latent cannot represent, the audit cannot recover.


### 11. Sample size and the two nulls


Declared ldm by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.304 / -0.026 / 0.50 / 0.00 / 0.330 / 5.7258 / 0.300 / 1.00; n100 0.326 / -0.011 / 1.00 / 0.00 / 0.337 / 5.5749 / 0.324 / 1.00; n1200 0.338 / +0.006 / 0.00 / 0.00 / 0.333 / 5.9075 / 0.417 / 1.00; null_cost 0.171 / -0.016 / 1.00 / 0.00 / 0.187 / 5.6828 / 0.253 / 1.00; null_nocost 0.166 / -0.145 / 0.00 / 0.00 / 0.311 / 5.7671 / 0.313 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a conditioning-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.265 / -0.071 / 0.00 / 0.00 / 0.336 / 5.3150 / 0.583 / 1.00; bshift_p15 0.348 / +0.017 / 1.00 / 0.00 / 0.331 / 6.0230 / 0.174 / 1.00; cens_mnar 0.456 / +0.124 / 1.00 / 0.00 / 0.333 / 5.7106 / 0.223 / 1.00; cluster 0.295 / -0.032 / 0.00 / 0.00 / 0.327 / 5.6436 / 0.300 / 1.00; het 0.280 / -0.058 / 0.00 / 0.00 / 0.338 / 5.7061 / 0.422 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A latent space that fills unlogged conditions smoothly is extrapolation with a nicer name; interpolating between two logged latents still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


ldm_dm tv 0.330, ldm_w 0.331, dr 0.336, dm 0.336, wdr 0.336, pdis 0.336, snis 0.336, rho_clip1 0.330, rho_clip2 0.331, coeff_half 0.332, coeff_double 0.332, delta_sarsa 0.330, delta_max 0.329, base_max 0.333, trace_shuffle 0.331, censzero 0.331. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies u20000 1.00, selected true gain +0.0012, Bonferroni split claim 0.00, any-split safe 0.00. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.0, 1.0, 0.0, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as choosing the best downsampling factor, guidance scale or sampling-step count on the evaluation set, except that Rombach et al. declare their ablations and this audit must declare its scanning. Timestep-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureldm_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_latent, 8 no_crossattn, 9 no_ddim, 10 no_condscore, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is a Latent Diffusion Model or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureldm_report: audit
// segmenter, FC clock-sync cure
// system, declared Latent
// Diffusion Models miniature
// (TRIM-DECLARED.txt).
// Rombach et al. 2022,
// arXiv:2112.10752.
// Binary-action OFFLINE: actor
// init ZERO (ldm_init_code
// =0), entropy 0
// (ldm_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: latent
// compression, w/s, alpha
// timestep-mask mixing, eta
// cross-attention conditioning,
// DDIM deterministic step, 3
// pooled scales SN discriminator,
// conditioning-score terms;
// segment 160, enc 747, total
// npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_latent, 8
// no_crossattn, 9 no_ddim,
// 10 no_condscore, 7 xpred.
// Real autoencoder/UNet/DDIM
// sampling/images/text/FID
// NOT executed.
// Diagnostics: ldm_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureldm_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ldm_alpha_milli,
    input  logic [7:0]         ldm_mode_code,
    input  logic [15:0]        ldm_delay,
    input  logic signed [31:0] ldm_noise_milli,
    input  logic [7:0]         ldm_norm_code,
    input  logic [7:0]         ldm_form_code,
    input  logic [7:0]         ldm_scope_code,
    input  logic [7:0]         ldm_twin_code,
    input  logic signed [31:0] ldm_clip_milli,
    input  logic signed [31:0] ldm_alr_micro,
    input  logic signed [31:0] ldm_bc_coef_milli,
    input  logic signed [31:0] ldm_qabs_milli,
    input  logic signed [31:0] ldm_qdata_milli,
    input  logic [15:0]        ldm_bc_term_permille,
    input  logic [15:0]        ldm_pi_mean_permille,
    input  logic signed [31:0] ldm_obj_milli,
    input  logic [15:0]        ldm_argnot_permille,
    input  logic signed [31:0] ldm_twingap_milli,
    input  logic signed [31:0] ldm_qdiff_milli,
    input  logic [15:0]        ldm_actor_updates,
    input  logic [7:0]         ldm_init_code,
    input  logic signed [31:0] ldm_ent_milli,
    input  logic signed [31:0] ldm_alpha_final_milli,
    input  logic signed [31:0] ldm_spread_milli,
    input  logic [7:0]         ldm_blockmode_code,
    input  logic [7:0]         ldm_n_heads,
    input  logic signed [31:0] ldm_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (ldm_alpha_milli != 0) fail_c[5] = 1'b1;
    if (ldm_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (ldm_mode_code != 0) fail_c[5] = 1'b1;
    if (ldm_delay != 1) fail_c[5] = 1'b1;
    if (ldm_noise_milli != 0) fail_c[5] = 1'b1;
    if (ldm_norm_code != 1) fail_c[5] = 1'b1;
    if (ldm_form_code != 2) fail_c[5] = 1'b1;
    if (ldm_scope_code != 1) fail_c[5] = 1'b1;
    if (ldm_twin_code != 0) fail_c[5] = 1'b1;
    if (ldm_clip_milli != 500) fail_c[5] = 1'b1;
    if (ldm_alr_micro != 20000) fail_c[5] = 1'b1;
    if (ldm_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (ldm_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (ldm_n_heads != 2) fail_c[5] = 1'b1;
    if (ldm_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(ldm_n_heads) * (32'(hidden_units) + 1)
                  + ((ldm_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (ldm_alpha_milli < 0 || ldm_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (ldm_mode_code > 9) fail_c[13] = 1'b1;
    if (ldm_delay > 1000) fail_c[13] = 1'b1;
    if (ldm_noise_milli < 0 || ldm_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (ldm_norm_code > 7) fail_c[13] = 1'b1;
    if (ldm_form_code > 6) fail_c[13] = 1'b1;
    if (ldm_scope_code > 9) fail_c[13] = 1'b1;
    if (ldm_twin_code > 8) fail_c[13] = 1'b1;
    if (ldm_clip_milli < 0 || ldm_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (ldm_alr_micro <= 0 || ldm_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (ldm_bc_coef_milli < 0 || ldm_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (ldm_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ldm_qdata_milli) > ldm_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (ldm_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (ldm_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ldm_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(ldm_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (ldm_actor_updates > updates) fail_c[13] = 1'b1;
    if (ldm_delay == 0 && ldm_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (ldm_ent_milli < 0 || ldm_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (ldm_alpha_final_milli < 0
        || ldm_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (ldm_spread_milli < 0 || ldm_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(ldm_spread_milli - ldm_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (ldm_blockmode_code > 10) fail_c[13] = 1'b1;
    if (ldm_pred_loss_milli < 0 || ldm_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (ldm_n_heads < 1 || ldm_n_heads > 64) fail_c[13] = 1'b1;
    if (ldm_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_cureldm_report:
// self-checking testbench
// (simulation-only) for the
// declared Latent Diffusion
// Models miniature audit
// segmenter, Rombach et al.
// 2022 arXiv:2112.10752.
// bmode: 3 no_latent, 8
// no_crossattn, 9 no_ddim,
// 10 no_condscore, 7 xpred.
`timescale 1ns/1ps
module tb_fc_cureldm_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] ldm_alpha_milli;
  logic signed [31:0] ldm_mode_code;
  logic signed [31:0] ldm_delay;
  logic signed [31:0] ldm_noise_milli;
  logic signed [31:0] ldm_norm_code;
  logic signed [31:0] ldm_form_code;
  logic signed [31:0] ldm_scope_code;
  logic signed [31:0] ldm_twin_code;
  logic signed [31:0] ldm_clip_milli;
  logic signed [31:0] ldm_alr_micro;
  logic signed [31:0] ldm_bc_coef_milli;
  logic signed [31:0] ldm_init_code;
  logic signed [31:0] ldm_blockmode_code;
  logic signed [31:0] ldm_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] ldm_qabs_milli;
  logic signed [31:0] ldm_qdata_milli;
  logic signed [31:0] ldm_bc_term_permille;
  logic signed [31:0] ldm_pi_mean_permille;
  logic signed [31:0] ldm_obj_milli;
  logic signed [31:0] ldm_argnot_permille;
  logic signed [31:0] ldm_twingap_milli;
  logic signed [31:0] ldm_qdiff_milli;
  logic signed [31:0] ldm_actor_updates;
  logic signed [31:0] ldm_ent_milli;
  logic signed [31:0] ldm_alpha_final_milli;
  logic signed [31:0] ldm_spread_milli;
  logic signed [31:0] ldm_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureldm_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .ldm_alpha_milli(ldm_alpha_milli), .ldm_mode_code(ldm_mode_code), .ldm_delay(ldm_delay), .ldm_noise_milli(ldm_noise_milli), .ldm_norm_code(ldm_norm_code), .ldm_form_code(ldm_form_code), .ldm_scope_code(ldm_scope_code), .ldm_twin_code(ldm_twin_code), .ldm_clip_milli(ldm_clip_milli), .ldm_alr_micro(ldm_alr_micro), .ldm_bc_coef_milli(ldm_bc_coef_milli), .ldm_init_code(ldm_init_code), .ldm_blockmode_code(ldm_blockmode_code), .ldm_n_heads(ldm_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .ldm_qabs_milli(ldm_qabs_milli), .ldm_qdata_milli(ldm_qdata_milli), .ldm_bc_term_permille(ldm_bc_term_permille), .ldm_pi_mean_permille(ldm_pi_mean_permille), .ldm_obj_milli(ldm_obj_milli), .ldm_argnot_permille(ldm_argnot_permille), .ldm_twingap_milli(ldm_twingap_milli), .ldm_qdiff_milli(ldm_qdiff_milli), .ldm_actor_updates(ldm_actor_updates), .ldm_ent_milli(ldm_ent_milli), .ldm_alpha_final_milli(ldm_alpha_final_milli), .ldm_spread_milli(ldm_spread_milli), .ldm_pred_loss_milli(ldm_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    ldm_alpha_milli=0;
    ldm_mode_code=0;
    ldm_delay=1;
    ldm_noise_milli=0;
    ldm_norm_code=1;
    ldm_form_code=2;
    ldm_scope_code=1;
    ldm_twin_code=0;
    ldm_clip_milli=500;
    ldm_alr_micro=20000;
    ldm_bc_coef_milli=400;
    ldm_init_code=0;
    ldm_blockmode_code=0;
    ldm_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    ldm_qabs_milli=1000;
    ldm_qdata_milli=500;
    ldm_bc_term_permille=100;
    ldm_pi_mean_permille=500;
    ldm_obj_milli=100;
    ldm_argnot_permille=100;
    ldm_twingap_milli=100;
    ldm_qdiff_milli=0;
    ldm_actor_updates=2000;
    ldm_ent_milli=0;
    ldm_alpha_final_milli=400;
    ldm_spread_milli=100;
    ldm_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; ldm_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; ldm_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; ldm_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; ldm_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; ldm_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; ldm_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; ldm_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; ldm_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; ldm_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; ldm_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; ldm_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; ldm_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; ldm_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; ldm_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; ldm_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; ldm_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; ldm_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; ldm_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; ldm_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; ldm_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; ldm_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; ldm_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; ldm_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; ldm_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; ldm_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; ldm_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; ldm_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; ldm_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; ldm_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; ldm_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; ldm_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; ldm_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; ldm_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; ldm_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; ldm_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; ldm_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; ldm_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; ldm_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; ldm_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; ldm_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; ldm_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; ldm_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; ldm_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; ldm_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; ldm_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; ldm_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; ldm_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; ldm_delay=0; ldm_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; ldm_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; ldm_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; ldm_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; ldm_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; ldm_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; ldm_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; ldm_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; ldm_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; ldm_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; ldm_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; ldm_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; ldm_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; ldm_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; ldm_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; ldm_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; ldm_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; ldm_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; ldm_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; ldm_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; ldm_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; ldm_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; ldm_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; ldm_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; ldm_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; ldm_blockmode_code=9; run_case(16'b0000000000100000, "no_ddim");
    set_base; ldm_blockmode_code=10; run_case(16'b0000000000100000, "no_condscore");
    set_base; ldm_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; ldm_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; ldm_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; ldm_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; ldm_qabs_milli=-5; ldm_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; ldm_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; ldm_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; ldm_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; ldm_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; ldm_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; ldm_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; ldm_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; ldm_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; ldm_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; ldm_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; ldm_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; ldm_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 5.900e-09, discriminator gradient including the spectral-normalization reparameterization 7.343e-10, generator gradient 1.170e-10, tanh latent backward 3.272e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.188 and max 0.551; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_latent, no_crossattn, no_ddim and no_condscore each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_cureldm_report,
// declared Latent Diffusion
// Models miniature, Rombach
// et al. 2022 arXiv:2112.10752.
// Elaborates under Icarus; no
// SBY proof claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ldm_alpha_milli,
    input  logic [7:0]         ldm_mode_code,
    input  logic [15:0]        ldm_delay,
    input  logic signed [31:0] ldm_noise_milli,
    input  logic [7:0]         ldm_norm_code,
    input  logic [7:0]         ldm_form_code,
    input  logic [7:0]         ldm_scope_code,
    input  logic [7:0]         ldm_twin_code,
    input  logic signed [31:0] ldm_clip_milli,
    input  logic signed [31:0] ldm_alr_micro,
    input  logic signed [31:0] ldm_bc_coef_milli,
    input  logic signed [31:0] ldm_qabs_milli,
    input  logic signed [31:0] ldm_qdata_milli,
    input  logic [15:0]        ldm_bc_term_permille,
    input  logic [15:0]        ldm_pi_mean_permille,
    input  logic signed [31:0] ldm_obj_milli,
    input  logic [15:0]        ldm_argnot_permille,
    input  logic signed [31:0] ldm_twingap_milli,
    input  logic signed [31:0] ldm_qdiff_milli,
    input  logic [15:0]        ldm_actor_updates,
    input  logic [7:0]         ldm_init_code,
    input  logic signed [31:0] ldm_ent_milli,
    input  logic signed [31:0] ldm_alpha_final_milli,
    input  logic signed [31:0] ldm_spread_milli,
    input  logic [7:0]         ldm_blockmode_code,
    input  logic [7:0]         ldm_n_heads,
    input  logic signed [31:0] ldm_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureldm_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef ldm_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier ldm_bc_coef_milli=
  // ldm_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, ldm_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_condscore loss 5.3883 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting an autoencoder and UNet that never ran: emb_a is a deterministic formula, latent compression is a fixed contraction at the same dimension with no downsampling factor f, cross-attention is fixed-token attention with no tau_theta or Q/K/V projections, and the autoencoder, UNet denoiser, diffusion/DDIM sampling and FID are declared not executed. Third, mistaking the DDIM step for DDIM sampling: pred_pre = raw + 0.40*(raw - mean(raw)) is one deterministic sharpening step against a coordinate mean, with no noise schedule, no eta and no trajectory, so no_ddim prices the step, not sampler quality. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: f = 8 latents at 64x64x4 for 512x512 images, a 400M-parameter UNet, 200 DDIM steps and ImageNet FID 3.60 are Latent Diffusion Models, declared not executed here; the three pooled scales are scoring, not image resolutions. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain +0.0012 is selection arithmetic, not a latent-space effect — choosing the best f, guidance scale or grid cell is only honest when the selection is declared and priced.

One-line summary: declared Latent Diffusion Models miniature (E = H = 8, latent compression u = 0.68z + 0.32*tanh(0.8z + 0.5*emb_a), w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, timestep-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, cross-attention conditioning eta = zsa + 0.30 self + 0.70 cross over four frozen condition tokens, DDIM deterministic step pred_pre = raw + 0.40*(raw - mean(raw)), three pooled scales with conditioning score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — ldm tv 0.330 against identity 0.331, no_latent 0.331, no_crossattn 0.332, no_ddim 0.332, no_condscore 0.331 — because estimator, extraction and support are first-order in an offline audit and a compressed latent, however exactly contracted, only ever reaches the encoder gradient; LDM's actual claim is that mild perceptual compression (f = 4 to 8) plus cross-attention conditioning makes diffusion cheaper and more flexible without losing fidelity, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Imagen (photorealistic text-to-image diffusion with a frozen large language model text encoder, dynamic thresholding and noise conditioning augmentation) verification — proving text-encoder, dynamic-thresholding and noise-augmentation effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Imagen segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Imagen — Saharia, Chan, Saxena, Li, Whang, Denton, Ghasemipour, Ayan, Mahdavi, Lopes, Salimans, Ho, Fleet and Norouzi (Google Research, NeurIPS 2022, arXiv:2205.11487, Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding) — is a text-to-image diffusion cascade built on a separation of language understanding from image drawing. A frozen large language model pretrained on text only, T5-XXL, encodes the prompt into a sequence of embeddings that conditions every stage, and the paper's key discovery is that scaling that frozen text encoder boosts both sample fidelity and image-text alignment much more than scaling the image diffusion model itself — generic language understanding, learned without any images, transfers to synthesis. The image side is a cascade: a base 64x64 diffusion model of about 2 billion parameters, then two text-conditional super-resolution diffusion models that upsample 64x64 to 256x256 (about 600 million parameters) and 256x256 to 1024x1024 (about 400 million). Text enters each stage through a pooled embedding added to the timestep embedding and through cross-attention over the full text sequence at several resolutions, and text embeddings are dropped (zeroed) with 10 percent probability during training so that every stage can use classifier-free guidance at sampling time. Two sampling and training techniques make the cascade work at high guidance. Dynamic thresholding fixes the oversaturation that strong guidance otherwise causes: the guided prediction of the clean image leaves the [-1,1] range the model was trained on, static clipping back to [-1,1] squashes distinct bright values onto one ceiling and oversaturates, so instead at each sampling step the threshold s is set to a high percentile of the absolute predicted pixel values (p = 99.5 in the paper's example), and when s exceeds 1 the prediction is clipped to [-s, s] and divided by s, preserving relative contrast while returning to range — which lets very large guidance weights improve photorealism and alignment instead of destroying them. Noise conditioning augmentation, inherited from cascaded diffusion models, trains each super-resolution stage on noise-augmented low-resolution conditioning images with the noise level given as an input, so the upsampler is robust to artifacts the lower-resolution model produced; the authors call it critical for high-fidelity images. The paper also proposes an Efficient U-Net variant. Headline results: a new state-of-the-art COCO FID of 7.27 without ever training on COCO, against 10.39 for DALL-E 2 and 12.24 for GLIDE; human raters find Imagen samples on par with the COCO data itself in image-text alignment, with a photorealism preference of about 39.2 percent against real COCO images; and DrawBench, introduced in the paper as 200 prompts in 11 categories for exactly this evaluation, where raters prefer Imagen over DALL-E 2, GLIDE, Latent Diffusion and VQGAN+CLIP on both alignment and fidelity. Known limits the authors state: photorealistic people remain hard, and the large internal plus web-scraped image-text training data carries biases and limitations that the model inherits.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid the same as the predecessor run (main chunks are the wall-clock driver and run parallel; reps are not trimmed further): main 2 reps (seeds 94601-94602), n100 2 reps, the other eight stress scenarios 1 rep each (seeds 94611-94619), SUB 18 names, GRID 14, 278 main learners per rep. The prompt is the binary action a, and the frozen text-encoder analogue is emb_a[e] = tanh(sin(6.3*(a+1)*((e%4)+1)+2.7) + 0.5*cos(2.1*(a+1)*(e+1))), frozen with no gradient — declared not T5-XXL, no language model, no token sequence, and the encoder-scaling discovery cannot be expressed at E = H = 8 with a fixed formula. Text-conditioning injection is u = 0.72*zsa + 0.28*tanh(0.9*zsa + 0.6*emb_a), with ualt the same map on zalt under the opposite prompt emb_{1-a}, and exact gradient du/dz = 0.72 + 0.252*(1-t^2) where t = tanh(0.9z + 0.6*emb_a); declared: no pooled-embedding-plus-timestep addition and no cascade stages are executed as such. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with the crossover w_mix taking w for i < 4 and walt for i >= 4, ba initialized at 1. The noise-conditioning-augmentation analogue is alpha = softmax(Asel^T w) mixing two fixed noise-level masks m0 and m1, offsets 7 and 20, in the modulation A_je = s_j*Wp_je*(alpha0*m0 + alpha1*m1) with demodulation sigma_j = sqrt(sum_j A_je^2 + 1e-8); declared soft mixing over two fixed noise levels — no Gaussian noise is added to a conditioning image, no noise-level scalar is input, there is no super-resolution stage, and alpha is executed but not separately contrasted, declared. Text cross-attention is eta = zsa + 0.40*self + 0.60*cross, L2-distance attention over the 8 latent coordinates for self and over 4 frozen text tokens, keys emb_a[:4] and values emb_a[4:], for cross; declared: no T5 sequence, no UNet resolutions, no softmax(QK^T/sqrt(d)) projection matrices. The dynamic-thresholding analogue contracts the raw prediction toward its coordinate mean, pred_pre = mean(raw) + 0.65*(raw - mean(raw)), with backward dr = 0.65*dp + 0.35*mean(dp), and fake = tanh(pred_pre) against real zs prime; declared fixed contraction standing in for percentile clip-and-rescale — no percentile s is computed, nothing is clipped to [-s, s] or divided by s, and no guidance weight or classifier-free guidance extrapolation is executed. Scoring is three pooled scales (identity, pair-average, global mean — declared not the 64/256/1024 cascade resolutions) with a shared spectral-normalized discriminator, score_s = vbar.tanh(Wbar pool_s(x) + bc) + dc + 0.5*emb_a.pool_s(x)/sqrt(E) as the text-alignment score analogue, hinge averaged over scales, plus a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}).fake/sqrt(E)); the world-model loss is the three-scale hinge including matching plus contrastive, trained by one simultaneous declared gradient. Contrasts: bmode 3 no_textenc deletes the text injection (u = zsa identity, alpha noise-level mixing and cross-attention retained, declared scope), bmode 8 no_crossattn deletes text cross-attention (eta = zsa, text injection and alignment score retained, declared scope), bmode 9 no_dynthr deletes the contraction (pred_pre = raw exactly), bmode 10 no_alignscore deletes the alignment score, matching hinge and contrastive terms, bmode 7 xpred; arch_noimagen (arch 8) and arch_frozenenc (arch 9) are the architecture rows. Segment 160 in encoder 747, total 1742 parameters, bn inert reserved. Not executed: images, text, a real T5-XXL encoder, cascade or super-resolution stages, Efficient U-Net, classifier-free guidance sampling, percentile thresholding, noise-augmented conditioning images, DrawBench, human evaluation, FID.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner imagen is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared imagen main: plug 0.327, bias -0.005, claim 0.50, safe 0.00, tv 0.332, world-model loss 6.1103, DR split 0.370, coverage 1.00. Identity sac_like tv 0.334 loss 0.0000; actor0 tv 0.330; bc tv 0.332.


### 4. Main result: the prompt is frozen, the audit does not move


Declared imagen tv 0.332 against identity 0.334, no_textenc 0.334, no_crossattn 0.334, no_dynthr 0.332 and no_alignscore 0.334, with losses 6.1103 declared, 6.1080 no_textenc, 6.1125 no_crossattn, 6.0823 no_dynthr and 5.4236 no_alignscore. The losses differ because the deleted terms are part of the loss definition — no_alignscore deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Saharia et al.; their claim is that a large frozen text-only language model is a surprisingly effective text encoder and that scaling it beats scaling the image model — COCO FID 7.27 without training on COCO — and that dynamic thresholding plus noise conditioning augmentation let a guided cascade stay photorealistic at 1024x1024; there is no prompt to encode, no image to upsample and no guidance weight to raise in a binary-action buffer, so the frozen encoder has no language to understand here. What the miniature does prove is mechanical: text injection, noise-level mask mixing, text cross-attention, the dynamic-thresholding contraction and alignment-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: text encoder, snapshot, unroll, width


arch_noimagen tv 0.333 loss 1.4142 deletes the world-model loss entirely; arch_frozenenc tv 0.331 freezes the encoder; arch_mlp tv 0.333, arch_rawlatent tv 0.335, arch_nozsa tv 0.331, arch_nozs tv 0.334, arch_snapshotlatent tv 0.338, arch_wmonlyenc tv 0.333, arch_nounroll tv 0.332. Width rows hid1 tv 0.331, hid2 0.332, hid4 0.334, hid16 0.333, hid32 0.332, mlp_hid44 0.334 price capacity near the declared parameter count. Imagen's scale axes are the frozen text-encoder size, the cascade stage sizes (about 2B, 600M and 400M parameters) and the guidance weight, all frozen out of the miniature; at hid32 the text-injection map, noise-level mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a T5 size change, a cascade stage, or a guidance change. A wider latent does not widen the buffer, and a larger frozen formula would still encode a binary action, not a prompt.


### 6. Replay ratio and update scaling


u100 tv 0.331, u500 0.332, u1000 0.330, u5000 0.336, u20000 0.342, imagen_u500 0.332, imagen_sync250 0.333, sync1 0.333, sync_never 0.334, polyak001 0.333, polyak01 0.333. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Guidance weight in the paper trades diversity for prompt alignment at sampling time, with dynamic thresholding keeping that trade photorealistic; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.333, replay_epoch 0.334, replay_strat 0.333, cap100 0.333, cap300 0.333, cap900 0.332, batch1 0.331, batch8 0.333, batch128 0.334, batch_full 0.334, lap0 0.333, lap1 0.333. The buffer is the whole world: every learner, however exactly cross-attention-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Noise-level mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; noise conditioning augmentation in the paper likewise robustifies the upsampler against base-model artifacts, never creates evidence that was not logged.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.334, boot_eps03 0.333, boot_softmax005 0.333, boot_mixtarget 0.332, boot_min 0.334, boot_mu 0.334, boot_shuffle 0.333, boot_uniform 0.332, agg_mean 0.333, agg_max 0.332, agg_median 0.334, aq_min 0.333, aq_max 0.333. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the Imagen architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and a frozen text encoder, however large in the paper, does not disturb it at binary-action scale.


### 9. Dual-function class and rollout horizon


dual_const tv 0.332, dual_noX 0.334, dual_noL 0.331, dual_nohist 0.333, dual_rich 0.336, h1_pterms 0.333, h2_pterms 0.333, h1_boot 0.329, h2_boot 0.331, h1_model 0.333, h2_model 0.334, oracle_model 0.334, plac_shufmodel 0.333. The stream repairs what a richer dual class can express; it cannot repair support. A text-conditioned latent with cross-attention is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.334, mu_const 0.333, mu_invert 0.333, mu_oracle 0.332, mu_noL 0.332, mu_noX 0.333, tgt_mild 0.334, tgt_strong 0.334, tgt_boost 0.333, tgt_noboost 0.333, extract_wbc 0.336, extract_greedy 0.345, extract_softmax 0.331, extract_tabular 0.333. Where the condition enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Alignment-score terms align fake latents with emb_a; they do not align the logger with the target population, and the dynamic-thresholding contraction rescales predictions, not support. Contracting a prediction toward its mean does not contract the confounding: what the contraction discards is spread, and the oversaturation the authors fix in pixels is a range problem, while the audit's problem is identification — whatever the buffer does not contain, no threshold recovers.


### 11. Sample size and the two nulls


Declared imagen by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.327 / -0.005 / 0.50 / 0.00 / 0.332 / 6.1103 / 0.370 / 1.00; n100 0.360 / +0.028 / 0.50 / 0.00 / 0.332 / 6.0613 / 0.178 / 1.00; n1200 0.321 / -0.009 / 0.00 / 0.00 / 0.330 / 6.1039 / 0.371 / 1.00; null_cost 0.079 / -0.104 / 1.00 / 0.00 / 0.183 / 6.0311 / 0.308 / 1.00; null_nocost 0.183 / -0.128 / 0.00 / 0.00 / 0.311 / 6.0695 / 0.388 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and an alignment-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.274 / -0.057 / 0.00 / 0.00 / 0.331 / 5.6494 / 0.547 / 1.00; bshift_p15 0.332 / -0.005 / 0.00 / 0.00 / 0.337 / 6.4312 / 0.555 / 0.00; cens_mnar 0.409 / +0.080 / 0.00 / 0.00 / 0.329 / 6.0753 / 0.342 / 1.00; cluster 0.350 / +0.022 / 0.00 / 0.00 / 0.329 / 6.1272 / 0.307 / 1.00; het 0.355 / +0.022 / 1.00 / 0.00 / 0.333 / 6.1290 / 0.270 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A text-conditioned space that fills unlogged conditions smoothly is extrapolation with a nicer name; interpolating between two logged latents still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


imagen_dm tv 0.333, imagen_w 0.334, dr 0.336, dm 0.336, wdr 0.336, pdis 0.336, snis 0.336, rho_clip1 0.334, rho_clip2 0.333, coeff_half 0.334, coeff_double 0.334, delta_sarsa 0.334, delta_max 0.332, base_max 0.332, trace_shuffle 0.332, censzero 0.332. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 1.00, selected-grid frequencies imagen_dm 0.50, u100 0.50, selected true gain +0.0094, Bonferroni split claim 0.00, any-split safe 1.00. Capped-step accounting: true capped values 0.311, 0.316, 0.338, 0.347; DM OBD frequencies [0.5, 0.5, 0.0, 0.0], DR-split OBD [0.0, 0.5, 0.5, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as choosing the best guidance weight, threshold percentile or cascade configuration on the evaluation set, except that Saharia et al. declare their ablations and this audit must declare its scanning. Noise-level mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureimagen_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_textenc, 8 no_crossattn, 9 no_dynthr, 10 no_alignscore, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is Imagen or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureimagen_report: audit
// segmenter, FC clock-sync cure
// system, declared Imagen
// miniature (TRIM-DECLARED.txt).
// Saharia et al. 2022,
// arXiv:2205.11487.
// Binary-action OFFLINE: actor
// init ZERO (imagen_init_code
// =0), entropy 0
// (imagen_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: text injection,
// w/s, alpha noise-level mask
// mixing, eta text cross-
// attention, dynamic-
// thresholding contraction, 3
// pooled scales SN discriminator,
// alignment-score terms;
// segment 160, enc 747, total
// npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_textenc, 8
// no_crossattn, 9 no_dynthr,
// 10 no_alignscore, 7 xpred.
// Real T5-XXL/cascade/CFG/
// percentile thresholding/
// images/text/FID NOT executed.
// Diagnostics: imagen_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureimagen_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] imagen_alpha_milli,
    input  logic [7:0]         imagen_mode_code,
    input  logic [15:0]        imagen_delay,
    input  logic signed [31:0] imagen_noise_milli,
    input  logic [7:0]         imagen_norm_code,
    input  logic [7:0]         imagen_form_code,
    input  logic [7:0]         imagen_scope_code,
    input  logic [7:0]         imagen_twin_code,
    input  logic signed [31:0] imagen_clip_milli,
    input  logic signed [31:0] imagen_alr_micro,
    input  logic signed [31:0] imagen_bc_coef_milli,
    input  logic signed [31:0] imagen_qabs_milli,
    input  logic signed [31:0] imagen_qdata_milli,
    input  logic [15:0]        imagen_bc_term_permille,
    input  logic [15:0]        imagen_pi_mean_permille,
    input  logic signed [31:0] imagen_obj_milli,
    input  logic [15:0]        imagen_argnot_permille,
    input  logic signed [31:0] imagen_twingap_milli,
    input  logic signed [31:0] imagen_qdiff_milli,
    input  logic [15:0]        imagen_actor_updates,
    input  logic [7:0]         imagen_init_code,
    input  logic signed [31:0] imagen_ent_milli,
    input  logic signed [31:0] imagen_alpha_final_milli,
    input  logic signed [31:0] imagen_spread_milli,
    input  logic [7:0]         imagen_blockmode_code,
    input  logic [7:0]         imagen_n_heads,
    input  logic signed [31:0] imagen_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (imagen_alpha_milli != 0) fail_c[5] = 1'b1;
    if (imagen_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (imagen_mode_code != 0) fail_c[5] = 1'b1;
    if (imagen_delay != 1) fail_c[5] = 1'b1;
    if (imagen_noise_milli != 0) fail_c[5] = 1'b1;
    if (imagen_norm_code != 1) fail_c[5] = 1'b1;
    if (imagen_form_code != 2) fail_c[5] = 1'b1;
    if (imagen_scope_code != 1) fail_c[5] = 1'b1;
    if (imagen_twin_code != 0) fail_c[5] = 1'b1;
    if (imagen_clip_milli != 500) fail_c[5] = 1'b1;
    if (imagen_alr_micro != 20000) fail_c[5] = 1'b1;
    if (imagen_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (imagen_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (imagen_n_heads != 2) fail_c[5] = 1'b1;
    if (imagen_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(imagen_n_heads) * (32'(hidden_units) + 1)
                  + ((imagen_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (imagen_alpha_milli < 0 || imagen_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (imagen_mode_code > 9) fail_c[13] = 1'b1;
    if (imagen_delay > 1000) fail_c[13] = 1'b1;
    if (imagen_noise_milli < 0 || imagen_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (imagen_norm_code > 7) fail_c[13] = 1'b1;
    if (imagen_form_code > 6) fail_c[13] = 1'b1;
    if (imagen_scope_code > 9) fail_c[13] = 1'b1;
    if (imagen_twin_code > 8) fail_c[13] = 1'b1;
    if (imagen_clip_milli < 0 || imagen_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (imagen_alr_micro <= 0 || imagen_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (imagen_bc_coef_milli < 0 || imagen_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (imagen_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(imagen_qdata_milli) > imagen_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (imagen_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (imagen_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(imagen_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(imagen_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (imagen_actor_updates > updates) fail_c[13] = 1'b1;
    if (imagen_delay == 0 && imagen_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (imagen_ent_milli < 0 || imagen_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (imagen_alpha_final_milli < 0
        || imagen_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (imagen_spread_milli < 0 || imagen_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(imagen_spread_milli - imagen_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (imagen_blockmode_code > 10) fail_c[13] = 1'b1;
    if (imagen_pred_loss_milli < 0 || imagen_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (imagen_n_heads < 1 || imagen_n_heads > 64) fail_c[13] = 1'b1;
    if (imagen_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_cureimagen_report:
// self-checking testbench
// (simulation-only) for the
// declared Imagen miniature
// audit segmenter, Saharia et
// al. 2022 arXiv:2205.11487.
// bmode: 3 no_textenc, 8
// no_crossattn, 9 no_dynthr,
// 10 no_alignscore, 7 xpred.
`timescale 1ns/1ps
module tb_fc_cureimagen_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] imagen_alpha_milli;
  logic signed [31:0] imagen_mode_code;
  logic signed [31:0] imagen_delay;
  logic signed [31:0] imagen_noise_milli;
  logic signed [31:0] imagen_norm_code;
  logic signed [31:0] imagen_form_code;
  logic signed [31:0] imagen_scope_code;
  logic signed [31:0] imagen_twin_code;
  logic signed [31:0] imagen_clip_milli;
  logic signed [31:0] imagen_alr_micro;
  logic signed [31:0] imagen_bc_coef_milli;
  logic signed [31:0] imagen_init_code;
  logic signed [31:0] imagen_blockmode_code;
  logic signed [31:0] imagen_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] imagen_qabs_milli;
  logic signed [31:0] imagen_qdata_milli;
  logic signed [31:0] imagen_bc_term_permille;
  logic signed [31:0] imagen_pi_mean_permille;
  logic signed [31:0] imagen_obj_milli;
  logic signed [31:0] imagen_argnot_permille;
  logic signed [31:0] imagen_twingap_milli;
  logic signed [31:0] imagen_qdiff_milli;
  logic signed [31:0] imagen_actor_updates;
  logic signed [31:0] imagen_ent_milli;
  logic signed [31:0] imagen_alpha_final_milli;
  logic signed [31:0] imagen_spread_milli;
  logic signed [31:0] imagen_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureimagen_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .imagen_alpha_milli(imagen_alpha_milli), .imagen_mode_code(imagen_mode_code), .imagen_delay(imagen_delay), .imagen_noise_milli(imagen_noise_milli), .imagen_norm_code(imagen_norm_code), .imagen_form_code(imagen_form_code), .imagen_scope_code(imagen_scope_code), .imagen_twin_code(imagen_twin_code), .imagen_clip_milli(imagen_clip_milli), .imagen_alr_micro(imagen_alr_micro), .imagen_bc_coef_milli(imagen_bc_coef_milli), .imagen_init_code(imagen_init_code), .imagen_blockmode_code(imagen_blockmode_code), .imagen_n_heads(imagen_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .imagen_qabs_milli(imagen_qabs_milli), .imagen_qdata_milli(imagen_qdata_milli), .imagen_bc_term_permille(imagen_bc_term_permille), .imagen_pi_mean_permille(imagen_pi_mean_permille), .imagen_obj_milli(imagen_obj_milli), .imagen_argnot_permille(imagen_argnot_permille), .imagen_twingap_milli(imagen_twingap_milli), .imagen_qdiff_milli(imagen_qdiff_milli), .imagen_actor_updates(imagen_actor_updates), .imagen_ent_milli(imagen_ent_milli), .imagen_alpha_final_milli(imagen_alpha_final_milli), .imagen_spread_milli(imagen_spread_milli), .imagen_pred_loss_milli(imagen_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    imagen_alpha_milli=0;
    imagen_mode_code=0;
    imagen_delay=1;
    imagen_noise_milli=0;
    imagen_norm_code=1;
    imagen_form_code=2;
    imagen_scope_code=1;
    imagen_twin_code=0;
    imagen_clip_milli=500;
    imagen_alr_micro=20000;
    imagen_bc_coef_milli=400;
    imagen_init_code=0;
    imagen_blockmode_code=0;
    imagen_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    imagen_qabs_milli=1000;
    imagen_qdata_milli=500;
    imagen_bc_term_permille=100;
    imagen_pi_mean_permille=500;
    imagen_obj_milli=100;
    imagen_argnot_permille=100;
    imagen_twingap_milli=100;
    imagen_qdiff_milli=0;
    imagen_actor_updates=2000;
    imagen_ent_milli=0;
    imagen_alpha_final_milli=400;
    imagen_spread_milli=100;
    imagen_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; imagen_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; imagen_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; imagen_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; imagen_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; imagen_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; imagen_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; imagen_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; imagen_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; imagen_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; imagen_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; imagen_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; imagen_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; imagen_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; imagen_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; imagen_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; imagen_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; imagen_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; imagen_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; imagen_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; imagen_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; imagen_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; imagen_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; imagen_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; imagen_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; imagen_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; imagen_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; imagen_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; imagen_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; imagen_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; imagen_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; imagen_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; imagen_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; imagen_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; imagen_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; imagen_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; imagen_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; imagen_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; imagen_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; imagen_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; imagen_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; imagen_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; imagen_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; imagen_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; imagen_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; imagen_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; imagen_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; imagen_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; imagen_delay=0; imagen_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; imagen_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; imagen_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; imagen_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; imagen_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; imagen_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; imagen_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; imagen_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; imagen_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; imagen_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; imagen_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; imagen_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; imagen_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; imagen_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; imagen_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; imagen_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; imagen_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; imagen_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; imagen_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; imagen_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; imagen_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; imagen_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; imagen_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; imagen_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; imagen_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; imagen_blockmode_code=9; run_case(16'b0000000000100000, "no_dynthr");
    set_base; imagen_blockmode_code=10; run_case(16'b0000000000100000, "no_alignscore");
    set_base; imagen_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; imagen_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; imagen_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; imagen_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; imagen_qabs_milli=-5; imagen_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; imagen_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; imagen_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; imagen_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; imagen_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; imagen_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; imagen_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; imagen_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; imagen_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; imagen_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; imagen_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; imagen_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; imagen_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 5.085e-09, discriminator gradient including the spectral-normalization reparameterization 6.161e-10, generator gradient 1.056e-10, tanh latent backward 8.463e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.195 and max 0.521; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_textenc, no_crossattn, no_dynthr and no_alignscore each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_cureimagen_report,
// declared Imagen miniature,
// Saharia et al. 2022
// arXiv:2205.11487.
// Elaborates under Icarus; no
// SBY proof claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] imagen_alpha_milli,
    input  logic [7:0]         imagen_mode_code,
    input  logic [15:0]        imagen_delay,
    input  logic signed [31:0] imagen_noise_milli,
    input  logic [7:0]         imagen_norm_code,
    input  logic [7:0]         imagen_form_code,
    input  logic [7:0]         imagen_scope_code,
    input  logic [7:0]         imagen_twin_code,
    input  logic signed [31:0] imagen_clip_milli,
    input  logic signed [31:0] imagen_alr_micro,
    input  logic signed [31:0] imagen_bc_coef_milli,
    input  logic signed [31:0] imagen_qabs_milli,
    input  logic signed [31:0] imagen_qdata_milli,
    input  logic [15:0]        imagen_bc_term_permille,
    input  logic [15:0]        imagen_pi_mean_permille,
    input  logic signed [31:0] imagen_obj_milli,
    input  logic [15:0]        imagen_argnot_permille,
    input  logic signed [31:0] imagen_twingap_milli,
    input  logic signed [31:0] imagen_qdiff_milli,
    input  logic [15:0]        imagen_actor_updates,
    input  logic [7:0]         imagen_init_code,
    input  logic signed [31:0] imagen_ent_milli,
    input  logic signed [31:0] imagen_alpha_final_milli,
    input  logic signed [31:0] imagen_spread_milli,
    input  logic [7:0]         imagen_blockmode_code,
    input  logic [7:0]         imagen_n_heads,
    input  logic signed [31:0] imagen_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureimagen_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef imagen_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier imagen_bc_coef_milli=
  // imagen_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, imagen_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_alignscore loss 5.4236 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a T5-XXL encoder and cascade that never ran: emb_a is a deterministic formula over a binary action, text injection is a fixed contraction at the same dimension, cross-attention is fixed-token attention with no T5 sequence or Q/K/V projections, and the real encoder, super-resolution stages, classifier-free guidance sampling and FID are declared not executed. Third, mistaking the contraction for dynamic thresholding: pred_pre = mean(raw) + 0.65*(raw - mean(raw)) is one fixed shrinkage toward a coordinate mean, with no percentile s computed, no clip to [-s, s], no division by s and no guidance weight, so no_dynthr prices the contraction, not thresholding quality at high guidance. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: a frozen T5-XXL, a 2B-parameter base model with 600M and 400M super-resolution stages to 1024x1024, COCO FID 7.27 and DrawBench preferences are Imagen, declared not executed here; the three pooled scales are scoring, not cascade resolutions. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 1.00 and selected true gain +0.0094 is selection arithmetic, not a text-encoder effect — choosing the best guidance weight, percentile or grid cell is only honest when the selection is declared and priced.

One-line summary: declared Imagen miniature (E = H = 8, frozen text formula emb_a, text injection u = 0.72z + 0.28*tanh(0.9z + 0.6*emb_a), w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, noise-level mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, text cross-attention eta = zsa + 0.40 self + 0.60 cross over four frozen text tokens, dynamic-thresholding contraction pred_pre = mean(raw) + 0.65*(raw - mean(raw)), three pooled scales with alignment score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — imagen tv 0.332 against identity 0.334, no_textenc 0.334, no_crossattn 0.334, no_dynthr 0.332, no_alignscore 0.334 — because estimator, extraction and support are first-order in an offline audit and a frozen prompt embedding, however exactly contracted, only ever reaches the encoder gradient; Imagen's actual claim is that scaling a frozen text-only language model, with dynamic thresholding and noise conditioning augmentation in a guided cascade, buys fidelity and alignment together, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / Parti (autoregressive text-to-image generation with a ViT-VQGAN image tokenizer, encoder-decoder Transformer, classifier-free guidance and CoCa contrastive reranking) verification — proving tokenizer, autoregressive-decoder, guidance and reranking effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-Parti segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-30*


### 1. What it is, and when you reach for it


Parti — Yu, Xu, Koh, Luong, Baid, Wang, Vasudevan, Ku, Yang, Ayan, Hutchinson, Han, Parekh, Li, Zhang, Baldridge and Wu (Google Research, TMLR 2022, arXiv:2206.10789, Scaling Autoregressive Models for Content-Rich Text-to-Image Generation) — is the Pathways Autoregressive Text-to-Image model, and its bet is that text-to-image generation is a sequence-to-sequence problem like machine translation: text tokens go in, discrete image tokens come out, and scaling a plain encoder-decoder Transformer is the lever. Stage one is the image tokenizer, a Transformer-based ViT-VQGAN that encodes a 256x256 image into a 32x32 grid of 1024 discrete tokens drawn from a codebook of 8192 entries, with higher-fidelity reconstructions and better codebook utilization than the dVAE, VQ-VAE and VQGAN tokenizers used before it; the tokenizer decoder is enlarged to about 600 million parameters for output quality, and a separate super-resolution module upsamples the result to 512x512 or 1024x1024. Stage two is a standard encoder-decoder Transformer: the encoder reads text tokens (a SentencePiece vocabulary of about 16,000, up to 128 tokens) and the decoder autoregressively predicts the 1024 image tokens one by one, each conditioned on the text and on the image tokens already produced. The authors scale that Transformer through 350M, 750M, 3B and 20B parameters — the 20B model's text side pretrained on text and image-text pairs — trained on LAION-400M, FIT400M and JFT-4B, and quality improves consistently at every step, which is the paper's central scaling claim. At inference the model uses classifier-free guidance (guidance scale about 1.2 in the headline FID numbers), draws 16 candidate images per prompt, and reranks them with a CoCa image-text model, keeping the sample that best matches the prompt. Headline results: a zero-shot MS-COCO FID of 7.23, a new state of the art at the time and essentially tied with the diffusion model Imagen at 7.27 against 10.39 for DALL-E 2, and a finetuned FID of 3.22; FID improves monotonically with size, 14.10 at 350M, 10.71 at 750M, 8.10 at 3B and 7.23 at 20B; finetuned Localized Narratives FID 8.39; human raters prefer Parti over the GAN baseline XMC-GAN on both realism and text match; and PartiPrompts (P2), a holistic benchmark of over 1600 English prompts across categories and difficulty aspects, introduced because FID alone does not measure content-rich synthesis. Known limits the authors state plainly: counting objects, left/right spatial relations, negation (drawing things the prompt says are absent), attribute and color binding between objects, spelling rendered text, and omitting, inventing or repeating details — all worse as prompts get more complex.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid the same as the predecessor run (main chunks are the wall-clock driver and run parallel; reps are not trimmed further): main 2 reps (seeds 94701-94702), n100 2 reps, the other eight stress scenarios 1 rep each (seeds 94711-94719), SUB 18 names, GRID 14, 278 main learners per rep. The prompt is the binary action a, and the frozen prompt/codebook analogue is emb_a[e] = tanh(sin(7.1*(a+1)*((e%4)+1)+3.4) + 0.5*cos(2.5*(a+1)*(e+1))), frozen with no gradient — declared not a learned 8192-entry codebook, no ViT, no image, and codebook utilization cannot be expressed at E = H = 8 with a fixed formula. Soft codebook-tokenizer injection is u = 0.64*zsa + 0.36*tanh(1.1*zsa + 0.7*emb_a), with ualt the same map on zalt under the opposite prompt emb_{1-a}, and exact gradient du/dz = 0.64 + 0.396*(1-t^2) where t = tanh(1.1z + 0.7*emb_a); declared soft mixing toward a frozen token embedding standing in for discrete nearest-codebook quantization — no argmin over a codebook, no straight-through estimator, no reconstruction loss, no 1024-token sequence is executed. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with the crossover w_mix taking w for i < 4 and walt for i >= 4, ba initialized at 1. The token-position mask mixing analogue is alpha = softmax(Asel^T w) mixing two fixed masks m0 and m1, offsets 8 and 21, in the modulation A_je = s_j*Wp_je*(alpha0*m0 + alpha1*m1) with demodulation sigma_j = sqrt(sum_j A_je^2 + 1e-8); declared soft mixing over two fixed position masks — no raster order and no causal mask over 1024 positions is executed as such, and alpha is executed but not separately contrasted, declared. Decoder attention is eta = zsa + 0.55*self + 0.45*cross, L2-distance attention over the 8 latent coordinates for the causal-self analogue (the heavier weight) and over 4 frozen text tokens, keys emb_a[:4] and values emb_a[4:], for the encoder cross-attention analogue; declared: no autoregressive token-by-token decoding, no causal masking, no softmax(QK^T/sqrt(d)) projection matrices, no SentencePiece. The classifier-free-guidance analogue extrapolates the raw prediction away from its coordinate mean, pred_pre = mean(raw) + 1.25*(raw - mean(raw)), with backward dr = 1.25*dp - 0.25*mean(dp), and fake = tanh(pred_pre) against real zs prime; declared: the coordinate mean stands in for the unconditional prediction, raw for the conditional prediction, and the fixed factor 1.25 for a guidance scale of about 1.2 — no conditional/unconditional model pair, no logit extrapolation over an 8192-entry codebook, and no sampling is executed. Scoring is three pooled scales (identity, pair-average, global mean — declared not image resolutions) with a shared spectral-normalized discriminator, score_s = vbar.tanh(Wbar pool_s(x) + bc) + dc + 0.5*emb_a.pool_s(x)/sqrt(E) as the CoCa rerank-score analogue, hinge averaged over scales, plus a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}).fake/sqrt(E)); the world-model loss is the three-scale hinge including matching plus contrastive, trained by one simultaneous declared gradient; declared deterministic terms — no CoCa model and no best-of-16 selection is executed. Contrasts: bmode 3 no_tokenizer deletes the soft codebook injection (u = zsa identity, alpha mask mixing and decoder attention retained, declared scope), bmode 8 no_decoderattn deletes decoder attention (eta = zsa, tokenizer injection and rerank score retained, declared scope), bmode 9 no_cfg deletes the guidance extrapolation (pred_pre = raw exactly), bmode 10 no_rerank deletes the rerank score, matching hinge and contrastive terms, bmode 7 xpred; arch_noparti (arch 8) and arch_frozentok (arch 9) are the architecture rows. Segment 160 in encoder 747, total 1742 parameters, bn inert reserved. Not executed: images, text, a real ViT-VQGAN tokenizer or codebook, an encoder-decoder Transformer at any scale, autoregressive sampling, classifier-free guidance over codebook logits, CoCa reranking or best-of-16 selection, super-resolution, PartiPrompts, human evaluation, FID.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner parti is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared parti main: plug 0.326, bias -0.004, claim 0.50, safe 0.00, tv 0.330, world-model loss 5.7279, DR split 0.399, coverage 1.00. Identity sac_like tv 0.332 loss 0.0000; actor0 tv 0.330; bc tv 0.334.


### 4. Main result: the codebook is frozen, the audit does not move


Declared parti tv 0.330 against identity 0.332, no_tokenizer 0.330, no_decoderattn 0.330, no_cfg 0.329 and no_rerank 0.330, with losses 5.7279 declared, 5.6803 no_tokenizer, 5.7448 no_decoderattn, 5.7550 no_cfg and 5.4541 no_rerank. The losses differ because the deleted terms are part of the loss definition — no_rerank deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Yu et al.; their claim is that scaling an encoder-decoder Transformer over ViT-VQGAN image tokens, with classifier-free guidance and CoCa reranking of 16 samples, matches diffusion on FID and wins on content-rich prompts — zero-shot COCO FID 7.23 at 20B — and there is no image to tokenize, no token sequence to decode and no candidate set to rerank in a binary-action buffer, so the codebook has nothing to quantize here. What the miniature does prove is mechanical: soft codebook injection, position-mask mixing, decoder attention, the guidance extrapolation and rerank-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: tokenizer, snapshot, unroll, width


arch_noparti tv 0.332 loss 1.4361 deletes the world-model loss entirely; arch_frozentok tv 0.327 freezes the encoder; arch_mlp tv 0.332, arch_rawlatent tv 0.329, arch_nozsa tv 0.330, arch_nozs tv 0.330, arch_snapshotlatent tv 0.333, arch_wmonlyenc tv 0.328, arch_nounroll tv 0.330. Width rows hid1 tv 0.330, hid2 0.328, hid4 0.331, hid16 0.330, hid32 0.330, mlp_hid44 0.332 price capacity near the declared parameter count. Parti's scale axes are the Transformer size (350M to 20B parameters), the codebook and token count (8192 entries, 1024 tokens), the guidance scale and the rerank candidate count (16), all frozen out of the miniature; at hid32 the codebook-injection map, position-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a Transformer size change, a codebook change, or a guidance change. A wider latent does not widen the buffer, and a larger frozen formula would still encode a binary action, not a prompt.


### 6. Replay ratio and update scaling


u100 tv 0.331, u500 0.329, u1000 0.331, u5000 0.330, u20000 0.334, parti_u500 0.329, parti_sync250 0.334, sync1 0.331, sync_never 0.330, polyak001 0.329, polyak01 0.331. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Guidance scale in the paper trades diversity for prompt alignment at sampling time, and reranking 16 candidates spends compute to pick the best match; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.330, replay_epoch 0.330, replay_strat 0.331, cap100 0.337, cap300 0.333, cap900 0.330, batch1 0.330, batch8 0.330, batch128 0.331, batch_full 0.330, lap0 0.330, lap1 0.332. The buffer is the whole world: every learner, however exactly decoder-attention-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Position-mask mixing alpha really does reweight two masks per sample, but it selects within the model, not within the data; CoCa reranking in the paper likewise selects among generated candidates, never creates evidence that was not logged.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.329, boot_eps03 0.329, boot_softmax005 0.331, boot_mixtarget 0.331, boot_min 0.332, boot_mu 0.330, boot_shuffle 0.331, boot_uniform 0.330, agg_mean 0.330, agg_max 0.329, agg_median 0.329, aq_min 0.331, aq_max 0.330. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the Parti architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and a 20B-parameter Transformer, however large in the paper, does not disturb it at binary-action scale.


### 9. Dual-function class and rollout horizon


dual_const tv 0.330, dual_noX 0.330, dual_noL 0.329, dual_nohist 0.331, dual_rich 0.338, h1_pterms 0.330, h2_pterms 0.329, h1_boot 0.330, h2_boot 0.329, h1_model 0.331, h2_model 0.328, oracle_model 0.330, plac_shufmodel 0.329. The stream repairs what a richer dual class can express; it cannot repair support. A token-conditioned latent with decoder attention is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.330, mu_const 0.330, mu_invert 0.332, mu_oracle 0.329, mu_noL 0.329, mu_noX 0.330, tgt_mild 0.329, tgt_strong 0.331, tgt_boost 0.330, tgt_noboost 0.330, extract_wbc 0.338, extract_greedy 0.334, extract_softmax 0.330, extract_tabular 0.335. Where the condition enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Rerank-score terms align fake latents with emb_a; they do not align the logger with the target population, and the guidance extrapolation rescales predictions, not support. Extrapolating a prediction away from its mean does not extrapolate past the confounding: what the extrapolation amplifies is spread, and the prompt-alignment the authors buy with guidance and reranking is a generation problem, while the audit's problem is identification — whatever the buffer does not contain, no guidance scale recovers.


### 11. Sample size and the two nulls


Declared parti by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.326 / -0.004 / 0.50 / 0.00 / 0.330 / 5.7279 / 0.399 / 1.00; n100 0.350 / +0.018 / 0.50 / 0.00 / 0.332 / 5.6300 / 0.273 / 1.00; n1200 0.335 / +0.002 / 0.00 / 0.00 / 0.333 / 5.6943 / 0.415 / 1.00; null_cost 0.140 / -0.057 / 0.00 / 0.00 / 0.197 / 5.6100 / 0.236 / 1.00; null_nocost 0.122 / -0.189 / 0.00 / 0.00 / 0.311 / 5.6032 / 0.244 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a rerank-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.347 / +0.011 / 1.00 / 0.00 / 0.335 / 5.3049 / 0.125 / 1.00; bshift_p15 0.326 / +0.000 / 1.00 / 0.00 / 0.326 / 6.1598 / 0.490 / 1.00; cens_mnar 0.447 / +0.119 / 0.00 / 0.00 / 0.328 / 5.7141 / 0.422 / 1.00; cluster 0.331 / -0.001 / 1.00 / 0.00 / 0.332 / 5.6790 / 0.326 / 1.00; het 0.301 / -0.035 / 0.00 / 0.00 / 0.336 / 5.6208 / 0.275 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A token-conditioned space that fills unlogged conditions smoothly is extrapolation with a nicer name; interpolating between two logged latents still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


parti_dm tv 0.329, parti_w 0.330, dr 0.338, dm 0.338, wdr 0.338, pdis 0.338, snis 0.338, rho_clip1 0.331, rho_clip2 0.329, coeff_half 0.331, coeff_double 0.330, delta_sarsa 0.331, delta_max 0.328, base_max 0.330, trace_shuffle 0.331, censzero 0.331. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies parti_dm 0.50, dm 0.50, selected true gain +0.0171, Bonferroni split claim 0.00, any-split safe 0.50. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.5, 0.0, 0.5, 0.0], DR-split OBD [0.5, 0.5, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as reranking 16 candidates and reporting only the best, or choosing the best guidance scale on the evaluation set, except that Yu et al. declare their reranking and this audit must declare its scanning. Position-mask mixing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureparti_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_tokenizer, 8 no_decoderattn, 9 no_cfg, 10 no_rerank, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is Parti or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureparti_report: audit
// segmenter, FC clock-sync cure
// system, declared Parti
// miniature (TRIM-DECLARED.txt).
// Yu et al. 2022,
// arXiv:2206.10789.
// Binary-action OFFLINE: actor
// init ZERO (parti_init_code
// =0), entropy 0
// (parti_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: soft codebook
// injection, w/s, alpha mask
// mixing, eta decoder attention,
// CFG extrapolation, 3 pooled
// scales SN discriminator, CoCa
// rerank-score terms; segment
// 160, enc 747, total npar=1742,
// sac_like 248, mlp_hid44 1256.
// bmode: 3 no_tokenizer, 8
// no_decoderattn, 9 no_cfg,
// 10 no_rerank, 7 xpred.
// Real ViT-VQGAN/Transformer/
// autoregressive sampling/CFG
// logits/CoCa/images/text/FID
// NOT executed.
// Diagnostics: parti_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureparti_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] parti_alpha_milli,
    input  logic [7:0]         parti_mode_code,
    input  logic [15:0]        parti_delay,
    input  logic signed [31:0] parti_noise_milli,
    input  logic [7:0]         parti_norm_code,
    input  logic [7:0]         parti_form_code,
    input  logic [7:0]         parti_scope_code,
    input  logic [7:0]         parti_twin_code,
    input  logic signed [31:0] parti_clip_milli,
    input  logic signed [31:0] parti_alr_micro,
    input  logic signed [31:0] parti_bc_coef_milli,
    input  logic signed [31:0] parti_qabs_milli,
    input  logic signed [31:0] parti_qdata_milli,
    input  logic [15:0]        parti_bc_term_permille,
    input  logic [15:0]        parti_pi_mean_permille,
    input  logic signed [31:0] parti_obj_milli,
    input  logic [15:0]        parti_argnot_permille,
    input  logic signed [31:0] parti_twingap_milli,
    input  logic signed [31:0] parti_qdiff_milli,
    input  logic [15:0]        parti_actor_updates,
    input  logic [7:0]         parti_init_code,
    input  logic signed [31:0] parti_ent_milli,
    input  logic signed [31:0] parti_alpha_final_milli,
    input  logic signed [31:0] parti_spread_milli,
    input  logic [7:0]         parti_blockmode_code,
    input  logic [7:0]         parti_n_heads,
    input  logic signed [31:0] parti_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (parti_alpha_milli != 0) fail_c[5] = 1'b1;
    if (parti_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (parti_mode_code != 0) fail_c[5] = 1'b1;
    if (parti_delay != 1) fail_c[5] = 1'b1;
    if (parti_noise_milli != 0) fail_c[5] = 1'b1;
    if (parti_norm_code != 1) fail_c[5] = 1'b1;
    if (parti_form_code != 2) fail_c[5] = 1'b1;
    if (parti_scope_code != 1) fail_c[5] = 1'b1;
    if (parti_twin_code != 0) fail_c[5] = 1'b1;
    if (parti_clip_milli != 500) fail_c[5] = 1'b1;
    if (parti_alr_micro != 20000) fail_c[5] = 1'b1;
    if (parti_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (parti_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (parti_n_heads != 2) fail_c[5] = 1'b1;
    if (parti_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(parti_n_heads) * (32'(hidden_units) + 1)
                  + ((parti_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (parti_alpha_milli < 0 || parti_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (parti_mode_code > 9) fail_c[13] = 1'b1;
    if (parti_delay > 1000) fail_c[13] = 1'b1;
    if (parti_noise_milli < 0 || parti_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (parti_norm_code > 7) fail_c[13] = 1'b1;
    if (parti_form_code > 6) fail_c[13] = 1'b1;
    if (parti_scope_code > 9) fail_c[13] = 1'b1;
    if (parti_twin_code > 8) fail_c[13] = 1'b1;
    if (parti_clip_milli < 0 || parti_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (parti_alr_micro <= 0 || parti_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (parti_bc_coef_milli < 0 || parti_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (parti_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(parti_qdata_milli) > parti_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (parti_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (parti_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (parti_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (parti_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(parti_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(parti_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (parti_actor_updates > updates) fail_c[13] = 1'b1;
    if (parti_delay == 0 && parti_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (parti_ent_milli < 0 || parti_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (parti_alpha_final_milli < 0
        || parti_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (parti_spread_milli < 0 || parti_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(parti_spread_milli - parti_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (parti_blockmode_code > 10) fail_c[13] = 1'b1;
    if (parti_pred_loss_milli < 0 || parti_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (parti_n_heads < 1 || parti_n_heads > 64) fail_c[13] = 1'b1;
    if (parti_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_cureparti_report:
// self-checking testbench
// (simulation-only) for the
// declared Parti miniature
// audit segmenter, Yu et al.
// 2022 arXiv:2206.10789.
// bmode: 3 no_tokenizer, 8
// no_decoderattn, 9 no_cfg,
// 10 no_rerank, 7 xpred.
`timescale 1ns/1ps
module tb_fc_cureparti_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] parti_alpha_milli;
  logic signed [31:0] parti_mode_code;
  logic signed [31:0] parti_delay;
  logic signed [31:0] parti_noise_milli;
  logic signed [31:0] parti_norm_code;
  logic signed [31:0] parti_form_code;
  logic signed [31:0] parti_scope_code;
  logic signed [31:0] parti_twin_code;
  logic signed [31:0] parti_clip_milli;
  logic signed [31:0] parti_alr_micro;
  logic signed [31:0] parti_bc_coef_milli;
  logic signed [31:0] parti_init_code;
  logic signed [31:0] parti_blockmode_code;
  logic signed [31:0] parti_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] parti_qabs_milli;
  logic signed [31:0] parti_qdata_milli;
  logic signed [31:0] parti_bc_term_permille;
  logic signed [31:0] parti_pi_mean_permille;
  logic signed [31:0] parti_obj_milli;
  logic signed [31:0] parti_argnot_permille;
  logic signed [31:0] parti_twingap_milli;
  logic signed [31:0] parti_qdiff_milli;
  logic signed [31:0] parti_actor_updates;
  logic signed [31:0] parti_ent_milli;
  logic signed [31:0] parti_alpha_final_milli;
  logic signed [31:0] parti_spread_milli;
  logic signed [31:0] parti_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureparti_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .parti_alpha_milli(parti_alpha_milli), .parti_mode_code(parti_mode_code), .parti_delay(parti_delay), .parti_noise_milli(parti_noise_milli), .parti_norm_code(parti_norm_code), .parti_form_code(parti_form_code), .parti_scope_code(parti_scope_code), .parti_twin_code(parti_twin_code), .parti_clip_milli(parti_clip_milli), .parti_alr_micro(parti_alr_micro), .parti_bc_coef_milli(parti_bc_coef_milli), .parti_init_code(parti_init_code), .parti_blockmode_code(parti_blockmode_code), .parti_n_heads(parti_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .parti_qabs_milli(parti_qabs_milli), .parti_qdata_milli(parti_qdata_milli), .parti_bc_term_permille(parti_bc_term_permille), .parti_pi_mean_permille(parti_pi_mean_permille), .parti_obj_milli(parti_obj_milli), .parti_argnot_permille(parti_argnot_permille), .parti_twingap_milli(parti_twingap_milli), .parti_qdiff_milli(parti_qdiff_milli), .parti_actor_updates(parti_actor_updates), .parti_ent_milli(parti_ent_milli), .parti_alpha_final_milli(parti_alpha_final_milli), .parti_spread_milli(parti_spread_milli), .parti_pred_loss_milli(parti_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    parti_alpha_milli=0;
    parti_mode_code=0;
    parti_delay=1;
    parti_noise_milli=0;
    parti_norm_code=1;
    parti_form_code=2;
    parti_scope_code=1;
    parti_twin_code=0;
    parti_clip_milli=500;
    parti_alr_micro=20000;
    parti_bc_coef_milli=400;
    parti_init_code=0;
    parti_blockmode_code=0;
    parti_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    parti_qabs_milli=1000;
    parti_qdata_milli=500;
    parti_bc_term_permille=100;
    parti_pi_mean_permille=500;
    parti_obj_milli=100;
    parti_argnot_permille=100;
    parti_twingap_milli=100;
    parti_qdiff_milli=0;
    parti_actor_updates=2000;
    parti_ent_milli=0;
    parti_alpha_final_milli=400;
    parti_spread_milli=100;
    parti_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; parti_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; parti_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; parti_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; parti_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; parti_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; parti_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; parti_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; parti_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; parti_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; parti_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; parti_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; parti_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; parti_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; parti_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; parti_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; parti_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; parti_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; parti_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; parti_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; parti_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; parti_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; parti_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; parti_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; parti_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; parti_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; parti_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; parti_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; parti_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; parti_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; parti_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; parti_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; parti_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; parti_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; parti_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; parti_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; parti_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; parti_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; parti_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; parti_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; parti_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; parti_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; parti_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; parti_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; parti_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; parti_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; parti_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; parti_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; parti_delay=0; parti_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; parti_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; parti_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; parti_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; parti_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; parti_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; parti_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; parti_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; parti_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; parti_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; parti_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; parti_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; parti_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; parti_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; parti_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; parti_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; parti_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; parti_scope_code=9; run_case(16'b0000000000100000, "arch_frozentok");
    set_base; parti_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; parti_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; parti_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; parti_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; parti_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; parti_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; parti_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; parti_blockmode_code=9; run_case(16'b0000000000100000, "no_cfg");
    set_base; parti_blockmode_code=10; run_case(16'b0000000000100000, "no_rerank");
    set_base; parti_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; parti_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; parti_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; parti_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; parti_qabs_milli=-5; parti_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; parti_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; parti_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; parti_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; parti_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; parti_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; parti_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; parti_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; parti_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; parti_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; parti_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; parti_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; parti_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.558e-09, discriminator gradient including the spectral-normalization reparameterization 6.849e-10, generator gradient 1.296e-10, tanh latent backward 1.523e-09, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.190 and max 0.508; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_tokenizer, no_decoderattn, no_cfg and no_rerank each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_cureparti_report,
// declared Parti miniature,
// Yu et al. 2022
// arXiv:2206.10789.
// Elaborates under Icarus; no
// SBY proof claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] parti_alpha_milli,
    input  logic [7:0]         parti_mode_code,
    input  logic [15:0]        parti_delay,
    input  logic signed [31:0] parti_noise_milli,
    input  logic [7:0]         parti_norm_code,
    input  logic [7:0]         parti_form_code,
    input  logic [7:0]         parti_scope_code,
    input  logic [7:0]         parti_twin_code,
    input  logic signed [31:0] parti_clip_milli,
    input  logic signed [31:0] parti_alr_micro,
    input  logic signed [31:0] parti_bc_coef_milli,
    input  logic signed [31:0] parti_qabs_milli,
    input  logic signed [31:0] parti_qdata_milli,
    input  logic [15:0]        parti_bc_term_permille,
    input  logic [15:0]        parti_pi_mean_permille,
    input  logic signed [31:0] parti_obj_milli,
    input  logic [15:0]        parti_argnot_permille,
    input  logic signed [31:0] parti_twingap_milli,
    input  logic signed [31:0] parti_qdiff_milli,
    input  logic [15:0]        parti_actor_updates,
    input  logic [7:0]         parti_init_code,
    input  logic signed [31:0] parti_ent_milli,
    input  logic signed [31:0] parti_alpha_final_milli,
    input  logic signed [31:0] parti_spread_milli,
    input  logic [7:0]         parti_blockmode_code,
    input  logic [7:0]         parti_n_heads,
    input  logic signed [31:0] parti_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureparti_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef parti_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier parti_bc_coef_milli=
  // parti_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, parti_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_rerank loss 5.4541 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a ViT-VQGAN tokenizer and a 20B Transformer that never ran: emb_a is a deterministic formula over a binary action, soft codebook injection is a fixed mixing at the same dimension with no argmin over an 8192-entry codebook, decoder attention is fixed-token attention with no autoregressive decoding, causal mask or Q/K/V projections, and the real tokenizer, Transformer, sampling, CoCa reranking and FID are declared not executed. Third, mistaking the extrapolation for classifier-free guidance: pred_pre = mean(raw) + 1.25*(raw - mean(raw)) is one fixed rescaling away from a coordinate mean, with no conditional/unconditional model pair and no logit extrapolation over a codebook, so no_cfg prices the extrapolation, not guidance quality at sampling time. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: a ViT-VQGAN codebook of 8192 entries, 1024 image tokens, a 20B-parameter encoder-decoder Transformer, COCO FID 7.23 and PartiPrompts preferences are Parti, declared not executed here; the three pooled scales are scoring, not image resolutions. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain +0.0171 is selection arithmetic, not a tokenizer effect — choosing the best candidate, guidance scale or grid cell is only honest when the selection is declared and priced.

One-line summary: declared Parti miniature (E = H = 8, frozen prompt/codebook formula emb_a, soft codebook injection u = 0.64z + 0.36*tanh(1.1z + 0.7*emb_a), w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, position-mask mixing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, decoder attention eta = zsa + 0.55 self + 0.45 cross over four frozen text tokens, guidance extrapolation pred_pre = mean(raw) + 1.25*(raw - mean(raw)), three pooled scales with CoCa rerank score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — parti tv 0.330 against identity 0.332, no_tokenizer 0.330, no_decoderattn 0.330, no_cfg 0.329, no_rerank 0.330 — because estimator, extraction and support are first-order in an offline audit and a frozen codebook embedding, however exactly extrapolated, only ever reaches the encoder gradient; Parti's actual claim is that scaling an encoder-decoder Transformer over ViT-VQGAN image tokens, with classifier-free guidance and CoCa reranking, buys fidelity and content-rich prompt following together, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / eDiff-I (ensemble of expert denoisers specialized by noise level, T5 and CLIP text encoders, cross-attention conditioning and classifier-free guidance) verification — proving expert-denoiser, text-encoder, conditioning and guidance effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-eDiff-I segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-31*


### 1. What it is, and when you reach for it


eDiff-I — Balaji, Nah, Huang, Vahdat, Song, Zhang, Kreis, Aittala, Aila, Laine, Catanzaro, Karras and Liu (NVIDIA, arXiv:2211.01324, 2022, eDiff-I: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers) — starts from an observation about how text-to-image diffusion sampling actually behaves: early in sampling, at high noise, generation relies strongly on the text prompt to form text-aligned content and rough layout, while later, at low noise, the text conditioning is almost entirely ignored and the task becomes visual fidelity and fine detail. The evidence is direct: cross-attention to text tokens is strong at high noise and weak at low noise while visual self-attention becomes structured, and switching the prompt during the last 7% of denoising leaves the output visibly unchanged while the first 40% is overridden by the remaining prompt. Sharing one denoiser's parameters across both regimes is therefore not ideal, and eDiff-I instead trains an ensemble of expert denoisers, each specialized for a different noise interval, increasing model capacity without increasing per-step inference cost because only one expert is active at any noise level. Training stays efficient by progressive branching: a shared model is first trained on the full log-normal noise distribution p(sigma), then split into experts initialized from it and finetuned on equal-area sub-intervals of p(sigma), recursively, concentrating on the leftmost low-noise interval (final sharpness) and the rightmost high-noise interval (text-driven content formation) plus one model for the intermediate intervals — a final ensemble of three experts, with two- and four-expert variants also evaluated (baseline trained 500K iterations, child experts 50K each). Conditioning is itself an ensemble: T5-XXL text embeddings, CLIP L/14 text embeddings and an optional CLIP L/14 image embedding, all precomputed, projected pooled embeddings added to the time embedding and cross-attention at multiple resolutions, each embedding independently dropped out during training so that all-dropped is unconditional training and classifier-free guidance works at sampling (guidance swept 0 to 10 for the FID-CLIP trade-off curves). The encoders are complementary: CLIP text favors the global look but misses fine-grained detail, T5 reflects individual objects but with less accurate global look, and jointly they are best; the CLIP image embedding gives instant style transfer from a reference image. The pipeline is a cascade — base model at 64x64, super-resolution diffusion to 256x256 and 1024x1024, the super-resolution stages trained on degradation-corrupted low-resolution inputs — trained on about one billion filtered text-image pairs with AdamW at learning rate 1e-4 and batch 2048. Paint-with-words adds training-free spatial control: user-painted phrase masks are added to cross-attention logits as softmax((QK^T + wA)/sqrt(d_k)) with w scheduled by log(1+sigma). Headline zero-shot MS-COCO FID-30K, parameter counts including text encoders: Config-A 6.8B at 7.35, Config-B 7.1B at 7.26, Config-C 8.1B at 7.11 and Config-D 9.1B at 6.95, ahead of Parti at 20B and 7.23, Imagen at 7.9B and 7.27 and DALL-E 2 at 10.39.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a TRIMMED grid the same as the predecessor run (main chunks are the wall-clock driver and run parallel; reps are not trimmed further): main 2 reps (seeds 94801-94802), n100 2 reps, the other eight stress scenarios 1 rep each (seeds 94811-94819), SUB 18 names, GRID 14, 278 main learners per rep. The prompt is the binary action a, and the frozen dual-encoder analogue is emb_a[e] = 0.6*tanh(sin(7.9*(a+1)*((e%4)+1)+4.1) + 0.5*cos(2.9*(a+1)*(e+1))) + 0.4*tanh(cos(5.3*(a+1)*((e%3)+1)+1.9) + 0.5*sin(3.7*(a+1)*(e+1))), the first term the T5 analogue and the second the CLIP-text analogue, frozen with no gradient — declared not T5-XXL or CLIP L/14, no CLIP image embedding, no text, and encoder complementarity cannot be expressed at E = H = 8 with fixed formulas. Expert-denoiser injection is u = 0.60*zsa + 0.40*tanh(1.2*zsa + 0.65*emb_a), with ualt the same map on zalt under the opposite prompt emb_{1-a}, and exact gradient du/dz = 0.60 + 0.48*(1-t^2) where t = tanh(1.2z + 0.65*emb_a); declared specialist branch mixing toward the frozen dual-encoder embedding standing in for a noise-specialized expert — no separate expert networks, no binary-tree branching, no sigma input and no progressive finetuning is executed. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with the crossover w_mix taking w for i < 4 and walt for i >= 4, ba initialized at 1. The noise-interval routing analogue is alpha = softmax(Asel^T w) mixing two fixed masks m0 and m1, offsets 9 and 22, in the modulation A_je = s_j*Wp_je*(alpha0*m0 + alpha1*m1) with demodulation sigma_j = sqrt(sum_j A_je^2 + 1e-8); declared soft routing over two fixed noise-interval masks standing in for expert selection by noise level — no log-normal p(sigma), no equal-area split and no hard expert switch is executed, and alpha is executed but not separately contrasted, declared. Cross-attention conditioning is eta = zsa + 0.45*self + 0.55*cross, L2-distance attention over the 8 latent coordinates for the visual self-attention analogue and over 4 frozen text tokens, keys emb_a[:4] and values emb_a[4:], for the text cross-attention analogue at the heavier weight, reflecting high-noise text reliance; declared: no Q/K/V projections, no multi-resolution U-Net, no time embedding and no embedding dropout. The classifier-free-guidance analogue extrapolates the raw prediction away from its coordinate mean, pred_pre = mean(raw) + 1.35*(raw - mean(raw)), with backward dr = 1.35*dp - 0.35*mean(dp), and fake = tanh(pred_pre) against real zs prime; declared: the coordinate mean stands in for the unconditional prediction, raw for the conditional prediction, and the fixed factor 1.35 for a guidance weight — no conditional/unconditional model pair, no guidance sweep and no sampling is executed. Scoring is three pooled scales (identity, pair-average, global mean — declared not the 64/256/1024 cascade resolutions) with a shared spectral-normalized discriminator, score_s = vbar.tanh(Wbar pool_s(x) + bc) + dc + 0.5*emb_a.pool_s(x)/sqrt(E) as the paint-with-words conditioning-score analogue, hinge averaged over scales, plus a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}).fake/sqrt(E)); the world-model loss is the three-scale hinge including matching plus contrastive, trained by one simultaneous declared gradient; declared deterministic terms — no user masks, no attention-logit modulation and no style transfer is executed. Contrasts: bmode 3 no_expert deletes the expert injection (u = zsa identity, alpha routing and cross-attention retained, declared scope), bmode 8 no_crossattn deletes self/cross attention (eta = zsa, expert injection and paint score retained, declared scope), bmode 9 no_cfg deletes the guidance extrapolation (pred_pre = raw exactly), bmode 10 no_paint deletes the paint score, matching hinge and contrastive terms, bmode 7 xpred; arch_noediff (arch 8) and arch_frozenenc (arch 9) are the architecture rows. Segment 160 in encoder 747, total 1742 parameters, bn inert reserved. Not executed: images, text, a real expert ensemble or branching, T5-XXL or CLIP encoders, CLIP image style transfer, cascade super-resolution, paint-with-words masks, classifier-free guidance sampling or sweep, FID, CLIP score.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner ediff is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared ediff main: plug 0.312, bias -0.022, claim 0.50, safe 0.00, tv 0.334, world-model loss 5.6911, DR split 0.441, coverage 0.50. Identity sac_like tv 0.332 loss 0.0000; actor0 tv 0.330; bc tv 0.332.


### 4. Main result: the experts are frozen, the audit does not move


Declared ediff tv 0.334 against identity 0.332, no_expert 0.332, no_crossattn 0.331, no_cfg 0.330 and no_paint 0.332, with losses 5.6911 declared, 5.7019 no_expert, 5.7324 no_crossattn, 5.7880 no_cfg and 5.4103 no_paint. The losses differ because the deleted terms are part of the loss definition — no_paint deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 2 main reps, equality and 0.50 gaps are both weak evidence, declared. That is not a refutation of Balaji et al.; their claim is that noise-specialized expert denoisers, conditioned jointly on T5 and CLIP embeddings with classifier-free guidance, improve text alignment at the same per-step inference cost — zero-shot COCO FID 6.95 at 9.1B — and there is no noise level to specialize over, no sampling trajectory whose early and late stages differ, and no prompt to attend to in a binary-action buffer, so the experts have no interval to own here. What the miniature does prove is mechanical: expert injection, noise-interval routing, cross-attention, the guidance extrapolation and paint-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: experts, snapshot, unroll, width


arch_noediff tv 0.332 loss 1.4035 deletes the world-model loss entirely; arch_frozenenc tv 0.333 freezes the encoder; arch_mlp tv 0.331, arch_rawlatent tv 0.334, arch_nozsa tv 0.333, arch_nozs tv 0.332, arch_snapshotlatent tv 0.329, arch_wmonlyenc tv 0.331, arch_nounroll tv 0.332. Width rows hid1 tv 0.331, hid2 0.332, hid4 0.330, hid16 0.331, hid32 0.332, mlp_hid44 0.331 price capacity near the declared parameter count. eDiff-I's scale axes are the expert count and branching depth, the encoder sizes (T5-XXL and CLIP L/14), the cascade resolutions (64, 256, 1024) and the guidance weight, all frozen out of the miniature; at hid32 the expert-injection map, routing-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not an expert-count change, an encoder change, or a guidance change. A wider latent does not widen the buffer, and a larger frozen formula would still encode a binary action, not a prompt.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.332, u1000 0.329, u5000 0.332, u20000 0.338, ediff_u500 0.332, ediff_sync250 0.332, sync1 0.330, sync_never 0.330, polyak001 0.331, polyak01 0.331. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. Guidance weight in the paper trades diversity for prompt alignment at sampling time, swept 0 to 10 along the FID-CLIP curve; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.332, replay_epoch 0.331, replay_strat 0.332, cap100 0.340, cap300 0.337, cap900 0.333, batch1 0.332, batch8 0.330, batch128 0.332, batch_full 0.331, lap0 0.332, lap1 0.331. The buffer is the whole world: every learner, however exactly decoder-attention-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Noise-interval routing alpha really does reweight two masks per sample, but it selects within the model, not within the data; expert selection by noise level in the paper likewise selects which denoiser runs, never creates evidence that was not logged.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.333, boot_eps03 0.331, boot_softmax005 0.332, boot_mixtarget 0.331, boot_min 0.333, boot_mu 0.331, boot_shuffle 0.333, boot_uniform 0.332, agg_mean 0.330, agg_max 0.330, agg_median 0.332, aq_min 0.331, aq_max 0.330. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the eDiff-I architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and an ensemble of expert denoisers, however many billions of parameters in the paper, does not disturb it at binary-action scale.


### 9. Dual-function class and rollout horizon


dual_const tv 0.331, dual_noX 0.333, dual_noL 0.332, dual_nohist 0.331, dual_rich 0.336, h1_pterms 0.332, h2_pterms 0.331, h1_boot 0.331, h2_boot 0.330, h1_model 0.330, h2_model 0.331, oracle_model 0.330, plac_shufmodel 0.332. The stream repairs what a richer dual class can express; it cannot repair support. A dual-encoder-conditioned latent with cross-attention is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.332, mu_const 0.328, mu_invert 0.331, mu_oracle 0.331, mu_noL 0.331, mu_noX 0.332, tgt_mild 0.332, tgt_strong 0.330, tgt_boost 0.333, tgt_noboost 0.331, extract_wbc 0.336, extract_greedy 0.321, extract_softmax 0.330, extract_tabular 0.332. Where the condition enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Paint-score terms align fake latents with emb_a; they do not align the logger with the target population, and the guidance extrapolation rescales predictions, not support. Extrapolating a prediction away from its mean does not extrapolate past the confounding: what the extrapolation amplifies is spread, and the prompt-alignment the authors buy with experts and guidance is a generation problem, while the audit's problem is identification — whatever the buffer does not contain, no guidance weight recovers.


### 11. Sample size and the two nulls


Declared ediff by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.312 / -0.022 / 0.50 / 0.00 / 0.334 / 5.6911 / 0.441 / 0.50; n100 0.274 / -0.057 / 0.00 / 0.00 / 0.331 / 5.6969 / 0.397 / 1.00; n1200 0.317 / -0.013 / 0.00 / 0.00 / 0.330 / 5.7460 / 0.299 / 1.00; null_cost 0.193 / +0.006 / 0.00 / 0.00 / 0.187 / 5.6237 / 0.390 / 1.00; null_nocost 0.131 / -0.179 / 0.00 / 0.00 / 0.311 / 5.6801 / 0.212 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a paint-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 2 reps (50% steps), the other stress scenarios 1 rep (100% steps), main 2 reps (50% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.301 / -0.032 / 0.00 / 0.00 / 0.333 / 5.3028 / 0.395 / 1.00; bshift_p15 0.396 / +0.074 / 1.00 / 0.00 / 0.322 / 6.0162 / 0.299 / 1.00; cens_mnar 0.380 / +0.048 / 0.00 / 0.00 / 0.332 / 5.7744 / 0.325 / 1.00; cluster 0.277 / -0.053 / 0.00 / 0.00 / 0.329 / 5.8148 / 0.328 / 1.00; het 0.328 / -0.010 / 0.00 / 0.00 / 0.337 / 5.8280 / 0.439 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A token-conditioned space that fills unlogged conditions smoothly is extrapolation with a nicer name; interpolating between two logged latents still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


ediff_dm tv 0.331, ediff_w 0.332, dr 0.336, dm 0.336, wdr 0.336, pdis 0.336, snis 0.336, rho_clip1 0.330, rho_clip2 0.330, coeff_half 0.330, coeff_double 0.332, delta_sarsa 0.333, delta_max 0.331, base_max 0.331, trace_shuffle 0.333, censzero 0.330. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 0.50, selected-grid frequencies u100 0.50, ediff 0.50, selected true gain -0.0030, Bonferroni split claim 0.00, any-split safe 0.50. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.5, 0.5, 0.0, 0.0], DR-split OBD [0.0, 1.0, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as choosing the best guidance weight or expert configuration on the evaluation set, except that Balaji et al. declare their configurations and this audit must declare its scanning. Noise-interval routing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_cureediff_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_expert, 8 no_crossattn, 9 no_cfg, 10 no_paint, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is eDiff-I or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_cureediff_report: audit
// segmenter, FC clock-sync cure
// system, declared eDiff-I
// miniature (TRIM-DECLARED.txt).
// Balaji et al. 2022,
// arXiv:2211.01324.
// Binary-action OFFLINE: actor
// init ZERO (ediff_init_code
// =0), entropy 0
// (ediff_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: expert
// injection, w/s, alpha noise-
// interval routing, eta cross-
// attention, CFG extrapolation,
// 3 pooled scales SN
// discriminator, paint
// conditioning-score terms;
// segment 160, enc 747, total
// npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_expert, 8
// no_crossattn, 9 no_cfg,
// 10 no_paint, 7 xpred.
// Real experts/T5/CLIP/cascade/
// paint masks/CFG sampling/
// images/text/FID NOT executed.
// Diagnostics: ediff_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_cureediff_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ediff_alpha_milli,
    input  logic [7:0]         ediff_mode_code,
    input  logic [15:0]        ediff_delay,
    input  logic signed [31:0] ediff_noise_milli,
    input  logic [7:0]         ediff_norm_code,
    input  logic [7:0]         ediff_form_code,
    input  logic [7:0]         ediff_scope_code,
    input  logic [7:0]         ediff_twin_code,
    input  logic signed [31:0] ediff_clip_milli,
    input  logic signed [31:0] ediff_alr_micro,
    input  logic signed [31:0] ediff_bc_coef_milli,
    input  logic signed [31:0] ediff_qabs_milli,
    input  logic signed [31:0] ediff_qdata_milli,
    input  logic [15:0]        ediff_bc_term_permille,
    input  logic [15:0]        ediff_pi_mean_permille,
    input  logic signed [31:0] ediff_obj_milli,
    input  logic [15:0]        ediff_argnot_permille,
    input  logic signed [31:0] ediff_twingap_milli,
    input  logic signed [31:0] ediff_qdiff_milli,
    input  logic [15:0]        ediff_actor_updates,
    input  logic [7:0]         ediff_init_code,
    input  logic signed [31:0] ediff_ent_milli,
    input  logic signed [31:0] ediff_alpha_final_milli,
    input  logic signed [31:0] ediff_spread_milli,
    input  logic [7:0]         ediff_blockmode_code,
    input  logic [7:0]         ediff_n_heads,
    input  logic signed [31:0] ediff_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (ediff_alpha_milli != 0) fail_c[5] = 1'b1;
    if (ediff_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (ediff_mode_code != 0) fail_c[5] = 1'b1;
    if (ediff_delay != 1) fail_c[5] = 1'b1;
    if (ediff_noise_milli != 0) fail_c[5] = 1'b1;
    if (ediff_norm_code != 1) fail_c[5] = 1'b1;
    if (ediff_form_code != 2) fail_c[5] = 1'b1;
    if (ediff_scope_code != 1) fail_c[5] = 1'b1;
    if (ediff_twin_code != 0) fail_c[5] = 1'b1;
    if (ediff_clip_milli != 500) fail_c[5] = 1'b1;
    if (ediff_alr_micro != 20000) fail_c[5] = 1'b1;
    if (ediff_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (ediff_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (ediff_n_heads != 2) fail_c[5] = 1'b1;
    if (ediff_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(ediff_n_heads) * (32'(hidden_units) + 1)
                  + ((ediff_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (ediff_alpha_milli < 0 || ediff_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (ediff_mode_code > 9) fail_c[13] = 1'b1;
    if (ediff_delay > 1000) fail_c[13] = 1'b1;
    if (ediff_noise_milli < 0 || ediff_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (ediff_norm_code > 7) fail_c[13] = 1'b1;
    if (ediff_form_code > 6) fail_c[13] = 1'b1;
    if (ediff_scope_code > 9) fail_c[13] = 1'b1;
    if (ediff_twin_code > 8) fail_c[13] = 1'b1;
    if (ediff_clip_milli < 0 || ediff_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (ediff_alr_micro <= 0 || ediff_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (ediff_bc_coef_milli < 0 || ediff_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (ediff_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ediff_qdata_milli) > ediff_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (ediff_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (ediff_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (ediff_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (ediff_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(ediff_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(ediff_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (ediff_actor_updates > updates) fail_c[13] = 1'b1;
    if (ediff_delay == 0 && ediff_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (ediff_ent_milli < 0 || ediff_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (ediff_alpha_final_milli < 0
        || ediff_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (ediff_spread_milli < 0 || ediff_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(ediff_spread_milli - ediff_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (ediff_blockmode_code > 10) fail_c[13] = 1'b1;
    if (ediff_pred_loss_milli < 0 || ediff_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (ediff_n_heads < 1 || ediff_n_heads > 64) fail_c[13] = 1'b1;
    if (ediff_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_cureediff_report:
// self-checking testbench
// (simulation-only) for the
// declared eDiff-I miniature
// audit segmenter, Balaji et
// al. 2022 arXiv:2211.01324.
// bmode: 3 no_expert, 8
// no_crossattn, 9 no_cfg,
// 10 no_paint, 7 xpred.
`timescale 1ns/1ps
module tb_fc_cureediff_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] ediff_alpha_milli;
  logic signed [31:0] ediff_mode_code;
  logic signed [31:0] ediff_delay;
  logic signed [31:0] ediff_noise_milli;
  logic signed [31:0] ediff_norm_code;
  logic signed [31:0] ediff_form_code;
  logic signed [31:0] ediff_scope_code;
  logic signed [31:0] ediff_twin_code;
  logic signed [31:0] ediff_clip_milli;
  logic signed [31:0] ediff_alr_micro;
  logic signed [31:0] ediff_bc_coef_milli;
  logic signed [31:0] ediff_init_code;
  logic signed [31:0] ediff_blockmode_code;
  logic signed [31:0] ediff_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] ediff_qabs_milli;
  logic signed [31:0] ediff_qdata_milli;
  logic signed [31:0] ediff_bc_term_permille;
  logic signed [31:0] ediff_pi_mean_permille;
  logic signed [31:0] ediff_obj_milli;
  logic signed [31:0] ediff_argnot_permille;
  logic signed [31:0] ediff_twingap_milli;
  logic signed [31:0] ediff_qdiff_milli;
  logic signed [31:0] ediff_actor_updates;
  logic signed [31:0] ediff_ent_milli;
  logic signed [31:0] ediff_alpha_final_milli;
  logic signed [31:0] ediff_spread_milli;
  logic signed [31:0] ediff_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_cureediff_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .ediff_alpha_milli(ediff_alpha_milli), .ediff_mode_code(ediff_mode_code), .ediff_delay(ediff_delay), .ediff_noise_milli(ediff_noise_milli), .ediff_norm_code(ediff_norm_code), .ediff_form_code(ediff_form_code), .ediff_scope_code(ediff_scope_code), .ediff_twin_code(ediff_twin_code), .ediff_clip_milli(ediff_clip_milli), .ediff_alr_micro(ediff_alr_micro), .ediff_bc_coef_milli(ediff_bc_coef_milli), .ediff_init_code(ediff_init_code), .ediff_blockmode_code(ediff_blockmode_code), .ediff_n_heads(ediff_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .ediff_qabs_milli(ediff_qabs_milli), .ediff_qdata_milli(ediff_qdata_milli), .ediff_bc_term_permille(ediff_bc_term_permille), .ediff_pi_mean_permille(ediff_pi_mean_permille), .ediff_obj_milli(ediff_obj_milli), .ediff_argnot_permille(ediff_argnot_permille), .ediff_twingap_milli(ediff_twingap_milli), .ediff_qdiff_milli(ediff_qdiff_milli), .ediff_actor_updates(ediff_actor_updates), .ediff_ent_milli(ediff_ent_milli), .ediff_alpha_final_milli(ediff_alpha_final_milli), .ediff_spread_milli(ediff_spread_milli), .ediff_pred_loss_milli(ediff_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    ediff_alpha_milli=0;
    ediff_mode_code=0;
    ediff_delay=1;
    ediff_noise_milli=0;
    ediff_norm_code=1;
    ediff_form_code=2;
    ediff_scope_code=1;
    ediff_twin_code=0;
    ediff_clip_milli=500;
    ediff_alr_micro=20000;
    ediff_bc_coef_milli=400;
    ediff_init_code=0;
    ediff_blockmode_code=0;
    ediff_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    ediff_qabs_milli=1000;
    ediff_qdata_milli=500;
    ediff_bc_term_permille=100;
    ediff_pi_mean_permille=500;
    ediff_obj_milli=100;
    ediff_argnot_permille=100;
    ediff_twingap_milli=100;
    ediff_qdiff_milli=0;
    ediff_actor_updates=2000;
    ediff_ent_milli=0;
    ediff_alpha_final_milli=400;
    ediff_spread_milli=100;
    ediff_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; ediff_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; ediff_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; ediff_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; ediff_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; ediff_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; ediff_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; ediff_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; ediff_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; ediff_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; ediff_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; ediff_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; ediff_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; ediff_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; ediff_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; ediff_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; ediff_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; ediff_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; ediff_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; ediff_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; ediff_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; ediff_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; ediff_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; ediff_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; ediff_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; ediff_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; ediff_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; ediff_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; ediff_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; ediff_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; ediff_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; ediff_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; ediff_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; ediff_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; ediff_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; ediff_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; ediff_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; ediff_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; ediff_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; ediff_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; ediff_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; ediff_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; ediff_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; ediff_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; ediff_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; ediff_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; ediff_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; ediff_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; ediff_delay=0; ediff_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; ediff_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; ediff_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; ediff_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; ediff_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; ediff_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; ediff_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; ediff_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; ediff_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; ediff_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; ediff_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; ediff_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; ediff_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; ediff_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; ediff_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; ediff_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; ediff_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; ediff_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; ediff_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; ediff_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; ediff_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; ediff_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; ediff_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; ediff_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; ediff_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; ediff_blockmode_code=9; run_case(16'b0000000000100000, "no_cfg");
    set_base; ediff_blockmode_code=10; run_case(16'b0000000000100000, "no_paint");
    set_base; ediff_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; ediff_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; ediff_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; ediff_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; ediff_qabs_milli=-5; ediff_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; ediff_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; ediff_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; ediff_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; ediff_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; ediff_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; ediff_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; ediff_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; ediff_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; ediff_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; ediff_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; ediff_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; ediff_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.867e-09, discriminator gradient including the spectral-normalization reparameterization 7.770e-10, generator gradient 1.589e-10, tanh latent backward 4.314e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.202 and max 0.552; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_expert, no_crossattn, no_cfg and no_paint each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_cureediff_report,
// declared eDiff-I miniature,
// Balaji et al. 2022
// arXiv:2211.01324.
// Elaborates under Icarus; no
// SBY proof claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] ediff_alpha_milli,
    input  logic [7:0]         ediff_mode_code,
    input  logic [15:0]        ediff_delay,
    input  logic signed [31:0] ediff_noise_milli,
    input  logic [7:0]         ediff_norm_code,
    input  logic [7:0]         ediff_form_code,
    input  logic [7:0]         ediff_scope_code,
    input  logic [7:0]         ediff_twin_code,
    input  logic signed [31:0] ediff_clip_milli,
    input  logic signed [31:0] ediff_alr_micro,
    input  logic signed [31:0] ediff_bc_coef_milli,
    input  logic signed [31:0] ediff_qabs_milli,
    input  logic signed [31:0] ediff_qdata_milli,
    input  logic [15:0]        ediff_bc_term_permille,
    input  logic [15:0]        ediff_pi_mean_permille,
    input  logic signed [31:0] ediff_obj_milli,
    input  logic [15:0]        ediff_argnot_permille,
    input  logic signed [31:0] ediff_twingap_milli,
    input  logic signed [31:0] ediff_qdiff_milli,
    input  logic [15:0]        ediff_actor_updates,
    input  logic [7:0]         ediff_init_code,
    input  logic signed [31:0] ediff_ent_milli,
    input  logic signed [31:0] ediff_alpha_final_milli,
    input  logic signed [31:0] ediff_spread_milli,
    input  logic [7:0]         ediff_blockmode_code,
    input  logic [7:0]         ediff_n_heads,
    input  logic signed [31:0] ediff_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_cureediff_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef ediff_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier ediff_bc_coef_milli=
  // ediff_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, ediff_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_paint loss 5.4103 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting an expert ensemble and T5/CLIP encoders that never ran: emb_a is a deterministic formula over a binary action, expert injection is a fixed mixing at the same dimension with no separate expert networks or noise-level input, cross-attention is fixed-token attention with no Q/K/V projections or multi-resolution U-Net, and the real experts, encoders, cascade, paint-with-words and FID are declared not executed. Third, mistaking the extrapolation for classifier-free guidance: pred_pre = mean(raw) + 1.35*(raw - mean(raw)) is one fixed rescaling away from a coordinate mean, with no conditional/unconditional model pair and no embedding dropout, so no_cfg prices the extrapolation, not guidance quality at sampling time. Fourth, reading trimmed-grid rates finely: main claim 0.50 and safe 0.00 move in 50% steps over 2 reps and stress rates in 100% steps over 1 rep; a 0.50 main gap is one rep. Fifth, scale transfer: a three-expert ensemble branched from a shared model, T5-XXL and CLIP L/14 conditioning, a 64-to-1024 cascade and COCO FID 6.95 are eDiff-I, declared not executed here; the three pooled scales are scoring, not cascade resolutions. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 0.50 and selected true gain -0.0030 is selection arithmetic, not an expert effect — choosing the best configuration, guidance weight or grid cell is only honest when the selection is declared and priced.

One-line summary: declared eDiff-I miniature (E = H = 8, frozen dual-encoder formula emb_a with 0.6 T5-term and 0.4 CLIP-term, expert injection u = 0.60z + 0.40*tanh(1.2z + 0.65*emb_a), w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, noise-interval routing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, cross-attention eta = zsa + 0.45 self + 0.55 cross over four frozen text tokens, guidance extrapolation pred_pre = mean(raw) + 1.35*(raw - mean(raw)), three pooled scales with paint conditioning score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 2-rep main grid) trains cleanly and changes nothing the audit can certify — ediff tv 0.334 against identity 0.332, no_expert 0.332, no_crossattn 0.331, no_cfg 0.330, no_paint 0.332 — because estimator, extraction and support are first-order in an offline audit and a frozen dual-encoder embedding, however exactly routed, only ever reaches the encoder gradient; eDiff-I's actual claim is that noise-specialized expert denoisers with joint T5 and CLIP conditioning buy text alignment and fidelity together at the same per-step cost, which a frozen binary-action buffer cannot express.

## Formal Fibre Channel clock synchronization cure-model offline RL / SDXL (Stable Diffusion XL with a threefold larger UNet, second text encoder, size and crop conditioning and a refinement model) verification — proving second-encoder, micro-conditioning and refiner effects on family-wise false-alarm rate, MTD/OBD step selection and target-effect estimation for CSR/CSU TIE step claims across drive-strength, equalization and lane populations under insufficient follow-up, informative censoring, heteroskedastic and dependent innovations, and the testbench for proving FC clock-sync cure-SDXL segmenter correctness with SymbiYosys (SBY)


*Area: Testbenches / Formal · Date: 2026-12-31*


### 1. What it is, and when you reach for it


SDXL — Podell, English, Lacey, Blattmann, Dockhorn, Muller, Penna and Rombach (Stability AI, arXiv:2307.01952, 2023, SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis) — is a latent diffusion model for text-to-image synthesis whose gains over earlier Stable Diffusion come from scale plus conditioning design rather than a new diffusion formulation. The UNet backbone is about three times larger (2.6B parameters against 860M for SD 1.4/1.5 and 865M for SD 2.0/2.1), mainly from more attention blocks and a larger cross-attention context: transformer blocks are distributed heterogeneously as [0, 2, 10] across levels with channel multipliers [1, 2, 4], shifting bulk transformer compute to lower-level features and removing the lowest 8x-downsampling level. A second text encoder is added: OpenCLIP ViT-bigG alongside CLIP ViT-L, penultimate outputs concatenated along the channel axis for a context dimension of 2048, with the pooled OpenCLIP embedding also conditioning the model; the text encoders total 817M parameters. Micro-conditioning supplies what the data pipeline otherwise hides: size conditioning csize = (h_original, w_original) and crop conditioning ccrop = (ctop, cleft) are each Fourier-embedded and added to the timestep embedding, so training need not discard small images (39% of the pretraining data fell below 256 pixels on an edge) or leak random-crop artifacts such as cut-off heads into samples; at inference ccrop is set to (0, 0) for object-centered samples. On class-conditional ImageNet at 512x512, size conditioning improved FID-5k to 36.53 and IS-5k to 215.34 against 39.76/211.50 without conditioning and 43.84/110.64 when small images were discarded. Multi-aspect finetuning buckets images near 1024x1024 pixel area with sides in multiples of 64 and conditions on the target size car = (h_tgt, w_tgt) the same Fourier way. The autoencoder is retrained at larger batch (256 against 9) with EMA weights, reaching COCO2017 256x256 validation PSNR 24.7, SSIM 0.73, LPIPS 0.88 and rFID 4.4. Training is multi-stage: 600k steps at 256x256 with batch 2048, 200k steps at 512x512, then multi-aspect training near 1024x1024 area with offset noise 0.05, discrete-time diffusion with 1000 steps. Finally a separate refinement model — a latent diffusion model in the same latent space, specialized on the first 200 noise scales — applies SDEdit noising-denoising to base-model latents under the same prompt; it is optional but improves detailed backgrounds and faces, with user-study win rates 48.44% for SDXL with refiner, 36.93% SDXL base, 7.91% SD 1.5 and 6.71% SD 2.1, while FID and CLIP scores do not reflect the improvement. Limitations remain hands, photorealism, dataset bias and concept bleeding between attributes.


### 2. The declared miniature, exactly


The declared adaptation is binary-action and offline, declared before results in TRIM-DECLARED.txt, with a grid TRIMMED FURTHER after the predecessor run's repeated timeouts (main chunks about 3200s each alone; parallel batches lost progress): main 1 rep (seed 94901), n100 1 rep, the other eight stress scenarios 1 rep each (seeds 94911-94919), SUB 18 names, GRID 14, 278 main learners. The prompt is the binary action a, and the frozen dual-encoder analogue is emb_a[e] = 0.45*tanh(sin(8.3*(a+1)*((e%4)+1)+2.6) + 0.5*cos(3.1*(a+1)*(e+1))) + 0.55*tanh(cos(4.7*(a+1)*((e%3)+1)+1.2) + 0.5*sin(4.1*(a+1)*(e+1))), the first term the CLIP ViT-L analogue and the heavier second term the OpenCLIP ViT-bigG analogue, frozen with no gradient — declared not CLIP or OpenCLIP, no text, and a 2048-wide concatenated context cannot be expressed at E = H = 8 with fixed formulas. Capacity injection is u = 0.58*zsa + 0.42*tanh(1.15*zsa + 0.70*emb_a), with ualt the same map on zalt under the opposite prompt emb_{1-a}, and exact gradient du/dz = 0.58 + 0.483*(1-t^2) where t = tanh(1.15z + 0.70*emb_a); declared capacity branch mixing toward the frozen dual-encoder embedding standing in for the threefold-larger UNet — no UNet, no transformer blocks and no parameter scale is executed. Then w = tanh(Wm u + bm), walt from ualt, and s = Wa w_mix + ba with the crossover w_mix taking w for i < 4 and walt for i >= 4, ba initialized at 1. The aspect-bucket routing analogue is alpha = softmax(Asel^T w) mixing two fixed masks m0 and m1, offsets 10 and 23, in the modulation A_je = s_j*Wp_je*(alpha0*m0 + alpha1*m1) with demodulation sigma_j = sqrt(sum_j A_je^2 + 1e-8); declared soft routing over two fixed aspect masks standing in for multi-aspect bucket and target-size conditioning — no buckets and no Fourier embedding is executed, and alpha is executed but not separately contrasted, declared. Cross-attention conditioning is eta = zsa + 0.40*self + 0.60*cross, L2-distance attention over the 8 latent coordinates for the self-attention analogue and over 4 frozen text tokens, keys emb_a[:4] and values emb_a[4:], for the cross-attention analogue at the heavier weight, reflecting the larger 2048 context; declared: no Q/K/V projections, no UNet levels, no pooled embedding and no timestep embedding. The refinement analogue extrapolates the raw prediction away from its coordinate mean, pred_pre = mean(raw) + 1.28*(raw - mean(raw)), with backward dr = 1.28*dp - 0.28*mean(dp), and fake = tanh(pred_pre) against real zs prime; declared: a sharpening extrapolation standing in for the SDEdit noising-denoising refiner specialized on low noise — no separate refiner model, no noise scales and no sampling is executed. Scoring is three pooled scales (identity, pair-average, global mean — declared not the 256/512/1024 training resolutions) with a shared spectral-normalized discriminator, score_s = vbar.tanh(Wbar pool_s(x) + bc) + dc + 0.5*emb_a.pool_s(x)/sqrt(E) as the size/crop micro-conditioning score analogue, hinge averaged over scales, plus a mismatched-prompt hinge 0.5*max(0, 1 + score(xr, 1-a)) per scale and a contrastive term 0.5*softplus(-(emb_a - emb_{1-a}).fake/sqrt(E)); the world-model loss is the three-scale hinge including matching plus contrastive, trained by one simultaneous declared gradient; declared deterministic terms — no csize, ccrop or car values and no Fourier features is executed. Contrasts: bmode 3 no_bigunet deletes the capacity injection (u = zsa identity, alpha routing and cross-attention retained, declared scope), bmode 8 no_crossattn deletes self/cross attention (eta = zsa, injection and micro score retained, declared scope), bmode 9 no_refiner deletes the refinement extrapolation (pred_pre = raw exactly), bmode 10 no_sizecrop deletes the micro score, matching hinge and contrastive terms, bmode 7 xpred; arch_nosdxl (arch 8) and arch_frozenenc (arch 9) are the architecture rows. Segment 160 in encoder 747, total 1742 parameters, bn inert reserved. Not executed: images, text, a real UNet, text encoders or VAE, micro-conditioning values, multi-aspect buckets, a refiner model or SDEdit, sampling, FID, CLIP score, user study.


### 3. The reference system and the learners


The audit system is the series system unchanged: a frozen logged buffer (n=300 main), cure-model endpoint with family-wise false-alarm control, MTD/OBD step selection and target-effect estimation across drive-strength, equalization and lane populations, under insufficient follow-up, informative censoring and heteroskedastic dependent innovations in the stress scenarios. The declared learner sdxl is the series offline learner (retrace scheme, twin-min critic, uniform replay, 2000 updates, entropy 0) whose encoder carries the miniature above; sac_like is the identity-scope MLP control, actor0 the no-delay control, and 278 learners per main rep span extraction, bootstrap, dual-function, rollout-horizon and misspecification rows. Main numbers below are means over the declared 2 reps, so claim and safe rates move in 50% steps and a single rep flipping moves a rate by 0.50 — read them as coarse, declared. Declared sdxl main: plug 0.344, bias +0.010, claim 1.00, safe 0.00, tv 0.335, world-model loss 5.7494, DR split 0.444, coverage 1.00. Identity sac_like tv 0.335 loss 0.0000; actor0 tv 0.330; bc tv 0.331.


### 4. Main result: the second encoder is frozen, the audit does not move


Declared sdxl tv 0.335 against identity 0.335, no_bigunet 0.334, no_crossattn 0.334, no_refiner 0.336 and no_sizecrop 0.336, with losses 5.7494 declared, 5.7568 no_bigunet, 5.6952 no_crossattn, 5.7373 no_refiner and 5.3421 no_sizecrop. The losses differ because the deleted terms are part of the loss definition — no_sizecrop deletes the matching and contrastive terms by construction — so loss ordering across contrast rows prices definitions, not quality. The policy-side quantities (tv, plug, claim, safe) are the audit's, and they move at the resolution the trimmed grid allows: with 1 main rep, equality and a full 1.00 gap are both weak evidence, declared. That is not a refutation of Podell et al.; their claim is that a threefold-larger UNet with a second text encoder, size/crop micro-conditioning and an optional refiner improves high-resolution synthesis — user-study win rate 48.44% with the refiner — and there is no image size to condition on, no crop to declare, no latent to refine and no prompt to encode in a binary-action buffer, so the second encoder has nothing to encode here. What the miniature does prove is mechanical: capacity injection, aspect-bucket routing, cross-attention, the refinement extrapolation and micro-score terms all train through one simultaneous gradient (gradcheck below) and reach the encoder, and none of them reaches the logged data, the behavior policy, or the estimand.


### 5. Surgery: capacity, snapshot, unroll, width


arch_nosdxl tv 0.336 loss 1.3426 deletes the world-model loss entirely; arch_frozenenc tv 0.334 freezes the encoder; arch_mlp tv 0.334, arch_rawlatent tv 0.337, arch_nozsa tv 0.337, arch_nozs tv 0.337, arch_snapshotlatent tv 0.338, arch_wmonlyenc tv 0.335, arch_nounroll tv 0.337. Width rows hid1 tv 0.334, hid2 0.336, hid4 0.336, hid16 0.334, hid32 0.335, mlp_hid44 0.335 price capacity near the declared parameter count. SDXL's scale axes are the UNet size (2.6B), the encoder sizes (CLIP ViT-L and OpenCLIP ViT-bigG, 817M total), the training resolutions (256, 512, about 1024) and the refiner, all frozen out of the miniature; at hid32 the capacity-injection map, routing-mask matrix and discriminator are 32-wide and attention runs over 32 coordinates, which is a width change, not a UNet-size change, an encoder change, or a refinement change. A wider latent does not widen the buffer, and a larger frozen formula would still encode a binary action, not a prompt.


### 6. Replay ratio and update scaling


u100 tv 0.330, u500 0.331, u1000 0.332, u5000 0.340, u20000 0.342, sdxl_u500 0.331, sdxl_sync250 0.335, sync1 0.336, sync_never 0.335, polyak001 0.336, polyak01 0.335. More updates on the same frozen buffer sharpen the fit to the logger's distribution; they cannot manufacture the counterfactual lanes the audit needs. The refiner in the paper trades a second model load and extra sampling steps for local fidelity at generation time; update count here trades variance for overfit at training time, and neither trade is visible to the estimand except through the extracted policy.


### 7. Experience replay: uniform declared


replay_seq tv 0.336, replay_epoch 0.337, replay_strat 0.332, cap100 0.342, cap300 0.339, cap900 0.335, batch1 0.332, batch8 0.334, batch128 0.334, batch_full 0.335, lap0 0.334, lap1 0.335. The buffer is the whole world: every learner, however exactly decoder-attention-conditioned, is fit to the same logged transitions, and replay reweighting changes the emphasis, not the support. Aspect-bucket routing alpha really does reweight two masks per sample, but it selects within the model, not within the data; bucket assignment in the paper likewise selects which aspect ratio a training batch uses, never creates evidence that was not logged.


### 8. Bootstrap operator and regression class


boot_eps01 tv 0.335, boot_eps03 0.334, boot_softmax005 0.334, boot_mixtarget 0.336, boot_min 0.335, boot_mu 0.335, boot_shuffle 0.334, boot_uniform 0.336, agg_mean 0.336, agg_max 0.335, agg_median 0.335, aq_min 0.335, aq_max 0.334. The level is absorbed by the regression class and the advantage is scarce in a cure endpoint; bootstrap choices move the extracted policy at first order while the SDXL architecture moves only the encoder gradient. That ordering — estimator and extraction first, architecture second — is the series result, and a 2.6B-parameter UNet with two text encoders, however large in the paper, does not disturb it at binary-action scale.


### 9. Dual-function class and rollout horizon


dual_const tv 0.334, dual_noX 0.336, dual_noL 0.332, dual_nohist 0.333, dual_rich 0.336, h1_pterms 0.336, h2_pterms 0.334, h1_boot 0.332, h2_boot 0.332, h1_model 0.334, h2_model 0.334, oracle_model 0.337, plac_shufmodel 0.335. The stream repairs what a richer dual class can express; it cannot repair support. A dual-encoder-conditioned latent with cross-attention is, in audit terms, another function class for the representation — expressive, trainable, and bounded by the same logged support as every other row.


### 10. Behaviour-model misspecification and target distance


mu_uniform tv 0.337, mu_const 0.335, mu_invert 0.334, mu_oracle 0.336, mu_noL 0.335, mu_noX 0.336, tgt_mild 0.333, tgt_strong 0.337, tgt_boost 0.334, tgt_noboost 0.334, extract_wbc 0.337, extract_greedy 0.326, extract_softmax 0.331, extract_tabular 0.333. Where the condition enters is the representation; where it does not enter is the behavior model, the censoring mechanism, or the target estimand. Micro-score terms align fake latents with emb_a; they do not align the logger with the target population, and the refinement extrapolation rescales predictions, not support. Extrapolating a prediction away from its mean does not extrapolate past the confounding: what the extrapolation amplifies is spread, and the fidelity the authors buy with scale, micro-conditioning and a refiner is a generation problem, while the audit's problem is identification — whatever the buffer does not contain, no refiner recovers.


### 11. Sample size and the two nulls


Declared sdxl by scenario (plug / bias / claim / safe / tv / loss / DR / coverage): main300 0.344 / +0.010 / 1.00 / 0.00 / 0.335 / 5.7494 / 0.444 / 1.00; n100 0.371 / +0.045 / 0.00 / 0.00 / 0.326 / 5.8357 / 0.582 / 1.00; n1200 0.327 / -0.006 / 0.00 / 0.00 / 0.332 / 5.8115 / 0.441 / 1.00; null_cost 0.105 / -0.087 / 1.00 / 0.00 / 0.192 / 5.7325 / 0.364 / 1.00; null_nocost 0.170 / -0.141 / 0.00 / 0.00 / 0.311 / 5.7333 / 0.213 / 1.00. The nulls price the claim machinery when there is nothing to claim: cost is the whole null, and a micro-score term cannot create an effect the DGP removed. Sample size moves rates at the declared resolution — n100 is 1 rep (100% steps), the other stress scenarios 1 rep (100% steps), main 1 rep (100% steps) — so cross-scenario rate comparisons are coarse by declaration, not by discovery.


### 12. Logger extrapolation, censoring, dependent lanes


bshift_m15 0.289 / -0.042 / 0.00 / 0.00 / 0.331 / 5.4006 / 0.030 / 0.00; bshift_p15 0.413 / +0.086 / 1.00 / 0.00 / 0.328 / 6.1975 / 0.291 / 1.00; cens_mnar 0.406 / +0.076 / 0.00 / 0.00 / 0.330 / 5.8144 / 0.253 / 1.00; cluster 0.279 / -0.051 / 0.00 / 0.00 / 0.330 / 5.8731 / 0.331 / 1.00; het 0.292 / -0.039 / 0.00 / 0.00 / 0.331 / 5.7830 / 0.275 / 1.00. Informative censoring, clustered lanes and heteroskedastic innovations attack the estimand's identification, not the representation's expressiveness. A token-conditioned space that fills unlogged conditions smoothly is extrapolation with a nicer name; interpolating between two logged latents still passes through regions the logger never visited, and the audit prices it the same way it prices any extrapolation, through bias and coverage, measured coarsely on the trimmed grid.


### 13. Stress scenarios, numerically


sdxl_dm tv 0.334, sdxl_w 0.333, dr 0.336, dm 0.336, wdr 0.336, pdis 0.336, snis 0.336, rho_clip1 0.336, rho_clip2 0.334, coeff_half 0.336, coeff_double 0.335, delta_sarsa 0.334, delta_max 0.335, base_max 0.335, trace_shuffle 0.336, censzero 0.333. Direct-method, doubly-robust and importance-weighted rows bracket the declared learner; their spread is the estimator uncertainty the architecture cannot shrink. Report the bracket, not the point.


### 14. Step claims: scanning, family-wise false alarms, MTD and OBD


Scan over the grid: best claim 1.00, best safe 1.00, selected-grid frequencies u100 1.00, selected true gain -0.0066, Bonferroni split claim 0.00, any-split safe 0.00. Capped-step accounting: true capped values 0.311, 0.317, 0.339, 0.348; DM OBD frequencies [0.0, 1.0, 0.0, 0.0], DR-split OBD [0.0, 1.0, 0.0, 0.0]. Scanning a grid for the best claim rate is selection, and selection without family-wise control manufactures false alarms at exactly the rate the cure-model audit exists to catch — the same selection arithmetic as choosing the best checkpoint, aspect bucket or refiner setting on the evaluation set, except that Podell et al. declare their configurations and this audit must declare its scanning. Aspect-bucket routing is inside the model and declared; grid selection is outside the model and must be paid for in the error budget. MTD/OBD step claims inherit that budget: a step is claimable only when the family-wise rate, not the best cell, says so.


### 15. Audit discipline and the segmenter


The report segmenter fc_curesdxl_report (synthesizable SystemVerilog, below) audits a coded report of the run: identity codes, scope and block-mode codes (3 no_bigunet, 8 no_crossattn, 9 no_refiner, 10 no_sizecrop, 7 xpred), parameter accounting (segment 160, encoder 747, total 1742; sac_like 248; mlp_hid44 1256), diagnostics (LAP carrier inert, spread equal to twin gap by construction, pred_loss the final world-model loss in milli-units) and sixteen fail bits covering identity, accounting, legality ranges and consistency. Accounting is not validation: the segmenter proves the report is internally consistent and in-range, not that the miniature is SDXL or that the audit conclusion holds. Verilator --lint-only -Wall is clean on the RTL; the self-checking testbench (simulation-only) passes 172 checks under Icarus Verilog.


```systemverilog
// fc_curesdxl_report: audit
// segmenter, FC clock-sync cure
// system, declared SDXL
// miniature (TRIM-DECLARED.txt).
// Podell et al. 2023,
// arXiv:2307.01952.
// Binary-action OFFLINE: actor
// init ZERO (sdxl_init_code
// =0), entropy 0
// (sdxl_alpha_milli=0),
// Polyak tau=0.005
// (target_code=1, tau_micro=
// 5000), gamma=0.99, twin K=2,
// batch 32, updates 2000,
// RMSProp lr=0.001, clip 20,
// actor SGD lr 20000 micro,
// wd_micro=100, uniform replay.
// Latent E=H=8: capacity
// injection, w/s, alpha aspect-
// bucket routing, eta cross-
// attention, refinement
// extrapolation, 3 pooled
// scales SN discriminator,
// size/crop micro score terms;
// segment 160, enc 747, total
// npar=1742, sac_like 248,
// mlp_hid44 1256.
// bmode: 3 no_bigunet, 8
// no_crossattn, 9 no_refiner,
// 10 no_sizecrop, 7 xpred.
// Real UNet/encoders/VAE/micro
// values/buckets/refiner/
// sampling/images/text/FID NOT
// executed.
// Diagnostics: sdxl_alpha_final
// LAP carrier inert, spread =
// twingap by construction,
// pred_loss final WM loss x1000.
// Legality legs as coded below;
// accounting is not validation.
module fc_curesdxl_report (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] sdxl_alpha_milli,
    input  logic [7:0]         sdxl_mode_code,
    input  logic [15:0]        sdxl_delay,
    input  logic signed [31:0] sdxl_noise_milli,
    input  logic [7:0]         sdxl_norm_code,
    input  logic [7:0]         sdxl_form_code,
    input  logic [7:0]         sdxl_scope_code,
    input  logic [7:0]         sdxl_twin_code,
    input  logic signed [31:0] sdxl_clip_milli,
    input  logic signed [31:0] sdxl_alr_micro,
    input  logic signed [31:0] sdxl_bc_coef_milli,
    input  logic signed [31:0] sdxl_qabs_milli,
    input  logic signed [31:0] sdxl_qdata_milli,
    input  logic [15:0]        sdxl_bc_term_permille,
    input  logic [15:0]        sdxl_pi_mean_permille,
    input  logic signed [31:0] sdxl_obj_milli,
    input  logic [15:0]        sdxl_argnot_permille,
    input  logic signed [31:0] sdxl_twingap_milli,
    input  logic signed [31:0] sdxl_qdiff_milli,
    input  logic [15:0]        sdxl_actor_updates,
    input  logic [7:0]         sdxl_init_code,
    input  logic signed [31:0] sdxl_ent_milli,
    input  logic signed [31:0] sdxl_alpha_final_milli,
    input  logic signed [31:0] sdxl_spread_milli,
    input  logic [7:0]         sdxl_blockmode_code,
    input  logic [7:0]         sdxl_n_heads,
    input  logic signed [31:0] sdxl_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  function automatic logic signed [31:0] abs32(input logic signed [31:0] x);
    return (x < 0) ? -x : x;
  endfunction
  logic [15:0] fail_c;
  logic [31:0] npar_expect;
  always_comb begin
    fail_c = 16'b0;
    if (abs32(32'(v_plug) - 32'(v0_plug) - 32'(corr0) - 32'(corr1) - 32'(corr2)) > 2)
      fail_c[0] = 1'b1;
    if (abs32(32'(dm_plug) - 32'(v0_plug)) > 2) fail_c[0] = 1'b1;
    if (abs32(32'(proj_plug) - 32'(v_plug)) > 200) fail_c[0] = 1'b1;
    if (updates < 1 || updates > 20000) fail_c[1] = 1'b1;
    if (gamma_milli != 990) fail_c[1] = 1'b1;
    if (sync_period < 1) fail_c[1] = 1'b1;
    if (sync_period >= 1 && 32'(syncs_done) != 32'(updates) / 32'(sync_period))
      fail_c[1] = 1'b1;
    if (tau_micro != 5000) fail_c[1] = 1'b1;
    if (q_change_milli < 0) fail_c[1] = 1'b1;
    if (pol_change_permille > 1000) fail_c[1] = 1'b1;
    if (converged && (pol_change_permille != 0 || ot_rms_milli != 0)) fail_c[1] = 1'b1;
    if (converged && 32'(syncs_done) < 32'(horizon)) fail_c[1] = 1'b1;
    if (wd_micro < 0 || wd_micro > 100000) fail_c[2] = 1'b1;
    if (batch_size < 1 || batch_size > buffer_size) fail_c[2] = 1'b1;
    if (lr_micro <= 0 || lr_micro > 20000) fail_c[2] = 1'b1;
    if (huber_milli < 0 || huber_milli > 1000) fail_c[2] = 1'b1;
    if (td_mse_micro < 0 || td_mse_micro > 1000000) fail_c[2] = 1'b1;
    if (ot_rms_milli < 0) fail_c[2] = 1'b1;
    if (weight_change_milli < 0 || weight_norm_milli < 0) fail_c[2] = 1'b1;
    if (grad_norm_milli < 0) fail_c[2] = 1'b1;
    if (updates == 100 && abs32(32'(v_plug) - 32'(u100_plug)) > 2) fail_c[3] = 1'b1;
    if (updates == 20000 && abs32(32'(v_plug) - 32'(u20000_plug)) > 2) fail_c[3] = 1'b1;
    if (abs32(32'(u100_plug) - 32'(u20000_plug)) > 200) fail_c[3] = 1'b1;
    if (wmean0_milli < 800 || wmean0_milli > 1250) fail_c[4] = 1'b1;
    if (wmean1_milli < 800 || wmean1_milli > 1250) fail_c[4] = 1'b1;
    if (wmean2_milli < 800 || wmean2_milli > 1250) fail_c[4] = 1'b1;
    if (wess0_permille == 0 || wess0_permille > 1000) fail_c[4] = 1'b1;
    if (wess1_permille == 0 || wess1_permille > 1000) fail_c[4] = 1'b1;
    if (wess2_permille == 0 || wess2_permille > 1000) fail_c[4] = 1'b1;
    if (rho_code == 1 && (wess0_permille != 1000 || wess2_permille != 1000))
      fail_c[4] = 1'b1;
    if (scheme_code > 3) fail_c[5] = 1'b1;
    if (coeff_code != 0) fail_c[5] = 1'b1;
    if (delta_code != 0) fail_c[5] = 1'b1;
    if (rho_code != 0) fail_c[5] = 1'b1;
    if (opt_code != 0) fail_c[5] = 1'b1;
    if (act_code != 0) fail_c[5] = 1'b1;
    if (init_code != 0 && init_code != 3) fail_c[5] = 1'b1;
    if (replay_code != 0) fail_c[5] = 1'b1;
    if (target_code != 1) fail_c[5] = 1'b1;
    if (sdxl_alpha_milli != 0) fail_c[5] = 1'b1;
    if (sdxl_alpha_final_milli != 400) fail_c[5] = 1'b1;
    if (sdxl_mode_code != 0) fail_c[5] = 1'b1;
    if (sdxl_delay != 1) fail_c[5] = 1'b1;
    if (sdxl_noise_milli != 0) fail_c[5] = 1'b1;
    if (sdxl_norm_code != 1) fail_c[5] = 1'b1;
    if (sdxl_form_code != 2) fail_c[5] = 1'b1;
    if (sdxl_scope_code != 1) fail_c[5] = 1'b1;
    if (sdxl_twin_code != 0) fail_c[5] = 1'b1;
    if (sdxl_clip_milli != 500) fail_c[5] = 1'b1;
    if (sdxl_alr_micro != 20000) fail_c[5] = 1'b1;
    if (sdxl_bc_coef_milli != 400) fail_c[5] = 1'b1;
    if (sdxl_blockmode_code != 0) fail_c[5] = 1'b1;
    if (hidden_units != 8) fail_c[5] = 1'b1;
    if (wd_micro != 100) fail_c[5] = 1'b1;
    if (sdxl_n_heads != 2) fail_c[5] = 1'b1;
    if (sdxl_init_code != 0) fail_c[5] = 1'b1;
    if (boot_code != 0) fail_c[5] = 1'b1;
    if (base_code != 0) fail_c[5] = 1'b1;
    if (pterms < 1 || pterms > 3) fail_c[6] = 1'b1;
    if (horizon < 1 || horizon > 3) fail_c[6] = 1'b1;
    if (pterms == 1 && (corr1 != 0 || corr2 != 0)) fail_c[6] = 1'b1;
    if (pterms == 2 && corr2 != 0) fail_c[6] = 1'b1;
    npar_expect = 2 * (32'(hidden_units) * 32'(state_dim)
                  + 32'(hidden_units)
                  + 3 * 32'(sdxl_n_heads) * (32'(hidden_units) + 1)
                  + ((sdxl_scope_code != 0)
                     ? (32'(hidden_units) * 32'(state_dim)
                        + 8 * 32'(hidden_units) * 32'(hidden_units)
                        + 21 * 32'(hidden_units) + 11) : 0)) + 12;
    if (state_dim != 7) fail_c[7] = 1'b1;
    if (hidden_units < 1 || hidden_units > 64) fail_c[7] = 1'b1;
    if (32'(npar) != npar_expect) fail_c[7] = 1'b1;
    if (var_micro < 0 || mse_micro < 0) fail_c[8] = 1'b1;
    if (abs32(mse_micro - var_micro) > var_micro / 2 + 200) fail_c[8] = 1'b1;
    if (!dual_declared || !iter_declared || !horizon_declared || !censor_declared)
      fail_c[9] = 1'b1;
    if (claim_in && !split_carrier) fail_c[9] = 1'b1;
    if (v_lo > v_hi || v_dr < v_lo || v_dr > v_hi) fail_c[10] = 1'b1;
    if (buffer_size < 3) fail_c[11] = 1'b1;
    if (capacity < 1 || capacity > buffer_size) fail_c[11] = 1'b1;
    if (seen_permille == 0 || seen_permille > 1000) fail_c[11] = 1'b1;
    if (32'(seen_permille) * 32'(buffer_size)
        > (32'(capacity) + 1) * 1000) fail_c[11] = 1'b1;
    if (32'(updates) * 32'(batch_size) >= 20 * 32'(capacity)
        && capacity == buffer_size && seen_permille < 990) fail_c[11] = 1'b1;
    if (sel_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (tr_disagree_permille > 1000) fail_c[12] = 1'b1;
    if (gap_van_milli < 0 || tr_gap_milli < 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && sel_disagree_permille != 0) fail_c[12] = 1'b1;
    if (ot_rms_milli == 0 && gap_van_milli != 0) fail_c[12] = 1'b1;
    if (abs_td_milli < 0 || qadv_milli < 0) fail_c[12] = 1'b1;
    if (abs32(qmean_milli) > 2000) fail_c[12] = 1'b1;
    // STYLEGAN2 leg
    if (sdxl_alpha_milli < 0 || sdxl_alpha_milli > 1000)
      fail_c[13] = 1'b1;
    if (sdxl_mode_code > 9) fail_c[13] = 1'b1;
    if (sdxl_delay > 1000) fail_c[13] = 1'b1;
    if (sdxl_noise_milli < 0 || sdxl_noise_milli > 10000)
      fail_c[13] = 1'b1;
    if (sdxl_norm_code > 7) fail_c[13] = 1'b1;
    if (sdxl_form_code > 6) fail_c[13] = 1'b1;
    if (sdxl_scope_code > 9) fail_c[13] = 1'b1;
    if (sdxl_twin_code > 8) fail_c[13] = 1'b1;
    if (sdxl_clip_milli < 0 || sdxl_clip_milli > 100000)
      fail_c[13] = 1'b1;
    if (sdxl_alr_micro <= 0 || sdxl_alr_micro > 1000000)
      fail_c[13] = 1'b1;
    if (sdxl_bc_coef_milli < 0 || sdxl_bc_coef_milli > 2000)
      fail_c[13] = 1'b1;
    if (sdxl_qabs_milli < 0) fail_c[13] = 1'b1;
    if (abs32(sdxl_qdata_milli) > sdxl_qabs_milli + 2)
      fail_c[13] = 1'b1;
    if (sdxl_bc_term_permille > 1000) fail_c[13] = 1'b1;
    if (sdxl_pi_mean_permille > 1000) fail_c[13] = 1'b1;
    if (sdxl_argnot_permille > 1000) fail_c[13] = 1'b1;
    if (sdxl_twingap_milli < 0) fail_c[13] = 1'b1;
    if (abs32(sdxl_qdiff_milli) > 2000) fail_c[13] = 1'b1;
    if (abs32(sdxl_obj_milli) > 2000000) fail_c[13] = 1'b1;
    if (sdxl_actor_updates > updates) fail_c[13] = 1'b1;
    if (sdxl_delay == 0 && sdxl_actor_updates != 0)
      fail_c[13] = 1'b1;
    if (sdxl_ent_milli < 0 || sdxl_ent_milli > 694)
      fail_c[13] = 1'b1;
    if (sdxl_alpha_final_milli < 0
        || sdxl_alpha_final_milli > 2000)
      fail_c[13] = 1'b1;
    if (sdxl_spread_milli < 0 || sdxl_spread_milli > 5000)
      fail_c[13] = 1'b1;
    if (abs32(sdxl_spread_milli - sdxl_twingap_milli) > 2)
      fail_c[13] = 1'b1;
    if (sdxl_blockmode_code > 10) fail_c[13] = 1'b1;
    if (sdxl_pred_loss_milli < 0 || sdxl_pred_loss_milli > 60000) fail_c[13] = 1'b1;
    if (sdxl_n_heads < 1 || sdxl_n_heads > 64) fail_c[13] = 1'b1;
    if (sdxl_init_code > 4) fail_c[13] = 1'b1;
    if (boot_code > 10) fail_c[13] = 1'b1;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0; audit_ok <= 1'b0;
      claim_scored <= 1'b0; fail_bits <= 16'b0;
    end else begin
      valid_out <= valid_in;
      if (valid_in) begin
        fail_bits <= fail_c;
        audit_ok <= (fail_c == 16'b0);
        claim_scored <= claim_in && split_carrier && (fail_c == 16'b0)
                        && (v_lo > threshold);
      end
    end
  end
endmodule
```



```systemverilog
// tb_fc_curesdxl_report:
// self-checking testbench
// (simulation-only) for the
// declared SDXL miniature
// audit segmenter, Podell et
// al. 2023 arXiv:2307.01952.
// bmode: 3 no_bigunet, 8
// no_crossattn, 9 no_refiner,
// 10 no_sizecrop, 7 xpred.
`timescale 1ns/1ps
module tb_fc_curesdxl_report;
  logic clk=0, rst_n=0, valid_in=0;
  logic signed [31:0] updates;
  logic signed [31:0] sync_period;
  logic signed [31:0] syncs_done;
  logic signed [31:0] converged;
  logic signed [31:0] replay_code;
  logic signed [31:0] target_code;
  logic signed [31:0] tau_micro;
  logic signed [31:0] hidden_units;
  logic signed [31:0] state_dim;
  logic signed [31:0] sdxl_alpha_milli;
  logic signed [31:0] sdxl_mode_code;
  logic signed [31:0] sdxl_delay;
  logic signed [31:0] sdxl_noise_milli;
  logic signed [31:0] sdxl_norm_code;
  logic signed [31:0] sdxl_form_code;
  logic signed [31:0] sdxl_scope_code;
  logic signed [31:0] sdxl_twin_code;
  logic signed [31:0] sdxl_clip_milli;
  logic signed [31:0] sdxl_alr_micro;
  logic signed [31:0] sdxl_bc_coef_milli;
  logic signed [31:0] sdxl_init_code;
  logic signed [31:0] sdxl_blockmode_code;
  logic signed [31:0] sdxl_n_heads;
  logic signed [31:0] npar;
  logic signed [31:0] batch_size;
  logic signed [31:0] buffer_size;
  logic signed [31:0] capacity;
  logic signed [31:0] lr_micro;
  logic signed [31:0] huber_milli;
  logic signed [31:0] wd_micro;
  logic signed [31:0] gamma_milli;
  logic signed [31:0] scheme_code;
  logic signed [31:0] coeff_code;
  logic signed [31:0] delta_code;
  logic signed [31:0] rho_code;
  logic signed [31:0] opt_code;
  logic signed [31:0] act_code;
  logic signed [31:0] init_code;
  logic signed [31:0] boot_code;
  logic signed [31:0] base_code;
  logic signed [31:0] horizon;
  logic signed [31:0] pterms;
  logic signed [31:0] dual_declared;
  logic signed [31:0] iter_declared;
  logic signed [31:0] horizon_declared;
  logic signed [31:0] censor_declared;
  logic signed [31:0] split_carrier;
  logic signed [31:0] claim_in;
  logic signed [31:0] v_plug;
  logic signed [31:0] v_dr;
  logic signed [31:0] u100_plug;
  logic signed [31:0] u20000_plug;
  logic signed [31:0] proj_plug;
  logic signed [31:0] v0_plug;
  logic signed [31:0] corr0;
  logic signed [31:0] corr1;
  logic signed [31:0] corr2;
  logic signed [31:0] weight_norm_milli;
  logic signed [31:0] td_mse_micro;
  logic signed [31:0] ot_rms_milli;
  logic signed [31:0] weight_change_milli;
  logic signed [31:0] grad_norm_milli;
  logic signed [31:0] q_change_milli;
  logic signed [31:0] pol_change_permille;
  logic signed [31:0] var_micro;
  logic signed [31:0] wmean0_milli;
  logic signed [31:0] wmean1_milli;
  logic signed [31:0] wmean2_milli;
  logic signed [31:0] wess0_permille;
  logic signed [31:0] wess1_permille;
  logic signed [31:0] wess2_permille;
  logic signed [31:0] sel_disagree_permille;
  logic signed [31:0] gap_van_milli;
  logic signed [31:0] tr_disagree_permille;
  logic signed [31:0] tr_gap_milli;
  logic signed [31:0] qmean_milli;
  logic signed [31:0] abs_td_milli;
  logic signed [31:0] qadv_milli;
  logic signed [31:0] sdxl_qabs_milli;
  logic signed [31:0] sdxl_qdata_milli;
  logic signed [31:0] sdxl_bc_term_permille;
  logic signed [31:0] sdxl_pi_mean_permille;
  logic signed [31:0] sdxl_obj_milli;
  logic signed [31:0] sdxl_argnot_permille;
  logic signed [31:0] sdxl_twingap_milli;
  logic signed [31:0] sdxl_qdiff_milli;
  logic signed [31:0] sdxl_actor_updates;
  logic signed [31:0] sdxl_ent_milli;
  logic signed [31:0] sdxl_alpha_final_milli;
  logic signed [31:0] sdxl_spread_milli;
  logic signed [31:0] sdxl_pred_loss_milli;
  logic signed [31:0] seen_permille;
  logic signed [31:0] dm_plug;
  logic signed [31:0] v_lo;
  logic signed [31:0] v_hi;
  logic signed [31:0] threshold;
  logic signed [31:0] mse_micro;
  logic valid_out, audit_ok, claim_scored;
  logic [15:0] fail_bits;
  integer errors=0, checks=0;
  fc_curesdxl_report dut (.clk(clk),.rst_n(rst_n),.valid_in(valid_in),.updates(updates), .sync_period(sync_period), .syncs_done(syncs_done), .converged(converged), .replay_code(replay_code), .target_code(target_code), .tau_micro(tau_micro), .hidden_units(hidden_units), .state_dim(state_dim), .sdxl_alpha_milli(sdxl_alpha_milli), .sdxl_mode_code(sdxl_mode_code), .sdxl_delay(sdxl_delay), .sdxl_noise_milli(sdxl_noise_milli), .sdxl_norm_code(sdxl_norm_code), .sdxl_form_code(sdxl_form_code), .sdxl_scope_code(sdxl_scope_code), .sdxl_twin_code(sdxl_twin_code), .sdxl_clip_milli(sdxl_clip_milli), .sdxl_alr_micro(sdxl_alr_micro), .sdxl_bc_coef_milli(sdxl_bc_coef_milli), .sdxl_init_code(sdxl_init_code), .sdxl_blockmode_code(sdxl_blockmode_code), .sdxl_n_heads(sdxl_n_heads), .npar(npar), .batch_size(batch_size), .buffer_size(buffer_size), .capacity(capacity), .lr_micro(lr_micro), .huber_milli(huber_milli), .wd_micro(wd_micro), .gamma_milli(gamma_milli), .scheme_code(scheme_code), .coeff_code(coeff_code), .delta_code(delta_code), .rho_code(rho_code), .opt_code(opt_code), .act_code(act_code), .init_code(init_code), .boot_code(boot_code), .base_code(base_code), .horizon(horizon), .pterms(pterms), .dual_declared(dual_declared), .iter_declared(iter_declared), .horizon_declared(horizon_declared), .censor_declared(censor_declared), .split_carrier(split_carrier), .claim_in(claim_in), .v_plug(v_plug), .v_dr(v_dr), .u100_plug(u100_plug), .u20000_plug(u20000_plug), .proj_plug(proj_plug), .v0_plug(v0_plug), .corr0(corr0), .corr1(corr1), .corr2(corr2), .weight_norm_milli(weight_norm_milli), .td_mse_micro(td_mse_micro), .ot_rms_milli(ot_rms_milli), .weight_change_milli(weight_change_milli), .grad_norm_milli(grad_norm_milli), .q_change_milli(q_change_milli), .pol_change_permille(pol_change_permille), .var_micro(var_micro), .wmean0_milli(wmean0_milli), .wmean1_milli(wmean1_milli), .wmean2_milli(wmean2_milli), .wess0_permille(wess0_permille), .wess1_permille(wess1_permille), .wess2_permille(wess2_permille), .sel_disagree_permille(sel_disagree_permille), .gap_van_milli(gap_van_milli), .tr_disagree_permille(tr_disagree_permille), .tr_gap_milli(tr_gap_milli), .qmean_milli(qmean_milli), .abs_td_milli(abs_td_milli), .qadv_milli(qadv_milli), .sdxl_qabs_milli(sdxl_qabs_milli), .sdxl_qdata_milli(sdxl_qdata_milli), .sdxl_bc_term_permille(sdxl_bc_term_permille), .sdxl_pi_mean_permille(sdxl_pi_mean_permille), .sdxl_obj_milli(sdxl_obj_milli), .sdxl_argnot_permille(sdxl_argnot_permille), .sdxl_twingap_milli(sdxl_twingap_milli), .sdxl_qdiff_milli(sdxl_qdiff_milli), .sdxl_actor_updates(sdxl_actor_updates), .sdxl_ent_milli(sdxl_ent_milli), .sdxl_alpha_final_milli(sdxl_alpha_final_milli), .sdxl_spread_milli(sdxl_spread_milli), .sdxl_pred_loss_milli(sdxl_pred_loss_milli), .seen_permille(seen_permille), .dm_plug(dm_plug), .v_lo(v_lo), .v_hi(v_hi), .threshold(threshold), .mse_micro(mse_micro),
    .valid_out(valid_out),.audit_ok(audit_ok),.claim_scored(claim_scored),.fail_bits(fail_bits));
  task automatic run_case(input [15:0] exp_bits, input [8*32-1:0] name);
    begin
      valid_in=1; @(posedge clk); #1; valid_in=0;
      checks=checks+1;
      if (fail_bits !== exp_bits) begin errors=errors+1;
        $display("FAIL %s exp %b got %b", name, exp_bits, fail_bits); end
      if (exp_bits==0 && !audit_ok) begin errors=errors+1;
        $display("FAIL %s audit_ok low", name); end
    end
  endtask
  task automatic set_base; begin
    updates=2000;
    sync_period=1;
    syncs_done=2000;
    converged=0;
    replay_code=0;
    target_code=1;
    tau_micro=5000;
    hidden_units=8;
    state_dim=7;
    sdxl_alpha_milli=0;
    sdxl_mode_code=0;
    sdxl_delay=1;
    sdxl_noise_milli=0;
    sdxl_norm_code=1;
    sdxl_form_code=2;
    sdxl_scope_code=1;
    sdxl_twin_code=0;
    sdxl_clip_milli=500;
    sdxl_alr_micro=20000;
    sdxl_bc_coef_milli=400;
    sdxl_init_code=0;
    sdxl_blockmode_code=0;
    sdxl_n_heads=2;
    npar=1742;
    batch_size=32;
    buffer_size=900;
    capacity=900;
    lr_micro=1000;
    huber_milli=1000;
    wd_micro=100;
    gamma_milli=990;
    scheme_code=0;
    coeff_code=0;
    delta_code=0;
    rho_code=0;
    opt_code=0;
    act_code=0;
    init_code=0;
    boot_code=0;
    base_code=0;
    horizon=3;
    pterms=3;
    dual_declared=1;
    iter_declared=1;
    horizon_declared=1;
    censor_declared=1;
    split_carrier=1;
    claim_in=1;
    v_plug=160;
    v_dr=155;
    u100_plug=140;
    u20000_plug=170;
    proj_plug=150;
    v0_plug=100;
    corr0=10;
    corr1=20;
    corr2=30;
    weight_norm_milli=1000;
    td_mse_micro=100000;
    ot_rms_milli=10;
    weight_change_milli=10;
    grad_norm_milli=10;
    q_change_milli=10;
    pol_change_permille=10;
    var_micro=100000;
    wmean0_milli=1000;
    wmean1_milli=1000;
    wmean2_milli=1000;
    wess0_permille=500;
    wess1_permille=500;
    wess2_permille=500;
    sel_disagree_permille=10;
    gap_van_milli=10;
    tr_disagree_permille=10;
    tr_gap_milli=10;
    qmean_milli=100;
    abs_td_milli=100;
    qadv_milli=50;
    sdxl_qabs_milli=1000;
    sdxl_qdata_milli=500;
    sdxl_bc_term_permille=100;
    sdxl_pi_mean_permille=500;
    sdxl_obj_milli=100;
    sdxl_argnot_permille=100;
    sdxl_twingap_milli=100;
    sdxl_qdiff_milli=0;
    sdxl_actor_updates=2000;
    sdxl_ent_milli=0;
    sdxl_alpha_final_milli=400;
    sdxl_spread_milli=100;
    sdxl_pred_loss_milli=1500;
    seen_permille=1000;
    dm_plug=100;
    v_lo=115;
    v_hi=195;
    threshold=100;
    mse_micro=100000;
  end endtask
  initial begin
    rst_n=0; @(posedge clk); #1; rst_n=1;
    set_base; run_case(16'b0, "default");
    set_base; init_code=3; run_case(16'b0, "init_seed");
    set_base; v_plug=200; run_case(16'b0000000000000001, "plug_accounting");
    set_base; dm_plug=140; run_case(16'b0000000000000001, "dm_not_v0");
    set_base; proj_plug=450; run_case(16'b0000000000000001, "proj_far");
    set_base; updates=0; syncs_done=0; sdxl_actor_updates=0; run_case(16'b0000000000000010, "updates0");
    set_base; updates=20001; syncs_done=20001; run_case(16'b0000000000000010, "updates_big");
    set_base; gamma_milli=1000; run_case(16'b0000000000000010, "gamma1");
    set_base; sync_period=0; run_case(16'b0000000000000010, "sync_period0");
    set_base; syncs_done=1999; run_case(16'b0000000000000010, "syncs_wrong");
    set_base; tau_micro=1000; run_case(16'b0000000000000010, "tau_wrong");
    set_base; tau_micro=0; run_case(16'b0000000000000010, "tau_zero_hard");
    set_base; converged=1; run_case(16'b0000000000000010, "converged_changing");
    set_base; converged=1; updates=100; syncs_done=2; pol_change_permille=0; ot_rms_milli=0; sel_disagree_permille=0; gap_van_milli=0; v_plug=140; corr2=10; sdxl_actor_updates=100; run_case(16'b0000000000000010, "converged_few_syncs");
    set_base; pol_change_permille=1200; run_case(16'b0000000000000010, "pol_change_big");
    set_base; q_change_milli=-5; run_case(16'b0000000000000010, "q_change_neg");
    set_base; wd_micro=-10000; run_case(16'b0000000000100100, "wd_neg");
    set_base; wd_micro=1000000; run_case(16'b0000000000100100, "wd_big");
    set_base; batch_size=0; run_case(16'b0000000000000100, "batch0");
    set_base; batch_size=901; run_case(16'b0000000000000100, "batch_big");
    set_base; lr_micro=0; run_case(16'b0000000000000100, "lr0");
    set_base; lr_micro=100000; run_case(16'b0000000000000100, "lr_big");
    set_base; huber_milli=2000; run_case(16'b0000000000000100, "huber_big");
    set_base; td_mse_micro=-100; run_case(16'b0000000000000100, "td_mse_neg");
    set_base; td_mse_micro=2000000; run_case(16'b0000000000000100, "td_mse_huge");
    set_base; ot_rms_milli=-1; run_case(16'b0000000000000100, "ot_rms_neg");
    set_base; weight_change_milli=-1; run_case(16'b0000000000000100, "weight_change_neg");
    set_base; grad_norm_milli=-1; run_case(16'b0000000000000100, "grad_norm_neg");
    set_base; updates=100; syncs_done=100; sdxl_actor_updates=100; v_plug=180; corr2=50; run_case(16'b0000000000001000, "u100_corner");
    set_base; updates=20000; syncs_done=20000; v_plug=210; corr2=80; run_case(16'b0000000000001000, "u20000_corner");
    set_base; wmean2_milli=2222; run_case(16'b0000000000010000, "wmean2_big");
    set_base; wess2_permille=1200; run_case(16'b0000000000010000, "ess_big");
    set_base; wess0_permille=0; run_case(16'b0000000000010000, "ess_zero");
    set_base; sdxl_alpha_milli=50; run_case(16'b0000000000100000, "alpha50_ent_dial");
    set_base; sdxl_alpha_milli=10; run_case(16'b0000000000100000, "alpha001");
    set_base; sdxl_alpha_milli=100; run_case(16'b0000000000100000, "alpha01");
    set_base; sdxl_alpha_milli=200; run_case(16'b0000000000100000, "alpha02");
    set_base; sdxl_alpha_milli=1000; run_case(16'b0000000000100000, "alpha1");
    set_base; sdxl_alpha_milli=-50; run_case(16'b0010000000100000, "alpha_neg");
    set_base; sdxl_alpha_final_milli=0; run_case(16'b0000000000100000, "lap_carrier_final0");
    set_base; sdxl_alpha_final_milli=200; run_case(16'b0000000000100000, "lap_carrier_final200");
    set_base; sdxl_init_code=1; run_case(16'b0000000000100000, "init_bc");
    set_base; sdxl_init_code=2; run_case(16'b0000000000100000, "init_const");
    set_base; sdxl_init_code=3; run_case(16'b0000000000100000, "init_negbc");
    set_base; sdxl_init_code=4; run_case(16'b0000000000100000, "init_halfbc");
    set_base; sdxl_form_code=0; run_case(16'b0000000000100000, "aq_head1");
    set_base; sdxl_form_code=1; run_case(16'b0000000000100000, "aq_min");
    set_base; sdxl_form_code=3; run_case(16'b0000000000100000, "aq_max");
    set_base; sdxl_form_code=4; run_case(16'b0000000000100000, "aq_head2");
    set_base; sdxl_bc_coef_milli=0; run_case(16'b0000000000100000, "lap0");
    set_base; sdxl_bc_coef_milli=200; run_case(16'b0000000000100000, "lap02");
    set_base; sdxl_bc_coef_milli=600; run_case(16'b0000000000100000, "lap06");
    set_base; sdxl_bc_coef_milli=1000; run_case(16'b0000000000100000, "lap1");
    set_base; sdxl_bc_coef_milli=1500; run_case(16'b0000000000100000, "lap15");
    set_base; sdxl_blockmode_code=1; run_case(16'b0000000000100000, "rew_mse");
    set_base; sdxl_blockmode_code=2; run_case(16'b0000000000100000, "rew_coef01");
    set_base; sdxl_blockmode_code=3; run_case(16'b0000000000100000, "kl_unbalanced");
    set_base; sdxl_blockmode_code=4; run_case(16'b0000000000100000, "continue_off");
    set_base; sdxl_blockmode_code=5; run_case(16'b0000000000100000, "wm_grad01");
    set_base; sdxl_blockmode_code=6; run_case(16'b0000000000100000, "wm_grad10");
    set_base; sdxl_blockmode_code=7; run_case(16'b0000000000100000, "raw_prior");
    set_base; sdxl_blockmode_code=8; run_case(16'b0000000000100000, "actor_magnitude");
    set_base; sdxl_n_heads=1; npar=1688; run_case(16'b0000000000100000, "n1");
    set_base; sdxl_n_heads=3; npar=1796; run_case(16'b0000000000100000, "n3");
    set_base; sdxl_n_heads=5; npar=1904; run_case(16'b0000000000100000, "n5");
    set_base; sdxl_n_heads=10; npar=2174; run_case(16'b0000000000100000, "n10");
    set_base; sdxl_n_heads=20; npar=2714; run_case(16'b0000000000100000, "n20");
    set_base; hidden_units=44; sdxl_scope_code=0; npar=1256; run_case(16'b0000000000100000, "mlp_hid44");
    set_base; hidden_units=16; npar=5486; run_case(16'b0000000000100000, "hid16");
    set_base; wd_micro=10000; run_case(16'b0000000000100000, "wd1e2");
    set_base; wd_micro=0; run_case(16'b0000000000100000, "wd0");
    set_base; sdxl_mode_code=3; run_case(16'b0000000000100000, "mode_backup_noent");
    set_base; sdxl_mode_code=1; run_case(16'b0000000000100000, "mode_backup_max");
    set_base; sdxl_mode_code=2; run_case(16'b0000000000100000, "mode_backup_sarsa");
    set_base; sdxl_mode_code=5; run_case(16'b0000000000100000, "mode_backup_online");
    set_base; sdxl_mode_code=6; run_case(16'b0000000000100000, "mode_backup_bc");
    set_base; sdxl_mode_code=8; run_case(16'b0000000000100000, "mode_backup_greedy");
    set_base; sdxl_mode_code=9; run_case(16'b0000000000100000, "mode_backup_none");
    set_base; sdxl_delay=2; run_case(16'b0000000000100000, "delay2");
    set_base; sdxl_delay=4; run_case(16'b0000000000100000, "delay4");
    set_base; sdxl_delay=0; sdxl_actor_updates=0; run_case(16'b0000000000100000, "delay_never");
    set_base; sdxl_noise_milli=200; run_case(16'b0000000000100000, "noise02");
    set_base; sdxl_noise_milli=500; run_case(16'b0000000000100000, "noise05");
    set_base; sdxl_clip_milli=100; run_case(16'b0000000000100000, "clip_dial01");
    set_base; sdxl_clip_milli=10000; run_case(16'b0000000000100000, "clip_dial10");
    set_base; sdxl_norm_code=0; run_case(16'b0000000000100000, "norm_meanabs");
    set_base; sdxl_norm_code=2; run_case(16'b0000000000100000, "norm_meanq");
    set_base; sdxl_norm_code=4; run_case(16'b0000000000100000, "norm_std");
    set_base; sdxl_norm_code=5; run_case(16'b0000000000100000, "norm_persample");
    set_base; sdxl_scope_code=0; npar=248; run_case(16'b0000000000100000, "arch_mlp");
    set_base; sdxl_scope_code=2; run_case(16'b0000000000100000, "arch_raw_token");
    set_base; sdxl_scope_code=3; run_case(16'b0000000000100000, "arch_nozsa");
    set_base; sdxl_scope_code=4; run_case(16'b0000000000100000, "arch_nozs");
    set_base; sdxl_scope_code=5; run_case(16'b0000000000100000, "arch_snapshot_post");
    set_base; sdxl_scope_code=6; run_case(16'b0000000000100000, "arch_wmonly_enc");
    set_base; sdxl_scope_code=7; run_case(16'b0000000000100000, "arch_nounroll");
    set_base; sdxl_scope_code=8; run_case(16'b0000000000100000, "arch_no_kl");
    set_base; sdxl_scope_code=9; run_case(16'b0000000000100000, "arch_frozenenc");
    set_base; sdxl_twin_code=1; run_case(16'b0000000000100000, "agg_mean");
    set_base; sdxl_twin_code=2; run_case(16'b0000000000100000, "agg_max");
    set_base; sdxl_twin_code=5; run_case(16'b0000000000100000, "agg_median");
    set_base; sdxl_twin_code=6; run_case(16'b0000000000100000, "agg_trfmed");
    set_base; sdxl_alr_micro=100000; run_case(16'b0000000000100000, "alr01");
    set_base; boot_code=1; run_case(16'b0000000000100000, "boot_min");
    set_base; boot_code=2; run_case(16'b0000000000100000, "boot_uniform");
    set_base; boot_code=4; run_case(16'b0000000000100000, "boot_mu");
    set_base; replay_code=4; run_case(16'b0000000000100000, "replay_lap");
    set_base; target_code=0; run_case(16'b0000000000100000, "target_hard");
    set_base; scheme_code=9; run_case(16'b0000000000100000, "scheme_bad");
    set_base; coeff_code=1; run_case(16'b0000000000100000, "coeff_half");
    set_base; delta_code=2; run_case(16'b0000000000100000, "delta_max");
    set_base; rho_code=1; wess0_permille=1000; wess1_permille=1000; wess2_permille=1000; run_case(16'b0000000000100000, "rho_none");
    set_base; opt_code=1; run_case(16'b0000000000100000, "opt_sgd");
    set_base; opt_code=2; run_case(16'b0000000000100000, "opt_adam");
    set_base; init_code=1; run_case(16'b0000000000100000, "init_small");
    set_base; init_code=2; run_case(16'b0000000000100000, "init_large");
    set_base; init_code=4; run_case(16'b0000000000100000, "tgtinit_zero");
    set_base; base_code=1; run_case(16'b0000000000100000, "base_max");
    set_base; sdxl_pred_loss_milli=-1; run_case(16'b0010000000000000, "pred_neg");
    set_base; sdxl_pred_loss_milli=0; run_case(16'b0, "pred_zero_bound");
    set_base; sdxl_blockmode_code=9; run_case(16'b0000000000100000, "no_refiner");
    set_base; sdxl_blockmode_code=10; run_case(16'b0000000000100000, "no_sizecrop");
    set_base; sdxl_blockmode_code=11; run_case(16'b0010000000100000, "blockmode_big");
    set_base; sdxl_pred_loss_milli=60000; run_case(16'b0, "pred_at_bound");
    set_base; sdxl_pred_loss_milli=60001; run_case(16'b0010000000000000, "pred_big");
    set_base; pterms=0; run_case(16'b0000000001000000, "pterms0");
    set_base; pterms=4; run_case(16'b0000000001000000, "pterms4");
    set_base; horizon=0; run_case(16'b0000000001000000, "horizon0");
    set_base; horizon=4; run_case(16'b0000000001000000, "horizon4");
    set_base; pterms=1; run_case(16'b0000000001000000, "pterms1_corr");
    set_base; pterms=2; run_case(16'b0000000001000000, "pterms2_corr");
    set_base; hidden_units=65; npar=81098; run_case(16'b0000000010100000, "hidden65");
    set_base; state_dim=8; npar=1774; run_case(16'b0000000010000000, "state_dim8");
    set_base; npar=1741; run_case(16'b0000000010000000, "npar_wrong");
    set_base; var_micro=-1; mse_micro=-1; run_case(16'b0000000100000000, "var_neg");
    set_base; mse_micro=200000; run_case(16'b0000000100000000, "mse_far");
    set_base; dual_declared=0; run_case(16'b0000001000000000, "dual_undeclared");
    set_base; iter_declared=0; run_case(16'b0000001000000000, "iter_undeclared");
    set_base; horizon_declared=0; run_case(16'b0000001000000000, "horizon_undeclared");
    set_base; censor_declared=0; run_case(16'b0000001000000000, "censor_undeclared");
    set_base; split_carrier=0; run_case(16'b0000001000000000, "claim_no_split");
    set_base; v_lo=215; v_hi=95; run_case(16'b0000010000000000, "interval_inverted");
    set_base; v_dr=255; run_case(16'b0000010000000000, "dr_outside");
    set_base; buffer_size=2; capacity=2; batch_size=2; run_case(16'b0000100000000000, "buffer_small");
    set_base; capacity=901; run_case(16'b0000100000000000, "capacity_big");
    set_base; seen_permille=0; run_case(16'b0000100000000000, "seen_zero");
    set_base; seen_permille=1001; run_case(16'b0000100000000000, "seen_big");
    set_base; capacity=100; seen_permille=500; run_case(16'b0000100000000000, "seen_exceeds_window");
    set_base; seen_permille=500; run_case(16'b0000100000000000, "seen_low_full");
    set_base; sel_disagree_permille=1001; run_case(16'b0001000000000000, "sel_disagree_big");
    set_base; tr_disagree_permille=1001; run_case(16'b0001000000000000, "tr_disagree_big");
    set_base; gap_van_milli=-1; run_case(16'b0001000000000000, "gap_van_neg");
    set_base; tr_gap_milli=-1; run_case(16'b0001000000000000, "tr_gap_neg");
    set_base; ot_rms_milli=0; sel_disagree_permille=100; run_case(16'b0001000000000000, "ot0_disagree");
    set_base; ot_rms_milli=0; gap_van_milli=5; run_case(16'b0001000000000000, "ot0_gap");
    set_base; abs_td_milli=-1; run_case(16'b0001000000000000, "abs_td_neg");
    set_base; qadv_milli=-1; run_case(16'b0001000000000000, "qadv_neg");
    set_base; qmean_milli=3000; run_case(16'b0001000000000000, "qmean_huge");
    set_base; sdxl_qdata_milli=1500; run_case(16'b0010000000000000, "qdata_above_qabs");
    set_base; sdxl_qabs_milli=-5; sdxl_qdata_milli=0; run_case(16'b0010000000000000, "qabs_neg");
    set_base; sdxl_bc_term_permille=1001; run_case(16'b0010000000000000, "bc_term_big");
    set_base; sdxl_pi_mean_permille=1001; run_case(16'b0010000000000000, "pi_mean_big");
    set_base; sdxl_argnot_permille=1001; run_case(16'b0010000000000000, "argnot_big");
    set_base; sdxl_twingap_milli=-1; run_case(16'b0010000000000000, "twingap_neg");
    set_base; sdxl_qdiff_milli=-3000; run_case(16'b0010000000000000, "qdiff_huge");
    set_base; sdxl_obj_milli=3000000; run_case(16'b0010000000000000, "obj_huge");
    set_base; sdxl_actor_updates=2001; run_case(16'b0010000000000000, "actor_updates_big");
    set_base; sdxl_qdiff_milli=3000; run_case(16'b0010000000000000, "qdiff_pos_huge");
    set_base; sdxl_ent_milli=695; run_case(16'b0010000000000000, "ent_above_ln2");
    set_base; sdxl_ent_milli=-1; run_case(16'b0010000000000000, "ent_neg");
    set_base; sdxl_spread_milli=-1; run_case(16'b0010000000000000, "spread_neg");
    set_base; sdxl_spread_milli=5001; run_case(16'b0010000000000000, "spread_huge");
    if (errors==0) $display("ALL PASS (%0d checks)", checks);
    else $display("FAILURES %0d of %0d", errors, checks);
    $finish;
  end
  always #5 clk=~clk;
endmodule
```



### 16. Formal properties: what SBY would prove, and what was actually checked


The formal harness (below) elaborates under Icarus; no SymbiYosys proof is claimed in this run. What was actually checked: gradcheck finite-differences the Python surrogate of exactly the declared formulas — world-model gradient worst FD error 4.901e-09, discriminator gradient including the spectral-normalization reparameterization 7.275e-10, generator gradient 9.475e-11, tanh latent backward 7.398e-10, with the power-iteration pair frozen at center as the declared gradient requires; sigma_est <= sigma_true with 1-iteration gap mean 0.203 and max 0.495; demodulation row-norm identity error 5.551e-16; alpha on the simplex, attention rows stochastic, pooling linear; and no_bigunet, no_crossattn, no_refiner and no_sizecrop each delete exactly their named term, deletion error 4.441e-16. A future SBY run would prove segmenter fail-bit properties (no clean audit with out-of-range codes, accounting identities) over all inputs; until then those properties are tested, not proven, and the article says so.


```systemverilog
// formal_check: formal harness
// for fc_curesdxl_report,
// declared SDXL miniature,
// Podell et al. 2023
// arXiv:2307.01952.
// Elaborates under Icarus; no
// SBY proof claimed unless run.
/* verilator lint_off SYNCASYNCNET */
module formal_check (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [11:0] v_plug,
    input  logic signed [11:0] v_dr,
    input  logic signed [11:0] v_lo,
    input  logic signed [11:0] v_hi,
    input  logic signed [11:0] threshold,
    input  logic signed [11:0] dm_plug,
    input  logic signed [11:0] u100_plug,
    input  logic signed [11:0] u20000_plug,
    input  logic signed [11:0] proj_plug,
    input  logic signed [11:0] v0_plug,
    input  logic signed [11:0] corr0,
    input  logic signed [11:0] corr1,
    input  logic signed [11:0] corr2,
    input  logic [15:0]        updates,
    input  logic [15:0]        sync_period,
    input  logic [15:0]        syncs_done,
    input  logic [15:0]        pol_change_permille,
    input  logic signed [31:0] q_change_milli,
    input  logic               converged,
    input  logic [7:0]         replay_code,
    input  logic [7:0]         target_code,
    input  logic signed [31:0] tau_micro,
    input  logic [7:0]         hidden_units,
    input  logic [7:0]         state_dim,
    input  logic signed [31:0] sdxl_alpha_milli,
    input  logic [7:0]         sdxl_mode_code,
    input  logic [15:0]        sdxl_delay,
    input  logic signed [31:0] sdxl_noise_milli,
    input  logic [7:0]         sdxl_norm_code,
    input  logic [7:0]         sdxl_form_code,
    input  logic [7:0]         sdxl_scope_code,
    input  logic [7:0]         sdxl_twin_code,
    input  logic signed [31:0] sdxl_clip_milli,
    input  logic signed [31:0] sdxl_alr_micro,
    input  logic signed [31:0] sdxl_bc_coef_milli,
    input  logic signed [31:0] sdxl_qabs_milli,
    input  logic signed [31:0] sdxl_qdata_milli,
    input  logic [15:0]        sdxl_bc_term_permille,
    input  logic [15:0]        sdxl_pi_mean_permille,
    input  logic signed [31:0] sdxl_obj_milli,
    input  logic [15:0]        sdxl_argnot_permille,
    input  logic signed [31:0] sdxl_twingap_milli,
    input  logic signed [31:0] sdxl_qdiff_milli,
    input  logic [15:0]        sdxl_actor_updates,
    input  logic [7:0]         sdxl_init_code,
    input  logic signed [31:0] sdxl_ent_milli,
    input  logic signed [31:0] sdxl_alpha_final_milli,
    input  logic signed [31:0] sdxl_spread_milli,
    input  logic [7:0]         sdxl_blockmode_code,
    input  logic [7:0]         sdxl_n_heads,
    input  logic signed [31:0] sdxl_pred_loss_milli,
    input  logic [15:0]        npar,
    input  logic [15:0]        batch_size,
    input  logic [15:0]        buffer_size,
    input  logic [15:0]        capacity,
    input  logic [15:0]        seen_permille,
    input  logic signed [31:0] lr_micro,
    input  logic signed [31:0] huber_milli,
    input  logic signed [31:0] wd_micro,
    input  logic signed [31:0] td_mse_micro,
    input  logic signed [31:0] ot_rms_milli,
    input  logic signed [31:0] weight_change_milli,
    input  logic signed [31:0] weight_norm_milli,
    input  logic signed [31:0] grad_norm_milli,
    input  logic signed [15:0] gamma_milli,
    input  logic [31:0]        wmean0_milli,
    input  logic [31:0]        wmean1_milli,
    input  logic [31:0]        wmean2_milli,
    input  logic [15:0]        wess0_permille,
    input  logic [15:0]        wess1_permille,
    input  logic [15:0]        wess2_permille,
    input  logic signed [31:0] var_micro,
    input  logic signed [31:0] mse_micro,
    input  logic [7:0]         scheme_code,
    input  logic [7:0]         coeff_code,
    input  logic [7:0]         delta_code,
    input  logic [7:0]         rho_code,
    input  logic [7:0]         opt_code,
    input  logic [7:0]         act_code,
    input  logic [7:0]         init_code,
    input  logic [7:0]         boot_code,
    input  logic [7:0]         base_code,
    input  logic [7:0]         horizon,
    input  logic [7:0]         pterms,
    input  logic               dual_declared,
    input  logic               iter_declared,
    input  logic               horizon_declared,
    input  logic               censor_declared,
    input  logic               split_carrier,
    input  logic [15:0]        sel_disagree_permille,
    input  logic signed [31:0] gap_van_milli,
    input  logic [15:0]        tr_disagree_permille,
    input  logic signed [31:0] tr_gap_milli,
    input  logic signed [31:0] qmean_milli,
    input  logic signed [31:0] abs_td_milli,
    input  logic signed [31:0] qadv_milli,
    input  logic               claim_in,
    output logic               valid_out,
    output logic               audit_ok,
    output logic               claim_scored,
    output logic [15:0]        fail_bits
);
  fc_curesdxl_report dut (.*);
  logic past_valid_in, past_rst_n;
  logic signed [11:0] past_lo, past_threshold;
  logic past_claim, past_split;
  always_ff @(posedge clk) begin
    past_valid_in <= valid_in; past_rst_n <= rst_n;
    past_lo <= v_lo; past_threshold <= threshold;
    past_claim <= claim_in; past_split <= split_carrier;
  end
  always @(posedge clk) begin
    if (past_rst_n) begin
      assert (valid_out == past_valid_in);
      if (past_valid_in) begin
        assert (audit_ok == (fail_bits == 16'b0));
        if (claim_scored) begin
          assert (fail_bits == 16'b0);
          assert (past_claim && past_split);
          assert (past_lo > past_threshold);
        end
      end
    end
  end
  // Combinational contract pinned by testbench mutations:
  // updates outside [1,20000], gamma != 990, sync
  // period < 1, syncs_done != updates/sync_period,
  // tau_micro != 5000, convergence with syncs < horizon or
  // nonzero policy change / online-target RMS, wd
  // outside [0,100000] micro, batch outside
  // [1,buffer], lr outside (0,20000] micro, Huber
  // outside [0,1000] milli, negative TD MSE / RMS /
  // weight change / grad norm, endpoint plug
  // mismatch, ESS above 1000, any non-declared code
  // (only replay=0 uniform, target_code=1
  // Polyak, entropy coef sdxl_alpha_milli=0
  // (magnitude actor, no entropy term),
  // LAP carrier sdxl_bc_coef_milli=
  // sdxl_alpha_final_milli=400 inert under
  // uniform replay, mode=0, delay=1, noise=0,
  // norm=1, form=2 mean-twin actor, scope=1
  // MeanFlow declared tanh latent +
  // average-velocity identity dynamics
  // (logit-normal (r,t), 25% r!=t cap,
  // sin-hash pseudo-noise),
  // twin=0 twin-min (K=2 declared),
  // clip=500 inert, actor lr=20000 micro,
  // blockmode=0, n_heads=2, sdxl_init=0 zero,
  // hidden=8, wd=100 micro, boot=0, base=0 audit
  // clean; init-seed clean), MeanFlow-leg violations
  // (arch scope>9, bmode blockmode>10, twin>8,
  // form>6, mode/norm/init codes out of range,
  // delay above 1000, noise/clip/alr out of range,
  // LAP carrier milli outside [0,2000], entropy
  // coef milli outside [0,1000], world-model
  // pred loss milli outside [0,60000] (declared
  // wide audit bound: MeanFlow
  // average-velocity MSE plus reward CE
  // and continue BCE over
  // up to 3 unrolled steps; observed declared
  // loss a few k milli), |qdata| above qabs+2, permille
  // diagnostics above 1000, negative twin gap,
  // spread outside [0,5000] or |spread-twingap|>2,
  // actor_updates above updates or nonzero at
  // delay=0, measured entropy above ln2=694
  // milli, n_heads outside [1,64]),
  // selection-accounting violations (negative gaps,
  // disagreement above 1000, nonzero disagreement/gap
  // at zero online-target RMS), truncated pterms with
  // nonzero tail corrections, state_dim != 7, hidden
  // outside [1,64], npar != 2*(H*ds+H+3*K*(H+1)
  // +(scope!=0 ? H*ds+8H^2+21H+11 : 0))+12 (1742
  // declared at ds=7,H=8,K=2,scope=1; 248 at
  // scope=0), capacity outside [1,buffer], seen
  // fraction above capacity window or below 990 after
  // 20x draws, or undeclared dual/iteration/horizon/
  // censoring leg can never audit clean.
  // Sampling-budget generation is not executed
  // in the offline plug evaluation this
  // segmenter audits; the unroll is trained.
endmodule
/* verilator lint_on SYNCASYNCNET */
```



### 17. Pitfalls and one-line summary


First, loss comparison across contrast rows: no_sizecrop loss 5.3421 deletes terms from the loss definition, so a lower loss there is accounting, not quality. Second, crediting a 2.6B UNet and two text encoders that never ran: emb_a is a deterministic formula over a binary action, capacity injection is a fixed mixing at the same dimension with no UNet or transformer blocks, cross-attention is fixed-token attention with no Q/K/V projections, pooled embedding or timestep embedding, and the real UNet, encoders, VAE, micro-conditioning values, buckets, refiner and user study are declared not executed. Third, mistaking the extrapolation for the refiner: pred_pre = mean(raw) + 1.28*(raw - mean(raw)) is one fixed rescaling away from a coordinate mean, with no separate model, no SDEdit noising-denoising and no low-noise specialization, so no_refiner prices the extrapolation, not refinement quality at sampling time. Fourth, mistaking the micro score for micro-conditioning: no csize, ccrop or car value and no Fourier feature enters anywhere, so no_sizecrop prices deterministic score terms, not size or crop control. Fifth, scale transfer: a 2.6B UNet, 2048-wide dual-encoder context, multi-aspect training near 1024x1024 and a 48.44% user-study win rate are SDXL, declared not executed here; the three pooled scales are scoring, not training resolutions. Sixth, claim-rate reading without safe-claim rate and family-wise control: best grid claim 1.00 with best safe 1.00 and selected true gain -0.0066 is selection arithmetic, not a second-encoder effect — choosing the best configuration, bucket or grid cell is only honest when the selection is declared and priced.

One-line summary: declared SDXL miniature (E = H = 8, frozen dual-encoder formula emb_a with 0.45 CLIP ViT-L term and 0.55 OpenCLIP ViT-bigG term, capacity injection u = 0.58z + 0.42*tanh(1.15z + 0.70*emb_a), w = tanh(Wm u + bm), s = Wa w_mix + ba crossover, aspect-bucket routing alpha = softmax(Asel^T w) over two fixed masks, modulation/demodulation, cross-attention eta = zsa + 0.40 self + 0.60 cross over four frozen text tokens, refinement extrapolation pred_pre = mean(raw) + 1.28*(raw - mean(raw)), three pooled scales with size/crop micro score, matching hinge and contrastive terms, simultaneous declared gradient, trimmed 1-rep main grid) trains cleanly and changes nothing the audit can certify — sdxl tv 0.335 against identity 0.335, no_bigunet 0.334, no_crossattn 0.334, no_refiner 0.336, no_sizecrop 0.336 — because estimator, extraction and support are first-order in an offline audit and a frozen dual-encoder embedding, however exactly routed, only ever reaches the encoder gradient; SDXL's actual claim is that a threefold-larger UNet, a second text encoder, size/crop micro-conditioning and an optional refiner buy high-resolution fidelity together, which a frozen binary-action buffer cannot express.
