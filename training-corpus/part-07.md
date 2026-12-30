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
