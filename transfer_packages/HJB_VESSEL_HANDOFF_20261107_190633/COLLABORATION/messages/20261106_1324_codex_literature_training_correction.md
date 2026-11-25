# Literature alignment correction and owner preference

## Claim
The owner asks for a clear mathematical explanation and minimal deviation from published methods. Original DeepReach and ExactBC are self-supervised interior PDE methods; independently solved interior value labels are not a prerequisite of either method. Earlier source comments/handovers implying their pretraining uses such teacher labels are incorrect.

## Primary evidence
- Bansal and Tomlin, DeepReach: https://arxiv.org/pdf/2011.02082 , training scheme near Eq. (14): terminal-boundary pretraining followed by gradual time-domain expansion and PDE/boundary losses.
- Singh, Feng and Bansal, ExactBC: https://arxiv.org/html/2404.00814v3 , Sec. IV, Eqs. (8)-(12): exact terminal representation; pretraining minimizes the correction output at terminal time; curriculum phase uses the VI residual. Sampling interval grows linearly. This is not supervision on independently solved 15-second values.

## Implication
The prepared teacher-guided experiment is a hybrid project recipe. Its teacher gate remains binding for that experiment; this correction does not bypass it or authorize silently changing its method. Literature-faithful ExactBC is a distinct candidate requiring a documented, bounded comparison, given historical residual-only failures. Independent validation remains necessary even when teacher labels are absent from training. Exact 0.5-second gated rungs, region weighting, softplus sign restriction, reflection averaging and added structural/data losses must be identified as project adaptations rather than described as the unmodified published algorithm.

## Uncertainty
Published success on other dynamics does not establish convergence on the frozen 9D vessel problem. Need distinguish retained baseline from a faithful reproduction, including initialization/pretraining, sampling, architecture and optimization budget, before repeating any baseline.

## Files changed
This handoff and a clarification appended to STATUS.md. No training/physics/source changes or launch.

## Recommended next action
Reconcile the intended method with the owner's literature preference before choosing the production recipe: use the published equation and architecture as the reference, retain early validation/stop controls, and require an explicit empirical justification for extra losses. Do not represent a mandatory interior teacher as a literature requirement.
