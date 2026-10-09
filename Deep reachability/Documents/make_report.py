"""Generate a PDF methodology report (reportlab layout + matplotlib mathtext for
display equations).  Purely symbolic: no numerical constants in the narrative.

usage: python3 make_report.py [out.pdf]
"""
import sys
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, HRFlowable)

FIG = "output/nocoriolis_recheck/figures"
SCN = "output/nocoriolis_recheck/vessel_scenarios"
TMP = tempfile.mkdtemp(prefix="report_eq_")
CONTENT_W = A4[0] - 4 * cm      # usable width with 2cm margins

# ---------------------------------------------------------------- equation art
_eqcount = [0]


def eq_image(latex, fontsize=15):
    """Render a display equation to a tight transparent PNG; return its path."""
    _eqcount[0] += 1
    path = os.path.join(TMP, f"eq{_eqcount[0]}.png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=fontsize)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04,
                transparent=True)
    plt.close(fig)
    return path


def eq(latex, fontsize=15, max_w=0.9):
    """Centered display-equation flowable, aspect preserved, width-capped."""
    path = eq_image(latex, fontsize)
    iw, ih = ImageReader(path).getSize()
    w = iw / 220.0 * inch_per_px()          # natural width in points
    w = min(w, max_w * CONTENT_W)
    h = w * ih / iw
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return img


def inch_per_px():
    return 72.0 / 220.0 * (220.0 / 72.0) and 72.0    # points-per-inch helper
# (kept explicit below instead)


def eq_flow(latex, fontsize=15, max_w=0.9):
    path = eq_image(latex, fontsize)
    iw, ih = ImageReader(path).getSize()
    w = iw * 72.0 / 220.0                    # px -> points at 220 dpi
    w = min(w, max_w * CONTENT_W)
    h = w * ih / iw
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return img


def figure(path, width_frac, caption, styles):
    iw, ih = ImageReader(path).getSize()
    w = width_frac * CONTENT_W
    h = w * ih / iw
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return [Spacer(1, 6), img, Spacer(1, 3),
            Paragraph(caption, styles["Caption"]), Spacer(1, 8)]


# ---------------------------------------------------------------- styles
def make_styles():
    ss = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=ss["BodyText"], fontName="Times-Roman",
                          fontSize=10.5, leading=15, alignment=TA_JUSTIFY,
                          spaceAfter=6)
    styles = dict(
        Title=ParagraphStyle("TitleX", parent=ss["Title"], fontName="Times-Bold",
                             fontSize=17, leading=21, spaceAfter=4),
        Author=ParagraphStyle("Author", parent=body, alignment=TA_CENTER,
                              fontSize=10.5, textColor="#333333", spaceAfter=2),
        Abstract=ParagraphStyle("Abstract", parent=body, fontSize=10,
                                leftIndent=0.8*cm, rightIndent=0.8*cm,
                                leading=14),
        H1=ParagraphStyle("H1", parent=ss["Heading1"], fontName="Times-Bold",
                          fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4),
        H2=ParagraphStyle("H2", parent=ss["Heading2"], fontName="Times-Bold",
                          fontSize=11, leading=14, spaceBefore=7, spaceAfter=3),
        Body=body,
        Caption=ParagraphStyle("Caption", parent=body, fontSize=9, leading=12,
                               alignment=TA_CENTER, textColor="#222222",
                               spaceAfter=2),
    )
    return styles


def P(text, styles, kind="Body"):
    return Paragraph(text, styles[kind])


# ---------------------------------------------------------------- document
def build(out_pdf):
    styles = make_styles()
    doc = SimpleDocTemplate(out_pdf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=1.8*cm, bottomMargin=1.8*cm,
                            title="HJI Reachability Value Learning for "
                                  "Two-Vessel Pursuit-Evasion")
    s = []

    # ---- title block
    s.append(P("Learning a Hamilton&ndash;Jacobi&ndash;Isaacs Reachability Value "
               "for Two-Vessel Pursuit&ndash;Evasion:<br/>Dynamics, PDE Formulation, "
               "and Curriculum Training", styles, "Title"))
    s.append(Spacer(1, 4))
    s.append(P("A physics-informed value-function approach with exact terminal "
               "parameterization and horizon-marched training", styles, "Author"))
    s.append(Spacer(1, 8))
    s.append(HRFlowable(width="100%", thickness=0.6, color="#888888"))
    s.append(Spacer(1, 8))

    # ---- abstract
    s.append(P("<b>Abstract.</b> We formulate a two-player pursuit&ndash;evasion "
               "encounter between surface vessels as a zero-sum differential game and "
               "characterize the capture set through the value function of the "
               "associated Hamilton&ndash;Jacobi&ndash;Isaacs (HJI) equation. The value "
               "is represented by a sinusoidal neural network whose terminal condition "
               "is imposed exactly by construction, and it is trained as a "
               "physics-informed model whose loss is the HJI variational-inequality "
               "residual evaluated at collocation points drawn from a boundary-focused "
               "distribution. The central methodological ingredient is a curriculum in "
               "the time horizon: the value is solved first on a short horizon and then "
               "warm-started through a monotone sequence of longer horizons, each stage "
               "gated by acceptance criteria on the residual and on the physical "
               "structure of the solution. We describe the vessel dynamics, the game "
               "formulation, the exact-boundary physics-informed solver, and the "
               "horizon-marching curriculum, and we report the learned capture set, its "
               "dependence on relative heading, and closed-loop verification "
               "trajectories.", styles, "Abstract"))
    s.append(Spacer(1, 6))

    # ================================================================= 1
    s.append(P("1.&nbsp;&nbsp;Problem statement", styles, "H1"))
    s.append(P("We consider two vessels, a pursuer (interceptor) and an evader, moving "
               "in the horizontal plane. The pursuer seeks to drive the inter-vessel "
               "separation below a collision radius within a finite time; the evader "
               "acts to prevent this. Because the outcome is determined by the worst-case "
               "interplay of the two controls, the natural solution concept is the value "
               "of a zero-sum differential game, and the set of initial configurations "
               "from which the pursuer can force capture &mdash; the backward-reachable "
               "tube (BRT) &mdash; is exactly the non-positive sublevel set of that value. "
               "Our goal is to learn this value, and hence the BRT, over the full "
               "relative configuration space and over a finite horizon.", styles))

    # ================================================================= 2
    s.append(P("2.&nbsp;&nbsp;Vessel dynamics", styles, "H1"))
    s.append(P("2.1&nbsp;&nbsp;Single-vessel maneuvering model", styles, "H2"))
    s.append(P("Each vessel is modeled as a rigid body with three degrees of freedom "
               "&mdash; surge, sway, and yaw. Let the body-frame velocity be "
               "&nu;&nbsp;=&nbsp;(u,&nbsp;v,&nbsp;r)<super>&#8868;</super>, collecting "
               "surge speed u, sway speed v, and yaw rate r. With inertia matrix M and a "
               "velocity-dependent hydrodynamic reaction D(&nu;)&nu; identified from "
               "maneuvering data, the control-independent (drift) acceleration is the "
               "solution of the rigid-body balance", styles))
    s.append(eq_flow(r"M\,\dot{\nu} \;=\; -\,D(\nu)\,\nu, \qquad "
                     r"a(\nu)\;=\;M^{-1}(-D(\nu)\,\nu),"))
    s.append(P("so that a(&nu;) is the acceleration the hull would experience under no "
               "thrust. The actuation enters through a constant input map: the surge "
               "thrust drives surge, while the differential (yaw) thrust is coupled into "
               "both yaw and sway through the off-diagonal inertia. Writing the thruster "
               "command as &tau;&nbsp;=&nbsp;(&tau;<sub>u</sub>,&nbsp;&tau;<sub>r</sub>), "
               "the body dynamics take the control-affine form", styles))
    s.append(eq_flow(r"\dot{\nu} \;=\; a(\nu) \;+\; B\,\tau, \qquad "
                     r"B\,\tau \;=\; (\frac{\tau_u}{m_{11}},\; "
                     r"-\frac{m_{23}}{\Delta}\,\tau_r,\; "
                     r"\frac{m_{22}}{\Delta}\,\tau_r)^{\top},"))
    s.append(P("where the m<sub>&#8226;&#8226;</sub> are entries of M and &Delta; its "
               "sway&ndash;yaw coupling determinant. Both vessels share this model.",
               styles))

    s.append(P("2.2&nbsp;&nbsp;Admissible controls", styles, "H2"))
    s.append(P("Thrust is produced by a pair of actuators whose individual forces are "
               "bounded. The resulting set of attainable command pairs "
               "(&tau;<sub>u</sub>,&nbsp;&tau;<sub>r</sub>) is a convex region whose "
               "boundary is an ellipse; parameterizing it by a single angle &theta; "
               "makes the admissible set", styles))
    s.append(eq_flow(r"\mathcal{U} \;=\; \{\, (\,F_{\max} + "
                     r"\alpha_u\cos\theta,\;\; \alpha_r\sin\theta\,)\;:\; "
                     r"\theta \in [0,2\pi)\, \},"))
    s.append(P("with F<sub>max</sub> the surge bias and &alpha;<sub>u</sub>, "
               "&alpha;<sub>r</sub> the semi-axes. This one-parameter description is "
               "convenient both for the closed-form game Hamiltonian below and for the "
               "shooting-based evader search used in verification.", styles))

    s.append(P("2.3&nbsp;&nbsp;Relative two-vessel state", styles, "H2"))
    s.append(P("Rather than track both vessels in the world frame, we express the "
               "encounter in the pursuer&#39;s body frame. The game state collects the "
               "relative position (X,&nbsp;Y) of the evader, the relative heading "
               "&psi;, and the body-frame velocities of both vessels (subscript "
               "<i>e</i> for evader, <i>i</i> for interceptor):", styles))
    s.append(eq_flow(r"\zeta \;=\; (X,\,Y,\,\psi,\; u_e,v_e,\; u_i,v_i,\; "
                     r"r_e,\, r_i) \;\in\; \mathbb{R}^{9}."))
    s.append(P("The relative kinematics follow from differentiating the frame transform, "
               "which introduces the pursuer&#39;s own rotation and translation as "
               "transport terms:", styles))
    s.append(eq_flow(r"\dot X = u_e\cos\psi - v_e\sin\psi - u_i + r_i Y,\quad "
                     r"\dot Y = u_e\sin\psi + v_e\cos\psi - v_i - r_i X,\quad "
                     r"\dot\psi = r_e - r_i,"))
    s.append(P("while the six velocity components evolve by the single-vessel model of "
               "Section&nbsp;2.1. Collecting the control-independent parts into a drift "
               "field a<sub>0</sub>(&zeta;) and letting the two thruster commands enter "
               "through their respective input maps, the full game dynamics are "
               "control-affine and separable in the two players:", styles))
    s.append(eq_flow(r"\dot\zeta \;=\; f(\zeta,\tau_i,\tau_e) \;=\; a_0(\zeta) "
                     r"\;+\; B_i(\zeta)\,\tau_i \;+\; B_e(\zeta)\,\tau_e, \qquad "
                     r"\tau_i,\tau_e \in \mathcal{U}."))

    # ================================================================= 3
    s.append(P("3.&nbsp;&nbsp;Differential game and the HJI equation", styles, "H1"))
    s.append(P("3.1&nbsp;&nbsp;Value function and terminal cost", styles, "H2"))
    s.append(P("Capture is defined through the signed distance to the collision disc of "
               "radius R,", styles))
    s.append(eq_flow(r"\ell(\zeta) \;=\; \sqrt{X^2 + Y^2}\; -\; R,"))
    s.append(P("which is negative precisely when the vessels are in contact. Over a "
               "horizon we score an encounter by the closest approach the pursuer can "
               "enforce against the best evader response. Introducing the remaining time "
               "&tau; and the backward time coordinate t&nbsp;=&nbsp;&minus;&tau;, the "
               "lower value of the game is", styles))
    s.append(eq_flow(r"V(\zeta,-\tau) \;=\; \min_{\tau_i(\cdot)}\; "
                     r"\max_{\tau_e(\cdot)}\; \min_{s\in[0,\tau]}\; "
                     r"\ell(\zeta(s)),"))
    s.append(P("with the trajectory generated by f from the initial state &zeta;. The "
               "capture set at remaining time &tau; is the non-positive sublevel set", styles))
    s.append(eq_flow(r"\mathcal{C}(\tau) \;=\; \{\, \zeta \;:\; "
                     r"V(\zeta,-\tau)\leq 0 \,\},"))
    s.append(P("i.e. the states from which the pursuer can force the separation to reach "
               "the collision radius at some time within &tau;.", styles))

    s.append(P("3.2&nbsp;&nbsp;Isaacs Hamiltonian and the saddle point", styles, "H2"))
    s.append(P("Because the dynamics are control-affine and the two players optimize in "
               "opposite directions, the game Hamiltonian decomposes into a drift term "
               "and independent inner optimizations over each admissible set. With "
               "costate p&nbsp;=&nbsp;&nabla;<sub>&zeta;</sub>V,", styles))
    s.append(eq_flow(r"H(\zeta,p) \;=\; \langle p,\, a_0(\zeta)\rangle \;+\; "
                     r"\min_{\tau_i\in\mathcal{U}}\langle p,\,B_i\tau_i\rangle "
                     r"\;+\; \max_{\tau_e\in\mathcal{U}}\langle p,\,B_e\tau_e\rangle."))
    s.append(P("Projecting the costate onto the surge and coupled yaw&ndash;sway "
               "actuation directions of each vessel gives scalar sensitivities "
               "c<sub>&#8226;,0</sub>, c<sub>&#8226;,1</sub>; the extremal value over the "
               "thrust ellipse is then available in closed form,", styles))
    s.append(eq_flow(r"\min_{\tau_i\in\mathcal{U}}\langle p,B_i\tau_i\rangle "
                     r"= F_{\max}\,c_{i,0} - \mathcal{R}_i,\qquad "
                     r"\max_{\tau_e\in\mathcal{U}}\langle p,B_e\tau_e\rangle "
                     r"= F_{\max}\,c_{e,0} + \mathcal{R}_e,"))
    s.append(eq_flow(r"\mathcal{R}_\bullet \;=\; \sqrt{\,\sigma_0\,c_{\bullet,0}^{\,2} "
                     r"\;+\; \sigma_1\,c_{\bullet,1}^{\,2}\,}\,,"))
    s.append(P("so that the pursuer contributes the minimizing branch and the evader the "
               "maximizing one. That the resulting min&ndash;max equals the max&ndash;min "
               "(no duality gap) was checked against a brute-force optimization over the "
               "thrust ellipse, confirming that a genuine game value exists.", styles))

    s.append(P("3.3&nbsp;&nbsp;HJI variational inequality", styles, "H2"))
    s.append(P("The value satisfies a Hamilton&ndash;Jacobi&ndash;Isaacs variational "
               "inequality that couples the transport of information backward from the "
               "terminal time with the constraint that the value can never exceed the "
               "instantaneous distance (the running-minimum structure of the capture "
               "cost):", styles))
    s.append(eq_flow(r"\min\{\, \partial_t V + H(\zeta,\nabla_\zeta V),\;\; "
                     r"\ell(\zeta) - V \,\} \;=\; 0, \qquad "
                     r"V(\zeta,0) \;=\; \ell(\zeta)."))
    s.append(P("The first branch is the HJI transport equation; the second clamps the "
               "value to the obstacle/target signed distance. The terminal condition at "
               "t&nbsp;=&nbsp;0 is the only ground truth in the problem: all values at "
               "positive remaining time are determined by propagating this condition "
               "backward through the Hamiltonian.", styles))

    s.append(P("3.4&nbsp;&nbsp;Optimal feedback controls", styles, "H2"))
    s.append(P("The saddle point of the Hamiltonian yields state-feedback thruster laws "
               "read directly off the value gradient,", styles))
    s.append(eq_flow(r"\tau_i^\star(\zeta) = (F_{\max} - "
                     r"\frac{\sigma_0 c_{i,0}}{\mathcal{R}_i},\; "
                     r"-\frac{\sigma_1 c_{i,1}}{\mathcal{R}_i}),\qquad "
                     r"\tau_e^\star(\zeta) = (F_{\max} + "
                     r"\frac{\sigma_0 c_{e,0}}{\mathcal{R}_e},\; "
                     r"\frac{\sigma_1 c_{e,1}}{\mathcal{R}_e})."))
    s.append(P("These closed-loop policies are what a learned value must reproduce, and "
               "they are the policies simulated in the verification of Section&nbsp;7.", styles))

    s.append(PageBreak())

    # ================================================================= 4
    s.append(P("4.&nbsp;&nbsp;Solving the HJI equation: a physics-informed value network",
               styles, "H1"))
    s.append(P("The state&ndash;time domain is ten-dimensional, so grid-based "
               "Hamilton&ndash;Jacobi solvers are infeasible. We instead represent the "
               "value by a neural network and train it so that it satisfies the HJI "
               "variational inequality &mdash; a physics-informed (PINN) formulation in "
               "which the differential equation itself, rather than any labelled value "
               "data, is the supervision.", styles))

    s.append(P("4.1&nbsp;&nbsp;Network and exact terminal parameterization", styles, "H2"))
    s.append(P("Accurate gradients matter as much as accurate values here, because the "
               "optimal controls are obtained by differentiating V. We therefore use a "
               "sinusoidal-activation network (SIREN), whose smooth periodic nonlinearity "
               "resolves the value and its derivatives simultaneously; the relative "
               "heading enters through its sine and cosine so that the representation is "
               "periodic in &psi;. Rather than penalize the terminal condition softly, we "
               "impose it exactly by construction. Writing N<sub>&theta;</sub> for the "
               "network and using the backward time coordinate,", styles))
    s.append(eq_flow(r"V_\theta(\zeta,t) \;=\; \ell(\zeta) \;+\; t\,"
                     r"N_\theta(\zeta,t),"))
    s.append(P("which returns V<sub>&theta;</sub>(&zeta;,0)&nbsp;=&nbsp;&ell;(&zeta;) "
               "identically, for every parameter setting. The terminal collision "
               "condition can thus never be violated, and the network devotes its "
               "capacity to the interior PDE rather than to a competing boundary loss.",
               styles))

    s.append(P("4.2&nbsp;&nbsp;Residual loss and structural constraints", styles, "H2"))
    s.append(P("The two derivatives entering the HJI operator &mdash; the time "
               "derivative and the spatial gradient &mdash; are obtained by automatic "
               "differentiation of the network output. The pointwise residual of the "
               "variational inequality is", styles))
    s.append(eq_flow(r"\mathcal{r}_\theta(\zeta,t) \;=\; \min\{\, "
                     r"\partial_t V_\theta + H(\zeta,\nabla_\zeta V_\theta),\;\; "
                     r"\ell(\zeta) - V_\theta \,\},"))
    s.append(P("and the training objective is its mean magnitude over a sampling "
               "distribution &mu; on the state&ndash;time domain, augmented with soft "
               "penalties that enforce physically necessary structure the residual alone "
               "can under-constrain &mdash; that the value never exceed the instantaneous "
               "distance, that it be monotone in remaining time, and that it respect a "
               "lower floor:", styles))
    s.append(eq_flow(r"\mathcal{L}(\theta) \;=\; "
                     r"\mathbb{E}_{(\zeta,t)\sim\mu}|\,\mathcal{r}_\theta(\zeta,t)\,| "
                     r"\;+\; \lambda\,\Omega(\theta)."))
    s.append(P("Here &Omega; aggregates the structural penalties and &lambda; weights "
               "them. No target values appear anywhere in the loss: the network learns "
               "the game solution purely by driving the physics residual to zero, at "
               "which point the gradient-induced controls are self-consistent with the "
               "value they were derived from.", styles))

    s.append(P("4.3&nbsp;&nbsp;Collocation points", styles, "H2"))
    s.append(P("The residual is enforced at collocation points that are resampled afresh "
               "at every optimization step rather than fixed on a grid. To resolve the "
               "zero level set &mdash; the object of interest &mdash; the sampling "
               "measure &mu; is a mixture: a uniform component for global coverage; a "
               "near-boundary component concentrated around the collision disc where the "
               "surface {V&nbsp;=&nbsp;0} lives; components drawn from realistic closing "
               "encounters and from the full range of relative headings; and a "
               "near-terminal component whose remaining time is drawn from a narrow "
               "window at t&nbsp;&#8776;&nbsp;0. This last component is essential: the "
               "terminal slope &minus;N<sub>&theta;</sub>(&zeta;,0) must match the "
               "Hamiltonian of the terminal cost, a constraint that lives at t&nbsp;=&nbsp;0 "
               "and that a uniform time sample would barely touch. Mixing the components, "
               "rather than sampling uniformly, is what sharpens the learned boundary.",
               styles))

    # ================================================================= 5
    s.append(P("5.&nbsp;&nbsp;Curriculum training by horizon splitting", styles, "H1"))
    s.append(P("The defining choice of our training procedure is that the long-horizon "
               "value is <i>not</i> solved directly. Instead the horizon is grown in a "
               "sequence of warm-started stages. This section explains why, and how.",
               styles))

    s.append(P("5.1&nbsp;&nbsp;Why a single long-horizon solve is ill-posed", styles, "H2"))
    s.append(P("The capture set grows with the horizon. On a short horizon it is a small "
               "region hugging the collision disc, and the value is almost a local "
               "correction to the terminal distance &mdash; an easy, well-conditioned "
               "problem. On a long horizon the pursuer has time to run the evader down "
               "from far away, so the capture set is large and its boundary is a strongly "
               "curved surface in the relative configuration space. Attempting to solve "
               "the long horizon from a cold start asks the network to propagate "
               "information all the way from the terminal condition across a stiff, "
               "highly non-convex landscape in one shot, which tends to collapse onto "
               "trivial or spurious solutions.", styles))

    s.append(P("5.2&nbsp;&nbsp;Time-marching by warm-started horizon expansion", styles, "H2"))
    s.append(P("Information in a Hamilton&ndash;Jacobi equation propagates backward in "
               "time from the terminal data. We exploit this by solving a monotone "
               "sequence of horizons", styles))
    s.append(eq_flow(r"\tau^{(1)} < \tau^{(2)} < \cdots < \tau^{(K)} = T,"))
    s.append(P("training the value to convergence on &tau;<sup>(1)</sup> and then using "
               "the converged parameters as the initialization for &tau;<sup>(2)</sup>, "
               "and so on. Each stage begins from an already-correct shorter-horizon "
               "field and only has to extend the solution a little further back in time. "
               "In effect the difficult long-horizon solve is decomposed into a chain of "
               "small, well-conditioned increments &mdash; a numerical continuation, or "
               "time-marching, in the horizon. Concretely, the value at remaining time "
               "&tau;<sup>(k+1)</sup> inherits the near-terminal structure it shares with "
               "&tau;<sup>(k)</sup> for free, and the optimizer need only correct the "
               "newly reachable outer band.", styles))

    s.append(P("5.3&nbsp;&nbsp;Acceptance gating", styles, "H2"))
    s.append(P("A stage becomes the seed for the next horizon only if it passes a fixed "
               "battery of acceptance checks &mdash; on the magnitude of the HJI residual "
               "across the sampling distribution, on the exactness of the terminal "
               "condition and its slope, on monotonicity in remaining time, and on the "
               "absence of predicted-safe-but-caught states on the collision disc. Gating "
               "prevents a poorly converged intermediate from contaminating every "
               "subsequent horizon, so the curriculum is not merely a sequence of "
               "trainings but a sequence of <i>verified</i> ones.", styles))

    s.extend(figure(f"{FIG}/training_curriculum.png", 1.0,
                    "Figure&nbsp;1.&nbsp; The complete curriculum on a single axis. "
                    "The shaded staircase (right axis) is the training horizon, grown in "
                    "warm-started stages from short to full length; the curve (left axis, "
                    "logarithmic) is the mean HJI variational-inequality residual. After "
                    "each horizon expansion the residual rises and is then driven back "
                    "below the acceptance threshold before the next stage begins. The two "
                    "final stages at full horizon are the orientation broadening and the "
                    "boundary refinement of Section&nbsp;6.", styles))

    # ================================================================= 6
    s.append(P("6.&nbsp;&nbsp;Refinement at full horizon", styles, "H1"))
    s.append(P("6.1&nbsp;&nbsp;Broadening across relative headings", styles, "H2"))
    s.append(P("Because only the relative heading and the body-frame velocities enter the "
               "geometry, the capture set for any absolute orientation of the pair is a "
               "rigid rotation of a family indexed by the relative heading &psi;. After "
               "reaching the full horizon we broaden the heading component of the "
               "sampling measure to the entire circle, so that the value is resolved as "
               "well off the head-on axis as on it. The resulting capture sets vary "
               "smoothly and physically with &psi;, being most compact in the bow-on "
               "geometry and most extended in the quartering and overtaking geometries.",
               styles))

    s.extend(figure(f"{FIG}/step34/capture_vs_heading.png", 1.0,
                    "Figure&nbsp;2.&nbsp; Learned capture set as a function of relative "
                    "heading, drawn in the pursuer body frame (pursuer at the origin "
                    "heading along +X; the evader-heading arrow indicates the constant "
                    "relative orientation on each panel). The solid contour is the "
                    "boundary {V&nbsp;=&nbsp;0}; the dashed circle is the collision disc. "
                    "A single small disconnected component on one panel is flagged as a "
                    "spurious sublevel island: closed-loop rollouts from within it escape, "
                    "so it is a conservative artifact rather than a genuine capture "
                    "region.", styles))

    s.append(P("6.2&nbsp;&nbsp;Rollout-labelled boundary sharpening", styles, "H2"))
    s.append(P("A value with a small residual can still place its zero level set slightly "
               "inside the true capture set, predicting escape where the pursuer can in "
               "fact force capture &mdash; the safety-critical direction of error. To "
               "remove this we generate labels by simulating the closed-loop game under "
               "the value&#39;s own feedback policies and recording the realized closest "
               "approach", styles))
    s.append(eq_flow(r"m(\zeta_0) \;=\; \min_{s\in[0,T]}\; "
                     r"\| (X,Y)(s) \|,\qquad "
                     r"\dot\zeta = f(\zeta,\tau_i^\star(\zeta),\tau_e^\star(\zeta)),"))
    s.append(P("labelling a state <i>danger</i> when m&nbsp;&#8804;&nbsp;R and "
               "<i>safe</i> when m&nbsp;&#8805;&nbsp;R&nbsp;+&nbsp;&beta; for a clearance "
               "margin &beta;, with a deadband between. An asymmetric hinge penalty then "
               "drags the boundary onto the realized separatrix, weighting the "
               "safety-critical side far more heavily than the conservative side:", styles))
    s.append(eq_flow(r"\mathcal{L}_{\mathrm{cap}} = "
                     r"w_d\,\mathbb{E}_{\mathrm{danger}}[(V(\zeta_0,-T)+\gamma)_+] "
                     r"\;+\; "
                     r"w_s\,\mathbb{E}_{\mathrm{safe}}[(\gamma - V(\zeta_0,-T))_+], "
                     r"\qquad w_d \gg w_s."))
    s.append(P("The heavy term forbids danger states from being labelled safe; the light "
               "term keeps the set from collapsing outward; the margin &gamma; seats the "
               "boundary firmly on the danger side. Under this penalty the false-safe "
               "portion of the loss falls essentially to zero while the HJI residual "
               "stays within its acceptance limit, so the boundary is corrected without "
               "sacrificing the physics.", styles))

    s.extend(figure(f"{FIG}/step34_sharpening_loss.png", 1.0,
                    "Figure&nbsp;3.&nbsp; Refinement stage (two independent seeds). The "
                    "false-safe penalty (the safety-critical term) collapses toward zero "
                    "over training, while the HJI variational-inequality residual remains "
                    "flat and below its acceptance threshold. The boundary is thus "
                    "relocated onto the realized capture separatrix without degrading the "
                    "physics residual.", styles))

    # ================================================================= 7
    s.append(P("7.&nbsp;&nbsp;Closed-loop verification", styles, "H1"))
    s.append(P("As an end-to-end check we instantiate the learned feedback policies of "
               "Section&nbsp;3.4 and integrate the two-vessel dynamics from "
               "representative initial separations: one inside the realized capture set, "
               "one in the conservative band where the value predicts danger but a "
               "competent evader still escapes, and one clearly outside. The telemetry of "
               "the capture case is shown below; the separation decreases monotonically "
               "to the collision radius while the predicted value crosses zero, and the "
               "surge, sway, yaw-rate, heading, and thruster channels of both vessels "
               "evolve consistently with the saddle-point policies. The escape cases "
               "confirm that outside the realized set the evader maintains clearance, so "
               "the learned sublevel set is an over-approximation of the true capture set "
               "&mdash; the conservative, safety-preserving direction.", styles))

    s.extend(figure(f"{SCN}/1_captured/1_captured_telemetry.png", 0.92,
                    "Figure&nbsp;4.&nbsp; Closed-loop capture trajectory. Top: "
                    "inter-vessel separation (falling to the collision radius) and the "
                    "predicted value along the trajectory (crossing zero). Remaining "
                    "panels: surge and sway speeds, yaw rate, heading, and the two "
                    "thruster commands for pursuer and evader under the learned "
                    "feedback policies.", styles))

    # ================================================================= 8
    s.append(P("8.&nbsp;&nbsp;Summary", styles, "H1"))
    s.append(P("We cast a two-vessel pursuit&ndash;evasion encounter as a zero-sum "
               "differential game, derived its HJI variational inequality with a "
               "closed-form Isaacs Hamiltonian over an elliptical thrust set, and solved "
               "it with a physics-informed sinusoidal network whose terminal condition is "
               "exact by construction and whose loss is the variational-inequality "
               "residual on a boundary-focused collocation distribution. The horizon was "
               "grown through a warm-started, acceptance-gated curriculum, turning one "
               "ill-conditioned long-horizon solve into a chain of well-conditioned "
               "increments; the value was then broadened across relative headings and "
               "its boundary sharpened onto the realized capture separatrix by an "
               "asymmetric rollout-labelled penalty. The learned non-positive sublevel "
               "set is a physically consistent, conservative over-approximation of the "
               "backward-reachable capture tube, verified in closed loop.", styles))

    s.append(Spacer(1, 6))
    s.append(HRFlowable(width="100%", thickness=0.5, color="#aaaaaa"))
    s.append(P("Background.&nbsp; The formulation follows the Hamilton&ndash;Jacobi "
               "theory of reachability for differential games (Isaacs; Mitchell, Bayen "
               "&amp; Tomlin), its deep-learning solution in the style of DeepReach "
               "(Bansal &amp; Tomlin), sinusoidal implicit representations (Sitzmann et "
               "al.), the physics-informed neural network paradigm (Raissi, Perdikaris "
               "&amp; Karniadakis), and marine-craft maneuvering modeling (Fossen).",
               styles, "Caption"))

    doc.build(s)
    print("wrote", out_pdf)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else \
        "output/nocoriolis_recheck/HJI_reachability_training_report.pdf"
    build(out)
