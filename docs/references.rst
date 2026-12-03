References
==========

Where the criteria and algorithms in this library come from. They are listed for
orientation -- to point you at the source of a formula or a constant. **Check the
original before you quote a threshold**: an injury reference value belongs to the
dummy, the human-body model and the loading it was derived on, and the numbers in
this library's defaults are no exception.

Head kinematics
---------------

.. [Lissner1960] Lissner, H.R., Lebow, M., Evans, F.G. (1960).
   *Experimental studies on the relation between acceleration and intracranial
   pressure changes in man.* Surgery, Gynecology & Obstetrics.
   -- The Wayne State Tolerance Curve, the experimental basis of HIC.

.. [Gadd1966] Gadd, C.W. (1966).
   *Use of a weighted-impulse criterion for estimating injury hazard.*
   Proc. 10th Stapp Car Crash Conference, SAE 660793.
   -- The Severity Index; the origin of the 2.5 exponent.

.. [Versace1971] Versace, J. (1971).
   *A review of the severity index.*
   Proc. 15th Stapp Car Crash Conference, SAE 710881.
   -- Introduces HIC in the sliding-window form used here (:func:`~HBMToolbox.InjuryExtractor.criteria.hic`).

.. [Eppinger1999] Eppinger, R., Sun, E., Bandak, F., et al. (1999).
   *Development of improved injury criteria for the assessment of advanced
   automotive restraint systems -- II.* NHTSA.
   -- The basis of the HIC15 = 700 injury assessment reference value used in
   FMVSS 208.

.. [NHTSA2008] National Highway Traffic Safety Administration (2008).
   *Consumer Information; New Car Assessment Program.* Federal Register 73(134),
   40016-40050, 11 July 2008.
   -- States FMVSS 208's AIS 3+ head risk curve for the NCAP: equation (1) over
   HIC15 (frontal), equation (10) over HIC36 (side). The source of
   :data:`~HBMToolbox.InjuryExtractor.risk.HIC_AIS3`'s coefficients.

.. [Hazay2021] Hazay, M., Bojtar, I. (2021). *Evaluation of brain injury
   criteria based on reliability analysis.* Acta of Bioengineering and
   Biomechanics 23(1), 173-185. doi:10.37190/ABB-01755-2020-04.
   -- Restates [Takhounts2013]_'s two AIS 4+ BrIC risk curves (equations 5a, 5b)
   and its critical angular velocities; where
   :data:`~HBMToolbox.InjuryExtractor.risk.BRIC_AIS4_MPS` and
   :data:`~HBMToolbox.InjuryExtractor.risk.BRIC_AIS4_CSDM` were transcribed from.

.. [Takhounts2013] Takhounts, E.G., Craig, M.J., Moorhouse, K., McFadden, J.,
   Hasija, V. (2013). *Development of Brain Injury Criteria (BrIC).*
   Stapp Car Crash Journal, Vol. 57.
   -- BrIC and its critical angular velocities
   (:data:`~HBMToolbox.InjuryExtractor.criteria.BRIC_CRITICAL`). Also the source
   of the **CSDM and MPS injury risk curves**: Weibull fits for AIS 4+ (diffuse
   axonal injury, which is what the underlying animal data were), given
   *separately for the SIMon and the GHBMC head models* -- BrIC's own curves are
   derived from those through the near-linear CSDM--BrIC and MPS--BrIC
   relationships. BrIC's AIS 4+ curves are implemented
   (:mod:`HBMToolbox.InjuryExtractor.risk`, via [Hazay2021]_); CSDM and MPS risk
   are not -- see the guide's *Injury risk functions*.

Brain tissue
------------

.. [Takhounts2003] Takhounts, E.G., Eppinger, R.H., Campbell, J.Q., et al. (2003).
   *On the development of the SIMon finite element head model.*
   Stapp Car Crash Journal, Vol. 47.
   -- The SIMon head model and the CSDM measure
   (:func:`~HBMToolbox.InjuryExtractor.criteria.csdm`).

.. [Takhounts2008] Takhounts, E.G., Ridella, S.A., Hasija, V., et al. (2008).
   *Investigation of traumatic brain injuries using the next generation of
   simulated injury monitor (SIMon) finite element head model.*
   Stapp Car Crash Journal, Vol. 52.
   -- CSDM strain thresholds and their injury correlation.

.. [Kleiven2007] Kleiven, S. (2007).
   *Predictors for traumatic brain injuries evaluated through accident
   reconstructions.* Stapp Car Crash Journal, Vol. 51, pp. 81--114.
   -- Evaluates maximum principal strain (MPS) and other tissue-level predictors
   against reconstructed real-world head injuries; the source of the MPS = 0.26
   (grey matter) / 0.21 (corpus callosum) 50 %-concussion-risk values.

.. [Bain2000] Bain, A.C., Meaney, D.F. (2000).
   *Tissue-level thresholds for axonal damage in an experimental model of
   central nervous system white matter injury.* Journal of Biomechanical
   Engineering, Vol. 122(6), pp. 615--622.
   -- In-vivo optic-nerve stretch: the strain thresholds 0.18 (electrophysiological
   impairment) and 0.21 (morphological axonal injury). A tissue tolerance, measured
   on tissue rather than fitted through a head model.

.. [Patton2012] Patton, D.A., McIntosh, A.S., Kleiven, S., Frechede, B. (2012).
   *Injury data from unhelmeted football head impacts evaluated against critical
   strain tolerance curves.* Proc. IMechE Part P: Journal of Sports Engineering
   and Technology, Vol. 226(3-4), pp. 177--184.
   -- Regional MPS thresholds for 50 % concussion risk (corpus callosum 0.15,
   thalamus 0.13).

.. [Ghajari2017] Ghajari, M., Hellyer, P.J., Sharp, D.J. (2017).
   *Computational modelling of traumatic brain injury predicts the location of
   chronic traumatic encephalopathy pathology.* Brain, Vol. 140(2), pp. 333--343.
   -- Whole-brain MPS 0.27 for functional impairment, on the **90th-percentile**
   strain.

.. [Clark2020] Clark, J.M., Adanty, K., Post, A., Hoshizaki, T.B., et al. (2020).
   *Proposed injury thresholds for concussion in equestrian sports.* Journal of
   Science and Medicine in Sport, Vol. 23(3), pp. 222--236.
   -- Whole-brain MPS 0.24 for 50 % concussion risk.

.. [Zhang2024] Zhang, Y., Tang, L., Liu, Y., Yang, B., et al. (2024).
   *An objective injury threshold for the maximum principal strain criterion for
   brain tissue in the finite element head model and its application.*
   Bioengineering, Vol. 11(9), 918.
   -- MPS 0.20 for the THUMS head model, derived from the shape of the
   injury-degree curve rather than fitted to outcomes; also tabulates the
   published MPS thresholds.

.. [Fahlstedt2022] Fahlstedt, M., Meng, S., Kleiven, S. (2022).
   *Influence of strain post-processing on brain injury prediction.* Journal of
   Biomechanics, Vol. 132, 110940.
   -- Why a strain threshold is only valid with the post-processing it was fitted
   with: the injury risk functions shift with the percentile (100th / 99th / 95th /
   90th / 50th) and with element vs. nodal-averaged strain
   (:data:`~HBMToolbox.InjuryExtractor.criteria.MPS_FILTERS`).

Thorax
------

.. [Larsson2021] Larsson, K.-J., Blennow, A., Iraeus, J., Pipkorn, B., Lubbe, N.
   (2021). *Rib cortical bone fracture risk as a function of age and rib strain:
   updated injury prediction using finite element human body models.*
   Frontiers in Bioengineering and Biotechnology 9:677768.
   -- The age-dependent log-normal rib-fracture risk function and its
   coefficients (:data:`~HBMToolbox.InjuryExtractor.criteria.LARSSON_COEFFS`).
   The predictor is the **first principal** (tensile) strain: "the input to the
   probabilistic framework was the same peak first principal strains from each
   of the 24 rib cortical bone meshes in the HBM".

.. [Larsson2021b] Larsson, K.-J., Iraeus, J., Pipkorn, B., et al. (2021).
   *Age-dependent ultimate strain distribution of human rib cortical bone.*
   Journal of the Mechanical Behavior of Biomedical Materials 115:104287.
   -- The companion coupon-test paper. Its ultimate-strain distribution is what
   [Heo2026]_ re-expressed as the ``pmhs`` Weibull row, and the source of the
   fixed Weibull shape :math:`\alpha = 3.3562`. Distinct from [Larsson2021]_,
   which is where :data:`~HBMToolbox.InjuryExtractor.criteria.LARSSON_COEFFS`
   comes from.

.. [Forman2012] Forman, J.L., Kent, R.W., Mroz, K., Pipkorn, B., Bostrom, O.,
   Segui-Gomez, M. (2012). *Predicting rib fracture risk with whole-body finite
   element models: development and preliminary evaluation of a probabilistic
   analytical framework.* Annals of Advances in Automotive Medicine.
   -- The probabilistic number-of-fractured-ribs framework: per-rib probabilities
   aggregated as a Poisson-binomial
   (:func:`~HBMToolbox.InjuryExtractor.criteria.rib_fracture`). The aggregation
   assumes the ribs fracture independently; see the caveat under
   :ref:`rib-fracture-limits`.

.. [Forman2022] Forman, J., Kulkarni, S., Perez-Rapela, D., Mukherjee, S.,
   Panzer, M., Hallman, J. (2022). *A Method for Thoracic Injury Risk Function
   Development for Human Body Models.* Proceedings of the IRCOBI Conference
   (IRC-22-97).
   -- The frontal-only predecessor of [Heo2026]_, **superseded** by it. Its
   published curves were described as MPS95 but were in fact MPS100 (corrected
   by erratum), so its coefficients must not be used with an MPS95 strain. They
   are deliberately not shipped here.

.. [Heo2026] Heo, J., Gepner, B., Sun, Z., Hallman, J., Forman, J. (2026).
   *Tuned Rib Fracture Risk Functions for Human Body Models in Frontal and Side
   Impacts.* Proceedings of the IRCOBI Conference (IRC-26-51).
   -- HBM-specific age-dependent **Weibull** rib-fracture IRFs tuned for THUMS
   v4.1 and GHBMC v6.0 on the tensile (MPS95) principal strain
   (:data:`~HBMToolbox.InjuryExtractor.criteria.WEIBULL_COEFFS`,
   :data:`~HBMToolbox.InjuryExtractor.criteria.RIB_WEIBULL_PRESETS`). Table II
   is headed "based on MPS95 tensile strain"; the combined frontal+lateral fit
   is recommended for all directions, with greatest confidence over roughly
   55-80 years. Also the source of the argument against the *absolute*
   principal strain: cortical bone is stronger in compression than in tension,
   so only the tensile component belongs in the IRF.

Extremities
-----------

.. [Mertz1993] Mertz, H.J. (1993). *Anthropomorphic test devices.*
   In: Nahum, A.M., Melvin, J.W. (eds), Accidental Injury: Biomechanics and
   Prevention. Springer.
   -- The Tibia Index as a combined axial-force / bending-moment interaction
   criterion (:meth:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor.tibia_index`).

Peak Virtual Power
------------------

The criterion and its theoretical basis are due to **Clive Neal-Sturgess**; its
transfer into modern numerical human body models, and the Organ Trauma Model built
on it, are due to **Christophe Bastien** with Neal-Sturgess and colleagues.

.. [NealSturgess2001] Neal-Sturgess, C.E. (2001).
   *The relationship of AIS to Peak Virtual Power.*
   IRCOBI Conference.
   -- Introduces Peak Virtual Power as an injury criterion and establishes the
   relationship between local damage, dissipation and the AIS scale.

.. [NealSturgess2002] Neal-Sturgess, C.E. (2002).
   *A thermomechanical theory of impact trauma.*
   Proc. Institution of Mechanical Engineers, Part D: Journal of Automobile
   Engineering, 216(D11), 883-895.
   -- The theoretical basis, from continuum mechanics and irreversible
   thermodynamics: impact trauma is modelled as a mechanical *dissipative* process
   (continuum damage mechanics), and PVP is derived self-consistently from the
   rate-dependent 2nd law via the Clausius-Duhem inequality, with injury severity
   proportional to the maximum rate of entropy production. The same treatment shows
   PVP to predict the *form* of the acceleration-based criteria (HIC) and the
   Viscous Criterion -- they fall out of it as special cases.

.. [Bastien2019] Bastien, C., Neal-Sturgess, C., Christensen, J., Wen, L. (2019).
   *A Deterministic Method to Calculate the AIS Trauma Score from a Finite Element
   Organ Trauma Model (OTM).* arXiv:1904.00919.
   -- The **Organ Trauma Model** (OTM): calibrates PVP against medical thresholds
   and scales it across the AIS levels, so an AIS score is computed *deterministically*
   from an FE simulation. Validated against real pedestrian accidents, where it
   predicted severity closer to the real-world outcome than the MPS methods in
   common use.

.. [Bastien2020] Bastien, C., Neal-Sturgess, C., Davies, H., Cheng, X. (2020).
   *Computing brain white and grey matter injury severity in a traumatic fall.*
   Mathematical and Computational Applications, 25(3), 61.
   -- OTM applied to the brain: white- and grey-matter trauma response as a function
   of impact location and speed, and **ageing** included through soft-tissue material
   degradation and the change in brain volume with age.

.. [Bastien2024] Bastien, C., Neal-Sturgess, C., Davies, H., Wellings, R., Bonsor, J.,
   Cheng, X. (2024). *A proof of concept model to calculate white and grey matter AIS
   injuries in pedestrian collisions.* Computer Methods in Biomechanics and Biomedical
   Engineering, 27(11), 1563-1585.
   -- White/grey-matter AIS in real pedestrian impact scenarios.

.. note::

   PVP is implemented here in both formulations that are in circulation -- the full
   :math:`\boldsymbol{\sigma} : \dot{\boldsymbol{\varepsilon}}` contraction and the
   principal form :math:`\sigma_1 \dot{\varepsilon}_1` -- and they do **not** give
   the same number (see :doc:`guide/injury`). Before quoting a threshold, check
   which one the paper it comes from used: a value derived with one is meaningless
   against the other.

   Note also what this library does **not** do: it computes the PVP *value*. Turning
   that into an **AIS score** is the OTM calibration [Bastien2019]_, which needs the
   per-organ thresholds -- and, for the brain, the white/grey-matter distinction and
   the age dependence [Bastien2020]_.

Signal processing
-----------------

.. [SAEJ211] SAE J211-1. *Instrumentation for impact test -- Part 1: Electronic
   instrumentation.* SAE International.
   -- The CFC (Channel Frequency Class) filter classes implemented in
   :func:`~HBMToolbox.InjuryExtractor.filters.cfc_filter`.

.. [Kabsch1976] Kabsch, W. (1976).
   *A solution for the best rotation to relate two sets of vectors.*
   Acta Crystallographica A32, pp. 922--923.
   -- The closed-form least-squares rigid fit between two point sets, via the SVD
   of their cross-covariance. It places the whole dummy on its targets before any
   joint is articulated
   (:meth:`~HBMToolbox.Tools.positioning.solve.TreePositioner.solve`).

.. [Umeyama1991] Umeyama, S. (1991).
   *Least-squares estimation of transformation parameters between two point
   patterns.* IEEE Transactions on Pattern Analysis and Machine Intelligence,
   Vol. 13(4), pp. 376--380.
   -- The correction that keeps that fit a *rotation*: without the determinant
   guard the SVD solution can come back as a reflection, which mirrors the model
   rather than turning it.

.. [Buss2004] Buss, S.R. (2004).
   *Introduction to inverse kinematics with Jacobian transpose, pseudoinverse and
   damped least squares methods.* Technical report, UC San Diego.
   -- The inverse-kinematics Jacobian used by
   :class:`~HBMToolbox.Tools.positioning.solve.TreePositioner`: a revolute joint of
   axis :math:`u` through pivot :math:`c` moves a point :math:`p` at
   :math:`u \times (p - c)`, and damped least squares is what keeps a redundant
   chain (far more joint angles than targets) from swinging wildly for a fraction
   of a millimetre.

.. [Levenberg1944] Levenberg, K. (1944). *A method for the solution of certain
   non-linear problems in least squares.* Quarterly of Applied Mathematics, 2(2).
   Marquardt, D.W. (1963). *An algorithm for least-squares estimation of nonlinear
   parameters.* SIAM Journal on Applied Mathematics, 11(2).
   -- The damped least-squares algorithm behind the trust-region solver the
   positioning uses (``scipy.optimize.least_squares``, ``method="trf"``), which
   takes the tree's stop angles as bounds.

Mesh algorithms
---------------

.. [Taubin1995] Taubin, G. (1995).
   *A signal processing approach to fair surface design.*
   Proc. SIGGRAPH '95.
   -- The two-pass λ/μ smoothing used by
   :class:`~HBMToolbox.Tools.smoother.MeshSmoother`: a shrink pass followed by an
   anti-shrink pass, so the surface is smoothed without losing volume.

.. [Trochu1993] Trochu, F. (1993).
   *A contouring program based on dual kriging interpolation.*
   Engineering with Computers, Vol. 9.
   -- Dual kriging, the interpolation behind
   :class:`~HBMToolbox.Tools.kriging.KrigingInterpolator`.

.. [Wendland1995] Wendland, H. (1995).
   *Piecewise polynomial, positive definite and compactly supported radial
   functions of minimal degree.*
   Advances in Computational Mathematics, Vol. 4, pp. 389-396.
   -- The compactly supported ``wendland_c0`` ... ``wendland_c6`` kernels of
   :class:`~HBMToolbox.Tools.kriging.KrigingInterpolator`.

.. [Biancolini2020] Biancolini, M. E., Chiappa, A., Cella, U., Costa, E.,
   Groth, C., Porziani, S. (2020).
   *Radial Basis Functions Mesh Morphing: A comparison between the bi-harmonic
   spline and the Wendland C2 radial function.*
   ICCS 2020, Lecture Notes in Computer Science, Vol. 12142.
   -- The same interpolation written as RBF rather than as kriging: dual kriging
   with :math:`K(r) = r` and affine drift *is* an RBF fit with a linear polynomial.
   Source of the bi-/tri-harmonic naming used by
   :meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.setCovariance`, and of the
   ~10 000-point ceiling the kriging solve warns about: a dense direct solve scales
   cubically with the control-point count.

.. [Gabler2019] Gabler, L.F., Crandall, J.R., Panzer, M.B. (2019).
   *Development of a Second-Order System for Rapid Estimation of Maximum Brain
   Strain.* Annals of Biomedical Engineering, Vol. 47.
   -- DAMAGE: the three-degree-of-freedom system behind
   :func:`~HBMToolbox.InjuryExtractor.criteria.damage`, and the fit of its
   parameters against maximum principal strain from a human head FE model.

.. [TB035] Euro NCAP (2023). *Brain Injury Calculation*, Technical Bulletin
   TB 035, Version 1.0.1, 21 March 2023.
   https://cdn.euroncap.com/cars/assets/tb_035_brain_injury_calculation_v101_c2c66b7d6c.pdf
   -- The implementation Euro NCAP assesses against from 2023: the equations of
   motion written out, the mass / stiffness / damping constants and the scale
   factor, the AIS2 risk curve, the -1 / -2 point modifier at 0.42 and 0.47, and
   the calculation window that keeps a secondary head contact out of the peak.
   The source of every DAMAGE constant in this library.

.. [TB021] Euro NCAP (2023). *Data Acquisition and Injury Calculation*,
   Technical Bulletin TB 021, Version 4.1, November 2023.
   -- The channel list with its filter classes (section 2.2 for THOR: head
   acceleration and upper-neck forces CFC 1000, head angular rate CFC 60) and
   the injury formulae, DAMAGE among them (section 3.1.3, TB 035's model and
   constants repeated). The source of the CFC 1000 default for the channels of
   the DAMAGE calculation window (``neck_cfc``).

Objective rating
----------------

.. [ISO18571] ISO/TS 18571:2014.
   *Road vehicles -- Objective rating metric for non-ambiguous signals.*
   -- The metric implemented by
   :mod:`~HBMToolbox.ObjectiveRatings.iso18571`: a CORA corridor score
   plus EEARTH phase, magnitude and slope scores, weighted 0.4/0.2/0.2/0.2. Note
   what it does *not* define -- the evaluation interval, the filtering, and the
   constraint on the warping path; see :doc:`guide/ratings`.

.. [Gehre2009] Gehre, C., Gades, H., Wernicke, P. (2009).
   *Objective rating of signals using test and simulation responses.*
   Proc. 21st ESV Conference, paper 09-0407.
   -- CORA: the corridor rating that became ISO/TS 18571's, combined there with a
   cross-correlation rating of progression, phase shift and size.

.. [CORAplus] Partnership for Dummy Technology and Biomechanics (2026).
   *CORAplus 4.2.0 User's Manual*, section 8.
   -- The reference implementation, and the only public statement of the metric
   precise enough to code from: the corridor and score formulae, the DTW cost
   matrix and traceback, the 9-point slope averaging, and the constants. Its
   ISO 18571 example ships the standard's Annex A signals with their published
   sub-ratings, which is what
   :mod:`HBMToolbox.ObjectiveRatings.iso18571` was verified against.

.. [ARCGen] Hartlen, D. C., Cronin, D. S. (2022).
   *Arc-length re-parametrization and signal registration to determine a
   characteristic average and statistical response corridors of biomechanical
   data.* Frontiers in Bioengineering and Biotechnology 10:843148,
   doi:10.3389/fbioe.2022.843148.
   -- The characteristic average and standard deviation the OpenVT / HBM4VT
   load cases ship as ``ARCGen_Data_*.csv``, which
   :mod:`~HBMToolbox.ObjectiveRatings.arcgen_ellipse` rates a simulation
   against (with the case's own ``score_calculation.py``, TU Graz).

.. [Bouquet1994] Bouquet, R., Ramet, M., Bermond, F., Cesari, D. (1994).
   *Thoracic and pelvis human response to impact.* Proc. 14th ESV Conference.
   -- The hub impacts on sternum and pelvis of the OpenVT / HBM4VT load case
   whose shipped scores verify
   :mod:`~HBMToolbox.ObjectiveRatings.arcgen_ellipse`.
