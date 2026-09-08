# IHV Background Research Overview

What tends to make “better wine quality” (from a vineyard standpoint) The “sweet spot” for a
precision viticulture + ML project is to predict + steer grape composition and uniformity so
the winery can consistently hit a desired style. In practice, “quality” is most controllable
during the growing season via things that drive berry chemistry and fruit condition at harvest:
Ripeness balance (sugar vs acidity): soluble solids (°Brix), titratable acidity (TA), pH are
standard targets. Process-based viticulture models commonly treat these as core “berry
composition” outputs/inputs to decision-making. [oai_citation:0‡[Agricultural Systems 2021-oct
vol. 193] Knowling, Matthew J. (author)\_Bennett, Bree (author)Ostendorf, - Bridging the gap
between data and decisions A review of process-based models for viticulture (2021, Elsevier
BV) 10. - libgen.li.pdfL75-L90】

Phenolic maturity for reds (color + tannin structure): In cold-climate cultivars, monomeric
anthocyanins and (to a lesser extent) tannins were among the more predictable indicators
through ripening, while “total phenolics” was a weaker indicator. L1-L8】

Water status / stress timing: Remote sensing vegetation index work in viticulture most
frequently focuses on water stress monitoring and management zone delineation (which is exactly
what you need if your goal is variable-rate irrigation, differential canopy work, or selective
harvest). [oai_citation:3‡[Agriculture (MDPI) 2021-may 18 vol. 11 iss. 5] Giovos, Rigas
(author)\_Tassopoulos, Dimitrios (author)Kalivas, - Remote Sensing Vegetation Indices in
Viticulture A Critical Review (2021, MDPI AG) 10.3390_agriculture1105045 -
libgen.li.pdfL34-L45】

Disease / defects avoidance: “Quality” collapses quickly when fruit is compromised (rot, mildew
impacts, sunburn, desiccation, etc.), even if sugars look good.

Soil function + vine balance: Practices like cover crops can materially improve soil organic
carbon, nitrogen, microbial biomass, and enzyme activity (soil “capacity” and resilience),
though short-term grape quality impacts may be subtle and can reduce yield in dry years (water
competition). [oai*citation:4‡[Agronomy 2020-sep 05 vol. 10 iss. 9] Gattullo, Concetta Eliana*
Mezzapesa, Giuseppe Natale*Stellacci - Cover Crop for a Sustainable Viticulture* Effects on
Soil Properties and Table Grape Production (2020) 10.3390_agronomy1 - libgen.li.pdfL1-L12】

Can you predict/select for it during the growing process? Predict: yes - especially for
proximal targets You can often predict: Vigor / canopy status / spatial variability (management
zones)

Water stress trajectories

Harvest readiness proxies (Brix/TA/pH; and, with enough ground truth, phenolics) Ripeness
balance: sugar/acid/pH trajectories and uniformity (spatial + temporal)

Phenolic maturity (esp. reds): tannin/anthocyanin development and extraction potential

Aroma potential: cultivar- and site-dependent, partly trackable via ripening + stress history

Canopy microclimate: light exposure, temperature, humidity around clusters (drives disease +
composition)

Vine balance and yield components: over/under-cropping, vigor vs. fruit load

Disease/virus pressure: directly hurts yield and can degrade fruit/wine outcomes

Harvest timing + within-block variability: a huge lever - often where sensing/AI pays off
fastest The Scharfetter paper is a good “target selection” reminder: some measurements are
stable and useful (Brix/TA/pH, anthocyanins; sometimes tannins/protein), while others are
noisier/less useful (e.g., total phenolics). Select/steer: yes - through zone-based actions
Once you can map and forecast zones, you can act: Variable rate irrigation (and timing of
deficits)

Targeted canopy ops (leaf removal/hedging) where exposure or vigor is off

Differential sampling + selective harvest (pick zones separately; ferment separately)

Why a sensor + imaging stack is a strong fit Remote sensing (UAV multispectral) = “field-scale
physiology map” The viticulture VI review shows UAVs are heavily used, and VIs are commonly
applied to water stress and management zones. [oai_citation:7‡[Agriculture (MDPI) 2021-may 18
vol. 11 iss. 5] Giovos, Rigas (author)\_Tassopoulos, Dimitrios (author)Kalivas, - Remote
Sensing Vegetation Indices in Viticulture A Critical Review (2021, MDPI AG)
10.3390_agriculture1105045 - libgen.li.pdf A practical note from that same review:
medium-resolution imagery (e.g., Sentinel-2) can be useful, but row extraction and mixed pixels
(inter-row soil, canopy gaps) are a real issue - so your row-aware workflows matter a lot.
[oai_citation:8‡[Agriculture (MDPI) 2021-may 18 vol. 11 iss. 5] Giovos, Rigas
(author)\_Tassopoulos, Dimitrios (author)Kalivas, - Remote Sensing Vegetation Indices in
Viticulture A Critical Review (2021, MDPI AG) 10.3390_agriculture1105045 - libgen.li.pdf 360°
row video (up/down rows) = “ground truth at scale” This is where you can beat pure VI
approaches: canopy density / porosity and gap fraction

cluster exposure (shade vs sun)

visible disease symptoms / damage

berry color development (late season)

yield components (cluster counts; with calibration)

Soil + environment sensors = “causal context” for the imagery Soil and plant sensing reviews
emphasize measuring things like soil moisture, salinity/EC, nutrients (e.g., nitrate) and
highlight the real-world constraints you’ll have to engineer around (deployment robustness,
drift/calibration, power/communications). L52-L61】A pragmatic ML framing If the goal is
“improve wine quality,” structure the modeling like this: Predict vine state (weekly): vigor
class, stress class, disease risk

Inputs: multispectral features + row-video features + soil moisture/EC + weather/microclimate

Predict harvest outcomes (block/zone): Brix/TA/pH, anthocyanins/tannins (where relevant),
recommended harvest window

Train on: lab samples + (if possible) small-lot vinifications / standardized winemaking

Prescribe actions: irrigation/canopy/harvest separation with estimated tradeoffs (yield vs
composition) Your ML system will work best if you treat “quality” as: (A) a predicted
probability of hitting a target style/spec + (B) a recommended action (irrigation, thinning,
leafing, harvest partitioning) under constraints.

Article Summaries

1. “The Olympic Village of Ag Tech for Vineyards” (Sonoma County Winegrowers) A practical look
   at a vineyard-scale ag-tech testbed - the kind of place where sensors, scouting workflows,
   and vendor systems get trialed together under real constraints (installation, connectivity,
   grower adoption). For your project, it’s most relevant as a partnership + data access
   blueprint: co-locate environmental/soil sensing and repeatable row imaging, and bake in
   “decision moments” (irrigation set, canopy ops, sampling plans, harvest picks) so the
   dataset naturally includes management actions and outcomes. Project hook: treat this
   “village” concept as the scaffolding for your own “instrumented blocks,” where you
   standardize: sensor specs, calibration routines, flight/drive capture protocols, and
   ground-truth sampling.

2. Soil Sensors & Plant Wearables for Smart/Precision Ag (Advanced Materials, 2021) A broad
   review emphasizing that soil sensors (moisture, salinity/EC, nutrients, temperature, etc.)
   and plant-wearable sensors (e.g., tracking plant water status proxies like
   transpiration/leaf metrics) are powerful - but the hard problems are calibration drift,
   field robustness, power/communications, and turning raw signals into decisions. The paper is
   most relevant to your ML pipeline because it highlights what usually breaks datasets:
   inconsistent calibrations across blocks/seasons and “pretty time series” that aren’t aligned
   to actionable labels. Project hook: design your sensing so every signal has: a known failure
   mode (drift, fouling, placement bias),

a periodic calibration/validation step,

and a mapping to a viticulture decision (irrigation timing/amount, deficit strategy, stress
avoidance).

1. Process-based models in viticulture (Agricultural Systems, 2021) A review of
   mechanistic/process-based models (phenology, growth, water balance, carbon allocation, etc.)
   and why they often don’t translate into day-to-day decisions: parameterization burden,
   uncertainty, and usability. For you, the key value is the hybrid approach: use process
   models as structured priors/features (e.g., modeled water status, phenology stage, stress
   integrals), then let ML learn block-specific corrections using your sensor + imagery data.
   Project hook: “physics + ML” tends to outperform either alone when you’re trying to
   generalize across vintages and sites.

2. Remote Sensing Vegetation Indices in Viticulture (MDPI Agriculture, 2021) A critical review
   of vegetation indices (NDVI and friends) and their uses in vineyards: vigor zoning, canopy
   variability, stress signals, and sometimes yield proxies. The practical caveat is that
   vineyards are visually weird: row geometry, soil/background, shadows, and phenology stage
   can dominate the index unless you standardize acquisition and processing. This aligns
   directly with your multispectral UAV + 360° row vision idea: indices are good features, but
   you’ll likely do better with learned representations (ML features) once your capture
   pipeline is consistent. Project hook: use VIs as: baseline features,

sanity checks for your model,

and anchors for cross-season comparability - then move beyond them with ML.

1. Cover Crops for Sustainable Viticulture (Agronomy, 2020) Focuses on how cover cropping
   affects soil physical/chemical properties (structure, organic matter dynamics, water
   behavior, nutrient cycling) and consequently vine performance and production outcomes (study
   context: table grapes, but mechanisms matter broadly). It’s relevant because it’s a strong
   reminder that “quality” signals often start below-ground: cover crops can shift water
   availability and vigor patterns - exactly the kind of spatial pattern your soil sensors +
   UAV will detect. Project hook: treat cover crop regime as an explicit model input
   (management feature) and look for interactions: cover crop × soil moisture profile × canopy
   vigor × ripening uniformity.

2. Reactor engineering model for red winemaking practices (AJEV, 2019) This paper is
   winery-side: it models how winemaking/fermentation practices influence outcomes using a
   reactor-engineering framework. For your vineyard ML project, it’s valuable as a reminder
   that “wine quality” labels are confounded by the cellar. If your goal is truly “better
   wine,” you either: control/standardize winemaking for experiments, or

model the winery steps too (or at least record them).

Project hook: build an end-to-end dataset where vineyard predictions feed winery decisions
(pick timing, lot separation, maceration choices), and evaluate quality per-lot.

1. Costs of powdery mildew + value of resistance (AJEV, 2019) Frames powdery mildew as having
   both direct monetary costs (treatments, yield loss) and non-monetary costs (risk, management
   burden, market/quality impacts depending on context). This is highly relevant because
   disease prediction is one of the best near-term wins for ML using your toolset: canopy
   imagery + microclimate sensors can produce actionable risk maps. Project hook: your model
   outputs shouldn’t just be “disease yes/no”; they should produce: a risk surface,

confidence/uncertainty,

and a recommended intervention window (or scouting priority).

1. Early leaf removal + cluster thinning impacts (AJEV, 2019) A management-practice study
   showing that canopy and crop-load interventions can shift yield components and fruit
   composition (and potentially vine health). For your system, it’s a near-perfect “decision
   lever”: you can use row-level imagery to quantify canopy density and cluster counts, then
   predict the likely outcomes of interventions at specific timings. Project hook: this is
   ideal for a causal-ish modeling setup: predict counterfactual outcomes under different
   thinning/leafing intensities,

constrain recommendations by labor capacity and target style.

1. Heterogeneous benefits of virus screening (AJEV, 2020) An economic analysis showing virus
   screening benefits aren’t uniform - returns depend on vineyard conditions and assumptions.
   For precision viticulture, the technical takeaway is that vineyard health status is a latent
   variable that can quietly dominate yield/quality variability. If you don’t account for it,
   your ML model will attribute “mystery underperformance” to the wrong sensor signals. Project
   hook: combine: long-term vigor anomalies from imagery,

block history,

and targeted lab tests

to build a “vine health status” layer your models can condition on.

1. Ripening indicators for harvest decisions in cold-climate grapes (AJEV, 2020) Challenges the
   idea that Brix/TA/pH alone are sufficient, and explores broader chemistry as ripeness
   indicators (context: cold climate). For your project, harvest timing is the highest ROI
   endpoint because it’s where sensing directly turns into money and style: ripeness is
   spatially variable, and partitioning harvests (or sampling smarter) can improve lot
   consistency. Project hook: train models to predict: block-level ripeness trajectory,

within-block variability,

and “optimal harvest windows” per target style,

then recommend sampling locations using uncertainty-aware mapping.

How to make this actionable in your ML system If you want a clean modeling objective that
aligns with “better wine,” a strong approach is: Predict (at row/block resolution):

ripeness trajectory + variability,

disease risk,

vigor/crop load,

stress exposure integrals.

Recommend actions:

irrigation scheduling/amount,

leafing/thinning timing/intensity,

targeted scouting,

harvest partitioning strategy.

Label outcomes in a way the model can actually learn:

grape chemistry panels (not just Brix),

within-lot uniformity metrics,

and if possible: lot-level wine chemistry/sensory under standardized winemaking.

Below are refreshed, project-relevant summaries of the 10 new papers (remote sensing + in-field
sensors + ML/AI, with an eye toward “quality” outcomes).

1. Red Blotch disease impacts (Cabernet franc) - Bowen et al. (2020) What it studied: How
   Grapevine red blotch virus (GRBV) affects vine physiology, bud cold hardiness, and fruit
   metrics in Cabernet franc.

Key findings: GRBV-infected vines showed reduced mid-season photosynthesis and stomatal
conductance, reduced bud hardiness, and reduced yield and berry quality.

Relevance to your ML stack: This is a “quality destroyer” you can often see indirectly: delayed
ripening/altered canopy function → changed berry chemistry. It supports building disease-status
features from time-series UAV multispectral (canopy vigor + senescence timing) plus
microclimate + soil moisture covariates to predict “ripening delay risk” and “cold-hardiness
risk.”

1. Virus/viroid survey in Missouri - Schoelz et al. (2020) What it studied: High-throughput
   sequencing survey of viruses/viroids in Missouri vineyards and prevalence by cultivar/site.

Key findings: Detected 16 viruses + 2 viroids, with several at high prevalence (e.g., GPGV,
GRSPaV, GRBV, GFkV; and GYSVd-1 among viroids). [oai*citation:3‡[American Journal of Enology
and Viticulture 2020-oct 09 vol. 72 iss. 1] Schoelz, James* Volenberg, Dean*Adhab, Mustafa*
Fang, Zhiwei_K - A Survey of Viruses Found in Grapevine Cultivars Grown in Missouri (2020)
10.5344_aje - libgen.li.pdf

Relevance to your ML stack: Supports treating “vineyard health” as a latent variable: many
viruses won’t be obvious row-to-row until stress hits. This motivates longitudinal anomaly
detection from row-driving video/360 plus multispectral trends, and “targeted ground-truthing”
(lab tests) to label training data. [oai*citation:4‡[American Journal of Enology and
Viticulture 2020-oct 09 vol. 72 iss. 1] Schoelz, James* Volenberg, Dean*Adhab, Mustafa* Fang,
Zhiwei_K - A Survey of Viruses Found in Grapevine Cultivars Grown in Missouri (2020)
10.5344_aje - libgen.li.pdf

1. Mechanization, time, and cost efficiency - Strub et al. (2020) What it studied: How
   mechanization changes working time requirements and production costs; uses efficiency
   analysis (DEA + stochastic frontier).

Key findings: Average technical efficiency ~0.74; analysis suggests material cost savings
potential around 35% under more efficient operation; labor and investment are major cost
drivers. [oai*citation:5‡[American Journal of Enology and Viticulture 2020-oct 09 vol. 72 iss.
1] Strub, Larissa* Kurth, Andreas\_ Mueller Loose, Simone - Effects of Viticultural
Mechanization on Working Time Requirements and Production Costs (2020) - libgen.li.pdf

Relevance to your ML stack: Not “quality” directly, but it affects timeliness of
canopy/crop-load operations and spray execution - often the hidden driver of quality
consistency. Also sets the business case for sensor/AI adoption (ROI framing).
[oai*citation:6‡[American Journal of Enology and Viticulture 2020-oct 09 vol. 72 iss. 1] Strub,
Larissa* Kurth, Andreas\_ Mueller Loose, Simone - Effects of Viticultural Mechanization on
Working Time Requirements and Production Costs (2020) - libgen.li.pdf

1. When to measure leaf & stem water potential - Tian & Schreiner (2020) What it studied: Best
   time-of-day windows to measure leaf water potential (LWP) and stem water potential (SWP) in
   N–S oriented, VSP vineyard blocks.

Key findings: SWP was relatively stable 12:00–15:00, while LWP showed more variability; authors
recommend using the more stable windows for consistency.

Relevance to your ML stack: If you’re using water potential as a ground-truth label (for
irrigation stress models, quality/stress relationships), timing consistency matters. This paper
tells you how to standardize sampling so your ML labels aren’t noisy.

1. Telemetry for spray monitoring economics - Sarri et al. (2020) What it studied:
   Techno-economic impact of telemetry to monitor crop-protection operations (sprayer
   monitoring) in vineyards.

Key findings: Found non-trivial operational issues (e.g., incorrect operations and data gaps)
and estimated a ~5.4% increase in variable costs for monitored operations (as implemented).

Relevance to your ML stack: Telemetry provides high-value labels/features: actual spray
timing/coverage proxies, operator variability, “execution quality.” That data is often the
missing link when models try to connect canopy imagery + weather → disease outcomes or residue
risk.

1. Cover crops as reservoirs for black-foot pathogens - León et al. (2021) What it studied:
   Survey across 6 European countries: whether cover crops/spontaneous weeds host
   Cylindrocarpon-like fungi linked to black-foot disease in organic viticulture.

Key findings: Recovered pathogens from 9.9% of sampled plants; identified Dactylonectria
alcacerensis, D. torresensis, Ilyonectria robusta; incidence correlated with seasonal
temperature and soil organic matter.

Relevance to your ML stack: Adds an important “soil biology / disease pressure” axis:
management decisions that help soil health can also change inoculum dynamics. This supports
integrating soil sensors + management logs + vigor imagery to predict young-vine decline risk
and to guide cover-crop selection.

1. Yield estimation/prediction/forecasting review - Laurent et al. (2021) What it covered:
   Methods for yield estimation and forecasting in viticulture (from field sampling to remote
   sensing and model-based approaches).

Relevance to your ML stack: Even if your end-goal is quality, yield/crop-load is a core
covariate: it mediates canopy balance, ripening rate, and phenolic development. This is a
natural place to fuse UAV multispectral + row imagery + historical block data into forecasts
(and then study yield–quality tradeoffs).

1. LoRa-based field monitoring device (with prediction) - Swain et al. (2021) What it covered:
   A low-cost LoRa monitoring device for agriculture, aimed at field sensing and predictive use
   cases.

Relevance to your ML stack: LoRa is a pragmatic backbone for “always-on” vineyard telemetry
(soil moisture, temperature/RH, leaf wetness). It complements UAV/row imagery by providing the
continuous context that imagery snapshots miss.

1. Organic viticulture elements development - Klimenko et al. (2021) What it covered: A
   conference-style overview of organic viticulture elements (management practices,
   constraints, and development directions). [oai_citation:16‡[IOP Conference Series Earth and
   Environmental Science 2021-feb 1 vol. 659 iss. 1] Klimenko, O E (author)\_Klimenko, N I
   (author)\_Klimenko, N N (aut - Organic viticulture elements development (2021, IOP
   Publishing) 10.1088_175 - libgen.li.pdf

Relevance to your ML stack: Helps define the management-action space you may want to model
(cover crops, soil/organic matter practices, pest control constraints). Those actions are
critical “inputs” if you want an AI system that recommends interventions, not just predicts
outcomes.

1. ML techniques in WSN precision agriculture - Mekonnen et al. (2020) What it covered: Review
   of machine learning approaches used in wireless sensor network (WSN)-based precision
   agriculture (e.g., prediction, clustering, routing/energy efficiency considerations).

Relevance to your ML stack: Useful for architecture: how to handle distributed, noisy,
intermittent sensor data and still produce robust decisions (and where ML can sit - on-edge vs
cloud).

What these 10 papers suggest about “better wine quality” and whether you can predict/select for
it Across them, “quality” is most actionable during growing when you treat it as a set of
measurable precursors rather than a single score: Healthy, virus-free vines (avoid ripening
delay and chemistry dilution effects): virus/disease status and chronic stress matter.
[oai*citation:19‡[American Journal of Enology and Viticulture 2020-oct 09 vol. 72 iss. 1]
Schoelz, James* Volenberg, Dean*Adhab, Mustafa* Fang, Zhiwei_K - A Survey of Viruses Found in
Grapevine Cultivars Grown in Missouri (2020) 10.5344_aje - libgen.li.pdf

Right water status at the right time (a controllable lever tied to ripening trajectory): your
labels need consistent sampling windows.

Execution quality of operations (sprays, canopy work, crop load): telemetry/mechanization
papers underline that “doing the right thing late” often looks like random noise in data unless
you measure it. [oai*citation:22‡[American Journal of Enology and Viticulture 2020-oct 09 vol.
72 iss. 1] Strub, Larissa* Kurth, Andreas\_ Mueller Loose, Simone - Effects of Viticultural
Mechanization on Working Time Requirements and Production Costs (2020) - libgen.li.pdf

Here are updated, project-relevant summaries for the latest 10 papers (with an emphasis on
remote sensing + soil/environment sensors + ML/AI, and how they connect to wine-quality
outcomes).

1. Di Gennaro & Matese (Plant Methods, 2020) - 2.5D/3D canopy biomass + missing-plant detection
   They evaluate a precision-viticulture workflow that estimates canopy biomass and detects
   missing vines using 2.5D and 3D canopy representations (i.e., geometry/structure, not just
   color). This is directly aligned with building ML features from UAV/row-imaging that capture
   canopy volume/height gaps and spatial discontinuities (stand failure, weak vines), which
   later propagate into variability in ripening and composition. Why it matters for your
   project: 3D canopy structure is a strong, mechanistic bridge between imagery and outcomes
   (vigor balance, shading, disease risk, uneven ripening). It’s also ideal for training models
   that need to generalize across lighting conditions better than pure RGB indices.

2. Chitwood et al. (Plant Physiology, 2013) - “Modern ampelography”: genetic basis of leaf
   shape/venation This paper frames grape leaf shape as a quantitative, genetically-influenced
   trait, and links modern morphometrics/phenotyping to underlying biology. For your stack, the
   key idea is that stable morphological signals (leaf shape/venation patterns) can be
   extracted from imagery as features that may correlate with cultivar identity, vigor
   tendencies, and stress responses. Why it matters: it supports using computer vision not only
   for “current state” monitoring, but also for variety/block characterization and potentially
   separating genetic vs environmental drivers when training models.

3. Hendgen et al. (Plants, 2020) - spatial differentiation of soil physical/chemical parameters
   across management systems They show that soil properties vary spatially and that management
   regimes (integrated/organic/biodynamic) can be associated with different soil
   physical/chemical patterns. The practical takeaway is that soil heterogeneity is real and
   mappable, and it can confound (or improve) ML models depending on whether you include it as
   a feature layer. Why it matters: this supports building a “soil baseline map”
   (classes/zones) so your imagery-based vigor or quality predictions aren’t forced to learn
   soil effects indirectly.

4. Pichon et al. (Precision Agriculture, 2019) - what experts extract from UAV visible images
   They investigate what viticulture experts can reliably interpret from UAV RGB imagery for
   precision viticulture. The paper is useful because it effectively enumerates human-validated
   visual cues (symptoms, canopy density gaps, row patterns, vigor differences) that you can
   turn into ML label schemas or intermediate targets. Why it matters: it’s a roadmap for
   “what’s learnable” from visible imagery and a strong basis for designing annotation tasks
   (e.g., missing vines, underperforming segments, canopy density classes, obvious
   stress/disease patterns).

5. Oger et al. (Precision Agriculture, 2020) - route-optimized, targeted sampling for yield
   estimation They combine targeted sampling with within-field route optimization to improve
   the efficiency/accuracy of yield estimation. For your program, it’s a reminder that the
   hardest part is often collecting ground truth cheaply - and you can use optimization to
   reduce labor while maintaining model-quality training data. Balde, Abdou - Estimation of
   soil classes and their relationship to grapevine vigor in a Bordeaux vineyard advancing the
   prac - libgen.li.pdf Why it matters: if you’re planning to ground-truth yield or quality
   proxies (Brix/TA/anthocyanins/phenolics), this kind of approach can cut sampling cost and
   improve spatial representativeness.

6. Hubbard et al. (Precision Agriculture, 2021) - soil classes ↔ grapevine vigor in Bordeaux
   They estimate soil classes and analyze their relationship to vine vigor in a Bordeaux
   vineyard. Conceptually: soil class acts like a latent driver of vigor, water availability,
   and nutrient dynamics - exactly the kind of “slow variable” that improves prediction
   stability across seasons. Why it matters: pairing soil-class layers with multispectral/3D
   canopy features is a strong modeling strategy: soil explains baseline potential; imagery
   explains current expression.

7. Mesas-Carrascosa et al. (Remote Sensing, 2020) - 3D point clouds + color vegetation indices
   for classification They classify 3D point clouds using color vegetation indices, aimed at
   precision viticulture and digitizing applications. This is directly relevant to building a
   pipeline from UAV photogrammetry/LiDAR into structured features: canopy segmentation, ground
   vs vegetation separation, row structure, and canopy-density metrics. Why it matters: if
   you’re capturing 360°/row video plus UAV, point-cloud approaches can become your common
   geometry layer, with indices/texture layered on top.

8. Matese & Di Gennaro (Scientific Reports, 2021) - beyond NDVI for mainstream UAV use; ML
   yield prediction They argue that relying on NDVI alone is limiting, and show improved
   results using alternative indices/approaches. In their case, a machine-learning workflow
   using a canopy-thickness indicator plus ground-penetrating radar (GPR) achieved strong yield
   prediction performance (reported R² ≈ 0.80) and classification accuracy around 85.95%. Why
   it matters: it supports your direction: go beyond a single vegetation index and fuse
   modalities (multispectral + structure + subsurface/soil sensing) to better predict
   production outcomes - and potentially quality proxies.

9. Mulidzi et al. (S. Afr. J. Enol. Vitic., 2020) - soil vulnerability + leaching/salinity risk
   after winery wastewater irrigation They run a pot trial across six soils irrigated with
   winery wastewater (COD ~3000 mg/L) and then simulate winter rainfall; they observe that
   cation leaching (esp. K⁺, Na⁺) depended strongly on soil texture and rainfall, and warn that
   low-rainfall regions may see cation accumulation and salinity increases. Why it matters: it
   highlights why continuous soil EC/salinity + moisture sensing, combined with management
   records, should be part of any quality-focused PV program - salinity and nutrient imbalance
   can change vine water relations and ripening trajectories.

10. Minnaar et al. (S. Afr. J. Enol. Vitic., 2020) - canopy side (exposure) affects sensory
    wine attributes They show that canopy side / exposure (east vs west; north vs south,
    depending on row orientation) can shift measured wine outcomes including color, aroma,
    mouthfeel, and overall quality, with site/cultivar-specific patterns (e.g., in some cases
    east side wines scoring higher for several attributes). They explicitly suggest future work
    monitoring temperature and photosynthetically active radiation. Why it matters: this is one
    of the cleanest “vineyard microclimate → sensory quality” links in your set, and it screams
    for your sensor stack: row-level PAR, canopy/fruit-zone temperature, and imagery-derived
    canopy density/shading as predictors of quality proxies.

What these 10 collectively say about “predicting better wine quality during grape growing”
Across these papers, the strongest predictable drivers are things you can sense or infer
remotely: Canopy structure + gaps (3D/2.5D, point clouds) → vigor balance, shading, uneven
ripening risk (Di Gennaro 2020; Mesas-Carrascosa 2020).

Microclimate/exposure (canopy side, radiation/temperature) → phenolic/aroma expression and
sensory shifts (Minnaar 2020).

Soil class/soil chemistry (and salinity/leaching risk) → baseline vigor/water status and
management constraints (Hubbard 2021; Hendgen 2020; Mulidzi 2020).

Smarter ground-truth sampling makes ML feasible at scale (Oger 2020).

Moving beyond NDVI + fusing modalities improves prediction (Matese & Di Gennaro 2021).

If you want, I can rewrite these into a single “model blueprint” (inputs → intermediate targets
→ final targets like wine sensory/chemistry), using only what these papers support. Below are
updated, project-relevant summaries of the 10 new papers (remote sensing + on-row imaging +
ML/AI, and how they connect to predicting/steering wine quality during the growing season).

1. 2D and 3D data fusion for crop monitoring in precision agriculture  
   What it does: Presents a multi-sensor data fusion workflow for vineyard vigor
   characterization using 2D multispectral imagery, 3D point-cloud crop models, and thermal
   imagery (UAV-based). Key takeaway: Fusion materially improves vigor-class discrimination
   versus single sources (authors report large error reductions and very low misclassification
   in best fusion cases). Why it matters for us: This is basically the blueprint for fusing
   your multispectral UAV + row/360 imagery + 3D canopy structure (SfM/LiDAR) into a single ML
   feature space. It also reinforces that “NDVI alone” can be strong - fusion helps most when
   it adds orthogonal signals (structure + temperature + spectra), not redundant ones.

2. A Camera and Laser System for Automatic Vine Balance Assessment  
   What it does: Tractor/implement-mounted camera + laser sensing to estimate crop weight
   (vision) and canopy volume (laser), enabling dense “vine balance” maps (crop vs vegetative
   growth). Key takeaway: Demonstrates canopy volume estimation from 3D occupancy grids,
   correlated against pruning-weight ground truth across many vines. Why it matters for us:
   “Balance” is one of the most practical quality levers: too much crop, too much vigor, or
   poor canopy architecture can push chemistry/sensory outcomes the wrong way. This paper
   supports building row-scale, high-density structural + fruit-load proxies that can be used
   as quality predictors or management targets.

3. A Collaborative Pilot Platform for Data Annotation and Enrichment in Viticulture  
   What it does: Proposes an annotation/enrichment platform combining AI automation (image +
   free-text analysis for metadata) with human expertise to improve dataset usability and reuse
   in viticulture. Key takeaway: Treats annotation and metadata as first-class infrastructure -
   not an afterthought. Why it matters for us: Your project will live or die on (1) consistent
   labels, (2) traceable provenance, and (3) a shared ontology for “what we mean by vigor block
   / canopy gap / sunburn / mildew severity / phenolic readiness.” This paper is directly
   relevant to designing your labeling workflow for 360° row video + UAV + sensor streams.

4. A computer vision system for early stage grape yield estimation based on shoot detection  
   What it does: Uses in-row video early in season (around E-L stage 9) to detect shoots, then
   infers yield-variation maps earlier than cluster-based approaches. Uses unsupervised feature
   selection + unsupervised learning to avoid manual labeling/training. Key takeaway:
   Early-season yield mapping is feasible, but error can vary widely by block/conditions; still
   valuable because it happens early enough to change management. Why it matters for us: This
   maps cleanly to your “360° camera up/down rows” idea. Even if final yield prediction is
   noisy, early indicators (shoot density, gaps, vigor heterogeneity) are strong management
   signals and can become upstream features for quality prediction.

5. A Critical Review on the Applications of Artificial Neural Networks in Winemaking
   Technology  
   What it does: Reviews ANN use in winemaking across four buckets: authenticity, electronic
   sensory systems (e-nose/e-tongue style inputs), process optimization, and computer vision
   tasks in winery contexts. Key takeaway: ANNs are repeatedly used where relationships are
   nonlinear and multi-factor (fermentation kinetics, composition-to-sensory mapping,
   classification/authenticity). Why it matters for us: It supports a two-stage strategy:
   vineyard-side ML predicts composition proxies (phenolics, acidity balance, stress history),
   then

winery-side ML predicts process/quality outcomes (fermentation trajectories, sensory proxies),
ideally with feedback loops.

1. A deep learning algorithm for detection of potassium deficiency… + spraying actuation using
   a Raspberry Pi3  
   What it does: Edge-deployable pipeline: Pi camera → ML classifier for potassium deficiency →
   GPIO trigger for actuation (spray/indicator). Key takeaway: Shows feasibility of low-cost
   edge ML, but reported evaluation is constrained by small datasets (good concept demo,
   limited scientific validation). Why it matters for us: Nutrient stress is a quality driver
   (via canopy function, ripening rate, and secondary metabolites). This paper is a reminder
   that leaf-level deficiency detection can be integrated into your sensor stack - but you’ll
   want far stronger dataset design (scale, seasons, cultivars, lighting) than a prototype
   demo.

2. A Digital Platform for the Management of Grapes and Wine Quality in the Winery  
   What it does: Winery-focused digital platform using IIoT concepts to integrate production
   data “vineyard → winery,” motivated by climate-change-driven harvest compression and
   tank-capacity constraints. Discusses combining ML with first-principles models for
   fermentation management. Key takeaway: Treats quality/logistics as a coupled optimization
   problem (harvest timing, intake scheduling, fermentation capacity). Why it matters for us:
   This is the “data backbone” argument: your vineyard ML becomes dramatically more valuable if
   it connects to winery decisions (pick/receive scheduling, fermenter assignment, protocol
   selection), and if outcomes feed back as labels.

3. A Low-Cost and Unsupervised Image Recognition Methodology for Yield Estimation in a
   Vineyard  
   What it does: Low-cost UAV RGB (20MP) imagery + an unsupervised cluster
   recognition/segmentation pipeline to estimate cluster count/size and yield per vine across
   vigor zones and lighting/canopy conditions (2017–2018). Key takeaway: Reports strong
   cluster-detection performance under favorable conditions (notably when fruit is visible) and
   decent yield-estimation accuracy. Why it matters for us: This supports a pragmatic approach:
   start with unsupervised or weakly supervised fruit visibility + cluster segmentation from
   UAV/row imagery, then progressively add supervision and domain adaptation for different
   canopies, cultivars, and phenology stages.

4. A Low-Cost Navigation Strategy for Yield Estimation in Vineyards  
   What it does: A mobile platform navigates vineyard rows using only a laser scanner for row
   detection; captures images (e.g., GoPro) for berry/cluster detection and yield estimation.
   Key takeaway: Navigation can be done cheaply; yield estimation quality is sensitive to
   lighting/camera geometry; reported fits vary by variety. Why it matters for us: This is
   directly relevant to building a reliable data-collection robot workflow. Even if you don’t
   deploy a robot, the paper highlights the failure modes you’ll want to design around for 360°
   video: exposure control, stabilization, consistent distance/angle, and repeatable row paths.

5. A method to estimate Grape Phenolic Maturity based on seed images  
   What it does: Estimates phenolic maturity (mature vs immature) using seed images,
   segmentation + descriptors, feature selection, and a simple neural classifier. Key takeaway:
   The method aligns with the practical reality that harvest timing for quality is strongly
   tied to phenolic readiness; reports high classification performance (including near-perfect
   separation in their evaluation). Why it matters for us: This is the most directly “wine
   quality” paper in the batch. Phenolic maturity is a credible intermediate target label for
   your ML stack - something you can try to predict from canopy microclimate history (thermal),
   vigor/structure (3D), and spectral signals (multispectral), not just from destructive lab
   chemistry.

What these papers collectively suggest about “better wine quality” and predicting it during the
season A consistent theme is that you’ll get the best traction by predicting intermediate,
operationally meaningful targets that are known to influence quality, then mapping those to
outcomes: Balance & canopy architecture (camera+laser/3D structure): links to shading, airflow,
disease pressure, ripening uniformity.

Vigor + stress history (multispectral + thermal + 3D fusion): links to berry size, phenolic
development, acidity/sugar trajectories.

Nutrient status (leaf-level deficiency detection): links to canopy function and ripening
behavior.

Phenolic readiness (seed/phenolic maturity proxy): closer to a “quality” label than yield
alone.

Winery process linkage (digital platforms + ANN review): quality isn’t only grown; it’s also
made, so connecting vineyard signals to fermentation decisions and final outcomes is where
prediction gets much stronger.

If you want, I can turn these into a project-facing “measurement-to-model” plan: recommended
sensors, per-phenophase captures, target labels (vigor classes, exposure, phenolic maturity,
disease risk, yield components), and the ML tasks that connect them.
