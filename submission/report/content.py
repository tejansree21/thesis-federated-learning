# -*- coding: utf-8 -*-
"""Report content (condensed from writing/Thesis_Draft_ExplainableFL_v2.docx).
Every number below is copied from that thesis' tables/text; build_report.py asserts the key ones
against the thesis file before building.  Tokens {S:key} {F:key} {T:key} are resolved at build time."""

FIG = r"D:\from desktop\thesis-federated-learning\writing\figures_v2"
FIG2 = r"D:\from desktop\thesis-federated-learning\submission\report"
# Public URLs of the two dashboards. None = not yet published; the build then prints a red placeholder so it cannot be missed.
LINK_REPO = "https://github.com/tejansree21/thesis-federated-learning"
LINK_REPLAY = "https://tejansree21.github.io/thesis-federated-learning/replay_dashboard.html"
LINK_CMS = "https://tejansree21.github.io/thesis-federated-learning/cms_example.html"


TITLE = "Explainable Federated Learning for Multi-Cancer Detection: A Cross-Modality Medical Imaging Framework"

ABSTRACT = (
    "Federated learning (FL) trains a shared model across institutions without moving patient data, but its behaviour on "
    "genuinely heterogeneous clinical data is less well characterised than on benchmark splits, and comparisons "
    "rarely repeat runs. This report compares six FL mechanisms (FedAvg, FedProx, SCAFFOLD, FedPer "
    "and two client-weighting schemes proposed here: adaptive and confound-aware weighting) for four-class brain-MRI "
    "classification across eight non-IID clients built from nine public sources, five of which hold a single class. A BiomedCLIP "
    "backbone, chosen from five candidates (89.3% on a 300-scan evaluation set), was trained for 15 rounds with three seeds per "
    "mechanism. FedAvg, FedProx, FedPer and adaptive weighting finished statistically indistinguishable (92.96\u201393.45% accuracy; "
    "AUC 0.20\u20130.58 points below the centralized model), and a first-seed ranking favouring FedProx did not survive repetition. "
    "Confound-aware weighting reproducibly cost about four accuracy points because its scoring rule penalises class diversity, and "
    "SCAFFOLD diverged in every seed. In a single-checkpoint comparison, federated occlusion-sensitivity maps overlapped "
    "radiologist masks more than centralized maps (mean IoU 0.058 against 0.002, both low), and DP-SGD cost 43\u201357 accuracy "
    "points at a three-round budget (28\u201342% against 85%). The evaluation sets mostly share sources "
    "with the training clients, and a file-level check found identical images across two Kaggle-derived clients and between the 2D evaluation images and the training clients, so the results describe in-distribution generalisation, probably optimistic for the 2D images, rather than external validity. A pre-registered case study of the same mechanisms on "
    "public Medicare payment data (51 state clients) found no uniform winner, and a registered FedPer deficit reversed once each method's learning rate and rounds were tuned."
)

# ---------------------------------------------------------------------------------------------
# ("h1", key, text) ("h2", key, text) ("p", text) ("fig", key, file, caption, width_cm)
# ("tab", key, caption, header, rows, col_widths_cm, font_pt)   ("ref",) marks the references heading
# ---------------------------------------------------------------------------------------------
BODY = [
("h1", "intro", "Introduction"),
("p", "Cancer causes roughly ten million deaths a year (Sung et al., 2021), and imaging (MRI, CT, mammography, dermoscopy) is the main route to diagnosis. "
      "Deep learning now reaches expert-level performance on single imaging tasks (Esteva et al., 2017; Litjens et al., 2017), but nearly every published system is trained on data "
      "pooled at one institution, which limits how well it transfers to other scanners, protocols and patient populations. GDPR and HIPAA restrict sharing images between "
      "institutions, so pooling data at the scale needed to fix this is rarely feasible."),
("p", "Federated learning (FL) is designed around that constraint: each site trains on its own data and only model updates leave the site, to be combined by a coordinator "
      "(McMahan et al., 2017). FL has been shown to work in medicine, for example for multi-institutional glioma segmentation (Sheller et al., 2020), for rare-tumour boundary "
      "detection across dozens of institutions (Pati et al., 2022) and for COVID-19 outcome prediction (Dayan et al., 2021). The open problem is non-IID data: sites differ in scanners, "
      "populations and class balance, and plain averaging of their updates can degrade the shared model (Zhao et al., 2018; Li et al., 2020). Clinical use also requires that "
      "predictions be explainable, and the EU AI Act (European Parliament, 2024) sets a transparency duty for high-risk medical AI, yet explanation methods have rarely been "
      "evaluated inside federated pipelines."),
("p", "This report is the empirical continuation of the Practicum Part 1 proposal, which specified the research questions and architecture but ran no federated round. On supervisor "
      "guidance the scope was narrowed from six cancer pathways to one, brain-tumour classification, so that the federated comparison could be run with depth, three seeds and honest "
      "reporting of negative results. The report answers three research questions on a real, non-IID, eight-client partition:"),
("p", "RQ1 (detection accuracy): how much AUC does each FL mechanism lose against a centrally trained model? "
      "RQ2 (explanation fidelity): do the occlusion-sensitivity explanations of the federated model overlap radiologist-annotated tumour regions as well as those of the centralized model? "
      "RQ3 (privacy\u2013utility): what accuracy does differentially private training cost at a given privacy budget?"),
("p", "The contributions are: (i) a leakage-checked comparison of five backbones that selects the architecture for the federated study; (ii) a partition of eight clients from nine public "
      "sources, five of them single-class; (iii) a comparison of six mechanisms with three seeds each, including two weighting schemes designed in this project; (iv) answers to RQ1 to RQ3, "
      "with the SCAFFOLD divergence, the cost of confound-aware weighting and the limits of a single-run privacy sweep reported as findings rather than omitted; and (v) fedplug, a plug-in layer that packages the mechanisms, "
      "with a pre-registered case study on public hospital-payment data that tests whether the conclusions carry from images to a tabular task and how far they depend on the training budget. Two dashboards (Section {S:dash}) let the reader inspect both studies. The report is organised as follows: "
      "Section {S:rw} reviews related work, Section {S:meth} the methodology, Section {S:design} the design, Section {S:impl} the implementation, Section {S:eval} the evaluation and "
      "Section {S:concl} concludes."),

("h1", "rw", "Related Work"),
("h2", "rw_brain", "Brain-tumour classification and backbones"),
("p", "Brain-tumour imaging is one of the best-benchmarked areas of medical AI, anchored by the BraTS challenge (Menze et al., 2015), and four-class MRI classification (glioma, "
      "meningioma, pituitary tumour, no tumour) is a common 2D task. Typical solutions fine-tune an ImageNet-pretrained convolutional backbone such as ResNet (He et al., 2016), "
      "EfficientNet (Tan and Le, 2019) or ConvNeXt (Liu et al., 2022); more recently, vision-language models pretrained on biomedical image\u2013text pairs, such as BiomedCLIP "
      "(Zhang et al., 2023), offer a different starting point. Surveys note that models trained and tested within one collection tend to overstate how well they transfer "
      "(Litjens et al., 2017), which is why this report separates patient-level from source-level independence when it describes its evaluation sets (Section {S:meth_eval}). "
      "A further blind spot is that a four-class classifier has no output for a scan outside its classes, which is examined in Section {S:e1}."),
("h2", "rw_noniid", "Non-IID data and aggregation rules"),
("p", "FedAvg averages client weights each round, weighted by data volume (McMahan et al., 2017). Its accuracy falls when client label distributions differ, because local updates "
      "pull in inconsistent directions (Zhao et al., 2018; Hsu et al., 2019; Kairouz et al., 2021). Three families of remedy are relevant here. FedProx adds a proximal term that penalises "
      "distance from the global weights during local training (Li et al., 2020). SCAFFOLD keeps a control variate per client that corrects local gradient steps for client drift "
      "(Karimireddy et al., 2020); its derivation assumes plain stochastic gradient descent, and the interaction of local and server optimizers is itself an active topic (Reddi et al., 2021). "
      "FedPer keeps a personalised classification head on each client and aggregates only the shared backbone (Arivazhagan et al., 2019). Robust aggregation such as Krum targets Byzantine "
      "clients that send arbitrary updates (Blanchard et al., 2017); the case of honest clients whose data carry an innocent structural confound is much less studied. "
      "Much of this literature evaluates on benchmark datasets with simulated label skew rather than on real multi-source clinical partitions."),
("h2", "rw_med", "Federated learning for medical imaging"),
("p", "Rieke et al. (2020) and Kaissis et al. (2020) survey the promise and open problems of FL and privacy-preserving learning in medical imaging. Sheller et al. (2020) showed "
      "that federated glioma segmentation can approach centralized performance, and Pati et al. (2022) scaled this to a very large consortium, arguing that federation lets small centres "
      "benefit from data they could never assemble themselves. Dayan et al. (2021) trained a clinical-outcome model across 20 institutions. Borazjani et al. (2024) is the closest "
      "neighbour to this work: multi-modal federated cancer staging on non-IID data, without explainability or confound-aware weighting. Truhn et al. (2024) add encryption to federated "
      "cancer-image analysis. Where such comparisons between aggregation rules rest on one run per method, differences of a point or two cannot be separated "
      "from run-to-run variance, as Section {S:e2} shows."),
("h2", "rw_xai", "Shortcuts, confounds and explainability"),
("p", "Networks readily exploit unintended cues instead of the disease signal (Geirhos et al., 2020); in chest radiography, apparent COVID-19 detection was shown to rely on "
      "dataset-specific shortcuts (DeGrave et al., 2021). In FL each site has its own scanners and protocols, so a site-specific shortcut is a realistic risk and motivates the "
      "confound-aware weighting evaluated here. Grad-CAM (Selvaraju et al., 2017) and SHAP (Lundberg and Lee, 2017) are the dominant post-hoc explanation methods, validated mostly "
      "in centralized settings. Gradient methods need a differentiable model; occlusion sensitivity (Zeiler and Fergus, 2014) needs only forward passes, which suits deployed frozen "
      "inference sessions. Saliency maps can mislead (Adebayo et al., 2018) and post-hoc explanation of black-box models is contested in high-stakes use (Rudin, 2019), so "
      "explanations here are scored against expert annotation rather than judged by eye. Mastoi et al. (2025) combine explainability and FL for brain tumours but within one modality "
      "and without comparing against a centralized counterpart."),
("h2", "rw_dp", "Differential privacy in FL"),
("p", "Sharing updates instead of images is not a formal privacy guarantee, because updates can leak information about training data. Differential privacy bounds the influence of any "
      "single example (Dwork and Roth, 2014), and DP-SGD implements it for deep networks by per-example gradient clipping and Gaussian noise controlled by a privacy budget epsilon "
      "(Abadi et al., 2016); smaller epsilon means stronger privacy and, usually, lower accuracy. Adnan et al. (2024) combine DP with FL for medical images and are the direct precedent "
      "for RQ3; the Opacus library (Yousefpour et al., 2021) provides the implementation used here."),
("h2", "rw_gap", "Research gap"),
("p", "In summary, it is established that federated averaging can work across real institutions, that label skew harms it and that several remedies exist, that DP-SGD costs accuracy, "
      "and that saliency maps need independent validation. It is not established how these remedies rank on a real partition when repeated seeds are used, whether weighting clients by "
      "information about their data helps, or how explanation quality and privacy cost behave on one and the same model. To the best of the author's knowledge, the reviewed work does not combine, on one architecture and one set of clients: a leakage-checked backbone selection; a real multi-source "
      "non-IID partition rather than a relabelled single dataset; a weighting scheme aimed at honest structural confounds rather than malicious clients; repeated seeds; and explanation "
      "fidelity and privacy cost measured on the same model. This report supplies that comparison, including where its outcome is negative, and asks whether conclusions drawn on images carry over to a tabular, hospital-side task."),

("h1", "meth", "Research Methodology"),
("p", "The study is a quantitative, controlled experiment. Candidate architectures and FL mechanisms are compared on held-out data; the primary evidence is accuracy, macro one-vs-rest "
      "ROC-AUC, intersection-over-union (IoU) against expert annotation, and the privacy budget epsilon. Wherever a result is reported over seeds it is the mean of three runs with the "
      "sample standard deviation (n \u2212 1)."),
("h2", "meth_data", "Data sources and client partition"),
("p", "A federated experiment is only informative if the partition is genuinely non-IID, so the eight clients were built from nine real public sources instead of re-splitting one pooled "
      "dataset. The task is four-class brain-MRI classification (glioma, meningioma, pituitary tumour, no tumour). Splits are patient-grouped wherever patient identifiers exist (the 3D-derived collections and Cheng): no such patient appears on both sides of "
      "any train/evaluation boundary, and zero overlap with the held-out cohorts was verified before training. The two Kaggle-derived clients carry no identifiers and were split by image. {T:clients} lists the clients; five of the eight hold a single class, which is "
      "more extreme than the label skew usually simulated in the FedProx and SCAFFOLD literature. The 29,099 training images equal the pool used to train the centralized comparators, "
      "so federated and centralized models see the same data. {F:clients} shows the class composition."),
("tab", "clients", "The eight federated clients and their non-IID character.",
    ["Client", "Images", "Patients", "Classes present"],
    [["kaggle_nickparvar", "5,600", "\u2014", "All 4, balanced"],
     ["kaggle_sartaj_br35h", "4,370", "\u2014", "All 4, no-tumour heavy"],
     ["cheng_figshare", "3,064", "233", "Glioma, meningioma, pituitary"],
     ["utsw_glioma", "5,000", "625", "Glioma only (3D-derived)"],
     ["openneuro_eu_gbm", "2,525", "363", "Glioma only (3D-derived)"],
     ["upenn_gbm_train", "2,403", "307", "Glioma only"],
     ["remind_glioma", "313", "82", "Glioma only"],
     ["aomic_notumor", "5,824", "728", "No tumour only"]],
    [4.6, 2.0, 2.0, 7.3], 10),
("fig", "clients", "fig1_client_composition.png", "Training images per federated client, by class. Five of the eight clients hold a single class.", 10.5),
("p", "The nine sources are not all independent. The Nickparvar Kaggle set describes itself as a combination of the Cheng, Sartaj and Br35H sets, so a file-level check was run (data/check_client_overlap.py; exact file hash, plus a perceptual hash for near duplicates). "
      "It found that {OV:nm_sb_exact} of the 5,600 Nickparvar images ({OV:nm_sb_pct}%) are byte-identical to images in the Sartaj+Br35H client, so those two clients are not independent samples and the federation sees these images twice. "
      "No exact duplicates exist between the Cheng client and the other two. The check was run after training and was not used to change any run or result."),
("h2", "meth_eval", "Evaluation sets and their independence"),
("p", "Three held-out sets are used ({T:evalsets}). The 300-scan set is patient-disjoint from the training data wherever patient identifiers exist and contains a 30-scan bucket of pathology that is none of the four classes "
      "(metastases, CNS lymphoma, DNET and others), included to catch a model that has learned a shortcut it cannot fail on the four-class task alone. Under the stricter rule that a dataset used "
      "anywhere in training is excluded in full from external validation, 256 of its 300 scans come from source collections that also supplied training clients; only the 44 BraTS-Africa scans "
      "are from a source no client used. Of the 120 two-dimensional scans (taken from the Nickparvar test folder), {OV:ev_exact} are byte-identical to training images of the Sartaj+Br35H client ({OV:ev_p} pituitary, {OV:ev_m} meningioma), and because Kaggle images carry no patient identifier their patient-level separation cannot be verified. The 1,994-image set was not audited at dataset level. Accuracy and AUC on these sets therefore measure generalisation to unseen patients from the "
      "training sources, not external validity, and are labelled that way throughout. Only the 51-patient RQ2 cohort is fully independent of every client."),
("tab", "evalsets", "Evaluation sets and independence from the federated training sources.",
    ["Set", "Used for", "Independent of training sources?"],
    [["300-scan set: glioma 75, meningioma 75, pituitary 45, no tumour 75, other 30", "Architecture selection; RQ1",
      "256 scans from collections that supplied clients (patient-disjoint where identifiers exist; {OV:ev_exact} of the 120 2D scans are exact copies of training images); 44 BraTS-Africa scans independent (glioma and other neoplasm only)"],
     ["Held-out 2D test set, 1,994 images", "Round tracking; mechanism comparison", "Not audited at dataset level; treat as in-distribution"],
     ["BraTS-Africa explanation cohort, 51 patients with expert masks", "RQ2", "Independent of every client; all cases are other neoplasms"]],
    [5.6, 3.8, 6.5], 9.5),
("h2", "meth_arch", "Architecture selection"),
("p", "Five backbones (the production system's EfficientNet-B4, BiomedCLIP, ConvNeXt-Tiny, ResNet-50 and a small custom CNN) were trained centrally and scored on the 300-scan set; "
      "the winner defines the model used in every federated run."),
("h2", "meth_fl", "Federated training protocol"),
("p", "The selected model was trained across the eight clients with six mechanisms, each for 15 communication rounds and three seeds: FedAvg, FedProx, SCAFFOLD, FedPer and the two "
      "weighting schemes of Section {S:design}. The state of each mechanism (global weights plus control variates or personal heads) was checkpointed after every round so that "
      "unattended runs could resume after interruption. Accuracy was tracked each round on the 1,994-image set; the 300-scan set was left untouched until the final RQ1 measurement."),
("h2", "meth_rq", "Evaluation protocol for the research questions"),
("p", "RQ1 is \u0394AUC(k) = AUC(federated, mechanism k) \u2212 AUC(centralized), macro one-vs-rest AUC over the four named classes on the 300-scan set. RQ2 is the mean IoU between "
      "an occlusion-sensitivity map and the radiologist mask for the 51 BraTS-Africa patients, computed identically for the centralized model and one federated checkpoint (seed-1 FedProx). "
      "RQ3 is accuracy after a fixed three rounds of DP-SGD with epsilon swept over 1, 3, 8 and no privacy, reporting the epsilon actually spent by the Opacus accountant, not only the target."),
("h2", "meth_cms", "Case-study design: CMS Medicare inpatient payments"),
("p", "A second, independent case study tests whether the mechanisms and the evaluation protocol carry over from images to tabular, hospital-side data. It uses the public CMS table "
      "Medicare Inpatient Hospitals by Provider and Service (CMS, n.d.), in which one row is a hospital's average for one diagnosis-related group (DRG) in one year. The 2019 table is a public "
      "reference only: it fixes the DRG vocabulary (the 200 most frequent DRGs) and the scalers and is never trained or tested on. The 2023 table (146,427 rows, 2,945 hospitals) supplies training, "
      "validation and two tests; the 2024 table (145,879 rows, 2,906 hospitals) is a temporal test. The target is the log of the average total payment, so errors in log units approximate relative error."),
("p", "The clients are the 51 states (50 plus DC). Per state and seed, 20% of hospitals are held out entirely (test T2, unseen hospitals); of the remaining hospitals' 2023 rows, 15% form T1 "
      "(seen hospitals, held-out rows), 10% of the rest are local validation and the rest training; T3 is the 2024 rows of the federated hospitals. Three feature sets are used: A (DRG, log discharges, "
      "rurality code), A_state (A plus the state, so the global model is told which client it serves) and B (A plus log average submitted charge, a strong hospital-specific predictor). The model is "
      "a numpy MLP with 64 ReLU units, trained for 30 rounds of two local epochs with one learning rate chosen on the centralised model's validation loss (0.2690, 0.2692 and 0.2694 for 0.01, 0.03 and 0.1, "
      "so nearly flat) and then frozen for every method. The mechanisms are those of Section {S:design} except confound-aware weighting, whose probe is defined for class labels, not continuous targets. "
      "Baselines are a per-DRG mean lookup that learns nothing, centralised training and local-only training."),
("p", "The primary metric is macro RMSE, the mean over states of each state's RMSE. Methods are compared with FedAvg in paired fashion by a 10,000-resample bootstrap over states, with five seeds that each draw "
      "their own split; an effect counts as supported only if the interval excludes zero and the sign agrees in at least four of five seeds. The analysis was pre-registered before any result was produced "
      "(Nosek et al., 2018): only H1 (FedPer beats FedAvg on unseen hospitals with feature set A) was confirmatory, and every other comparison is exploratory and uncorrected for multiplicity. The data are public "
      "and aggregated, no privacy mechanism is used and training is in-process, so the case study tests how mechanisms handle heterogeneity, not privacy or deployment."),
("h2", "meth_choice", "Design choices and alternatives considered"),
("p", "Several choices were made among alternatives. Heterogeneity: the common alternative is to split one public dataset by label with a Dirichlet prior (Hsu et al., 2019), which is easy "
      "but understates the difficulty that distinct scanners and sources create, so real sources were used and their independence audited. Backbone: instead of assuming the production "
      "EfficientNet-B4, five candidates were compared on a set that includes out-of-class scans; the cost is that the winner was chosen on the set later used for RQ1, which Section {S:e6} "
      "treats as a bias. Mechanisms: FedAvg is the baseline, FedProx and SCAFFOLD the standard drift remedies and FedPer the standard personalisation method; the two weighting schemes test "
      "whether information about each client (validation accuracy, nuisance-feature predictability) is a better weight than data volume. Explanations: Grad-CAM was considered and "
      "rejected because the deployed models are frozen inference sessions, so occlusion sensitivity was used and scored against radiologist masks rather than judged by eye, following the "
      "caution of Adebayo et al. (2018). Privacy: DP-SGD with a per-client accountant was preferred to secure aggregation alone because it gives a formal bound; its compute cost forced a "
      "three-round budget. Budget: fifteen rounds and three seeds per mechanism were the budget feasible on a single GPU, and three seeds is the smallest number that yields a sample "
      "standard deviation."),
("h2", "meth_stats", "Statistical analysis"),
("p", "Seed-level accuracies are compared with a one-way ANOVA across the four mechanisms that finished level, Welch t-tests with Holm correction for confound-aware weighting against "
      "each of them, and an exact Mann\u2013Whitney test. RQ2 uses the paired per-patient IoU with a Wilcoxon signed-rank test (zero differences dropped) and a bootstrap 95% interval of the "
      "mean difference (10,000 resamples). With three seeds these tests have little power, so a non-significant result is read as \u201ccannot be separated\u201d, not \u201cequal\u201d. "
      "The tests were run after the results were fixed, and no result was selected on them."),
("h2", "meth_eth", "Ethical considerations"),
("p", "All data are public, de-identified research datasets used under their published terms; no identifiable patient data was accessed and no raw data crossed a client boundary. "
      "The work is a research contribution: no claim of clinical readiness, regulatory clearance or diagnostic use is made."),

("h1", "design", "Design Specification"),
("h2", "design_harness", "Federated harness"),
("p", "Each round the server broadcasts the global model, every client trains a local copy for one epoch on its own data, returns only its updated weights, and the server aggregates "
      "them according to the mechanism in use ({F:round}). The original design used the Flower framework, but its simulation backends require Ray, which could not be initialised in the native "
      "Windows environment even on a minimal test; a sequential orchestration loop was therefore written in plain PyTorch. It keeps every requirement of the design (multi-round "
      "train, aggregate, broadcast with real weighted aggregation) and is the correct choice for a single GPU in any case."),
("fig", "round", "fig3_federated_round.png", "One communication round of the federated harness used for every mechanism.", 11.5),
("h2", "design_model", "Model and the two weighting schemes"),
("p", "The global model is the selected BiomedCLIP-based classifier: a shared visual backbone plus a classification head. FedAvg, FedProx and SCAFFOLD aggregate both parts; FedPer aggregates "
      "only the backbone. FedProx uses a proximal coefficient of 0.01."),
("p", "Adaptive weighting sets a client's aggregation weight to its image count multiplied by max(local validation accuracy after local training, 0.05), so a client that is currently "
      "learning well counts for more; the floor keeps one bad round from removing a client."),
("p", "Confound-aware aggregation targets honest clients whose update reflects an institutional shortcut, for example a scanner protocol that correlates with the local diagnosis mix. "
      "Each round, every client with at least two classes is probed: a logistic-regression model fitted on 300 of its images uses only nuisance features (file size, aspect ratio, JPEG "
      "recompression ratio) to predict the label. The probe's accuracy is the confound score, and the client's weight is its image count times max(0.2, 1 \u2212 score). Single-class "
      "clients cannot be probed and keep a factor of 1.0. The probe is scored on the images it was fitted on and is not corrected for chance; Section {S:abl} shows why this matters."),
("h2", "design_xai", "Explainability and privacy"),
("p", "The deployed models run as frozen, quantised inference sessions without gradient access, which rules out Grad-CAM. Explanations are therefore produced by occlusion sensitivity: "
      "masking small regions in turn and recording the drop in the predicted class probability gives a spatial map from forward passes alone. For RQ3, the FedProx local step is wrapped in "
      "the Opacus PrivacyEngine, so noise is added at each client's local training step with per-sample clipping at norm 1.0 and \u03b4 = 10\u207b\u2075."),

("h2", "design_fedplug", "fedplug: the mechanisms as a plug-in layer"),
("p", "The mechanisms are also packaged as fedplug, a model-agnostic layer intended so that a site's existing model and data can join a federation without rewriting either. A site wraps its model in a "
      "FedClient (number of examples, a fit method returning updated tensors, a sample count and scalar metrics, and an evaluate method); the coordinator runs a Strategy that holds all cross-round state and "
      "implements selection, weighting and aggregation. Mechanisms see only lists of numpy arrays, sample counts and a few scalars, never data or model code, and tests check that nothing row-level can appear in "
      "a result. All seven mechanisms (the six of this report plus the agent policy) sit behind these two interfaces, with adapters for a numpy MLP, a regression head and linear models. Two tiers are distinguished "
      "honestly. Aggregation-only mechanisms (FedAvg, adaptive and confound-aware weighting, the agent policy at \u03bc = 0, and FedPer given a backbone/head split) drop in on any model whose weights are averageable "
      "arrays. FedProx and SCAFFOLD change the local training step and so need a gradient-level hook, which means an adapter rather than an opaque library call; and because federation is a training procedure, an "
      "already trained model can only be a starting point. fedplug was verified by unit tests and by reproducing the audited live-demonstration curves exactly for six of seven mechanisms (FedPer differs only in "
      "its metric definition). It runs in a single process: it is a test bench, not a deployment."),
("h1", "impl", "Implementation"),
("p", "The system is written in Python with PyTorch; Opacus provides DP-SGD, scikit-learn computes every AUC, and local optimisation uses AdamW (Loshchilov and Hutter, 2019) at learning "
      "rate 10\u207b\u2075 with batch size 16 (SCAFFOLD runs plain SGD, see Section {S:scaf}). BiomedCLIP (Zhang et al., 2023) initialises the winning model; the other candidates are EfficientNet "
      "(Tan and Le, 2019), ConvNeXt (Liu et al., 2022), ResNet (He et al., 2016) and a custom CNN. Small modules separate shared model code, patient-grouped client data, the local step "
      "(plain, proximal, weighted), SCAFFOLD's control variates, orchestration with FedPer's backbone/head split, DP training, and a scoring module that handles 2D images, NIfTI volumes "
      "and DICOM series identically. The federated model class is the same class the centralized selection code uses, so the two are architecturally identical."),
("p", "Four engineering problems were diagnosed rather than worked around. Flower/Ray was incompatible with native Windows (Section {S:design_harness}). Opacus per-sample gradients caused GPU "
      "out-of-memory on the first DP client, solved with its BatchMemoryManager (logical batch 16, physical batches of at most 4) while keeping the same privacy accounting. A label-name mismatch "
      "silently dropped every example of the fifth class in an early five-class retrain; it was fixed with an explicit remap and a runtime guard, and the same pattern was audited across "
      "the other pathways. Scoring SCAFFOLD's final checkpoint crashed because all 153 parameter tensors were NaN; the scorer now reports this as a real, unusable result instead of a "
      "fabricated near-random AUC."),
("p", "Every number in Section {S:eval} traces to a result file (per-round history, the RQ2 and RQ1 result files and the evaluation-set manifest), and an audit script recomputes the quoted figures "
      "from those files (144 checks pass, none fail). The two dashboards (Section {S:dash}) and the full settings are documented in the Configuration Manual."),

("h2", "dash", "Companion dashboards"),
("p", "Two dashboards let an examiner inspect the work without running any training ({T:dash}). The simulation dashboard is a single self-contained web page that replays the logged runs of "
      "Sections {S:e2} to {S:e6}: six mechanisms with three seeds each, an animation of every round (broadcast, local training, upload, aggregation), each hospital's share of the aggregate (re-derived from the "
      "logged client sizes, validation accuracies and dampening factors exactly as the training code computed them), the accuracy curves, SCAFFOLD's loss growing to NaN, the confound-aware dampening and the "
      "privacy sweep. Nothing is trained when it opens. A companion live demonstration runs the same rules as eight hospital containers and one server over a real network with a small stand-in model, so its "
      "accuracies are not those of Section {S:eval} and are not evidence for RQ1 to RQ3."),
("p", "The CMS dashboard is the fedplug workbench, a web app that runs the mechanisms on uploaded per-site CSV files, or on a sample of the CMS table, and returns a verdict. It checks that averaging is "
      "possible, profiles the sites, tunes learning rate and rounds per method on validation rows in fair mode, shows every method against a baseline that needs no training, reports paired bootstrap differences "
      "(reliable only if the interval excludes zero and at least 80% of seeds agree), draws a per-site heatmap and ends with an explicit panel on what not to conclude. Uploads are CSV and numeric arrays only "
      "(no pickle), the server accepts connections from the local machine only, with a per-launch token, and nothing leaves it. The linked page is a static export of one tuned run on the CMS sample, written by the workbench; the live application runs from the artefact."),
("tab", "dash", "The two companion dashboards.",
    ["Dashboard", "What it shows", "Link"],
    [["Simulation dashboard (replay of the brain-MRI experiments)", "Six mechanisms x three seeds, round animation, aggregation weights, SCAFFOLD divergence, privacy sweep; no training on open", ("link", "LINK_REPLAY")],
     ["CMS dashboard (fedplug workbench)", "Exported verdict page of one tuned run on the CMS sample (static; the live app runs from the artefact): baselines, paired intervals, verdict and what not to conclude", ("link", "LINK_CMS")]],
    [5.0, 7.4, 3.5], 9.5),
("h1", "eval", "Evaluation"),
("h2", "e1", "Architecture selection"),
("p", "{T:arch} reports the five backbones on the 300-scan set. BiomedCLIP is best at 89.3% and was used for every federated run. "
      "The four non-production candidates lie within 0.6 points of one another (88.7–89.3%), so the task has little headroom left for architecture. No model identified a "
      "single one of the 30 scans outside the four classes: none has a \u201cnone of the above\u201d output, so such a scan is forced into the nearest known class. These are within-source results "
      "(Section {S:meth_eval}), not external validation."),
("tab", "arch", "Architecture selection on the 300-scan set (per-class accuracy; n = 300).",
    ["Model", "Glioma", "Mening.", "No tumour", "Pituitary", "Other (30)", "Overall"],
    [["BiomedCLIP (selected)", "100.0%", "97.3%", "100.0%", "100.0%", "0.0%", "89.3%"],
     ["ConvNeXt-Tiny", "100.0%", "97.3%", "100.0%", "95.6%", "0.0%", "88.7%"],
     ["ResNet-50", "100.0%", "94.7%", "100.0%", "100.0%", "0.0%", "88.7%"],
     ["Custom CNN", "97.3%", "98.7%", "100.0%", "97.8%", "0.0%", "88.7%"],
     ["EfficientNet-B4 (production)", "66.7%", "100.0%", "98.7%", "97.8%", "0.0%", "81.0%"]],
    [4.6, 1.8, 1.8, 2.0, 1.9, 2.0, 1.8], 9.5),
("p", "Two independent remedies for the missing \u201cother\u201d output were tried and neither was adopted. A post-hoc Mahalanobis out-of-distribution detector on the BiomedCLIP embeddings, "
      "iterated six times, recovered \u201cother\u201d detection from 0% to 100% without collapsing the real classes, but a held-out check showed its glioma recall stayed at 14.3% for the more "
      "heterogeneous of the two glioma sources, and a seventh iteration that modelled that source separately regressed every class. A genuine five-class retrain detected 23.3% of the "
      "\u201cother\u201d scans but lowered glioma accuracy from 100% to 66.7% and overall accuracy from 89.3% to 84.0%; all 25 newly missed gliomas came from the same heterogeneous source "
      "that the detector found hard. The gap is reported as an open structural limitation of the selected architecture, because each fix carried a real cost."),
("h2", "e2", "Mechanism comparison"),
("p", "{T:mech} gives final accuracy after 15 rounds on the 1,994-image set (mean \u00b1 sample SD over three seeds), and {F:acc} shows the round-by-round curves and per-seed spread. "
      "FedAvg, FedProx and FedPer finish within 0.5 points of each other (93.45%, 93.35%, 92.96%), and each gap is smaller than the seed-to-seed SD of FedAvg (1.09) and FedProx (0.90), "
      "so no ordering among them can be claimed: a one-way ANOVA over these four mechanisms gives F = 0.26, p = 0.85, and the smallest of the six pairwise Welch p-values is 0.19 (FedPer against adaptive weighting). The first full run (seed 1) had suggested a clear ranking, FedProx 94.3% above FedPer 92.8% and FedAvg 92.2%, which fits a client-drift story with "
      "the proximal term as remedy. The two repeat seeds reversed it: FedAvg reached 93.8% and 94.3%, FedProx 92.5% and 93.3%. Seed 1 was the most favourable run for FedProx and the least "
      "favourable for FedAvg, so the two-point advantage was run-to-run variance and is not claimed. What holds across all seeds is that plain averaging, with five of eight clients seeing "
      "one class, lands within about one point of the centrally trained comparators (93.4%, 92.8% and 92.1% for ConvNeXt, ResNet-50 and the custom CNN on this set). FedPer reports each "
      "client's personalised model, a different metric from a single global model, so its row is not strictly like-for-like."),
("tab", "mech", "Mechanism comparison, 15 rounds, three seeds (1,994-image test set; final accuracy, mean \u00b1 sample SD).",
    ["Mechanism", "Final accuracy", "Reading"],
    [["FedAvg", "93.45 \u00b1 1.09%", "Tied with FedProx, FedPer and adaptive"],
     ["FedProx (fixed weighting)", "93.35 \u00b1 0.90%", "Tied; seed-1 best (94.3%) not reproduced"],
     ["FedPer", "92.96 \u00b1 0.14%", "Tied, lowest variance; personalised metric"],
     ["Adaptive weighting", "93.35 \u00b1 0.35%", "Same mean as fixed weighting, lower variance"],
     ["Confound-aware weighting", "89.27 \u00b1 1.44%", "Reproducible cost of about four points"],
     ["SCAFFOLD", "25.08%, no spread", "Diverged in all three seeds (early peaks 30.0/40.2/40.3%)"]],
    [4.9, 3.6, 7.4], 10),
("fig", "acc", "fig5_mechanism_accuracy.png", "Test accuracy of the four core mechanisms over 15 rounds (left; line = mean of three seeds, band = range) and final accuracy of each seed (right; bar = mean).", 12.0),
("h2", "scaf", "SCAFFOLD: a documented negative result"),
("p", "SCAFFOLD failed in all three seeds after three repair attempts on seed 1. With AdamW it collapsed to near-random accuracy by round two, traced to a mismatch between its control-variate "
      "correction, derived for plain SGD, and AdamW's per-parameter step sizes. With SGD plus momentum 0.9 the three multi-class clients reached NaN by round three, because momentum amplifies "
      "movement beyond what the correction accounts for. With plain SGD (learning rate 10\u207b\u00b3, no momentum), the setting the derivation assumes, a three-round smoke test looked fixed "
      "(25.2% \u2192 44.4%), but in full runs the global loss grew geometrically from round four or five (seed 1: 2.7, 16.7, 130, 153 at rounds four to seven, NaN from round eight; seeds 2 and 3 NaN "
      "from round eleven) and accuracy stayed at 25.1\u201325.3%. The first two failures have a diagnosed mechanism; the third does not, and the suggestion that the correction is poorly conditioned when "
      "five of eight clients hold one class is an untested hypothesis. Two caveats limit what this says about SCAFFOLD: it ran on plain SGD at 10\u207b\u00b3 while the others use AdamW at 10\u207b\u2075 "
      "(its round-one accuracy of 28.1%, 27.1% and 40.3% was already below FedAvg's 53.2%, 44.0% and 44.2%), and FedAvg on that same SGD setting was not run as a control. The supportable "
      "claim is that SCAFFOLD, as implemented here, was less stable than FedAvg and FedProx on this partition."),
("h2", "abl", "Weighting ablations"),
("p", "Both weighting schemes were built on FedProx's local step and compared with its fixed, volume-based weighting ({T:mech}). Adaptive weighting matched fixed FedProx in mean (93.35% in both) "
      "with a smaller spread (SD 0.35 against 0.90); the modest first-seed gain (93.7%) was noise, so it neither helped nor hurt on this partition. Confound-aware weighting is the one "
      "mechanism that separates from the rest: it converged stably but ended at 89.27 \u00b1 1.44%, and all three seeds (87.6%, 90.2%, 90.0%) sit below every seed of FedProx, FedAvg, FedPer and "
      "adaptive weighting. The statistical evidence is weaker than the ranking suggests: against each of the other four, Welch tests give raw p between 0.018 and 0.046 but Holm-adjusted p = 0.074, so at "
      "n = 3 the four-point gap does not reach 0.05 after correcting for four comparisons. Against the pooled twelve seeds of the other four the difference is 4.0 points (Welch p = 0.035), and all three "
      "confound-aware seeds rank below all twelve, an outcome with probability 1/455 under no difference (exact two-sided Mann\u2013Whitney p = 0.0044). The cost is therefore reproducible in sign and size, "
      "with weak parametric support at three seeds."),
("fig", "abl", "fig6_weighting_ablation.png", "Client-weighting ablation: test accuracy over 15 rounds (mean of three seeds, band = range across seeds).", 11.0),
("p", "The recorded confound scores explain why. The three multi-class clients scored 0.53 (kaggle_nickparvar), 0.42 (kaggle_sartaj_br35h) and 0.64 (cheng_figshare), giving dampening factors of "
      "0.47, 0.58 and 0.36. A probe that has learned nothing still scores about the majority-class rate (0.25 for the balanced four-class client), so 1 \u2212 accuracy can never approach 1.0 "
      "for a multi-class client even when no confound exists. The rule therefore cuts exactly the three clients that carry the most diverse disease signal to 36\u201358% of their volume weight "
      "while the five single-class clients keep full weight. This is a structural property of an unnormalised probe score, not evidence that spurious shortcuts were found; it says nothing yet "
      "about a chance-corrected, held-out probe."),
("h2", "e4", "Explanation fidelity (RQ2)"),
("p", "Occlusion-sensitivity maps were computed for the centralized model and the seed-1 FedProx checkpoint (the best of FedProx's three seeds) on the 51 BraTS-Africa patients with "
      "radiologist masks. All 51 are other neoplasms, so the scored class is by construction not the true class: IoU measures where each model's evidence lies relative to the tumour, not "
      "class-correct localisation. The federated model's mean IoU is 0.0577 against 0.0024 for the centralized model, about 24 times higher, with no overlap at all in 20 of 51 cases against "
      "43 of 51 ({F:iou}). Both values are low in absolute terms. The federated IoU exceeds the centralized in 29 patients, is lower in 3 and equal (both zero) in 19; 36 of 51 federated "
      "values are 0.05 or below and the ten patients above 0.1 account for about 77% of the summed IoU, so the higher mean comes mostly from a minority of cases. A further confound is that "
      "the centralized model's predictions are far more saturated, which suppresses occlusion sensitivity, so part of the gap may reflect confidence calibration rather than spatial "
      "attention. A paired Wilcoxon signed-rank test over the 32 patients with a non-zero difference gives p = 1.2 \u00d7 10\u207b\u2075 (sign test: 29 of 32 favour the federated model, p = 2.6 \u00d7 10\u207b\u2076), and the bootstrap 95% "
      "interval for the mean per-patient difference is 0.030 to 0.085 (mean 0.055). The relative gain is therefore clear across patients for this pair of checkpoints, but patients are the unit of "
      "replication and training runs are not: the test cannot say whether another federated seed would behave the same. With one checkpoint per model, RQ2 supports only the relative statement that federated explanations were more aligned, not that either model localises tumours reliably."),
("fig", "iou", "fig7_explanation_iou.png", "Occlusion-sensitivity IoU against radiologist masks for the 51 patients: per-patient scatter (left) and distribution (right).", 11.0),
("h2", "e5", "Privacy\u2013utility trade-off (RQ3)"),
("p", "{T:dp} shows the DP-SGD sweep. At an identical three-round budget the no-privacy arm reaches 85.31% and is still rising, while every private arm lies between 28% and 42%: formal "
      "privacy is not free here, and its cost at this budget is severe. The shape between private arms cannot be resolved: accuracy is non-monotonic (epsilon 3 gives 41.83%, epsilon 8 only 34.40%), "
      "the opposite of a strictly improving trade-off. Each epsilon is a single three-round run, so ordinary run-to-run variance plausibly exceeds the true difference between adjacent "
      "budgets; repeated seeds were a disclosed scope reduction. The epsilon = 8 figure is also an undercount: a code review found that resumed runs did not persist the accountant state, "
      "so accounting restarted from zero after a resume (the accountant's value after round one, 6.405, exceeds the 5.917 reported after round three, which a cumulative accountant cannot "
      "produce). The bug is fixed, but the historical number was not recomputed because that needs a re-run of the sweep. The supportable claim is a large accuracy cost at this training "
      "budget, not a precise curve."),
("fig", "dp", "fig8_dp_sweep.png", "Test accuracy after each round of the DP-SGD sweep (three rounds, one run per privacy budget).", 11.0),
("tab", "dp", "Privacy\u2013utility sweep, three rounds per budget, one run each.",
    ["Target \u03b5", "\u03b5 spent (first client)", "Final accuracy", "Accuracy by round"],
    [["1", "0.561", "28.03%", "28.64 \u2192 28.08 \u2192 28.03"],
     ["3", "2.205", "41.83%", "42.28 \u2192 41.83 \u2192 41.83"],
     ["8", "5.917 (undercounted)", "34.40%", "27.23 \u2192 31.44 \u2192 34.40"],
     ["\u221e (no privacy)", "n/a", "85.31%", "65.40 \u2192 81.64 \u2192 85.31"]],
    [2.8, 4.2, 3.0, 5.9], 10),
("h2", "e6", "Detection accuracy against the centralized model (RQ1)"),
("p", "{T:rq1} gives \u0394AUC(k) over three seeds. SCAFFOLD's checkpoints were confirmed to be entirely NaN, so its AUC is reported as N/A rather than a fabricated near-random value. "
      "All five mechanisms that trained lose between 0.20 and 0.58 AUC points against the centralized model, which is the defensible RQ1 statement. A one-way ANOVA across the five gives F = 1.15, p = 0.39. Their ordering (FedAvg, FedPer, FedProx, "
      "confound-aware, adaptive) is not reliable: adjacent gaps are smaller than the seed SD of FedProx (0.0046) and confound-aware (0.0034), and the AUC ordering differs from the accuracy ordering "
      "(adaptive weighting is tied first on accuracy but last on AUC; confound-aware's four-point accuracy cost is only 0.56 points of AUC). Two structural caveats apply. The centralized "
      "model was selected on this same 300-scan set, so it sits near its own ceiling (AUC 0.99998; it misclassifies two meningiomas as glioma) and \u0394AUC(k) can only be zero or "
      "negative whatever the true strength of a mechanism. And because 256 of the 300 scans share sources with training clients, \u0394AUC(k) compares generalisation to unseen patients from "
      "the training sources, not to a new institution ({F:auc})."),
("tab", "rq1", "RQ1: macro one-vs-rest AUC on the 300-scan set and \u0394AUC(k) against the centralized model (mean \u00b1 sample SD, three seeds).",
    ["Mechanism", "AUC", "\u0394AUC(k)"],
    [["Centralized (BiomedCLIP)", "0.999983 (one model)", "\u2014"],
     ["FedAvg", "0.9980 \u00b1 0.0008", "\u22120.0020"],
     ["FedPer", "0.9975 \u00b1 0.0008", "\u22120.0025"],
     ["FedProx", "0.9959 \u00b1 0.0046", "\u22120.0041"],
     ["Confound-aware", "0.9943 \u00b1 0.0034", "\u22120.0056"],
     ["Adaptive weighting", "0.9942 \u00b1 0.0022", "\u22120.0058"],
     ["SCAFFOLD", "N/A (NaN checkpoints)", "N/A"]],
    [5.6, 5.4, 4.9], 10),
("fig", "auc", "fig9_delta_auc.png", "Change in macro AUC relative to the centralized model, per seed (dots) and mean \u00b1 sample SD (diamonds). SCAFFOLD diverged in every seed.", 11.0),
("h2", "cms1", "Case study: CMS Medicare payments, registered results"),
("p", "{T:cms} gives macro RMSE on test T2 (unseen hospitals) for the registered runs. The confirmatory hypothesis was not supported: with feature set A, FedPer was worse than FedAvg (+0.0390 "
      "[+0.0222, +0.0562], all five seeds), the opposite of the prediction. When the global model was told the state (A_state) the gap shrank to +0.0098 [\u22120.0039, +0.0239], consistent with personalisation "
      "partly substituting for knowing the state, although as H1 failed this is interpretive only. With set B, which adds log submitted charge, the ranking flipped: FedPer was the best federated method "
      "(\u22120.0338 [\u22120.0686, \u22120.0079] against FedAvg on T2) and the rank correlation of the mechanism ordering between A and B was \u22120.83 (H2 not supported; a weak test with six near-tied "
      "methods). Personalisation therefore helped only where the site-specific relation was present in the features. Local-only training was worse than FedAvg on set A (+0.1438 on T1, +0.1499 on T2; H3 "
      "supported) but better on set B on T1. FedProx, adaptive weighting and the agent policy tied FedAvg within 0.001; FedProx's +0.0005, about 0.05% in relative terms, is flagged supported only because "
      "the paired design gives very narrow intervals and is negligible in size. SCAFFOLD failed on A_state (pooled R\u00b2 between \u22121.07 and \u22121.23, macro RMSE about 0.91) without producing "
      "non-finite weights, for a reason that was not investigated; it did not fail on A or B."),
("tab", "cms", "CMS case study, registered runs: macro RMSE on test T2, unseen hospitals (log payment; mean \u00b1 SD over five seeds; lower is better).",
    ["Method", "Set A", "Set A_state", "Set B"],
    [["Per-DRG lookup (no learning)", "0.2817 \u00b1 0.0072", "0.2817 \u00b1 0.0072", "0.2817 \u00b1 0.0072"],
     ["Local-only", "0.4495 \u00b1 0.0163", "0.4423 \u00b1 0.0156", "0.3092 \u00b1 0.0097"],
     ["Centralised", "0.2812 \u00b1 0.0077", "0.2571 \u00b1 0.0083", "0.2360 \u00b1 0.0081"],
     ["FedAvg", "0.2996 \u00b1 0.0053", "0.3249 \u00b1 0.0130", "0.3258 \u00b1 0.0052"],
     ["FedProx", "0.3000 \u00b1 0.0054", "0.3253 \u00b1 0.0130", "0.3262 \u00b1 0.0051"],
     ["Adaptive weighting", "0.2990 \u00b1 0.0053", "0.3247 \u00b1 0.0126", "0.3270 \u00b1 0.0054"],
     ["Agent policy", "0.2999 \u00b1 0.0064", "0.3247 \u00b1 0.0126", "0.3258 \u00b1 0.0049"],
     ["FedPer", "0.3386 \u00b1 0.0151", "0.3348 \u00b1 0.0173", "0.2920 \u00b1 0.0088"],
     ["SCAFFOLD", "0.3034 \u00b1 0.0097", "0.9097 \u00b1 0.3234", "0.3160 \u00b1 0.0033"]],
    [4.9, 3.7, 3.7, 3.6], 9.5),
("p", "The most sobering result concerns informativeness (H5). On set A a per-DRG lookup that learns nothing matched the centralised network on T1 (macro RMSE 0.3003 against 0.2995, difference "
      "\u22120.0008 [\u22120.0046, +0.0033]) and beat every federated mechanism by 0.020 to 0.051, because set A carries almost no signal beyond the DRG. On set B only the centralised network and FedPer beat the "
      "lookup. Errors on the 2024 rows (T3) differed from those on held-out 2023 rows (T1) by at most 0.014 for any method, so temporal drift is small beside the differences between methods. As in the brain study, "
      "the supported differences among the near-tied mechanisms are tiny and the interesting results are the failures and the reversals."),
("h2", "cms2", "Case study: effect of the training budget (exploratory)"),
("p", "A post-hoc observation motivated an exploratory check that was not pre-registered and is reported as such. The registered learning rate had been chosen on the centralised model, where validation "
      "loss was nearly flat across the grid, and averaging makes far fewer effective optimiser steps than 60 centralised epochs (a rough count gives about 2,700 against 120,000). The registered comparison "
      "therefore favoured centralised training, and \u201cFedAvg is worse than the lookup\u201d could reflect optimisation budget rather than the federated setting. The check re-ran FedAvg, FedPer, SCAFFOLD and "
      "centralised training with a learning rate and number of rounds chosen per method on local validation rows, never on test rows, for five seeds ({T:budget}, {F:cms})."),
("tab", "budget", "CMS case study, exploratory budget check: macro RMSE on test T1 at the registered setting and tuned per method (mean \u00b1 SD over five seeds).",
    ["Method", "A registered", "A tuned", "B registered", "B tuned"],
    [["Per-DRG lookup", "0.3003 \u00b1 0.0053", "\u2014", "0.3003 \u00b1 0.0053", "\u2014"],
     ["Centralised", "0.2995 \u00b1 0.0058", "same", "0.2416 \u00b1 0.0024", "same"],
     ["FedAvg", "0.3204 \u00b1 0.0050", "0.2999 \u00b1 0.0046", "0.3277 \u00b1 0.0026", "0.2431 \u00b1 0.0036"],
     ["FedPer", "0.3510 \u00b1 0.0047", "0.2607 \u00b1 0.0037", "0.2707 \u00b1 0.0025", "0.1841 \u00b1 0.0027"],
     ["SCAFFOLD", "0.3231 \u00b1 0.0041", "0.3088 \u00b1 0.0228", "0.3189 \u00b1 0.0044", "0.2413 \u00b1 0.0036"]],
    [3.6, 3.1, 3.1, 3.1, 3.0], 9.5),
("fig", "cms", "fig_cms_budget.png", "CMS case study: macro RMSE on T1 at the registered setting (open) and tuned per method (filled); error bars are SD over five seeds.", 11.5, "FIG2"),
("p", "Tuning improved FedAvg by about 0.02 log units on set A and 0.085 on set B. Tuned FedAvg then matched tuned centralised training (A +0.0004 [\u22120.0018, +0.0024], B +0.0015 [\u22120.0037, +0.0069] on T1), "
      "tied the lookup on set A (\u22120.0004 [\u22120.0029, +0.0024]) and beat it on set B (\u22120.0572 [\u22120.0705, \u22120.0432]). The registered FedPer deficit did not survive: tuned FedPer beat tuned FedAvg on every "
      "set and test (A, T1: \u22120.0391 [\u22120.0513, \u22120.0280]; B, T1: \u22120.0590 [\u22120.0843, \u22120.0408]; all five seeds), so the registered result (+0.0306 on A, T1) was an artefact of FedPer being "
      "under-trained at lr 0.01 and 30 rounds (tuned: lr 0.03 and 300 rounds). Local-only training no longer beat FedAvg on set B (+0.0370 on T1), and tuned SCAFFOLD was not reliably different from tuned FedAvg. "
      "Caveats: the tuning split's rows can overlap other splits' test rows (two scalars per method, so the effect should be small but is not zero); FedProx, adaptive weighting and the agent policy were not re-tuned "
      "because they tied FedAvg in the registered runs; A_state, where SCAFFOLD failed, was not re-run; and seeds vary initialisation and batch order within one split family. Both sets of numbers are kept. The registered "
      "results stand as registered, and the conclusions that depended on the budget (FedPer worse on set A, FedAvg below the lookup) are marked as budget-dependent."),
("h2", "disc", "Discussion"),
("p", "{T:summary} collects the results and the main reason each should not be over-read. Taken together they support a modest claim: federation costs little accuracy here, "
      "and the choice among the stable mechanisms cannot be settled with three seeds. Two negative results show that mechanism choice can matter: SCAFFOLD failed outright on this severely "
      "non-IID partition, and confound-aware weighting reproducibly lost about four points. The first-seed findings that FedProx was best and that adaptive weighting helped did not survive "
      "repetition and are withdrawn. Against the literature, the work extends Borazjani et al. (2024) with an explicit backbone-selection step and a confound-targeted weighting rule, "
      "extends Mastoi et al. (2025) by comparing federated and centralized explanations on the same cohort, and finds a privacy cost whose direction agrees with Adnan et al. (2024), "
      "though not necessarily its magnitude. The seed-repetition result echoes the concern in Section {S:rw_med} that single-run comparisons of aggregation rules are unreliable."),
("p", "The CMS case study cuts two ways for the brain results. It agrees that no mechanism wins uniformly: FedPer was worse than FedAvg on set A and better on set B, so what separates the mechanisms is whether the "
      "site-specific relation is in the features, not an inherent ranking. More importantly, a registered conclusion reversed once each method was tuned. The brain comparison used one learning rate for all mechanisms "
      "(AdamW at 10\u207b\u2075, and plain SGD at 10\u207b\u00b3 for SCAFFOLD) and was not tuned per mechanism, so the near-tie among the four stable mechanisms and the SCAFFOLD failure hold at that setting; whether a tuned "
      "SCAFFOLD or FedPer would separate from FedAvg on the brain partition is untested. The case study also shows why every method should be shown against a baseline that needs no training: on set A a lookup table "
      "matched the network, which is the default comparison in the workbench of Section {S:dash}."),
("tab", "summary", "Summary of results and their main limitation.",
    ["Question", "Result", "Main limitation"],
    [["Architecture selection", "BiomedCLIP 89.3%; three others 88.7%; EfficientNet-B4 81.0%; none of 30 \u201cother\u201d scans identified", "256 of 300 scans same-source; winner chosen on this set"],
     ["Mechanisms", "FedAvg, FedProx, adaptive, FedPer tied (92.96\u201393.45%); confound-aware 89.27%; SCAFFOLD diverged", "Three seeds cannot rank the tied mechanisms; SCAFFOLD on a different optimizer"],
     ["RQ1", "\u0394AUC \u22120.0020 to \u22120.0058 for the five that trained", "Comparator selected on the same set"],
     ["RQ2", "Mean IoU 0.058 federated vs 0.002 centralized (51 patients)", "One checkpoint per model; confidence confound; low in absolute terms"],
     ["RQ3", "28\u201342% under DP-SGD vs 85% without, three rounds", "One run per \u03b5; \u03b5 = 8 undercounted; ordering not interpretable"],
     ["CMS case study", "No uniform winner; registered FedPer deficit on set A reversed after per-method tuning; a lookup matched the network on set A", "Public aggregated data, no privacy; tuning exploratory; one model family"]],
    [3.2, 7.1, 5.6], 9),
("p", "The study also sits next to results from the wider six-pathway production system that must not be read as federated findings. On breast mammography, an RSNA-trained retrain "
      "was evaluated against pre-registered gates in December 2026: pooled out-of-fold AUC 0.81 (lower bound 0.787, gate 0.80) but only 0.64 and 0.69 when trained on one RSNA site and "
      "tested on the other (gate 0.75), and no improvement over the deployed model on CDD-CESM (0.61 against 0.68); it was not promoted. An earlier external figure of 0.799 on CMMD "
      "was withdrawn because CMMD was a training source. On brain, the glioma segmentation model holds up externally (Dice 0.863) but the deployed tumour-versus-normal classifier "
      "flagged 22.0% of 150 tumour-free FLAIR scans and 41.7% of white-matter-lesion scans, and a metastasis segmenter found 75.6% of lesions overall but only 32.1% of those under 100 mm\u00b3 "
      "on an external cohort. These results indicate that generalisation is pathway-dependent and, for breast, unsolved; whether the mechanism ranking here carries to a pathway with a "
      "documented generalisation gap is untested."),
("p", "Limitations. Three seeds give only a coarse variance estimate and can show that the first-seed ranking failed but not that small differences exist. RQ2 rests on 51 patients from one "
      "cohort, one checkpoint per model and a confidence confound; RQ3 is single-run per epsilon. The 300-scan and 1,994-image sets are mostly same-source, so no result is external validation "
      "except the 44 BraTS-Africa scans and the RQ2 cohort, and the identical files between clients and in the 2D evaluation images make the 2D accuracies probably optimistic. The confound-aware probe tests one scoring rule, not confound-aware weighting in general. The brain mechanisms were not tuned per method, and the CMS data are public and aggregated, with no privacy mechanism and in-process training. The selected architecture has no capacity "
      "to recognise a scan outside its four classes (Section {S:e1}). Institutional separation is simulated from public data rather than run across live sites, as is standard in FL research."),

("h1", "concl", "Conclusion and Future Work"),
("p", "The report set out to compare federated mechanisms on a real, severely non-IID brain-MRI partition and to answer three research questions. A leakage-checked selection chose BiomedCLIP, "
      "which was trained across eight clients with six mechanisms and three seeds each. For RQ1, every mechanism that trained loses 0.20\u20130.58 AUC points against the centralized model, "
      "and FedAvg, FedProx, FedPer and adaptive weighting cannot be ranked; SCAFFOLD diverged and confound-aware weighting reproducibly cost about four accuracy points because its score penalises "
      "class diversity. For RQ2, federated explanations overlapped radiologist masks about 24 times more than centralized ones (mean IoU 0.058 against 0.002), a relative gain from a single "
      "checkpoint that is still low in absolute terms. For RQ3, DP-SGD cost 43\u201357 accuracy points at a three-round budget, with the shape of the curve unresolved. Each question therefore has a measured answer; "
      "those to RQ2 and RQ3 are limited by single runs, and no claim of clinical readiness is made."),
("p", "The pre-registered CMS case study, run through the fedplug layer on 51 state clients, adds that the mechanisms do not rank the same way across tasks: FedPer lost to FedAvg when the site-specific signal was absent "
      "from the features and won when it was present, a per-DRG lookup matched the network on the weak feature set, and the one confirmatory hypothesis (FedPer better than FedAvg on unseen hospitals) was not "
      "supported until each method was tuned, when it reversed. The practical lesson is that federated comparisons should be repeated over seeds, shown against a no-training baseline and re-run with a tuned budget before "
      "a mechanism is ranked."),
("p", "Five extensions follow from the limitations. First, repeat the privacy sweep with several seeds per epsilon and a longer budget, to learn whether the non-monotonic ordering is "
      "variance or a real effect. Second, replace the confound probe by a chance-corrected, held-out score (probe accuracy above the majority-class baseline, evaluated on unseen images), "
      "optionally with declared client metadata such as scanner type, and test whether it separates genuine shortcuts from legitimate heterogeneity. Third, re-run the brain comparison with a learning rate tuned per mechanism, "
      "as the CMS check did, with a matched-optimiser control for SCAFFOLD. Fourth, repeat the protocol on the breast "
      "pathway, where held-out performance is weak, to test the pre-registered hypothesis that pathways with a large single-site generalisation gap gain more from federation; this needs new, "
      "domain-diverse training data and a new pre-registration. Fifth, run a prospective deployment across physically separate sites, which would expose operational and network issues "
      "that simulation cannot. Potential commercial relevance lies in giving hospitals evidence of what "
      "federation does and does not cost before they commit to it; that value depends on the negative results above being taken as seriously as the positive ones."),
("ref",),
]

REFS = [
"Abadi, M., Chu, A., Goodfellow, I., McMahan, H.B., Mironov, I., Talwar, K. and Zhang, L. (2016) 'Deep learning with differential privacy', in Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security. New York: ACM, pp. 308\u2013318.",
"Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M. and Kim, B. (2018) 'Sanity checks for saliency maps', in Advances in Neural Information Processing Systems, 31. Curran Associates, pp. 9505\u20139515.",
"Adnan, M., Kalra, S., Cresswell, J.C., Taylor, G.W. and Tizhoosh, H.R. (2024) 'Federated learning and differential privacy for medical image analysis', Scientific Reports, 14(1), pp. 1\u201314.",
"Arivazhagan, M.G., Aggarwal, V., Singh, A.K. and Choudhary, S. (2019) Federated learning with personalization layers. arXiv:1912.00818.",
"Blanchard, P., El Mhamdi, E.M., Guerraoui, R. and Stainer, J. (2017) 'Machine learning with adversaries: Byzantine tolerant gradient descent', in Advances in Neural Information Processing Systems, 30. Curran Associates, pp. 119\u2013129.",
"Borazjani, S., Haghshenas, H., Alamdari, A., Kalra, S. and Martel, A.L. (2024) 'Multi-modal federated learning for cancer staging over non-IID datasets with unbalanced modalities', IEEE Transactions on Medical Imaging, 43(8), pp. 2491\u20132502.",
"Centers for Medicare & Medicaid Services (n.d.) Medicare Inpatient Hospitals - by Provider and Service. Available at: https://data.cms.gov (Accessed: 23 November 2026).",
"Dayan, I. et al. (2021) 'Federated learning for predicting clinical outcomes in patients with COVID-19', Nature Medicine, 27(10), pp. 1735\u20131743.",
"DeGrave, A.J., Janizek, J.D. and Lee, S.-I. (2021) 'AI for radiographic COVID-19 detection selects shortcuts over signal', Nature Machine Intelligence, 3(7), pp. 610\u2013619.",
"Dwork, C. and Roth, A. (2014) 'The algorithmic foundations of differential privacy', Foundations and Trends in Theoretical Computer Science, 9(3\u20134), pp. 211\u2013407.",
"Esteva, A., Kuprel, B., Novoa, R.A., Ko, J., Swetter, S.M., Blau, H.M. and Thrun, S. (2017) 'Dermatologist-level classification of skin cancer with deep neural networks', Nature, 542(7639), pp. 115\u2013118.",
"European Parliament (2024) EU Artificial Intelligence Act (Regulation (EU) 2024/1689). Brussels: European Union.",
"Geirhos, R. et al. (2020) 'Shortcut learning in deep neural networks', Nature Machine Intelligence, 2(11), pp. 665\u2013673.",
"He, K., Zhang, X., Ren, S. and Sun, J. (2016) 'Deep residual learning for image recognition', in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. IEEE, pp. 770\u2013778.",
"Hsu, T.-M.H., Qi, H. and Brown, M. (2019) Measuring the effects of non-identical data distribution for federated visual classification. arXiv:1909.06335.",
"Kairouz, P. et al. (2021) 'Advances and open problems in federated learning', Foundations and Trends in Machine Learning, 14(1\u20132), pp. 1\u2013210.",
"Kaissis, G.A., Makowski, M.R., R\u00fcckert, D. and Braren, R.F. (2020) 'Secure, privacy-preserving and federated machine learning in medical imaging', Nature Machine Intelligence, 2(6), pp. 305\u2013311.",
"Karimireddy, S.P., Kale, S., Mohri, M., Reddi, S., Stich, S. and Suresh, A.T. (2020) 'SCAFFOLD: stochastic controlled averaging for federated learning', in Proceedings of the 37th International Conference on Machine Learning. PMLR, pp. 5132\u20135143.",
"Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A. and Smith, V. (2020) 'Federated optimization in heterogeneous networks', Proceedings of Machine Learning and Systems, 2, pp. 429\u2013450.",
"Litjens, G., Kooi, T., Bejnordi, B.E., Setio, A.A.A., Ciompi, F., Ghafoorian, M., van der Laak, J.A.W.M., van Ginneken, B. and S\u00e1nchez, C.I. (2017) 'A survey on deep learning in medical image analysis', Medical Image Analysis, 42, pp. 60\u201388.",
"Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T. and Xie, S. (2022) 'A ConvNet for the 2020s', in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. IEEE, pp. 11976\u201311986.",
"Loshchilov, I. and Hutter, F. (2019) 'Decoupled weight decay regularization', in International Conference on Learning Representations.",
"Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', in Advances in Neural Information Processing Systems, 30. Curran Associates, pp. 4765\u20134774.",
"Mastoi, Q., Latif, S., Brohi, S., Ahmad, J., Alqhatani, A., Alshehri, M.S., Al Mazroa, A. and Ullah, R. (2025) 'Explainable AI in medical imaging: an interpretable and collaborative federated learning model for brain tumor classification', Frontiers in Oncology, 15, p. 1535478.",
"McMahan, H.B., Moore, E., Ramage, D., Hampson, S. and Aguera y Arcas, B. (2017) 'Communication-efficient learning of deep networks from decentralized data', in Proceedings of the 20th International Conference on Artificial Intelligence and Statistics. PMLR, pp. 1273\u20131282.",
"Menze, B.H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J. et al. (2015) 'The multimodal brain tumor image segmentation benchmark (BraTS)', IEEE Transactions on Medical Imaging, 34(10), pp. 1993\u20132024.",
"Nosek, B.A., Ebersole, C.R., DeHaven, A.C. and Mellor, D.T. (2018) 'The preregistration revolution', Proceedings of the National Academy of Sciences, 115(11), pp. 2600\u20132606.",
"Pati, S., Baid, U., Edwards, B., Sheller, M., Wang, S.-H., Reina, G.A. et al. (2022) 'Federated learning enables big data for rare cancer boundary detection', Nature Communications, 13(1), p. 7346.",
"Reddi, S.J. et al. (2021) 'Adaptive federated optimization', in International Conference on Learning Representations.",
"Rieke, N. et al. (2020) 'The future of digital health with federated learning', npj Digital Medicine, 3, p. 119.",
"Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', Nature Machine Intelligence, 1(5), pp. 206\u2013215.",
"Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2017) 'Grad-CAM: visual explanations from deep networks via gradient-based localization', in Proceedings of the IEEE International Conference on Computer Vision. IEEE, pp. 618\u2013626.",
"Sheller, M.J., Edwards, B., Reina, G.A., Martin, J., Pati, S., Kotrotsou, A. et al. (2020) 'Federated learning in medicine: facilitating multi-institutional collaborations without sharing patient data', Scientific Reports, 10(1), p. 12598.",
"Sung, H., Ferlay, J., Siegel, R.L., Laversanne, M., Soerjomataram, I., Jemal, A. and Bray, F. (2021) 'Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries', CA: A Cancer Journal for Clinicians, 71(3), pp. 209\u2013249.",
"Tan, M. and Le, Q. (2019) 'EfficientNet: rethinking model scaling for convolutional neural networks', in Proceedings of the 36th International Conference on Machine Learning. PMLR, pp. 6105\u20136114.",
"Truhn, D., Tayebi Arasteh, S., Saldanha, O.L., M\u00fcller-Franzes, G., Khader, F., Quirke, P. et al. (2024) 'Encrypted federated learning for secure decentralized collaboration in cancer image analysis', Medical Image Analysis, 92, p. 103059.",
"Yousefpour, A. et al. (2021) Opacus: user-friendly differential privacy library in PyTorch. arXiv:2109.12298.",
"Zeiler, M.D. and Fergus, R. (2014) 'Visualizing and understanding convolutional networks', in Proceedings of the European Conference on Computer Vision. Springer, pp. 818\u2013833.",
"Zhang, S. et al. (2023) BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image\u2013text pairs. arXiv:2303.00915.",
"Zhao, Y., Li, M., Lai, L., Suda, N., Civin, D. and Chandra, V. (2018) Federated learning with non-IID data. arXiv:1806.00582.",
]
