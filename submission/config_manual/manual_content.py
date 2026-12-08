# -*- coding: utf-8 -*-
"""Text of the Configuration Manual as data. Item types:
("h1", key, text) ("h2", key, text) ("p", text) ("code", text) ("tab", key, caption, header, rows, widths_cm, font_pt)
("fig", key, absolute_path, caption, width_cm)   ("note", text)
Tokens {S:key} {T:key} {F:key} are resolved at build time. Every command here was run on the test machine on 2026-12-08 unless Section 11 says otherwise."""
import os
R = r"D:\from desktop\thesis-federated-learning"
SHOTS = os.path.join(R, "viz", "shots")
WB = os.path.join(R, "submission", "config_manual")

TITLE = "Explainable Federated Learning for Multi-Cancer Detection: A Cross-Modality Medical Imaging Framework"

BODY = [
("h1", "intro", "Introduction"),
("p", "This manual explains how to install, run and check the artefact that accompanies the research report. It is written for a reader who wants to verify a number in the report, open one of the dashboards, or repeat an experiment on their own machine. "
      "All commands are PowerShell commands run from the root folder of the artefact (the folder that contains requirements-core.txt); paths are relative to that folder unless stated."),
("p", "The artefact has five parts. The first is the brain-MRI federated-learning harness (folder fl): eight hospital clients, six aggregation mechanisms, a differential-privacy sweep and an explanation-fidelity test. "
      "The second is fedplug (folder fedplug), a model-agnostic layer that runs the same mechanisms on any model and any tabular data. The third is the CMS Medicare payment case study (folder cms), which uses fedplug on public data. "
      "The fourth is a pair of dashboards for the brain experiments: a replay of the logged runs (folder viz) and a live demonstration with one server and eight hospital processes (folder live). "
      "The fifth is the fedplug workbench (folder workbench), a local web application that runs the mechanisms on data the user uploads and writes a verdict. The CMS dashboard referred to in the report is a static export of the verdict page this workbench writes for its CMS example; the workbench itself runs on the reader's machine."),
("h2", "levels", "What can be reproduced, and what it needs"),
("p", "Reproduction is described in three levels because the brain-image data are too large and too restricted to ship with the artefact. Level 0 needs only Python and re-derives every number in the report from the stored result files. "
      "Level 1 adds a download of public CMS data and re-runs the CMS study and the dashboards. Level 2 repeats the brain-MRI training and needs a GPU and the image collections; it is documented here but cannot be executed from the package alone. "
      "{T:levels} lists the levels with the times measured on the test machine ({S:sys})."),
("tab", "levels", "Reproduction levels, what each needs, and measured time on the test machine.",
    ["Level", "What you can do", "Needs", "Time"],
    [["0", "Recompute the statistics; audit 156 figures in the thesis against the result files; rebuild the replay dashboard; re-run the CMS analyses from the stored results; run the unit tests",
      "Python 3.11 and requirements-core.txt. No GPU, no data download", "Analyses under 20 s; tests about 1 min"],
     ["1", "Re-run the CMS study (3 feature sets x 5 seeds) and the exploratory budget check; run the live demonstration and the workbench; run the fedplug examples",
      "Level 0, plus internet access to download the public CMS files", "CMS study about 50 min; budget check about 29 min; demo and workbench: seconds"],
     ["2", "Re-train the brain mechanisms, the DP sweep, and score the checkpoints for RQ1, RQ2 and RQ3",
      "requirements-brain.txt, an NVIDIA GPU (8 GB on the test machine), and the image collections of {S:brain} (not distributed)",
      "About 3 to 4 h per 15-round run; DP arms are 4 to 8 times slower per round"]],
    [1.2, 6.3, 5.0, 3.4], 9),
("p", "Every round-by-round history, AUC table, explanation-fidelity result and privacy-sweep result produced at Level 2 is stored in the package (fl/history, fl/rq2_results.json, data/rq1_results_multiseed.json). "
      "For that reason the figures in the report can be audited at Level 0 without repeating the training."),

("h1", "sys", "System requirements"),
("p", "{T:sys} gives the configuration on which all reported results were produced and on which this manual was checked. The Python code is portable, but the launchers (.bat, .ps1) and the overnight orchestration scripts (.sh, which need Git Bash) were only used on Windows; "
      "no other operating system was tested."),
("tab", "sys", "Test machine and software versions.",
    ["Item", "Version or value"],
    [["Operating system", "Windows 11 Home (build 10.0.26300)"],
     ["GPU (Level 2 only)", "NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB; driver 621.47; CUDA 12.6 runtime in the PyTorch wheel"],
     ["Python", "3.11.9 (64-bit)"],
     ["PyTorch, torchvision", "2.10.0+cu126, 0.25.0+cu126 (Level 2 only)"],
     ["open_clip_torch, Opacus, nibabel", "3.3.0, 1.6.0, 5.4.2 (Level 2 only)"],
     ["NumPy, pandas, SciPy, scikit-learn", "1.26.4, 2.2.3, 1.15.2, 1.7.2"],
     ["FastAPI, Uvicorn, pytest", "0.138.2, 0.49.0, 9.0.3"],
     ["Docker (optional, live demo)", "Docker 29.9.2"],
     ["Browser", "Any current browser; the dashboards are plain HTML and JavaScript with no external libraries or network calls"]],
    [5.6, 10.3], 9.5),

("h1", "pack", "Package contents"),
("p", "{T:pack} maps each folder to the part of the report it supports. Files that are large or restricted (images, model checkpoints, raw CMS downloads) are not in the package; {S:data} says where each comes from."),
("tab", "pack", "Folders and the main files in each.",
    ["Folder or file", "Contents", "Report section"],
    [["fl/", "Brain harness: data.py, model.py, local_train.py, scaffold.py, run_experiment.py (FedAvg, FedProx, SCAFFOLD, FedPer), run_phase3.py (adaptive, confound-aware, agent policy), run_rq3.py and dp_local_train.py (DP-SGD), rq2_explainability.py; history/ holds the 25 round logs; brain_model/ holds the model definition", "3, 4, 6"],
     ["data/", "Client partition (partition_clients.py, clients/*.csv), evaluation-set manifest, scoring scripts (score_300_fl.py), compute_rq1_multiseed.py and the result files; check_client_overlap.py", "3, 6"],
     ["fedplug/", "The plug-in layer (strategies.py, client.py, core.py, adapters/), DESIGN.md, examples/ and tests/", "4.4"],
     ["cms/", "PREREGISTRATION.md, DEVIATIONS.md, EXPLORATORY_BUDGET.md; download_cms.py, prepare_cms.py, run_cms.py, analyze_cms.py, budget_check.py, analyze_budget.py; results/ and results_budget/. The package also holds cms_data/prepared/data_card.json (the data description the analysis scripts read); the data files themselves are downloaded, see {S:cmsdata}", "3.6, 6.8, 6.9"],
     ["viz/", "build_replay_dashboard.py and the built replay_dashboard.html (self-contained, 369 KB)", "5.1"],
     ["live/", "Live demonstration: server.py, hospital.py, fl_core.py, dashboard.html, Dockerfile, docker-compose.yml, run_local.py, test_live.py", "5.1"],
     ["workbench/", "The fedplug workbench: server.py, wb/, static/, tests/, README.md", "5.1"],
     ["tests/", "Two tests for the brain harness (split determinism, privacy-accountant resume)", "3.4"],
     ["submission/", "Report and manual build sources (report/: content.py, build_report.py, stats_tests.py, stats_results.json)", "all"],
     ["writing/", "The long thesis draft; audit_v2_numbers.py checks it against the result files. In the zip on Moodle only, not in the public repository", "all"],
     ["START_DEMO.bat, STOP_DEMO.bat, OPEN_REPLAY.bat", "One-click launchers for the live demonstration and the replay dashboard", "5.1"],
     ["requirements-core.txt, requirements-brain.txt", "Pinned package versions for Levels 0 and 1, and for Level 2", "-"]],
    [3.6, 10.6, 1.7], 9),
("tab", "links", "Where the artefact and the two dashboards are published.",
    ["Item", "Link or location"],
    [["Artefact package (code, results, this manual)", ("link", "LINK_REPO")],
     ["Replay dashboard (brain experiments)", ("link", "LINK_REPLAY")],
     ["CMS dashboard: exported verdict page of the fedplug workbench on the CMS example (static page of one tuned run; the live workbench runs locally)", ("link", "LINK_CMS")],
     ["Replay dashboard inside the package", "viz/replay_dashboard.html (open it in a browser, or run OPEN_REPLAY.bat)"],
     ["Workbench inside the package", "python workbench/server.py, then open the printed address ({S:wb})"]],
    [6.4, 9.5], 9.5),

("h1", "install", "Installation"),
("h2", "env", "Python environment (Levels 0 and 1)"),
("p", "Install Python 3.11, open PowerShell in the artefact folder and create an isolated environment. The pinned versions are those on the test machine."),
("code", "py -3.11 -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip\npython -m pip install -r requirements-core.txt"),
("p", "This environment was checked on 2026-12-08 by building it from an empty folder with exactly these commands and then running the Level 0 steps of {S:level0} and the unit tests of {S:tests} in it; the results are in {T:tests}. "
      "That check found that the workbench tests also need the package httpx2, which is now in requirements-core.txt."),
("h2", "gpu", "GPU components (Level 2 only)"),
("code", "python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126\npython -m pip install -r requirements-brain.txt"),
("p", "BiomedCLIP weights are downloaded from the Hugging Face hub the first time the model is built (microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), so Level 2 needs internet access once."),
("h2", "docker", "Docker (optional)"),
("p", "The live demonstration can run as nine containers (one server, eight hospitals) if Docker Desktop is installed and running. Without Docker the same code runs as ordinary processes ({S:live}), so Docker is never required."),

("h1", "data", "Data"),
("h2", "brain", "Brain-MRI collections (Level 2)"),
("p", "The brain experiments use eight federated clients built from nine public collections, listed in {T:src}. The images are not part of the package: the 3D collections total hundreds of gigabytes and each collection has its own terms of use. "
      "Each collection must be obtained from its own page and converted with the extraction scripts named in {T:src}. The client files in data/clients/*.csv list, for every training image, its relative path, class, source and (where it exists) patient identifier, so the partition itself can be inspected without the images."),
("tab", "src", "Source collections of the eight federated clients.",
    ["Client (images)", "Collection", "Where it is obtained"],
    [["kaggle_nickparvar (5,600)", "Brain Tumor MRI Dataset (Nickparvar, 2021), the training folder", "Kaggle: masoudnickparvar/brain-tumor-mri-dataset"],
     ["kaggle_sartaj_br35h (4,370)", "Brain Tumor Classification (MRI) (Bhuvaji et al., 2020) with the no-tumour images of Br35H (Hamada, 2020)", "GitHub: sartajbhuvaji/brain-tumor-classification-dataset; Kaggle: ahmedhamada0/brain-tumor-detection"],
     ["cheng_figshare (3,064)", "Brain tumor dataset (Cheng, 2017), 233 patients, T1 contrast-enhanced", "figshare, DOI 10.6084/m9.figshare.1512427"],
     ["utsw_glioma (5,000)", "University of Texas Southwestern Glioma Dataset: MRI, molecular markers and segmentations (625 patients)", "Data descriptor from UT Southwestern; the hosting page was not recorded (the download folder was named PKG - UTSW-Glioma)"],
     ["openneuro_eu_gbm (2,525)", "Glioblastoma MRI collection in BIDS format, 363 patients (folder openneuro_gbm_eu)", "OpenNeuro; the accession number was not recorded when the files were downloaded"],
     ["upenn_gbm_train (2,403)", "UPenn-GBM (Bakas and Davatzikos, 2021), 307 training patients", "The Cancer Imaging Archive, DOI 10.7937/TCIA.709X-DN49"],
     ["remind_glioma (313)", "ReMIND: the Brain Resection Multimodal Imaging Database (Juvekar et al., 2024), 82 patients", "The Cancer Imaging Archive, DOI 10.7937/3RAG-D070"],
     ["aomic_notumor (5,824)", "AOMIC-ID1000, healthy volunteers (Snoek et al., 2021), 728 subjects", "OpenNeuro ds003097"]],
    [3.7, 7.0, 5.2], 8.5),
("p", "The 3D collections are turned into 2D slices by two scripts kept with the image folder (extract_3d_slices.py and extract_aomic_notumor.py, which write the manifests manifest_train_from3d.csv and manifest_train_notumor_from3d.csv); "
      "data/partition_clients.py then splits the manifests into the eight client files. The evaluation sets are the 300-scan set (data/build_eval_300.py; manifest data/eval_300_manifest.json), "
      "the 1,994-image round-tracking set (manifest_test_2d.csv) and the 51 BraTS-Africa patients with radiologist masks used for RQ2 (Adewole et al., 2023). Table B2 of the thesis lists the independence of each evaluation set from the training sources."),
("h2", "overlap", "A provenance check on the three 2D clients"),
("p", "The Kaggle brain-tumour set of Nickparvar describes itself as a combination of the figshare set of Cheng et al., the Sartaj set and Br35H. Three of the eight clients are built from these sources, so they may hold the same files. "
      "The script data/check_client_overlap.py compares every image by file hash (exact duplicates) and by a perceptual difference hash with a Hamming distance of at most 4 (near duplicates, an upper bound that was not confirmed visually). "
      "Its output is stored in data/client_overlap_check.json and summarised in {T:overlap}. The result is a limitation of the data partition and is discussed with the numbers."),
("OVERLAP_TEXT",),
("OVERLAP_TABLE",),
("h2", "cmsdata", "CMS Medicare data (Level 1)"),
("p", "The CMS study uses the public file Medicare Inpatient Hospitals by Provider and Service from data.cms.gov (CMS, n.d.), for the data years 2019 (public reference), 2023 (training and validation) and 2024 (temporal test). No login is needed. Two scripts fetch and prepare it:"),
("code", "python cms\\download_cms.py\npython cms\\prepare_cms.py"),
("p", "download_cms.py reads the catalogue at data.cms.gov, saves each year's CSV under cms_data/raw and records its size and SHA-256 in cms_data/raw/manifest.json; a file that is already complete is skipped, so the command can be repeated after an interruption. "
      "prepare_cms.py fits the shared preprocessing on the 2019 reference year only (the vocabulary of the 200 most frequent diagnosis-related groups, the scalers, the state and rurality vocabularies) and writes cms_data/prepared (about 158 MB with the raw files). "
      "The downloaded CSVs are only ever read as text."),

("h1", "brainrun", "Running the brain experiments (Level 2)"),
("p", "This section records the commands behind the reported brain results. It cannot be executed without the images and a GPU. The scripts contain absolute paths from the machine on which the runs were made; before running anything, change the constants below to the local locations."),
("tab", "paths", "Path constants to change before a Level 2 run.",
    ["File", "Constant", "Should point to"],
    [["fl/data.py", "RA_EXP_2", "The folder that holds the normalised 2D images and the manifests (called ra exp 2 on the test machine)"],
     ["fl/model.py", "BRAIN_DIR", "The folder that holds the model definition: fl/brain_model in the package"],
     ["data/*.py scoring scripts", "image and manifest folders at the top of each script", "The local copies of the evaluation images (data/eval_300) and the BraTS-Africa data"]],
    [3.6, 4.2, 8.1], 9),
("h2", "settings", "Training settings"),
("tab", "settings", "Training settings of the federated experiments (the thesis Table B1).",
    ["Setting", "Value"],
    [["Model", "BiomedCLIP ViT-B/16 visual encoder plus a four-class linear head, 224 x 224 input, initialised from the pretrained BiomedCLIP weights (not from the centralised model)"],
     ["Local optimiser", "AdamW, learning rate 1e-5, batch size 16, one local epoch per round; SCAFFOLD uses plain SGD, learning rate 1e-3, no momentum"],
     ["Rounds", "15 for the mechanism comparison and the weighting ablations; 3 for the differential-privacy sweep"],
     ["FedProx", "proximal coefficient mu = 0.01"],
     ["Adaptive weighting", "client weight = image count x max(local validation accuracy, 0.05)"],
     ["Confound-aware weighting", "logistic-regression probe on 300 images using file size, aspect ratio and JPEG recompression ratio; weight = image count x max(0.2, 1 - probe accuracy); single-class clients keep a factor of 1.0"],
     ["Differential privacy", "Opacus around the FedProx local step; per-sample clipping at norm 1.0; delta = 1e-5; target epsilon 1, 3, 8 and none; logical batch 16, physical batches of at most 4"],
     ["Seeds", "three per mechanism (RQ1, mechanism comparison, ablations); one run for the explanation comparison and for each privacy budget. The client split is fixed (seed 42); seeds change weight initialisation and batch order"],
     ["Evaluation sets", "1,994 held-out 2D images scored after every round; the 300-scan set for RQ1; 51 BraTS-Africa patients for RQ2"]],
    [3.9, 12.0], 9),
("h2", "commands", "Commands"),
("p", "Run these from the fl folder with the GPU environment active. Every script writes a checkpoint after each round and continues from it if it is started again with the same tag, so an interrupted run is resumed by repeating its command."),
("code", "cd fl\n# FedAvg, FedProx, SCAFFOLD, FedPer (seed 1; tags separate seeds 2 and 3)\npython run_experiment.py --mechanism fedavg --rounds 15\npython run_experiment.py --mechanism fedprox --rounds 15 --proximal_mu 0.01\npython run_experiment.py --mechanism scaffold --rounds 15\npython run_experiment.py --mechanism fedper --rounds 15\n"
         "# Adaptive and confound-aware weighting (built on FedProx)\npython run_phase3.py --variant adaptive --rounds 15\npython run_phase3.py --variant confound --rounds 15\n"
         "# Differential privacy: one run per privacy budget\npython run_rq3.py --epsilon 1\npython run_rq3.py --epsilon 3\npython run_rq3.py --epsilon 8\npython run_rq3.py --epsilon inf\n"
         "# Explanation fidelity (RQ2)\npython rq2_explainability.py"),
("p", "The shell scripts fl/phase2_orchestrate.sh, fl/phase3_orchestrate.sh, fl/rq3_orchestrate.sh and fl/seed_variance_orchestrate.sh chain these runs for unattended execution under Git Bash and retry a run up to five times if it dies; they were used for the reported results. "
      "Seeds 2 and 3 were produced by seed_variance_orchestrate.sh, which starts each run with a different --tag."),
("h2", "outputs", "Where the outputs go"),
("tab", "outputs", "Output files and the report content they support.",
    ["File", "Content", "Used for"],
    [["fl/history/<mechanism>_history.json (and _seed2, _seed3)", "Per-round accuracy, loss and, where relevant, client weights", "Report 6.2, 6.3"],
     ["fl/history/phase3_<variant>_history.json", "Same for adaptive and confound-aware weighting, including the logged confound score per client", "Report 6.4"],
     ["fl/history/rq3_eps<value>_history.json", "Per-round accuracy of the differential-privacy sweep", "Report 6.6"],
     ["fl/rq2_results.json", "Per-patient IoU of the centralised and federated models", "Report 6.5"],
     ["data/rq1_results_multiseed.json", "Macro AUC of every mechanism and seed against the centralised model", "Report 6.7"],
     ["fl/checkpoints/ (not in the package)", "Final and resume checkpoints, about 49 GB", "Scoring step below"]],
    [5.6, 7.3, 3.0], 9),
("p", "To score a federated checkpoint on the 300-scan set and recompute the AUC comparison (RQ1), run the following from the data folder, once per mechanism and seed tag, and then the comparison script:"),
("code", "cd data\npython score_300_fl.py fedavg\npython score_300_fl.py fedavg --seed-tag seed2\npython compute_rq1_multiseed.py"),

("h1", "level0", "Reproducing the numbers without a GPU"),
("p", "These four steps need only requirements-core.txt. Each was run on 2026-12-08, both in the working environment and in a new environment built from the requirements file ({T:tests}), and gave the same outputs (the statistics file differs only in the last digit of some floating-point values)."),
("h2", "audit", "Audit of the thesis figures"),
("code", "python audit_v2_numbers.py"),
("p", "The script recomputes every table and quoted figure of the thesis from the result files and the logs and prints PASS, CHECK or FAIL for each. The expected last line is: 144 PASS, 12 CHECK (matched against CHECKLIST.md text), 0 FAIL, 156 checks. "
      "A CHECK is a figure that comes from a log note rather than a result file, so it is matched against that text and not recomputed."),
("h2", "stats", "Significance tests"),
("code", "python submission\\report\\stats_tests.py"),
("p", "This computes the tests quoted in the report from the same history files: the analysis of variance over the four mechanisms that tie (F = 0.26, p = 0.85), Welch tests of confound-aware weighting against each of them with Holm correction, the exact Mann-Whitney test, "
      "and the paired Wilcoxon, sign and bootstrap tests for RQ2. It writes submission/report/stats_results.json. With three seeds per mechanism the tests have little power, so a non-significant result means that the mechanisms cannot be separated, not that they are equal."),
("h2", "replaybuild", "Replay dashboard and CMS analyses"),
("code", "python viz\\build_replay_dashboard.py\npython cms\\analyze_cms.py\npython cms\\analyze_budget.py"),
("p", "build_replay_dashboard.py rebuilds viz/replay_dashboard.html from fl/history and the RQ1 and RQ3 results; nothing is trained. analyze_cms.py applies the pre-registered analysis (paired bootstrap over states, 10,000 resamples) to cms/results and writes analysis.md and analysis.json; "
      "analyze_budget.py does the same for the exploratory budget check in cms/results_budget. After these commands git reported no change in any tracked file, so the stored analyses are exactly what the scripts produce from the stored run files."),

("h1", "cmsrun", "Running the CMS study (Level 1)"),
("p", "The study is pre-registered in cms/PREREGISTRATION.md, which was committed before any result existed; changes made afterwards are listed in cms/DEVIATIONS.md. It trains a small numpy network (64 hidden units) with 51 state clients, six mechanisms and three feature sets (A, A_state, B) over five seeds, for 30 rounds of two local epochs. "
      "It runs on the CPU. After the data steps of {S:cmsdata}:"),
("code", "python cms\\run_cms.py\npython cms\\analyze_cms.py\n\n# exploratory budget check (design in cms/EXPLORATORY_BUDGET.md)\npython cms\\budget_check.py all\npython cms\\analyze_budget.py"),
("p", "run_cms.py writes one result file per feature set and seed (cms/results/run_<set>_s<seed>.json) and skips any that exist, so it resumes after an interruption; cms/RESUME_CMS_RUNS.bat starts it detached. The options --sets, --seeds and --bench select a subset or time one round. "
      "On the test machine one feature set and seed took about three and a half minutes, so the full study takes about 50 minutes. budget_check.py tunes the learning rate and number of rounds of each method on validation rows only, never on test rows, and is also resumable (about 29 minutes)."),

("h1", "dash", "Dashboards"),
("h2", "replay", "Replay dashboard"),
("p", "The replay dashboard shows the logged brain runs: one page, no server, no network. Open viz/replay_dashboard.html in a browser, or double-click OPEN_REPLAY.bat. Choose a mechanism, press Play or move the round slider, and choose the seed. "
      "{F:replay} shows what appears: the server in the middle, each hospital as a node whose colour is its local loss, line thickness equal to its share of the aggregate, and a table with the share and loss per hospital. "
      "Other tabs show the accuracy of all mechanisms, the SCAFFOLD divergence, the confound-aware weights, the RQ1 AUCs and the privacy sweep. The coordination-agent panel replays the policy in fl/agent_policy.py on the real client sizes and is labelled as simulated in the page."),
("fig", "replay", os.path.join(SHOTS, "fig_replay_fedavg.png"), "Replay dashboard: FedAvg at round 5 of 15, seed 1.", 14.0),
("h2", "live", "Live demonstration"),
("p", "The live demonstration runs the same federation as separate processes that exchange model updates over HTTP: one server and eight hospitals, each generating its own data inside its own process. It is a demonstration of the protocol and of the aggregation rules, not of the thesis accuracies: "
      "the task is a synthetic four-class problem (12 x 12 images, a 144-32-4 network in numpy) that mirrors only the structure of the real partition (which hospital holds which classes, relative sizes, one scanner whose nuisance features track the label). It has no security and no differential privacy, and all processes run on one machine."),
("code", "# without Docker (needs requirements-core.txt only)\ncd live\npython run_local.py --latency-ms 350\n# then open http://localhost:8080/\n\n# with Docker Desktop running\ncd live\ndocker compose up --build\ndocker compose down\n\n# or from the artefact root, one click: START_DEMO.bat (add -Local for no Docker) and STOP_DEMO.bat"),
("p", "On the page, tick one or more mechanisms and press Run selected, or Run all 7. The page shows each hospital as idle, training or uploaded, the global accuracy and loss per round, the bytes each hospital sent (measured from the request bodies), and a privacy ledger that counts raw images sent, which is always zero. "
      "Things worth trying: run all seven and compare the curves; set the learning rate to 0.5 and watch SCAFFOLD become unstable while FedAvg does not; run the agent policy with participation 0.5, in which four hospitals train each round. {F:live} shows the page after a run."),
("fig", "live", os.path.join(SHOTS, "fig_live_network.png"), "Live demonstration with eight hospitals connected (8/8), after a run.", 14.0),
("p", "The unit and end-to-end tests of the demonstration are in live/test_live.py (python test_live.py, 12 tests; the last starts the real server and eight hospital processes on a free port). "
      "The compose file publishes the server on 127.0.0.1 only because the control endpoints have no authentication."),
("h2", "wb", "fedplug workbench (CMS dashboard)"),
("p", "The workbench is a local web application that runs the real fedplug mechanisms on a user's own data and returns a verdict that includes what not to conclude. It is the dashboard used for the CMS case study. Start it from the artefact root:"),
("code", "python workbench\\server.py"),
("p", "The server prints an address of the form http://127.0.0.1:8765/#<token> and listens on 127.0.0.1 only. Open exactly that address: every request needs the per-launch token, so the page works from that link and from no other. Stop the server with Ctrl+C. "
      "Uploads are written to workbench/sessions (not tracked by git) and the button Delete my data removes them. The steps are:"),
("p", "The static page linked from the report was written without the browser by python workbench\make_example_report.py --fair --rounds 30 --seeds 3 (about 11 minutes; without --fair it uses quick mode and takes about 22 seconds). It needs the CMS download of {S:cmsdata}."),
("p", "Step 1, add data. Drop one CSV per site, or one CSV with a column that names the site, optionally with a starting-weights .npz file; or press one of the three examples. CMS Medicare inpatient payments needs the files of {S:cmsdata} and loads a 20% sample (51 states, 29,285 rows)."),
("p", "Step 2, describe and check. Choose the target column, the task (detected automatically), the site column, an optional group column whose whole groups are held out as an unseen-groups test, and the model (neural network or linear). "
      "Check this federation reports whether federated averaging is possible and profiles the sites ({F:wb2})."),
("fig", "wb2", os.path.join(WB, "wb_step2_check.jpg"), "Workbench step 2 with the CMS example: the check reports 51 sites, identical columns, a numeric target and one caution (a site with fewer than 50 rows).", 12.5),
("p", "Step 3, run. Fair mode, the default, tunes each method's learning rate and number of rounds on validation rows that are never test rows; quick mode uses one setting for all methods and can make slow-starting methods look worse than they are. Estimate time measures one round first ({F:wb3})."),
("fig", "wb3", os.path.join(WB, "wb_step3_run.jpg"), "Workbench step 3: the mechanisms to compare, mode, rounds, local epochs, seeds, and the progress bar of a finished run.", 12.5),
("p", "Step 4, read the verdict. The page gives a headline, findings each with a status label, a dot plot of every method against a baseline that needs no training, paired differences with 95% intervals, a per-site heat map, the settings used, caveats and what not to conclude. "
      "Every chart has a table view. The report can be exported as standalone HTML, JSON or per-site CSV. {F:wb4} is an illustration from a deliberately short run (quick mode, one seed, ten rounds) made to check this manual; it is not a result of the study, whose registered and tuned runs are in the report."),
("fig", "wb4", os.path.join(WB, "wb_step4_verdict.jpg"), "Workbench step 4 after a short quick-mode run on the CMS example (illustration only: one seed, ten rounds).", 12.5),
("p", "The workbench states its limits on the page and in workbench/README.md: it is a single-process simulation with no network, authentication or differential privacy; a difference counts as reliable only if its 95% bootstrap interval excludes zero and at least 80% of seeds agree; "
      "uploaded weights are a starting point, because a trained model cannot be federated after the fact; FedPer needs a body-and-head split and so is available for the neural network only; and uploads are parsed as CSV text and numeric arrays only (no pickle), with size limits."),

("h1", "tests", "Verification and tests"),
("p", "{T:tests} lists the checks that were run for this manual on 2026-12-08. They were run once in the environment used for the thesis and again in a new virtual environment built only from requirements-core.txt, to confirm that the pinned file is complete."),
("tab", "tests", "Checks run for this manual.",
    ["Check", "Command", "Result"],
    [["Thesis figures against result files", "python audit_v2_numbers.py", "144 PASS, 12 CHECK, 0 FAIL (both environments)"],
     ["Live demonstration, unit and end-to-end", "cd live; python test_live.py", "12 of 12 passed (both environments)"],
     ["Workbench and fedplug", "python -m pytest workbench/tests fedplug/tests", "52 passed (new environment)"],
     ["All tests including the brain harness", "python -m pytest workbench/tests fedplug/tests tests", "56 passed (thesis environment; the 4 brain-harness tests need Level 2 packages)"],
     ["fedplug against the live demonstration", "python -m fedplug.tests.check_vs_live_demo", "Six of seven mechanisms identical over 15 rounds; FedPer differs by at most 1.38 points because the demo scores each hospital's model straight after local training and fedplug scores the aggregated backbone with the hospital's own head"],
     ["Statistics, replay build, CMS analyses", "stats_tests.py, build_replay_dashboard.py, analyze_cms.py, analyze_budget.py", "Run without error in the new environment; tracked outputs unchanged apart from last-digit floating-point differences in stats_results.json"],
     ["Workbench launch and CMS example", "python workbench/server.py", "Started; the CMS example loaded, passed the check, and a short run returned a verdict ({F:wb2} to {F:wb4})"]],
    [5.0, 5.6, 5.3], 8.5),
("p", "The two brain-harness tests in tests/ run without images or a GPU: test_client_split_determinism.py checks that the client split is identical across processes (which the seed-variance design relies on) and test_dp_accountant_resume.py checks that the privacy accountant is restored correctly when a differential-privacy run is resumed."),

("h1", "trouble", "Troubleshooting"),
("tab", "trouble", "Common problems and what to do.",
    ["Symptom", "Cause and fix"],
    [["The workbench page says missing or wrong token", "Open the exact address the server printed. The token changes at every launch"],
     ["Port 8765 or 8080 is in use", "Workbench: python workbench/server.py --port 8770. Live demo, local mode: python run_local.py --port 8090. Close a previous demo with STOP_DEMO.bat"],
     ["Docker will not start (initialising Inference manager or Secrets Engine, file cannot be accessed)", "Run live/start_docker.ps1, which moves the stale socket folders aside without touching Docker's data; or use local mode, which needs no Docker. The launcher START_DEMO.bat falls back to local mode by itself"],
     ["The CMS example button in the workbench reports no data", "Run cms/download_cms.py and cms/prepare_cms.py first ({S:cmsdata})"],
     ["pytest fails to import starlette.testclient", "The package httpx2 is missing; install it with python -m pip install -r requirements-core.txt"],
     ["A brain script cannot find an image or manifest", "The paths of {T:paths} still point to the original machine"],
     ["CUDA out of memory in a Level 2 run", "The harness uses batch size 16 on 8 GB. DP runs use physical batches of 4; do not raise them"],
     ["A long run stopped", "Start the same command again: every script resumes from the last checkpointed round (or result file) of the same tag"]],
    [5.4, 10.5], 9),

("h1", "limits", "Known limitations of the artefact"),
("p", "Level 2 cannot be repeated from the package alone: the image collections and the 49 GB of checkpoints are not distributed, the scripts carry absolute paths, and the two 3D collections whose accession numbers or hosting pages are not recorded in {T:src} must be identified by the reader. "
      "The logged results are included precisely so that every reported number can be audited without them."),
("p", "The Docker route of the live demonstration was not tested for this manual because Docker Desktop was not running on 2026-12-08; its local-process route, which uses the same code, passed its end-to-end test the same day. "
      "The demonstration is a protocol demonstration on synthetic data and does not reproduce the thesis accuracies, as stated in {S:live}."),
("p", "The seed-level conclusions rest on three seeds per mechanism, and the brain mechanisms were not tuned individually, so mechanism differences smaller than the seed spread are not claimed. "
      "The provenance check of {S:overlap} shows that the Kaggle-derived clients share images and that some evaluation images also occur in a training client; the reported accuracies on the 2D images are therefore probably optimistic, and the experiments were not repeated."),
("ref",),
]

REFS = [
"Adewole, M. et al. (2023) 'The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient Population (BraTS-Africa)', arXiv:2305.19369.",
"Bakas, S. and Davatzikos, C. (2021) Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM) [Data set]. The Cancer Imaging Archive. DOI: 10.7937/TCIA.709X-DN49.",
"Bhuvaji, S. et al. (2020) Brain Tumor Classification (MRI) [Data set]. GitHub. Available at: https://github.com/sartajbhuvaji/brain-tumor-classification-dataset.",
"Centers for Medicare & Medicaid Services (n.d.) Medicare Inpatient Hospitals - by Provider and Service. Available at: https://data.cms.gov (Accessed: 23 November 2026).",
"Cheng, J. (2017) Brain tumor dataset [Data set]. figshare. DOI: 10.6084/m9.figshare.1512427.",
"Hamada, A. (2020) Br35H: Brain Tumor Detection 2020 [Data set]. Kaggle. Available at: https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection.",
"Juvekar, P. et al. (2024) 'ReMIND: The Brain Resection Multimodal Imaging Database', Scientific Data, 11, article 494. DOI: 10.1038/s41597-024-03295-z.",
"Nickparvar, M. (2021) Brain Tumor MRI Dataset [Data set]. Kaggle. Available at: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset (Accessed: 8 December 2026).",
"Snoek, L. et al. (2021) 'The Amsterdam Open MRI Collection, a set of multimodal MRI datasets for individual difference analyses', Scientific Data, 8, article 85. DOI: 10.1038/s41597-021-00870-6.",
]
