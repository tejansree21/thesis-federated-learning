# Model definition used by the federated harness

`fl/model.py` imports `BiomedCLIPBrainClassifier` from a file called `smoke_test.py` that originally lives in a separate project folder
(`RA-Experiments/brain_biomedclip/`). This is an unmodified copy of that file (BiomedCLIP ViT-B/16 visual encoder + one linear 4-class head,
224 x 224 input) so that this repository is self-contained. To use it, set `BRAIN_DIR` in `fl/model.py` to this folder.
