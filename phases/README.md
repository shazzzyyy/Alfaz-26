# Project phases

This folder has the report, notebook and outputs we submitted for each phase of the project.

phase1/ has the project proposal.

phase2/ is the data phase. F26-5.ipynb cleans the PSL dataset and makes data/psl_v2_processed.npz. asl_kaggle_processing.ipynb does the same for ASL. It has to run on Kaggle with the "Google - Isolated Sign Language Recognition" competition data attached, because the raw ASL data is about 56 GB. It makes data/asl_subset_processed.npz. Both files are already in the data/ folder of this repository.

phase3/ trains the BiLSTM model and the logistic regression baseline for both languages.

phase4/ evaluates the models: precision, recall, F1, top-3, confusion matrices, the bias check, the mirroring experiment and the confidence threshold.

Phase 5 (the web app) is the main folder of this repository, and the final report is in final_report/.


## Running the notebooks again

The Phase 3 and 4 notebooks look for a data/ folder next to them, and Phase 4 also looks for a models/ folder. Before running them:

    cp -r data phases/phase3/data
    cp -r data phases/phase4/data
    cp -r backend/models phases/phase4/models

Then open the notebook from inside its folder and run all cells. You need numpy, torch, scikit-learn and matplotlib.
