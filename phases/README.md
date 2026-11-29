# Project phases

This folder has the report, notebook and outputs we submitted for each phase of the project.

phase1/ has the project proposal.

phase2/ is the data phase. F26-5.ipynb cleans the PSL dataset and makes data/psl_v2_processed.npz. asl_kaggle_processing.ipynb does the same for ASL. It has to run on Kaggle with the "Google - Isolated Sign Language Recognition" competition data attached, because the raw ASL data is about 56 GB. It makes data/asl_subset_processed.npz. Both files are already in the data/ folder of this repository.

phase3/ trains the BiLSTM model and the logistic regression baseline for both languages.

phase4/ evaluates the models: precision, recall, F1, top-3, confusion matrices, the bias check, the mirroring experiment and the confidence threshold.

phase6/ trains the ASL model again on 13 signers instead of 6 and tests it on 5 signers it never saw. asl_more_signers_kaggle.ipynb processes the other ASL signers on Kaggle (same code as Phase 2) and makes data/asl_more_signers.npz. F26-5_improved.ipynb builds the new split, trains the model and compares it with the old one. F26-5_improved_analysis.ipynb has the per-word F1, the most common mistakes and the hand slot check. app_check.ipynb sends every test clip to the server and to the live app. left_hand_check.ipynb checks the app's Left-handed button on mirrored PSL clips; it needs the raw PSL dataset zip from Kaggle. old_model/ has the Phase 3 models, which the app used before Phase 6.

Phase 5 (the web app) is the main folder of this repository, and the final report is in final_report/. The app now uses the Phase 6 ASL model and the Phase 3 PSL model.


## Running the notebooks again

The Phase 3, 4 and 6 notebooks look for a data/ folder next to them, and Phase 4 also looks for a models/ folder with the Phase 3 models and their results file. Before running them:

    cp -r data phases/phase3/data
    cp -r data phases/phase4/data
    cp -r data phases/phase6/data
    cp -r phases/phase6/old_model phases/phase4/models
    cp phases/phase3/outputs/phase3_results.json phases/phase4/models/

In phase6/, run F26-5_improved.ipynb first, because F26-5_improved_analysis.ipynb and app_check.ipynb use the split it saves. left_hand_check.ipynb looks for the PSL zip from Kaggle (archive (2).zip) at the path set at its top, so change that line to where you saved it.

Then open the notebook from inside its folder and run all cells. You need jupyter, numpy, torch, scikit-learn, scipy, matplotlib and pandas.
