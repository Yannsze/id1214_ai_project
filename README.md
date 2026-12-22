# id1214_ai_project

The public dataset used in this project is provided by CoachAI (ShuttleSet & ShuttleSet22)

@article{ShuttleSet,<br />
  author    = {Wei{-}Yao Wang and<br />
               Yung{-}Chang Huang and<br />
               Tsi{-}Ui Ik and<br />
               Wen{-}Chih Peng},<br />
  title     = {ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis},<br />
  journal   = {CoRR},<br />
  volume    = {abs/2306.04948},<br />
  year      = {2023}<br />
}

## Libraries
- pip install pandas
- pip install -U scikit-learn
- pip install torch

### How it works
- phase1_filter.py (removes the duplicated matches in ShuttleSet22)
- phase1_focalAssign.py (work through ShuttleSet, extract relevant information such as match, set number, each rally, lose reason)
- phase1_cleanTestData.py (uses the same structure as phase1_focalAssign.py, but from ShuttleSet22)
- Models/baseline_model.py (logistic model)
- Models/pyTorch_model.py (small ANN)
- phase2_scoringSimulator (simulates best of 3 match simulator, run Monte Carlo, reduction analysis)
