# League of Legends Match Predictor (Logistic Regression in PyTorch)

![Python](https://img.shields.io/badge/Python-3.x-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red) ![License](https://img.shields.io/badge/License-MIT-green)

A logistic regression model, built from scratch in PyTorch, that predicts whether a League of Legends match is **won (1)** or **lost (0)** from in-game statistics such as kills, deaths, gold earned and wards placed.

This was the final project of an IBM/Coursera deep-learning course.

## Approach

**Data:** 1,000 matches with 8 features (`kills`, `deaths`, `assists`, `gold_earned`, `cs`, `wards_placed`, `wards_killed`, `damage_dealt`) and a balanced `win` target (510 wins, 490 losses). The notebook downloads it automatically. Features are standardized with `StandardScaler` and split 80/20 into training and test sets.

**Model:** a single `nn.Linear(8, 1)` layer followed by a sigmoid, trained with binary cross-entropy (`BCELoss`) and SGD for 1,000 epochs.

| Step | What it does |
|---|---|
| Baseline | SGD, learning rate 0.01 |
| Regularization | L2 penalty via `weight_decay=0.01` |
| Evaluation | Confusion matrix, classification report, ROC curve and AUC |
| Persistence | Save and reload the model with `torch.save` / `load_state_dict` |
| Tuning | Learning rates 0.01, 0.05 and 0.1 (100 epochs each) |
| Interpretation | Feature importance from the learned weights |

## Results

| Model | Train accuracy | Test accuracy |
|---|---|---|
| Baseline | 53.6% | 49.0% |
| L2-regularized | 53.5% | 49.5% |
| Best learning rate (0.01, 100 epochs) | | 50.0% |

| Confusion matrix | ROC curve (AUC 0.49) | Feature importance |
|---|---|---|
| ![](images/confusion_matrix.png) | ![](images/roc_curve.png) | ![](images/feature_importance.png) |

The most influential features are `gold_earned`, `kills` and `wards_placed`. Accuracy stays around 50% and the AUC is close to 0.5: the course dataset is essentially random, so these statistics carry almost no signal about the outcome. The value of the project is the full PyTorch workflow, not the predictive power. Real match data, per-team features and a non-linear model are the obvious next steps.

## Run it

```bash
pip install -r requirements.txt
jupyter lab Final_Project_League_of_Legends_Match_Predictor.ipynb   # notebook with saved outputs
# or
python lol_match_predictor.py                                       # same pipeline as a script
```

Training runs on CPU in a few seconds.

## Files

- `Final_Project_League_of_Legends_Match_Predictor.ipynb`: executed notebook with all outputs
- `lol_match_predictor.py`: the same code as a standalone script
- `images/`: figures exported from the notebook
- `requirements.txt`: dependencies

## License

MIT, see [LICENSE](LICENSE).
