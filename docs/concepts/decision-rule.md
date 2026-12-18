# Decision rule

Most buildings belong to the majority class (masonry, in the paper's cities), so picking the class with the highest probability rarely predicts the others.

Each class probability $p_c$ is divided by a class divisor $d_c$, and the class with the largest ratio wins:

$$
\hat{y} = \arg\max_c \; \frac{p_c}{d_c}
$$

A divisor below 1 makes its class easier to predict, above 1 harder. The divisors are tuned on the **validation** set to maximize macro F1 (or to minimize expected cost, with `calibration_objective: expected_cost`):

- coordinate-wise search, one class at a time
- 120 log-spaced values between 0.05 and 5 per class
- two passes over the classes

The validation set is used for nothing else, so the test scores stay unbiased. The divisors are saved as `trained_models/<Model>/thresholds_<Model>.npy` and applied by [`predict`][ml_structural_system.predict.predict].

## Fitting on out-of-fold predictions

With `decision_rule.fit_on: out_of_fold`, the divisors are fitted on raw out-of-fold predictions of the chosen configuration, using the same folds, strategy and grouping as the search. Every row is predicted by a model that did not see it. This suits data without a validation split. Set `decision_rule.enabled: false` to predict the plain argmax.

## Probability calibration

Resampling and weights shift probabilities toward rare classes. With `probability_calibration.method` set, a calibrator is fitted on the out-of-fold probabilities by minimizing log loss:

- `temperature`: one scale on the log probabilities
- `temperature_bias`: the scale plus one bias per class
- `vector`: one scale and one bias per class
- `auto`: the kind with the lowest out-of-fold log loss

The calibrator is saved as `calibrator_<Model>.json` next to the divisors, with `calibration_report_<Model>.json` holding the reliability before and after. The divisors are fitted on and applied to the raw, uncalibrated probabilities, so the label never depends on the calibrator. The calibrated probabilities are only the probability output, which feeds the reliability metrics, the uncertainty columns and the probability columns of `predict`.

With `evaluation.reliability: true` the test stage writes `reliability_test.json` with log loss, the multiclass Brier score, and the expected calibration error (ECE) of the top label and of each class.

## Uncertainty

With `predict.uncertainty: true`, `predict` adds two columns per model. `entropy_<model>` is the entropy of the calibrated probabilities divided by the log of the number of classes, so it lies between 0 and 1. `margin_<model>` is the largest probability minus the second largest.

## Class priors

A model carries the class distribution of its training data. For an area with another distribution, `predict` can correct the probabilities with the known class shares:

$$
p_{adj}(c) \propto p(c)\,\frac{\pi_{target}(c)}{\pi_{train}(c)}
$$

then renormalises. Each building uses the prior of the smallest polygon that contains its centroid, else the prior of the whole area, else no correction. Shares must be non-negative, name existing classes and sum to 1 within 0.02. A class with no share, or less than 0.001, gets 0.001 and the shares are renormalised, with a warning. Empty or invalid polygons raise an error.

Without any shares, `em: true` estimates one prior for all buildings from the predictions with the EM algorithm of Saerens et al. (2002). It is off by default and ignored, with a warning, when shares are given. The estimate is only as good as the calibration of the model, and it can drift to an extreme when the classifier is weak, so treat it as a check, not as data.

The order in `predict` is: raw probabilities, prior correction, then the label with the divisors on the corrected raw probabilities. The reported probabilities, the uncertainty columns and the `proba_` columns are the calibrated ones after the prior correction.
