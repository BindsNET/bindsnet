"""``logreg_fit`` and ``logreg_predict``: the readout gives what the classifier itself predicts."""

import numpy as np
import pytest
import torch
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bindsnet.evaluation import logreg_fit, logreg_predict

CLASSIFIERS = {
    "plain": lambda: LogisticRegression(),
    "pipeline": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
    "neighbours": lambda: KNeighborsClassifier(3),
    "stacking": lambda: StackingClassifier([("a", LogisticRegression())]),
}


def counts():
    """Spike counts of 60 examples and 10 neurons; class c makes neuron c fire more."""
    torch.manual_seed(0)
    labels = torch.arange(3).repeat(20)
    spikes = torch.poisson(torch.full((60, 10), 2.0))
    spikes[torch.arange(60), labels] += 20
    return spikes, labels


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_a_fitted_classifier_answers(name):
    """Wrong change: ask for ``coef_`` again; the pipeline and the neighbours answer -1."""
    spikes, labels = counts()
    classifier = logreg_fit(spikes, labels, CLASSIFIERS[name]())
    answers = logreg_predict(spikes, classifier)
    assert answers.dtype == torch.int64
    assert torch.equal(answers, torch.as_tensor(classifier.predict(spikes)).long())
    assert torch.equal(answers, labels)


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_a_classifier_that_is_not_fitted_abstains(name):
    """Wrong change: ask by ``predict`` alone; stacking raises AttributeError."""
    spikes, _ = counts()
    answers = logreg_predict(spikes, CLASSIFIERS[name]())
    assert torch.equal(answers, torch.full((60,), -1))


def test_coefficients_that_are_none_count_as_not_fitted():
    """Wrong change: leave out the question for None."""
    spikes, _ = counts()
    classifier = LogisticRegression()
    classifier.coef_ = None
    assert torch.equal(logreg_predict(spikes, classifier), torch.full((60,), -1))


def test_other_errors_are_not_hidden():
    """Wrong change: catch every ValueError; a wrong number of neurons becomes -1."""
    spikes, labels = counts()
    classifier = logreg_fit(spikes, labels, LogisticRegression())
    with pytest.raises(ValueError, match="features"):
        logreg_predict(spikes[:, :5], classifier)


def test_labels_and_arrays_are_kept_exactly():
    """Wrong change: ``torch.Tensor(predictions)``; it rounds large labels (float32)."""
    spikes, labels = counts()
    classifier = logreg_fit(spikes, labels + 2**24, LogisticRegression())
    assert torch.equal(logreg_predict(spikes, classifier), labels + 2**24)
    assert torch.equal(logreg_predict(np.asarray(spikes), classifier), labels + 2**24)
