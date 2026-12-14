"""Regression tests for the LightGBM Fair loss parameter."""

import lightgbm as lgb
import numpy as np
import pytest

from lightautoml.dataset.np_pd_dataset import NumpyDataset
from lightautoml.dataset.roles import NumericRole
from lightautoml.ml_algo.boost_lgbm import BoostLGBM
from lightautoml.tasks import Task
from lightautoml.tasks.losses import LGBLoss
from lightautoml.validation.base import HoldoutIterator


@pytest.mark.parametrize(
    "params, expected",
    [(None, {}), ({"c": 5.0}, {"fair_c": 5.0}), ({"fair_c": 3.0, "c": 5.0}, {"fair_c": 3.0})],
)
def test_fair_loss_accepts_alias_and_native_parameter(params, expected):
    """Keep the default and native parameter available to direct callers."""
    original = params.copy() if params is not None else None
    assert LGBLoss("fair", params).fobj_params == expected
    assert params == original


def test_boost_lgbm_fair_loss_matches_native_lightgbm():
    """Train with the value of c supplied through Task.loss_params."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(192, 2)).astype(np.float32)
    target = 7 * features[:, 0] + features[:, 1]
    target[::11] += 25.0
    task = Task("reg", loss="fair", loss_params={"c": 5.0})
    train = NumpyDataset(features[:128], ["a", "b"], NumericRole(), task, target=target[:128])
    valid = NumpyDataset(features[128:], ["a", "b"], NumericRole(), task, target=target[128:])
    algo = BoostLGBM(
        default_params={
            "num_trees": 20,
            "early_stopping_rounds": 30,
            "verbose_eval": 0,
            "num_threads": 1,
            "verbosity": -1,
            "min_data_in_leaf": 5,
        }
    )
    predictions = algo.fit_predict(HoldoutIterator(train, valid)).data.ravel()
    booster = algo.models[0]
    params = {name: value for name, value in booster.params.items() if name not in {"c", "fair_c", "num_iterations"}}
    native_train = lgb.Dataset(train.data, label=train.target)
    native = lgb.train({**params, "fair_c": 5.0}, native_train, num_boost_round=booster.best_iteration)

    assert task.losses["lgb"].fobj_params == {"fair_c": 5.0}
    np.testing.assert_allclose(predictions, native.predict(valid.data), rtol=1e-6)
