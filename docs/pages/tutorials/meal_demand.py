"""Predict weekly orders from a fixed history of meals and fulfillment centers."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def make_features(history, queries, meals, centers):
    """Attach one row of historical features to each meal and center in the forecast."""
    db = Database(
        tables={
            "meals": meals,
            "centers": centers,
            "orders": history[["id", "meal_id", "center_id", "num_orders"]],
        },
        primary_keys={"meals": "meal_id", "centers": "center_id", "orders": "id"},
        relationships=[("orders.meal_id", "meals.meal_id"), ("orders.center_id", "centers.center_id")],
    )
    result = queries.drop(columns="id").copy()
    for entity, key, table in [("meals", "meal_id", meals), ("centers", "center_id", centers)]:
        generator = RelationalFeaturizer(
            db,
            entity=entity,
            primitives=["count", "mean", "max"],
            max_relationship_depth=1,
            max_lookup_depth=0,
            conditional=False,
        ).set_output(transform="pandas")
        # Compute each entity once, even when it appears in hundreds of forecast rows.
        features = generator.fit_transform(table[[key]]).add_prefix(key + "_")
        features.index = table[key]
        result = result.join(features, on=key, validate="many_to_one")
    return result


def evaluate(train, test, target):
    """Fit the same LightAutoML pipeline for each set of features."""
    from lightautoml.automl.base import AutoML
    from lightautoml.ml_algo.boost_lgbm import BoostLGBM
    from lightautoml.pipelines.features.lgb_pipeline import LGBSimpleFeatures
    from lightautoml.pipelines.ml.base import MLPipeline
    from lightautoml.reader.base import PandasToPandasReader
    from lightautoml.tasks import Task

    reader = PandasToPandasReader(Task("reg", metric="mae"), cv=3, n_jobs=1, advanced_roles=False)
    model = BoostLGBM(default_params={"num_threads": 1, "num_trees": 150, "num_leaves": 31})
    pipeline = MLPipeline([model], features_pipeline=LGBSimpleFeatures())
    automl = AutoML(reader, [[pipeline]], skip_conn=False)
    automl.fit_predict(train.assign(num_orders=target.loc[train.index]), roles={"target": "num_orders"})
    predictions = automl.predict(test).data[:, 0]
    return mean_absolute_error(target.loc[test.index], predictions)


if __name__ == "__main__":
    data = Path("examples/data/meal_delivery_company")
    orders = pd.read_csv(data / "relational_main.csv.zip")
    meals = pd.read_csv(data / "meal_info.csv")
    centers = pd.read_csv(data / "fulfilment_center_info.csv")

    history = orders[orders.week <= 80]
    queries = orders[orders.week > 80].drop(columns="num_orders")
    features = make_features(history, queries, meals, centers)
    # Check alignment on the original forecast rows before fitting a model.
    for key in ("meal_id", "center_id"):
        expected = queries[key].map(history.groupby(key).num_orders.mean())
        np.testing.assert_allclose(features[f"{key}_mean(orders.num_orders)"], expected, rtol=1e-6)

    train = queries.week <= 116
    metadata = features.drop(columns=features.filter(like="(orders").columns)
    for name, frame in [
        ("Orders only", queries.drop(columns="id")),
        ("Orders and metadata", metadata),
        ("Orders, metadata and history", features),
    ]:
        mae = evaluate(frame.loc[train], frame.loc[~train], orders.num_orders)
        print(f"{name} MAE = {mae:.2f}")
