Predict meal demand with a fixed order history
==============================================

How much does a center's past demand tell us about future orders?
This companion to Tutorial 10 uses the same meal delivery files. It keeps the
Featuretools example intact and builds a regular pandas table with
``scikit-link`` before fitting LightAutoML.

Run the example
---------------

Use a separate Python 3.12 environment with LightAutoML installed. From the
repository root, add the optional package and run the script.

.. code-block:: bash

    python -m pip install "scikit-link[pandas]==0.2.0"
    python docs/pages/tutorials/meal_demand.py

The example was tested with pandas 2.3.3 and scikit-learn 1.8.0.
It uses the CSV files in ``examples/data/meal_delivery_company``.

What can the model see?
-----------------------

* Weeks 1 to 80 supply the order history. For each meal and each center,
  compute the number of observations, the mean order count and the maximum
  order count once.
* Weeks 81 to 116 supply the training rows. Fit three versions of the same
  model, first with the order fields, then with meal and center details, and
  finally with the six historical features.
* Weeks 117 to 145 are held out. The model sees the week's prices and
  promotion flags, so assume these are known when making the forecast.

The history stays fixed for all three runs. For example, a week 117 order
cannot affect a week 118 feature. The checks compare the two historical
means with pandas after joining them back to the forecast rows.

Compare the last two mean absolute errors to isolate what the history adds.
Try moving the end of the history earlier and see how the error changes.

.. literalinclude:: meal_demand.py
    :language: python
