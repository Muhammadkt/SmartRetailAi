from sklearn.ensemble import RandomForestRegressor
import numpy as np

def test_model_training():

    X = np.random.rand(100, 3)

    y = np.random.rand(100)

    model = RandomForestRegressor()

    model.fit(X, y)

    prediction = model.predict(
        X[:5]
    )

    assert len(prediction) == 5