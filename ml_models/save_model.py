import os

def save_best_model(models, scores, path="models"):
    best_model_name = min(scores, key=scores.get)
    best_model = models[best_model_name]

    os.makedirs(path, exist_ok=True)
    best_model.write().overwrite().save(
        f"{path}/{best_model_name}"
    )

    return best_model_name
