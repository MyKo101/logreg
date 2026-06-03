
from logreg.dataframe import DataFrame
from logreg.regressor import LogisticRegressionModeller
from pathlib import Path

import numpy as np
import json

if __name__ == "__main__":
    raisin_file = Path("Raisin_Dataset.csv")

    data = DataFrame.read_csv(raisin_file)
    modeller = LogisticRegressionModeller()

    data = data.shuffle()

    data.print()

    data.drop("Class$Kecimen")


    training_data,testing_data = data.split(0.8)

    training_data.print()
    testing_data.print()

    model = modeller.fit_normal(training_data, "Class$Besni")

    print(model)
    print(model.coefficients)
    print(model.normaliser)

    testing_data.add("prediction",np.array(
        [model.predict(**row) for row in testing_data.iterate()]
    ))

    observed = testing_data.get("Class$Besni")
    expected = testing_data.get("prediction")

    log_loss = np.mean(
        -observed * np.log(expected) - (1 - observed) * np.log(1 - expected)
    )

    accuracy = np.mean((expected >= 0.5) == observed)

    print(f"Log Loss: {log_loss:.3f}")
    print(f"Accuracy: {accuracy:.3%}")

    threshold = 0.5
    expected_binary = (expected >= threshold).astype(int)

    tp = sum((observed == 1) & (expected_binary == 1))
    tn = sum((observed == 0) & (expected_binary == 0))
    fp = sum((observed == 0) & (expected_binary == 1))
    fn = sum((observed == 1) & (expected_binary == 0))

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"True Positive: {tp}")
    print(f"True Negative: {tn}")
    print(f"False Positive: {fp}")
    print(f"False Negative: {fn}")
    print(f"False Positive Rate: {fpr:>.3%}")
    print(f"True Positive Rate: {tpr:>.3%}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"Precision: {precision:>.3%}")
    print(f"Recall: {recall:>.3%}")

    stats = {
        "log_loss": float(log_loss),
        "accuracy": float(accuracy),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "false_positive_rate": float(fpr),
        "true_positive_rate": float(tpr),
        "precision": float(precision),
        "recall": float(recall)
    }
    stats_path = Path("raisin_stats.json")

    model.dump("raisin_model.json")

    with stats_path.open("w") as f:
        json.dump(stats, f, indent=4)
