
from logreg.dataframe import DataFrame
from logreg.regressor import LogisticRegressionModeller
from pathlib import Path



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

