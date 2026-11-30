from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from lime.lime_tabular import LimeTabularExplainer

iris = load_iris()
X, y = iris.data, iris.target

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

explainer = LimeTabularExplainer(
    X,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    mode="classification",
    random_state=42
)

i = 0
exp = explainer.explain_instance(
    X[i], model.predict_proba, num_features=4
)

print("Prediction:", iris.target_names[model.predict([X[i]])[0]])
print("LIME explanation:", exp.as_list())
exp.save_to_file("lime_explanation.html")
