import pandas  as pd
import numpy   as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets        import load_breast_cancer
from sklearn.model_selection  import (
    train_test_split, 
    cross_val_score
    )
from sklearn.preprocessing   import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm  import SVC          
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
     AdaBoostClassifier
)

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics         import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB


##################################################
##################################################

cancer = load_breast_cancer()

df = pd.DataFrame(
    data = cancer.data,
    columns= cancer.feature_names
)
df["target"] = cancer.target
print("Shape:",        df.shape)
print("Classes:",       cancer.target_names)
print("Class counts:\n", df['target'].value_counts())
print("\nFirst 3 rows:\n", df.columns.tolist())



###################################################
###################################################

X = df.drop(["target"], axis= 1)

y = df["target"]

print(X.shape)
print(y.shape)



######################################################



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training rows:", X_train.shape[0])
print("Testing  rows:", X_test.shape[0])
print("Train class dist.:", np.bincount(y_train))
print("Test  class dist.:", np.bincount(y_test))

###############################################################


models ={
   "Logistic Regression": LogisticRegression(
           penalty="l2",
           C=1.0,
           solver="lbfgs",
           max_iter=1000,
           random_state=42  
           ),

   "KNN" : KNeighborsClassifier(
            n_neighbors=8,
            metric      = 'minkowski',
            p           = 2,
            weights     = 'uniform',
            algorithm   = 'auto',
            n_jobs      = -1
               ),

   "SVM" : SVC(
            random_state=42,
            kernel       = "rbf",
            C            = 1.0,
            gamma        = 'scale',
            degree       = 3,         
            probability  = True
            ),

   "Decision Tree" : DecisionTreeClassifier(
            random_state=42,
            criterion = "gini",
            splitter="best",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
       ),


   "Random Forest" : RandomForestClassifier(
            random_state=42,
            n_estimators=300,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            n_jobs=-1
            ),


   "XGBoost" : XGBClassifier(
            random_state=42,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=1,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1
            ),


   "Gradient Boosting" : GradientBoostingClassifier(
            random_state=42,
            n_estimators=300,
            learning_rate=0.1,
            max_depth=3,
            subsample=1.0, 
            ),

   "Naive Bayes" : GaussianNB(
       var_smoothing=1e-9
   )
} 



#########################################################



results = []

best_score = -999
best_model = None
best_model_name = ""

for name, model in models.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    
    accuracy = accuracy_score(y_test, pred)
    error_rate = 1 - accuracy
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    
    cv = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"  
    ).mean()

    results.append([
        name, 
        accuracy,
        error_rate,
        precision,
        recall,
        f1,
        cv,
    ])


    if accuracy > best_score:
        best_score = accuracy
        best_model = model
        best_model_name = name 

############################################################


results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Error Rate",
        "Precision",
        "Recall",
        "F1 Score",
        "Cross-Validation"
    ]
)

results_df = results_df.sort_values(

    by="Accuracy",
    ascending=False,
    ).reset_index(drop=True)

print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)
print(results_df.round(4))

print("\n" + "=" * 80)
print(f" Best Model : {best_model_name}")
print(f" Accuracy   : {best_score:.4f}")
print("=" * 80)      


###########################################################


from sklearn.model_selection import RandomizedSearchCV

pipe_rcv = Pipeline([
    ("scaler", StandardScaler()),
    ("model", best_model)
])

param_grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10],
        "model__solver": ["lbfgs", "liblinear"],
        "model__penalty": ["l2"]
    },

    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5, 10]
    },

    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2]
    },

    "SVM": {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"],
        "model__gamma": ["scale", "auto"]
    }
}

param_dist = param_grids[best_model_name]

search = RandomizedSearchCV(
    estimator=pipe_rcv,
    param_distributions=param_dist,
    n_iter=10,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

print("=" * 80)
print("HYPERPARAMETER TUNING RESULTS")          
print("Best parameters:\n", search.best_params_)
print("\nBest CV score:", search.best_score_)

best_pipelien = search.best_estimator_

pred_rcv = best_pipelien.predict(X_test)

accuracy_rcv = accuracy_score(y_test, pred_rcv)

print("\nTest Accuracy after hyperparameter tuning:", accuracy_rcv)

################################################################################

report = classification_report(
    y_test, 
    pred,
    target_names = ['Malignant (0)', 'Benign (1)'],
    digits       = 4
)
print(report)

cm = confusion_matrix(y_test, pred)
print("Confusion Matrix:\n", cm)

tn, fp, fn, tp = cm.ravel()


##############################################################


final_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    ))
])

# Train the pipeline
final_pipeline.fit(X_train, y_train)

# Save the trained pipeline
import joblib

joblib.dump(final_pipeline, "breast_cancer_model.pkl")

print("Model saved successfully!")

