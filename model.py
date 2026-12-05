"""Same seven-feature KNN pipeline and evaluation settings as the uploaded notebook."""
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
FEATURES = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

def load_data():
    return pd.read_csv(ROOT / 'data' / 'train.csv')

def preprocessing():
    numerical = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([
        ('num', numerical, ['Age', 'Fare', 'SibSp', 'Parch']),
        ('cat', categorical, ['Pclass', 'Sex', 'Embarked']),
    ])

def make_models():
    classifiers = {
        'KNN': KNeighborsClassifier(n_neighbors=5, weights='uniform'),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=42),
    }
    return {name: Pipeline([('preprocessing', preprocessing()), ('classifier', classifier)])
            for name, classifier in classifiers.items()}

def train_final():
    """Refit K=5 on all 891 labeled records, as in the notebook's final cell."""
    df = load_data()
    return make_models()['KNN'].fit(df[FEATURES], df['Survived'])
