"""Reproduce experiment results and generate the dashboard's local JSON file."""
import json
import hashlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance
from model import ROOT, FEATURES, load_data, make_models, train_final

def records(df):
    return json.loads(df.to_json(orient='records'))

def evaluate():
    df = load_data()
    X, y = df[FEATURES], df['Survived']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = make_models()
    metrics = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        predictions[name] = pred
        report = classification_report(y_val, pred, output_dict=True, zero_division=0)
        metrics.append(dict(name=name, accuracy=accuracy_score(y_val, pred), precision=report['1']['precision'],
                            recall=report['1']['recall'], f1=report['1']['f1-score'],
                            auc=roc_auc_score(y_val, model.predict_proba(X_val)[:,1]),
                            cv=cross_val_score(model, X_train, y_train, cv=cv).mean(),
                            matrix=confusion_matrix(y_val, pred, labels=[0,1]).tolist(), report=report))
        print(name, 'validation accuracy:', round(metrics[-1]['accuracy']*100, 2), flush=True)
    grid = GridSearchCV(models['KNN'], {'classifier__n_neighbors': list(range(3,20,2)), 'classifier__weights':['uniform','distance']}, cv=cv)
    grid.fit(X_train, y_train)
    tuning = [dict(k=p['classifier__n_neighbors'], weights=p['classifier__weights'], score=float(s))
              for p,s in zip(grid.cv_results_['params'], grid.cv_results_['mean_test_score'])]
    groups = []
    for sex in ['male','female']:
        mask = (X_val['Sex'] == sex).to_numpy()
        pred = predictions['KNN'][mask]
        actual = y_val.iloc[mask]
        report = classification_report(actual,pred,labels=[0,1],output_dict=True,zero_division=0)
        groups.append(dict(group=sex, n=int(mask.sum()), accuracy=accuracy_score(actual,pred),
                           precision=report['1']['precision'], recall=report['1']['recall'], f1=report['1']['f1-score'],
                           support=int(report['1']['support']),matrix=confusion_matrix(actual,pred,labels=[0,1]).tolist()))
    imp = permutation_importance(models['KNN'], X_val, y_val, n_repeats=10, random_state=42, scoring='accuracy')
    importance = sorted([dict(feature=f,mean=float(m),std=float(s)) for f,m,s in zip(FEATURES,imp.importances_mean,imp.importances_std)], key=lambda x:x['mean'],reverse=True)
    rf = models['Random Forest']
    rf_importance = sorted([dict(feature=f,mean=float(m)) for f,m in zip(rf.named_steps['preprocessing'].get_feature_names_out(),rf.named_steps['classifier'].feature_importances_)],key=lambda x:x['mean'],reverse=True)
    final = train_final()
    example = pd.DataFrame([[1,'female',25,0,0,100,'S']],columns=FEATURES)
    eda = {}
    for field in ['Sex','Pclass']:
        eda[field] = [dict(group=str(g),not_survived=int((sub.Survived==0).sum()),survived=int((sub.Survived==1).sum())) for g,sub in df.groupby(field)]
    stats = df.describe().round(4).reset_index().rename(columns={'index':'statistic'})
    result = dict(dataset=dict(rows=len(df),columns=len(df.columns),test_rows=418,train_rows=len(X_train),val_rows=len(X_val),
                               survived=int(y.sum()),not_survived=int((y==0).sum()),duplicates=int(df.duplicated().sum()),
                               missing={k:int(v) for k,v in df.isna().sum().items()},dtypes={k:str(v) for k,v in df.dtypes.items()},
                               head=records(df.head()),tail=records(df.tail()),summary=records(stats),eda=eda),
                  features=FEATURES,metrics=metrics,tuning=tuning,best=dict(k=grid.best_params_['classifier__n_neighbors'],weights=grid.best_params_['classifier__weights'],cv=grid.best_score_,validation=accuracy_score(y_val,grid.predict(X_val))),
                  groups=groups,importance=importance,rf_importance=rf_importance,example=dict(prediction=int(final.predict(example)[0])),
                  environment=dict(sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,data_sha256=hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest()))
    (ROOT/'static'/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved static/results.json',flush=True)
    return result

if __name__ == '__main__':
    evaluate()
