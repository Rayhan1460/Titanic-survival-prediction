"""Optional Kaggle submission: supply the official unlabeled test.csv yourself."""
import argparse
import pandas as pd
from model import FEATURES, train_final
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('test_csv'); p.add_argument('--output',default='submission.csv'); a=p.parse_args()
    df=pd.read_csv(a.test_csv)
    if not {'PassengerId',*FEATURES}.issubset(df.columns): raise SystemExit('Expected the official Titanic test.csv columns.')
    pred=train_final().predict(df[FEATURES]); pd.DataFrame({'PassengerId':df.PassengerId,'Survived':pred}).to_csv(a.output,index=False)
    print('Saved',len(df),'predictions to',a.output)
