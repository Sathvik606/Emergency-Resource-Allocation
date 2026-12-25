from pathlib import Path
import json, joblib, pandas as pd, sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    df=pd.read_csv(ROOT/'data/Symptom2Disease.csv')[['text','label']].dropna()
    df['text']=df.text.str.lower().str.strip().str.replace(r'\s+',' ',regex=True)
    df=df[df.text.ne('')]; conflicts=df.groupby('text').label.nunique(); df=df[~df.text.isin(conflicts[conflicts>1].index)].drop_duplicates('text')
    X, Xt, y, yt=train_test_split(df.text,df.label,test_size=.2,random_state=42,stratify=df.label)
    models={'Logistic Regression':LogisticRegression(max_iter=2000),'Naive Bayes':MultinomialNB(),'Linear SVM':LinearSVC(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=2)}
    cv=StratifiedKFold(5,shuffle=True,random_state=42); scores=[]; fitted={}
    for name,est in models.items():
        p=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),est)
        s=cross_val_score(p,X,y,cv=cv,scoring='f1_macro'); p.fit(X,y); fitted[name]=p
        scores.append({'model':name,'cv_macro_f1':float(s.mean())}); print(name,round(s.mean(),4),flush=True)
    best=max(scores,key=lambda a:a['cv_macro_f1'])['model']; p=fitted[best]; pred=p.predict(Xt)
    report=classification_report(yt,pred,output_dict=True,zero_division=0)
    out=ROOT/'reports'; out.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    pd.DataFrame(scores).to_csv(out/'model_comparison.csv',index=False)
    result={'clean_records':len(df),'train':len(X),'test':len(Xt),'selected':best,'accuracy':accuracy_score(yt,pred),'report':report,'sklearn_version':sklearn.__version__}
    (out/'evaluation.json').write_text(json.dumps(result,indent=2)); joblib.dump(p,ROOT/'models/symptom_classifier.joblib')
    fig,ax=plt.subplots(figsize=(15,13)); ConfusionMatrixDisplay.from_predictions(yt,pred,ax=ax,xticks_rotation=90, colorbar=False); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh([a['model'] for a in scores],[a['cv_macro_f1'] for a in scores]); ax.set_xlim(0,1); ax.set_xlabel('Mean 5-fold macro F1 (training data)'); fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=150); plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='report'},indent=2))
if __name__=='__main__': main()
