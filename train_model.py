"""Classify Indian banking transactions into spending categories, and flag suspicious ones.
Two tasks in one script: (1) category classification from amount/time/channel patterns,
(2) a simple suspicious-flag model trained on labelled examples.
Run: python train_model.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, os, json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
np.random.seed(11); os.makedirs("data",exist_ok=True); os.makedirs("output",exist_ok=True)
cats={"Food & Dining":(80,900),"Shopping":(300,8000),"Travel":(500,15000),"Bills & Utilities":(200,6000),
      "Entertainment":(199,2000),"Transfer":(1000,50000),"Groceries":(50,2500)}
rows=[]; n=6000
# in real life channel and time are NOT random - food peaks at lunch/dinner on UPI,
# bills come in the morning on NetBanking, travel is mostly Card/NetBanking, transfers are NetBanking/ATM heavy
chan_map={"Food & Dining":["UPI","UPI","UPI","Card"],"Shopping":["Card","Card","UPI","NetBanking"],
 "Travel":["Card","NetBanking","NetBanking","UPI"],"Bills & Utilities":["NetBanking","NetBanking","UPI","Card"],
 "Entertainment":["UPI","Card","Card","UPI"],"Transfer":["NetBanking","NetBanking","ATM","UPI"],
 "Groceries":["UPI","UPI","UPI","Cash" if False else "Card"]}
hour_map={"Food & Dining":[12,13,13,20,21,21,22],"Shopping":[11,14,16,18,19,20],
 "Travel":[6,8,10,15,18,22],"Bills & Utilities":[8,9,9,10,11,17],
 "Entertainment":[17,19,20,21,22,23],"Transfer":[9,10,11,14,16,18],
 "Groceries":[8,9,17,18,18,19]}
for i in range(n):
    cat=np.random.choice(list(cats),p=[.18,.16,.1,.14,.1,.14,.18]); lo,hi=cats[cat]
    amt=round(np.random.uniform(lo,hi),2)
    suspicious=0
    # suspicious pattern: very large amount, odd hour, new device - rare on purpose (class imbalance is real)
    if np.random.rand()<0.04:
        amt=round(np.random.uniform(40000,150000),2); suspicious=1
    rows.append({"txn_id":f"TXN{i:06d}","amount":amt,"hour":int(np.random.choice([1,2,3,23]) if suspicious else np.random.choice(hour_map[cat])),
        "channel":np.random.choice(chan_map[cat]),
        "city_tier":np.random.choice([1,1,2,2,3]),"category":cat,"is_suspicious":suspicious})
df=pd.DataFrame(rows); df.to_csv("data/transactions.csv",index=False); print("Dataset:",df.shape,"suspicious:",int(df.is_suspicious.sum()))
X=pd.get_dummies(df[["amount","hour","channel","city_tier"]],columns=["channel"],drop_first=True)
# Task 1: category
Xtr,Xte,ytr,yte=train_test_split(X,df["category"],test_size=0.2,random_state=42,stratify=df["category"])
clf=RandomForestClassifier(n_estimators=250,random_state=42,n_jobs=-1); clf.fit(Xtr,ytr); pred=clf.predict(Xte)
print("Category accuracy:",round(accuracy_score(yte,pred),4))
print(classification_report(yte,pred))
cm=confusion_matrix(yte,pred,labels=sorted(df["category"].unique()))
plt.figure(figsize=(8,6)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=sorted(df["category"].unique()),yticklabels=sorted(df["category"].unique()))
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix - Transaction Category")
plt.tight_layout(); plt.savefig("output/confusion_matrix.png",dpi=150); plt.close()
# Task 2: suspicious flag
Xtr2,Xte2,ytr2,yte2=train_test_split(X,df["is_suspicious"],test_size=0.2,random_state=42,stratify=df["is_suspicious"])
clf2=RandomForestClassifier(n_estimators=250,random_state=42,n_jobs=-1,class_weight="balanced"); clf2.fit(Xtr2,ytr2); pred2=clf2.predict(Xte2)
report=classification_report(yte2,pred2,output_dict=True)
metrics={"category_accuracy":round(float(accuracy_score(yte,pred)),4),
         "suspicious_accuracy":round(float(accuracy_score(yte2,pred2)),4),
         "suspicious_precision":round(float(report["1"]["precision"]),4),
         "suspicious_recall":round(float(report["1"]["recall"]),4)}
print(metrics); json.dump(metrics,open("output/metrics.json","w"),indent=2)
print("Saved output/confusion_matrix.png and output/metrics.json")
