"""Projet AFD diabete - analyse reproductible. Execution: python src/analyse_afd.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parents[1]
for folder in ('data','figures','results'):(ROOT/folder).mkdir(exist_ok=True)
raw=load_diabetes(as_frame=True,scaled=False)
X=raw.data.copy(); target=raw.target.copy()
q1,q2=np.quantile(target,[1/3,2/3]); y=pd.Series(np.where(target<=q1,0,np.where(target<=q2,1,2)),name='classe')
labels=['Faible','Intermediaire','Elevee']; colors=['#007F86','#72B8B5','#DB7954']
df=X.copy();df['progression_1_an']=target;df['classe']=y
# Raw and prepared data, with target and class, for reproducibility.
df.to_csv(ROOT/'data'/'diabetes_442.csv',index=False)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
train_ids=Xtr.index;test_ids=Xte.index
pd.DataFrame({'index_original':train_ids,'classe':ytr.values}).to_csv(ROOT/'data'/'train_indices.csv',index=False)
pd.DataFrame({'index_original':test_ids,'classe':yte.values}).to_csv(ROOT/'data'/'test_indices.csv',index=False)
pipe=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis())
pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
lda=pipe.named_steps['lineardiscriminantanalysis']
Ztr=lda.transform(pipe.named_steps['standardscaler'].transform(Xtr))
cv=cross_val_score(pipe,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='balanced_accuracy')
cm=confusion_matrix(yte,pred)
metrics={'dataset':'sklearn.datasets.load_diabetes(scaled=False)','observations':len(X),'variables':list(X.columns),'seuils_terciles':[float(q1),float(q2)],'effectifs_classes':y.value_counts().sort_index().to_dict(),'train':len(Xtr),'test':len(Xte),'accuracy':accuracy_score(yte,pred),'balanced_accuracy':balanced_accuracy_score(yte,pred),'f1_macro':f1_score(yte,pred,average='macro'),'lda_explained_variance_ratio':lda.explained_variance_ratio_.tolist(),'cv_balanced_accuracy':cv.tolist(),'cv_mean':cv.mean(),'cv_std':cv.std(),'confusion_matrix':cm.tolist()}
with open(ROOT/'results'/'metrics.json','w',encoding='utf-8') as f:json.dump(metrics,f,indent=2,ensure_ascii=False,default=float)
pd.DataFrame({'index_original':test_ids,'classe_reelle':yte.values,'classe_predite':pred}).to_csv(ROOT/'results'/'predictions_test.csv',index=False)
pd.DataFrame({'variable':X.columns,'axe_1':lda.scalings_[:,0],'axe_2':lda.scalings_[:,1]}).to_csv(ROOT/'results'/'coefficients_afd.csv',index=False)
pd.DataFrame({'pli':range(1,6),'balanced_accuracy':cv}).to_csv(ROOT/'results'/'validation_croisee.csv',index=False)
with open(ROOT/'results'/'classification_report.txt','w',encoding='utf-8') as f:f.write(classification_report(yte,pred,target_names=labels,zero_division=0))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def save(name,title):
 plt.title(title,loc='left',fontweight='bold',color='#17324D',pad=10);plt.tight_layout();plt.savefig(ROOT/'figures'/f'{name}.png',dpi=150,facecolor='white');plt.close()
plt.figure(figsize=(8,4));plt.hist(target,bins=22,color=colors[0],edgecolor='white');plt.axvline(q1,color=colors[2],ls='--',label=f'T1={q1:.1f}');plt.axvline(q2,color='#17324D',ls='--',label=f'T2={q2:.1f}');plt.legend();plt.xlabel('Progression a un an');save('01_distribution','Distribution de la progression')
plt.figure(figsize=(8,4));plt.bar(labels,y.value_counts().sort_index(),color=colors);plt.ylabel('Patients');save('02_classes','Repartition des classes')
plt.figure(figsize=(8,4));plt.imshow(X.corr(),cmap='BrBG',vmin=-1,vmax=1);plt.xticks(range(10),X.columns,rotation=45);plt.yticks(range(10),X.columns);plt.colorbar();save('03_correlations','Correlations des variables')
for name,col in [('04_imc','bmi'),('05_s5','s5')]:
 plt.figure(figsize=(8,4))
 for k in range(3):plt.hist(X.loc[y==k,col],bins=16,alpha=.55,label=labels[k])
 plt.legend();plt.xlabel(col);save(name,f'Distribution de {col} par classe')
means=X.groupby(y).mean(); meansz=(means-X.mean())/X.std()
plt.figure(figsize=(9,4));meansz.T.plot(kind='bar',ax=plt.gca(),color=colors);plt.ylabel('Moyenne standardisee');plt.legend(labels);save('06_profils','Profils moyens standardises')
plt.figure(figsize=(8,4));plt.scatter(Ztr[:,0],Ztr[:,1],c=np.array(colors)[ytr.to_numpy()],s=20,alpha=.7);plt.xlabel('Axe 1');plt.ylabel('Axe 2');save('07_projection_afd','Projection des patients par AFD')
plt.figure(figsize=(8,4));plt.bar(['Axe 1','Axe 2'],lda.explained_variance_ratio_,color=colors[:2]);plt.ylim(0,1);save('08_axes','Importance des axes discriminants')
plt.figure(figsize=(9,4));pd.DataFrame(lda.scalings_[:,:2],index=X.columns,columns=['Axe 1','Axe 2']).plot.bar(ax=plt.gca(),color=colors[:2]);save('09_coefficients','Coefficients des axes discriminants')
fig,ax=plt.subplots(figsize=(8,4));ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,cmap='Blues',colorbar=False);save('10_confusion','Matrice de confusion')
plt.figure(figsize=(8,4));plt.bar(range(1,6),cv,color=colors[0]);plt.axhline(cv.mean(),color=colors[2],ls='--');plt.ylim(0,1);plt.xlabel('Pli');save('11_validation','Validation croisee stratifiee')
plt.figure(figsize=(8,4));plt.bar(labels,np.diag(cm)/cm.sum(axis=1),color=colors);plt.ylim(0,1);save('12_rappels','Rappel par groupe')
plt.figure(figsize=(8,4));plt.scatter(target,X['bmi'],c=np.array(colors)[y.to_numpy()],s=20,alpha=.7);plt.xlabel('Progression');plt.ylabel('IMC');save('13_imc_progression','IMC et progression')
Zp=PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
plt.figure(figsize=(8,4));plt.scatter(Zp[:,0],Zp[:,1],c=np.array(colors)[y.to_numpy()],s=20,alpha=.7);plt.xlabel('CP 1');plt.ylabel('CP 2');save('14_acp','Projection ACP exploratoire')
print('Analyse terminee. Exactitude test:',round(metrics['accuracy'],4),'CV moyenne:',round(metrics['cv_mean'],4))
