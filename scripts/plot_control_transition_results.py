"""Post-audit layout repair only; preserve original frozen reporter and outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/GNN/KONTROLLWECHSEL_2026-11-12'
assert json.loads((R/'independent-check-20261112.json').read_text())['passed']
d=json.loads((R/'details-20261112.json').read_text());groups={r['label']:r for r in d['all_class_fold_counts'] if r['fold'] is None};classes=sorted(groups)
keys=['nearest_team_switch','near_pressure_switch','stable_near_pressure_switch'];titles=['Näher gelegenes Team wechselt','Zusätzlich Ball-/Gegnernähe ≤2m','Zusätzlich zeitlich bestätigt']
plt.rcParams.update({'font.size':12});fig,axes=plt.subplots(1,3,figsize=(14,7),sharey=True,sharex=True)
fig.subplots_adjust(left=.13,right=.985,bottom=.15,top=.84,wspace=.14)
y=np.arange(10);labels=[f'{c.replace("PLAYER SUCCESSFUL TACKLE","TACKLE")} ({groups[c]["clips"]})' for c in classes]
for ax,key,title in zip(axes,keys,titles,strict=True):
    pos=np.asarray([100*groups[c]['signals'][key]['positive']/groups[c]['clips'] for c in classes]);unknown=np.asarray([100*groups[c]['signals'][key]['unknown']/groups[c]['clips'] for c in classes])
    ax.barh(y,100-pos-unknown,left=pos+unknown,color='#e3e6e8',label='negativ');ax.barh(y,pos,color='#247ba0',label='positiv');ax.barh(y,unknown,left=pos,color='#d69a3b',hatch='//',label='unbekannt')
    for i,c in enumerate(classes):ax.text(102,i,str(groups[c]['signals'][key]['positive']),va='center',fontsize=11)
    ax.set_yticks(y,labels);ax.set_xlim(0,114);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Anteil an ausgewählten Clips (%)',fontsize=11);ax.set_title(title,fontsize=11);ax.spines[['top','right']].set_visible(False)
axes[0].invert_yaxis();fig.suptitle('D11: Geometrie-Näherungen am Ereignisanker',y=.99,fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,.95),ncol=3,fontsize=11,frameon=False)
fig.text(.55,.035,'847 bekannte TRAIN-Clips /45 Spiele · rechts: Anzahl positiver Fälle · keine Ballbesitz-/Klassifikationsgenauigkeit',ha='center',fontsize=10)
for suffix in ['png','svg']:
    p=R/f'naehemuster-20261112-r2.{suffix}';assert not p.exists();fig.savefig(p,dpi=160)
plt.close(fig)
