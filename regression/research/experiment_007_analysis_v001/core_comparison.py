"""Post-fit reporting only. Reuses audited predictions; never fits a model."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    m=pd.read_csv(a.analysis/'mean_metrics.csv').set_index('method')
    f=pd.read_csv(a.analysis/'missingness_summary.csv')
    k3=f[(f.pattern=='random')&(f.n_retained==3)].set_index('method')
    k7=f[(f.pattern=='random')&(f.n_retained==7)].set_index('method')
    names=['005_aux','006_combined_lasso','006_fusion_ridge','wide_subset','set_natural','set_subset',
           'deep_subset','fusion_set_natural','fusion_set_subset','adapter_regression','adapter_consistency','adapter_adacon']
    rows=[dict(method=n,n_natural_patients=330,n_mask_patients=212,n_seeds=int(m.loc[n,'n_seeds']),
               natural_mae=m.loc[n,'mae'],natural_rmse=m.loc[n,'rmse'],natural_r2=m.loc[n,'r2'],
               k3_mae=k3.loc[n,'mae'],k7_mae=k7.loc[n,'mae'],k3_degradation=k3.loc[n,'degradation']) for n in names]
    pd.DataFrame(rows).to_csv(a.out/'core_comparison.csv',index=False)
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9})
    fig,ax=plt.subplots(figsize=(9,6))
    display=['006_combined_lasso','006_fusion_ridge','fusion_set_natural','fusion_set_subset','set_subset','005_aux','adapter_adacon']
    for letter,n in zip('ABCDEFG',display):
        ax.scatter(m.loc[n,'mae'],k3.loc[n,'mae'],s=55,label=f'{letter}: {n}')
        ax.annotate(letter,(m.loc[n,'mae'],k3.loc[n,'mae']),xytext=(5,7),textcoords='offset points',fontsize=9)
    ax.set(xlabel='Natural-availability MAE (330 patients; lower is better)',
           ylabel='Random K=3 MAE (same 212 complete patients; lower is better)',
           title='Accuracy and availability trade-off: observed internal OOF means',
           xlim=(.0755,.083),ylim=(.075,.122))
    ax.legend(loc='upper right',fontsize=9);ax.grid(alpha=.2);fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(a.out/f'accuracy_missingness_tradeoff.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
