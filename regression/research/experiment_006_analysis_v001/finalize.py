"""Independent CPU replay, same-patient missingness, plots and a Chinese report."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits


def table(path):
    return pd.read_csv(path, dtype={"patient_id": str, "mask_bits": str}, float_precision="round_trip")


def paired(errors, new, reference, seed=20261018):
    a, b = errors[new].align(errors[reference], join="inner")
    assert len(a) == 330 and a.index.is_unique and a.notna().all() and b.notna().all()
    difference = b.to_numpy() - a.to_numpy()
    rng = np.random.default_rng(seed)
    samples = difference[rng.integers(0, len(difference), size=(2000, len(difference)))].mean(1)
    return {"new": new, "reference": reference, "n_patients": len(a),
            "mae_reduction": float(difference.mean()), "relative_reduction_percent": float(100*difference.mean()/b.mean()),
            "lower95": float(np.percentile(samples, 2.5)), "upper95": float(np.percentile(samples, 97.5)),
            "scope": "conditional patient bootstrap; seeds averaged within patient; no multiplicity correction"}


def load_wide(group, wide_features):
    path = group.parent / "extraction/patch_features.csv"
    standard = wide_features(pd.read_csv(path, dtype={"patient_id": str}))
    exact = wide_features(table(path))
    return standard, exact


def deep_wide(group, base, seed, fold):
    source = group / "frozen_features" / f"seed{seed}" / f"fold{fold}"
    index = table(source/"full_index.csv")
    with np.load(source/"latent.npz", allow_pickle=False) as z:
        deep = pd.DataFrame(z["full"].astype(float), index=index.patient_id,
                            columns=[f"deep_{i:03d}" for i in range(128)])
    return base.join(deep, validate="one_to_one")


def audit_models(group, wide_base, wide_exact, parts):
    results = []
    for parent in (group/"regression", group/"incremental"):
        for path in sorted(parent.rglob("model.joblib")):
            run = path.parent
            scope = json.loads((run/"training_scope.json").read_text())
            status = json.loads((run/"status.json").read_text())
            assert status["status"] == "completed" and status["saved_model_prediction_replay_exact"]
            fold, seed = scope["fold"], scope["seed"]
            wide = wide_base if seed is None else deep_wide(group, wide_exact, seed, fold)
            saved = joblib.load(path); columns = saved["columns"]
            assert not set(columns) & {"patient_id", "ID", "target", "fold", "y_true", "y_pred"}
            for role, ids in scope["ids"].items():
                expected = sorted(parts.loc[(parts.fold==fold)&(parts.role==role), "patient_id"])
                assert ids == expected
                old = table(run/f"{role}_predictions.csv").set_index("patient_id")
                with threadpool_limits(limits=1):
                    pred = saved["pipeline"].predict(wide.loc[ids, columns])
                assert np.array_equal(pred, old.loc[ids, "y_pred"].to_numpy()), str(run)
            assert sha(path) == status["model_sha256"]
            results.append({"run": str(run), "model_sha256": sha(path), "replay_all_roles_exact": True,
                            "n_train": len(scope["ids"]["train"]), "n_inner": len(scope["ids"]["inner_val"]),
                            "n_outer": len(scope["ids"]["outer"]), "features": len(columns)})
    assert len(results) == 60
    return results


def audit_selected_lasso_cv(group, wide, truth, out):
    """Numerical replay at selected alpha only; no tuning or new comparison."""
    import warnings
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import mean_absolute_error
    records=[]
    for path in sorted((group/'regression').glob('fold*/*lasso/model.joblib')):
        run=path.parent;saved=joblib.load(path)
        scope=json.loads((run/'training_scope.json').read_text())
        status=json.loads((run/'status.json').read_text())
        alpha=status['best_parameters']['regressor__alpha']
        cv=table(run/'cv_results.csv')
        chosen=cv[np.isclose(cv['param_regressor__alpha'].astype(float),float(alpha),rtol=1e-12,atol=0)]
        assert len(chosen)==1
        for i,ids in enumerate(scope['cv_ids']):
            model=clone(saved['pipeline'])
            with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                model.fit(wide.loc[ids['train'],saved['columns']],truth.loc[ids['train']])
                pred=model.predict(wide.loc[ids['validation'],saved['columns']])
            score=-float(mean_absolute_error(truth.loc[ids['validation']],pred))
            difference=abs(score-float(chosen.iloc[0][f'split{i}_test_score']))
            assert difference<1e-10,(str(run),i,difference)
            reg=model.named_steps['regressor']
            records.append({'run':str(run),'cv_fold':i,'alpha':alpha,'iterations':int(reg.n_iter_),
                            'converged':bool(reg.n_iter_<reg.max_iter),
                            'score_replay_absolute_difference':difference,
                            'warning_count':len(caught)})
    assert len(records)==75
    pd.DataFrame(records).to_csv(out/'selected_lasso_cv_numerical_audit.csv',index=False)
    return records


def masked_wide(base, masks):
    wide = base.loc[masks.patient_id].reset_index(drop=True).copy()
    keep = np.array([[x=="1" for x in bits] for bits in masks.mask_bits])
    for i, level in enumerate(range(6, 13)):
        columns = [c for c in wide if c.startswith(f"T{level}::")]
        wide.loc[~keep[:, i], columns] = np.nan
        wide.loc[~keep[:, i], f"present_T{level}"] = 0.
    return wide


def missingness(group, base, exact, out, baseline_predictions):
    records = []
    for fold in range(5):
        canonical = table(group/"frozen_features"/"seed42"/f"fold{fold}"/"mask_index.csv")
        assert canonical.groupby("patient_id").size().eq(25).all()
        wide = masked_wide(base, canonical)
        selected = baseline_predictions[(baseline_predictions.fold==fold)&(baseline_predictions.method=="selected_traditional")]
        chosen = selected.selected_method.unique().tolist(); assert len(chosen)==1
        methods = [p.name for p in (group/"regression"/f"fold{fold}").iterdir() if p.is_dir()]
        for method in methods+["selected_traditional"]:
            actual = chosen[0] if method=="selected_traditional" else method
            saved = joblib.load(group/"regression"/f"fold{fold}"/actual/"model.joblib")
            with threadpool_limits(limits=1):
                pred = saved["pipeline"].predict(wide[saved["columns"]])
            frame = canonical.drop(columns="y_pred").copy(); frame["y_pred"]=pred
            frame["method"]=method; frame["seed"]=-1; frame["fold"]=fold; records.append(frame)
        for seed in (42, 2026, 3407):
            source=group/"frozen_features"/f"seed{seed}"/f"fold{fold}"
            masks=table(source/"mask_index.csv")
            keys=["patient_id","pattern","n_retained","repeat","mask_bits"]
            assert masks[keys].equals(canonical[keys])
            reference=masks.copy();reference["method"]="old_aux";reference["seed"]=seed;reference["fold"]=fold;records.append(reference)
            wide=masked_wide(exact,masks)
            with np.load(source/"latent.npz",allow_pickle=False) as z:
                deep=pd.DataFrame(z["masked"].astype(float),columns=[f"deep_{i:03d}" for i in range(128)])
            wide=pd.concat([wide,deep],axis=1)
            for method in ("deep_ridge","fusion_ridge"):
                saved=joblib.load(group/"incremental"/f"seed{seed}"/f"fold{fold}"/method/"model.joblib")
                with threadpool_limits(limits=1):pred=saved["pipeline"].predict(wide[saved["columns"]])
                frame=masks.drop(columns="y_pred").copy();frame["y_pred"]=pred
                frame["method"]=method;frame["seed"]=seed;frame["fold"]=fold;records.append(frame)
    all_rows=pd.concat(records,ignore_index=True)
    assert all_rows.patient_id.nunique()==212
    all_rows["absolute_error"]=(all_rows.y_pred-all_rows.y_true).abs()
    all_rows.to_csv(out/"all_missingness_predictions.csv",index=False)
    patient=all_rows.groupby(["method","seed","patient_id","pattern","n_retained"],as_index=False).absolute_error.mean()
    full=patient[patient.n_retained==7].set_index(["method","seed","patient_id"]).absolute_error
    patient["degradation"]=[err-full.loc[(m,s,p)] for m,s,p,err in patient[["method","seed","patient_id","absolute_error"]].itertuples(index=False,name=None)]
    patient.to_csv(out/"seed_patient_missingness.csv",index=False)
    averaged=patient.groupby(["method","patient_id","pattern","n_retained"],as_index=False)[["absolute_error","degradation"]].mean()
    averaged.to_csv(out/"patient_missingness.csv",index=False)
    summary=averaged.groupby(["method","pattern","n_retained"],as_index=False).agg(
        n=("patient_id","nunique"),mae=("absolute_error","mean"),degradation=("degradation","mean"))
    assert summary.n.eq(212).all()
    summary.to_csv(out/"missingness_summary.csv",index=False)
    return summary


def figures(out, baseline, incremental, old, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","font.size":10})
    dest=out/"figures";dest.mkdir()
    metrics_table=pd.read_csv(out/"baseline_metrics.csv")
    fig,ax=plt.subplots(figsize=(9,4.5));ax.barh(metrics_table.method,metrics_table.mae,color="#3676a0")
    ax.set_xlabel("OOF MAE (g/cm²); same 330 development patients");ax.invert_yaxis();fig.tight_layout()
    for suffix in ("png","pdf","svg"):fig.savefig(dest/f"baseline_comparison.{suffix}",dpi=300)
    plt.close(fig)
    sets=[("Inner-selected traditional",baseline[baseline.method=="selected_traditional"]),
          ("Original auxiliary, seed42",old[old.seed==42]),
          ("Frozen deep Ridge, seed42",incremental[(incremental.method=="deep_ridge")&(incremental.seed==42)]),
          ("Radiomics + frozen deep, seed42",incremental[(incremental.method=="fusion_ridge")&(incremental.seed==42)])]
    fig,axes=plt.subplots(2,2,figsize=(9,8))
    for ax,(name,data) in zip(axes.flat,sets):
        m=metrics(data.y_true,data.y_pred)
        ax.scatter(data.y_true,data.y_pred,s=12,alpha=.65)
        bounds=[min(data.y_true.min(),data.y_pred.min())-.03,max(data.y_true.max(),data.y_pred.max())+.03]
        ax.plot(bounds,bounds,"--",color="gray");ax.set(xlim=bounds,ylim=bounds,title=name,xlabel="Report BMD (g/cm²)",ylabel="Prediction (g/cm²)")
        ax.text(.04,.96,f"n=330\nMAE={m['mae']:.4f}\nR²={m['r2']:.3f}",transform=ax.transAxes,va="top")
    fig.tight_layout()
    for suffix in ("png","pdf","svg"):fig.savefig(dest/f"regression_scatter.{suffix}",dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ("selected_traditional","combined_lasso","combined_ridge","old_aux","deep_ridge","fusion_ridge"):
        data=summary[(summary.method==method)&(summary.pattern=="random")].sort_values("n_retained")
        for ax,column in zip(axes,("mae","degradation")):ax.plot(data.n_retained,data[column],"o-",label=method)
    axes[0].set_ylabel("Absolute MAE (g/cm²)");axes[1].set_ylabel("MAE increase from seven patches")
    for ax in axes:ax.set_xlabel("Retained labelled patches");ax.set_xticks(range(3,8));ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout()
    for suffix in ("png","pdf","svg"):fig.savefig(dest/f"missingness_comparison.{suffix}",dpi=300)
    plt.close(fig)


def main():
    global sha, metrics
    p=argparse.ArgumentParser();p.add_argument("--group",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--masks",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.source/"scripts"))
    from regression import sha,metrics,wide_features,write_json
    from run_phase2 import inventory
    a.out.mkdir(parents=True,exist_ok=False)
    registration=json.loads((a.group/"modelling_registration.json").read_text())
    assert inventory(a.source)==registration["source_inventory"]
    for name in ("regression","incremental","frozen_features"):
        assert json.loads((a.group/name/"status.json").read_text())["status"]=="completed"
    config=yaml.safe_load((a.source/"configs/study.yaml").read_text())
    previous=Path(config["study"]["previous_group"])
    parts=table(previous/"partitions.csv")
    base,exact=load_wide(a.group,wide_features)
    audited=audit_models(a.group,base,exact,parts)
    truth=table(previous/'development_manifest.csv').set_index('patient_id').target
    lasso_cv=audit_selected_lasso_cv(a.group,base,truth,a.out)
    baseline=table(a.group/"regression/outer_predictions.csv")
    incremental=table(a.group/"incremental/outer_predictions.csv")
    old=[]
    for path in sorted((a.group/"frozen_features").glob("seed*/fold*/provenance.json")):
        evidence=json.loads(path.read_text());run=Path(evidence["source_run"])
        assert sha(run/"checkpoints/best.pt")==evidence["checkpoint_sha256"]
        assert evidence["inner_and_outer_replay"]["inner_val"]["exact"] and evidence["inner_and_outer_replay"]["outer"]["exact"] and evidence["mask_replay_exact"]
        data=table(run/"outer_predictions.csv");data["method"]="old_aux";old.append(data)
    old=pd.concat(old,ignore_index=True)
    baseline_metrics=table(a.group/"regression/summary_metrics.csv")
    baseline_metrics.to_csv(a.out/"baseline_metrics.csv",index=False)
    combined=pd.concat([incremental,old],ignore_index=True)
    seed_metrics=pd.DataFrame([{"method":m,"seed":s,**metrics(g.y_true,g.y_pred)} for (m,s),g in combined.groupby(["method","seed"])])
    seed_metrics.to_csv(a.out/"seed_metrics.csv",index=False)
    means=seed_metrics.groupby("method")[["mae","rmse","r2"]].agg(["mean","std"])
    means.to_csv(a.out/"three_seed_metrics.csv")
    errors={m:g.set_index("patient_id").eval("abs(y_pred-y_true)") for m,g in baseline.groupby("method")}
    combined["absolute_error"]=(combined.y_pred-combined.y_true).abs()
    for name,g in combined.groupby("method"):errors[name]=g.groupby("patient_id").absolute_error.mean()
    comparisons=[paired(errors,"fusion_ridge",reference) for reference in ("combined_ridge","selected_traditional","deep_ridge","old_aux")]
    # Explicitly include the strongest fixed traditional candidate observed in
    # the completed matrix. This descriptive addition never selects/refits a model.
    comparisons.append(paired(errors,"fusion_ridge","combined_lasso"))
    comparisons.append(paired(errors,"selected_traditional","old_aux"))
    pd.DataFrame(comparisons).to_csv(a.out/"paired_comparisons.csv",index=False)
    summary=missingness(a.group,base,exact,a.out,baseline)
    figures(a.out,baseline,incremental,old,summary)
    links=json.loads((a.masks/"mask_links.json").read_text())
    assert len(links)==2103
    for row in links:
        assert sha(Path(row["path"]))==row["sha256"]
        assert sha(a.masks/"masks"/row["mask_file"])==row["mask_file_sha256"]
    audit={"status":"passed","n_development_patients":330,"n_rehashed_development_images":2103,
           "n_saved_regression_models_replayed":len(audited),"n_frozen_encoder_replays":15,
           "source_inventory_unchanged":inventory(a.source)==registration["source_inventory"],
           "selected_lasso_cv_fits_checked":len(lasso_cv),
           "selected_lasso_cv_nonconverged":sum(not x['converged'] for x in lasso_cv),
           "model_audits":audited,"holdout_images_read":False,"new_neural_training":False}
    write_json(a.out/"final_audit.json",audit)
    qc=table(a.group.parent/"extraction/quality_description.csv")
    qc.to_csv(a.out/"quality_description.csv",index=False)
    body_fraction=float(qc.loc[qc.iloc[:,0].eq("50%"),"qc__body_patch_fraction"].iloc[0])
    best=baseline_metrics[baseline_metrics.method=="selected_traditional"].iloc[0]
    rows=["# 实验006最终报告：回归强基线与深度信息增量", "", "日期：2026-10-18。所有结果为反复开发队列的内部评价。", "",
          "## 1. 本轮完成了什么", "", "完成2103块影像与掩码精确链接及重新提取；六种传统回归×五折，共30份最终模型；冻结深度特征的单独/融合回归×五折×三种子，共30份最终模型。没有新增神经网络训练。",
          "所有模型只拟合各折211人，53人用于候选选择，66人用于外折评价；330人每人一次折外预测。旧36特征名单没有参与新筛选。", "",
          "## 2. 传统回归结果", "", "| 方法 | n | MAE | RMSE | 预测R² |", "|---|---:|---:|---:|---:|"]
    for r in baseline_metrics.itertuples():rows.append(f"| {r.method} | {r.n} | {r.mae:.6f} | {r.rmse:.6f} | {r.r2:.4f} |")
    rows += ["", "selected_traditional是每折按53人内部验证MAE选择的完整策略，不按外折成绩选择方法。其余六候选全部列出，不隐藏负结果。", "",
             "## 3. 深度信息是否增加预测价值", "", "| 方法 | 种子 | MAE | RMSE | 预测R² |", "|---|---:|---:|---:|---:|"]
    for r in seed_metrics.itertuples():rows.append(f"| {r.method} | {r.seed} | {r.mae:.6f} | {r.rmse:.6f} | {r.r2:.4f} |")
    rows += ["", "| 新方法 → 参照 | MAE下降 | 条件性95%区间 |", "|---|---:|---:|"]
    for r in comparisons:rows.append(f"| {r['new']} → {r['reference']} | {r['mae_reduction']:.6f} | [{r['lower95']:.6f}, {r['upper95']:.6f}] |")
    rows += ["", "正值表示新方法误差较小。深度相关方法先对同一患者三个种子的绝对误差平均，再在330人之间比较。这不是预测集成、990名患者或新的五折。区间条件于已拟合模型，不包括全部方案选择及重训练不确定性，不据此夸大显著性。", "",
             "combined_lasso是完成矩阵中表现最好的固定传统候选，其额外配对区间是在模型全部完成后补充的描述性参照，不能当作事先登记的确证检验。保留这项比较，避免只与较弱的参照比较；不据其调整任何模型。", "",
             "## 4. 这次回归能否作为基线", "", "可以作为当前任务和开发队列的内部基线：相同330人、报告整体BMD、相同外折及211/53/66角色、训练折内预处理及参数选择、逐折重新选特征，且模型和预处理器均保存并独立精确重放。",
             "它不代表独立外部验证。回归流程利用了自动分割先验，和未使用掩码的深度方法比较时，应称完整流水线比较，不能直接归因为编码器能力。掩码编号仍需要医学确认。旧ml5.0的0.868针对算术平均目标和44人，不能混入本表。", "",
             "## 5. 对现有问题的回答", "", f"目标主体占整个输入块的体素比例中位数为{100*body_fraction:.3f}%。这表明输入包含大量上下文；它支持进一步检验骨区聚焦，但本身不能证明大范围输入导致误差。内部3 mm侵蚀区域只是代理，不能称已验证松质骨真值。",
             "质量字段是技术几何描述，不自动等同医学质量分数；本轮没有根据误差删病例或为不利结果重新选取区域。", "",
             "## 6. 同患者人工缺失", "", "对同212名七块完整患者，使用实验五同25mask。每患者内先平均，再患者间汇总，三种子同样先患者内平均。完整结果见missingness_summary.csv和图；同时报告绝对MAE和相对七块增量，不能只挑其中一项。这里只说明标记影像块可用性，不能扩大为真实解剖扫描范围缺失。", "",
             "## 7. 故障与来源保留", "", "首版冻结特征重放内部预测一致、外折最大差0.00166166，原因是未沿用旧代码外折批量1。失败版本没有训练新回归。独立v002改为原角色批量，15个权重的内部/外折/共同mask预测均精确重放，未修改旧源码或权重、未放宽容差。旧失败目录和日志保留。", "",
             f"Lasso网格中部分候选出现收敛警告，未隐藏日志。最终模型均通过既定迭代检查；额外按所选alpha重放75个内部CV拟合，分数与原日志一致，其中{sum(not x['converged'] for x in lasso_cv)}项未在预算内收敛。此数为0时，警告来自未选候选；非0时，应明确将相关Lasso参数选择视为数值受限结果，优先参考无此问题的Ridge/SVR，不能笼统宣称全部CV充分收敛。数值重放不调整alpha或迭代预算，不作为新增比较模型。", "",
             "## 8. 投稿判断", "", "本轮提供可核查的强基线和深度信息增量证据。是否能宣称性能突破应根据完整表和配对差异决定；如果融合不能同时超过强传统与原深度方法，应保留负结果并调整主线，不能用模型数量代替贡献。现有融合是冻结特征的后续开发分析，尚不构成全新算法原创性证明。",
             "后续端到端骨区聚焦、质量/缺失训练须在这一证据基础上独立登记，不在本轮根据外折结果反复调参。仍需补齐医学分割复核、临床资料和伦理文档；当前混合中心不可追溯，不能声称跨中心验证。", "",
             "## 9. 核验", "", "60份新回归模型及预处理器全部独立精确重放；15份既有神经权重的预测精确重放；结束后重新校验2103个开发影像和掩码摘要，源码登记保持一致。未读取59名历史留出影像。"]
    (a.out/"实验006回归基线与深度信息增量最终报告_20261018.md").write_text("\n".join(rows),encoding="utf-8")
    print(json.dumps({"status":"completed","baseline_mae":float(best.mae),"comparisons":comparisons},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
