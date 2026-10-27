"""Write local Chinese delivery notes after the independent final audit."""
import csv
import json
from pathlib import Path
import sys
from full_delivery_context import batches

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ctpipeline.common import atomic_json


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write():
    audit=read(ROOT/'reports/full_delivery_verification.json')
    contexts=batches()
    cfg=contexts[-1]['config']
    root=contexts[-1]['root']
    state=contexts[-1]['state']
    run=Path(state['run_directory'])
    inv=read(run/'inventory.json')
    timings=[]
    peaks=[]
    rows=[]
    for case in audit['cases']:
        case_id=case['case_id']
        case_run=Path(case['run_directory'])
        case_root=Path(case['intermediate_root'])
        per_stage={}
        for stage in ['convert','segment','roi','qc']:
            folder=case_run/'cases'/case_id/stage
            per_stage[stage]=read(folder/'complete.json')['seconds']
            peaks.append(read(folder/'resources.json')['sampled_peak_process_tree_RSS_GiB'])
        timings.append({'case_id':case_id,'original_folder_id':case['original_folder_id'],
                        'stage_seconds':per_stage,'sum_stage_seconds':sum(per_stage.values())})
        m=read(case_root/'本地质控与空间信息'/(case_id+'_npy.json'))
        for r in m['vertebrae']:
            rows.append({'original_folder_id':r['original_folder_id'],'case_id':case_id,
                         'vertebra':r['vertebra'],'status':r['status'],
                         'export_state':r['export_state'],'issues':';'.join(r['issues']),
                         'export_file':r.get('export_file','')})
    out=ROOT/'reports/全量椎体交付及待复核清单.csv'
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    local_bytes=sum(p.stat().st_size for c in contexts for p in c['root'].rglob('*') if p.is_file())
    wall_seconds=sum(c['state']['wall_seconds_this_launch'] for c in contexts)
    coarse=[s for s in inv['series'] if s['selected'] and isinstance(s['slice_spacing_mm'],(int,float)) and s['slice_spacing_mm']>=5]
    counts=audit['status_counts']
    stats={'batch_wall_seconds':wall_seconds,
           'stage_timings':timings,'maximum_sampled_process_tree_RSS_GiB':max(peaks),
           'GPU_memory_GiB':0,'RSS_caveat':'shared child memory may be counted more than once',
           'local_intermediate_bytes':local_bytes,'delivery_bytes':audit['bytes'],
           'coarse_selected_series':coarse}
    atomic_json(ROOT/'reports/full_resource_and_timing_summary.json',stats)
    lines=[
        '# 本批次CT处理交付结果', '',
        f"输入：`{cfg['input_dir']}`。按DICOM内容识别{audit['batch_cases']}例、{len(inv['series'])}个候选序列。",
        f"交付目录：`{audit['delivery_directory']}`。", '',
        f"最终交付 **{audit['npy_count']}个.npy**，其中胸椎{audit['thoracic_npy_count']}个、腰椎{audit['lumbar_npy_count']}个；总计{audit['GB']:.3f}GB（{audit['GiB']:.3f}GiB）。来自{audit['cases_with_uploaded_npy']}例。", '',
        '文件名为原数字ID_椎体_patch.npy，保留ID前导零；每个文件float32、96×128×128（D,H,W）、1×1×1mm RAS参考网格，保留HU。没有按患者或按块标准化，也没有提前窗截断。读取时默认固定窗[-1000,2000]截断后线性缩放到0–1。', '',
        '用户处理中调整了范围：前16例保留原流程的本地中间结果，但交付图像同样筛选为T6–T12；从第17例开始，剩余33例仅处理T6–T12。前面其他椎体图像移到本地非目标椎体目录保留，不需要上传。两阶段分别记录配置版本，病例归属明确，不重复处理已完成的16例。后续主体模型只在请求椎体的参考裁剪区域运行，保留12mm上下文和原始HU/空间，输出仍恢复至完整CT原始网格。', '',
        '交付目录仅含NPY影像，无掩码、日志或质控图片。空间变换、掩码、内部3mm物理侵蚀代理、质控图和异常记录留在本地工程；内部代理不是经验证的松质骨分割。', '',
        f"自动流程完成{audit['successful_cases']}例，整例运行失败{len(audit['failed_cases'])}例，未能选择序列{audit['unselected_cases']}例。最终状态：{json.dumps(counts,ensure_ascii=False)}。缺失原因不明与分割失败均记录，空掩码不自动判为未覆盖，不复制邻近椎体。", '',
        f"图片检查额外排除整例：{', '.join(audit['visual_review_excluded_cases']) or '无'}。具体原因及本地文件见全量椎体交付及待复核清单.csv和全量图像检查记录.json。", '',
        f"独立检查涵盖空间几何、图像/掩码对齐、插值、填充及原始输入文件属性；最终NPY逐个核对完整性、尺寸、数据类型和有限值。导出时精确读回与ROI原HU数组一致。按用户要求减少详细图片检查，已抽查{len(audit['preview_reviewed_cases'])}例的预览；自动质控异常排除并留在本地。此检查不能证明医学分割或椎体编号绝对正确，编号及异常仍需医生确认。", '',
        f"本次沿用隔离环境和公开权重，CPU非fast设置；两阶段记录运行耗时合计约{wall_seconds/3600:.2f}小时，平均{wall_seconds/max(1,audit['successful_cases'])/60:.2f}分钟/例。采样的最大处理进程树RSS为{max(peaks):.2f}GiB，GPU显存为0；共享内存可能被重复计入。", '',
        f"本地中间结果占{local_bytes/1e9:.2f}GB，不需要上传；最终上传仅{audit['GB']:.3f}GB。500例每例7个同格式NPY约22.02GB，低于180GB。", '',
        f"所选序列中{len(coarse)}例原始层间距为5mm："+', '.join(s['case_id'] for s in coarse)+'。统一1mm网格不会恢复原采集细节，需保留分辨率差异记录。', '',
        '原始DICOM和已有结果保持只读；旧空目录CT处理结果_20261003已移除。中间文件目前保留供追溯和医生复核。无模型训练、无数据集划分、无云端上传。', '',
        f"配置版本：`{audit['configuration_versions']}`；交付图片复核版本：`{audit['delivery_review_version']}`。"
    ]
    (ROOT/'reports/全量处理交付说明_中文.md').write_text('\n\n'.join(lines),encoding='utf-8')
    print('DELIVERY_NOTES_WRITTEN',flush=True)


if __name__=='__main__':
    write()
