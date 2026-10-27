"""Read explicitly linked conversion metadata only; never infer hospital IDs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import defaultdict
import numpy as np
import pandas as pd


FIELDS = ['slice_count', 'pixel_spacing_row_col_mm', 'slice_spacing_mm', 'slice_thickness_mm',
          'kernel', 'kernel_type', 'kvp', 'manufacturer', 'scanner_model', 'enhancement']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--links',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    links=json.loads(a.links.read_text(encoding='utf-8'));assert len(links)==2103
    by_patient=defaultdict(list)
    for r in links:
        assert r['mask_link_status']=='verified_image_and_masks'
        by_patient[r['patient_id']].append(r)
    assert len(by_patient)==330
    tables={};case_cache={};used={str(a.links):sha(a.links)};rows=[];scope=[]
    for pid,patches in sorted(by_patient.items()):
        cases=sorted({str(Path(r['npz']).parents[1]) for r in patches})
        matched=[]
        for name in cases:
            case=Path(name);run=case.parent.parent
            if run not in tables:
                p=run/'series_table.csv'
                with p.open(encoding='utf-8-sig',newline='') as f:tables[run]=list(csv.DictReader(f))
                used[str(p)]=sha(p)
            status_path=case/'case_status.json';status=json.loads(status_path.read_text(encoding='utf-8-sig'))
            used[str(status_path)]=sha(status_path)
            found=[r for r in tables[run] if r['case_id']==case.name and r['series_id']==status['series_id']]
            assert len(found)==1,(pid,'case/series technical metadata is not unique')
            matched.append(found[0]);scope.append(dict(patient_id=pid,run=str(run),case_id=case.name,
                 series_id=status['series_id'],linked_patch_count=sum(str(Path(r['npz']).parents[1])==name for r in patches)))
        result=dict(patient_id=pid,n_patches=len(patches),n_linked_processing_cases=len(cases));conflicts=[]
        for key in FIELDS:
            values=sorted({str(m.get(key,'')).strip() for m in matched if str(m.get(key,'')).strip()})
            result[key]=values[0] if len(values)==1 else ''
            if len(values)>1:conflicts.append(key)
        result['conflicting_fields']=';'.join(conflicts);result['hospital_id']='unavailable'
        rows.append(result)
    frame=pd.DataFrame(rows);frame.to_csv(a.out/'development_acquisition_metadata.csv',index=False)
    pd.DataFrame(scope).to_csv(a.out/'explicit_metadata_scope.csv',index=False)
    counts=[]
    for key in FIELDS:
        for value,n in frame[key].replace('','<missing>').value_counts(dropna=False).items():
            counts.append(dict(field=key,value=value,n_patients=int(n)))
    pd.DataFrame(counts).to_csv(a.out/'acquisition_value_counts.csv',index=False)
    numeric=[]
    for key in ('slice_spacing_mm','slice_thickness_mm','kvp'):
        x=pd.to_numeric(frame[key],errors='coerce')
        numeric.append(dict(field=key,n_observed=int(x.notna().sum()),n_unknown=int(x.isna().sum()),
             minimum=float(x.min()),q25=float(x.quantile(.25)),median=float(x.median()),q75=float(x.quantile(.75)),maximum=float(x.max())))
    pd.DataFrame(numeric).to_csv(a.out/'numeric_summary.csv',index=False)
    audit=dict(status='completed',n_patients=330,n_exactly_linked_patches=2103,n_processing_cases=len(scope),
          technical_conflict_patients=int(frame.conflicting_fields.ne('').sum()),input_metadata_sha256=used,
          original_ct_read=False,holdout_images_read=False,features_used_for_model_fitting=False,
          hospital_id_inferred=False,source='selected series identified by exact linked case_status.series_id')
    (a.out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 开发队列扫描元信息核对','', '日期：2026-10-19。仅按006已验证影像哈希关联的处理路径，读取series_table.csv和case_status.json；没有重遍历原始CT或读取59名历史留出影像。','',
           '330人/2103已配对patch；不推断医院。任何多来源技术字段冲突保留为空并记录，不能替合作者擅自选择。','',
           '## 数值摘要','',pd.DataFrame(numeric).to_string(index=False),'','## 设备字段','']
    for key in ('manufacturer','scanner_model','kernel','enhancement'):
        lines.append(key+'：'+json.dumps(frame[key].replace('','<missing>').value_counts().to_dict(),ensure_ascii=False))
    lines+=['','层间距是相邻重建切片位置的间隔；层厚是重建切片的厚度，两者不是同一字段。1mm输出网格也不能替代原始扫描层厚。本表是处理日志所存DICOM技术字段，临床合作者还应核实协议来源和有效值，不能将未知增强状态当平扫。','',
            '本补充仅用于论文数据描述，没有加入预测输入、改变划分、做设备分层调参或恢复医院身份。多中心来源及伦理“无问题”来自合作者陈述，具体中心/审批编号仍未在元信息中确证。']
    (a.out/'扫描元信息核对_20261019.md').write_text('\n\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='input_metadata_sha256'},ensure_ascii=False))
    print(pd.DataFrame(numeric).to_string(index=False))
    print(frame.manufacturer.value_counts().to_dict())


if __name__=='__main__':main()
