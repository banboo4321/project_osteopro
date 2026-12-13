"""Isolated CT worker used by the web job queue (no Flask dependency)."""
from pathlib import Path
import argparse
import json
import os
import sys
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
# Executed on import too, so spawned nnU-Net workers share Unicode-safe IO.
from ctpipeline.imageio import install_unicode_nifti_bridge
install_unicode_nifti_bridge()


def write_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job-dir', type=Path, required=True)
    job = parser.parse_args().job_dir.resolve()
    progress_file = job / 'progress.json'

    def progress(stage, percent, message, **extra):
        write_json(progress_file, dict(stage=stage, progress=percent, message=message, **extra))

    try:
        from ctpipeline.common import Config
        from ctpipeline.cli import inventory_load, process
        import numpy as np
        cfg = Config(job / 'config.json')
        progress('inventory', 8, '正在整理 DICOM 并选择 CT 序列。')
        inventory, _ = inventory_load(cfg)
        if len(inventory['cases']) != 1:
            progress('inventory', 8, '请一次上传一位患者的 CT；本次识别到的病例数量不为 1。')
            return 1
        case_id = inventory['cases'][0]
        if not inventory['selection']:
            choices = [{k: row[k] for k in ('case_id', 'series_id', 'study_id', 'slice_count', 'kernel_type', 'slice_spacing_mm', 'scan_extent_mm')}
                       for row in inventory['series'] if row['eligible']]
            if choices:
                progress('inventory', 10, '发现多个可用 CT 序列，请选择本次要处理的序列。', series_options=choices)
                return 10
            reasons = sorted({reason for row in inventory['series'] for reason in row['exclusion_reasons']})
            progress('inventory', 8, '没有可处理的 CT 序列，请检查切片数量、层间距和空间完整性。', issues=reasons)
            return 1

        stages = {'convert': (18, 30, 'DICOM 三维转换'), 'segment': (35, 65, '椎体及椎体主体分割'),
                  'roi': (70, 78, 'T10–T12 固定网格提取'), 'qc': (80, 88, '空间与完整性质控')}

        def stage_progress(case, stage, state):
            start, finish, message = stages[stage]
            progress(stage, finish if state == 'complete' else start,
                     message + ('已完成。' if state == 'complete' else '中，请稍候。'))

        process(cfg, only_case=case_id, progress=stage_progress)
        case_dir = cfg.run / 'cases' / case_id
        status = json.loads((case_dir / 'case_status.json').read_text(encoding='utf-8'))
        if status.get('status') == 'failed':
            progress(status.get('failed_stage', 'pipeline'), 35,
                     'CT 处理阶段未完成，请检查本地 worker.log 后重试。')
            return 1
        rows = json.loads((case_dir / 'roi' / 'vertebrae.json').read_text(encoding='utf-8'))
        by_name = {row['vertebra']: row for row in rows}
        required = ['T10', 'T11', 'T12']
        previews = {}
        for key, filename in [('overview', 'spine_overview.png'), *((v, v + '_overlay.png') for v in required)]:
            path = case_dir / 'qc' / filename
            if path.is_file():
                previews[key] = path.relative_to(job).as_posix()
        quality = [{'vertebra': v, 'status': by_name.get(v, {}).get('status', 'missing_unknown'),
                    'issues': by_name.get(v, {}).get('issues', [])} for v in required]
        output = dict(previews=previews, quality=quality, npy=[],
                      preprocessing={'profile': 'fixed-grid-96-hu-v1', 'shape_dhw': [96, 128, 128],
                                     'spacing_xyz_mm': [1, 1, 1], 'orientation': 'RAS',
                                     'stored_values': 'HU', 'model_normalization': 'per_patch_zscore'})
        problems = [row['vertebra'] for row in quality if row['status'] != 'valid']
        if problems:
            write_json(job / 'output.json', output)
            progress('qc', 88, '、'.join(problems) + ' 的完整性或分割结果需要复核；可先查看质控图，再补充影像重新处理。')
            return 20
        model_inputs = job / 'model_inputs'
        model_inputs.mkdir(exist_ok=True)
        for vertebra in required:
            path = case_dir / 'roi' / by_name[vertebra]['roi_file']
            with np.load(path, allow_pickle=False) as bundle:
                hu = bundle['hu']
                if hu.shape != (96, 128, 128) or hu.dtype != np.float32 or not np.isfinite(hu).all():
                    raise ValueError('INVALID_MODEL_ROI')
                target = model_inputs / (vertebra + '_patch.npy')
                np.save(target, hu, allow_pickle=False)
            output['npy'].append(target.relative_to(job).as_posix())
        write_json(job / 'output.json', output)
        progress('ready', 90, '三个椎体数组已通过质控，准备模型预测。')
        return 0
    except Exception:
        import traceback
        traceback.print_exc()
        progress('pipeline', 5, 'CT 处理环境或影像处理出现异常，请检查本地 worker.log。')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
