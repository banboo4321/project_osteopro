"""Shared prediction archive for NPY and DICOM workflows."""
import math
import json
from classification_payload import validate_classification
from database import Patient, Examination, Result, SessionLocal


def patient_fields(values):
    def field(key, limit, default=''):
        return str(values.get(key) or default).strip()[:limit]
    age_raw = field('age', 4)
    age = int(age_raw) if age_raw.isdigit() else None
    if age is not None and not 0 <= age <= 130:
        raise ValueError('年龄应在 0 至 130 之间。')
    raw_score = field('dxa_t_score', 30)
    try:
        score = float(raw_score) if raw_score else None
    except ValueError as exc:
        raise ValueError('DXA 报告 T 值应填写数值，或留空。') from exc
    if score is not None and (not math.isfinite(score) or not -20 <= score <= 20):
        raise ValueError('请核对 DXA 报告 T 值。')
    return dict(name=field('name', 100, '匿名患者'), record_no=field('record_no', 50),
                gender=field('gender', 10), age=age,
                fracture_history=field('history', 20, '无'), dxa_t_score=score)


def result_classification(result):
    raw = result.classification_json
    if not raw:
        return None
    try:
        return validate_classification(json.loads(raw))
    except (ValueError, TypeError):
        return None


def archive_prediction(prediction, filenames, operator, fields):
    # Numeric values keep compatibility with historical BMD-only callers.
    classification = None
    if isinstance(prediction, dict):
        bmd = prediction['bmd']
        classification = validate_classification(prediction.get('classification'))
    else:
        bmd = prediction
    if not math.isfinite(bmd):
        raise ValueError('模型返回了非有限数值。')
    session = SessionLocal()
    try:
        patient = session.query(Patient).filter_by(record_no=fields['record_no']).first() if fields['record_no'] else None
        if patient is None:
            patient = Patient(**{k: fields[k] for k in ('name', 'record_no', 'gender', 'age', 'fracture_history')})
            session.add(patient)
            session.flush()
        examination = Examination(patient_id=patient.id, operator=operator,
                                  **dict(zip(('t10_file', 't11_file', 't12_file'), filenames)))
        session.add(examination)
        session.flush()
        score = fields.get('dxa_t_score')
        conclusion = ('BMD 与三分类预测已完成：' + classification['class_name'] if classification else 'BMD 预测已完成')
        session.add(Result(examination_id=examination.id, bmd=round(bmd, 2),
                           t_score=score, z_score=None, conclusion=conclusion,
                           classification_json=json.dumps(classification, ensure_ascii=False, allow_nan=False) if classification else None))
        result = dict(success=True, bmd=round(bmd, 2), bmd_unit='g/cm²',
                      t_score=score, t_score_is_estimate=False,
                      t_score_source='DXA 报告录入' if score is not None else None,
                      z_score=None, conclusion=conclusion, classification=classification,
                      examination_id=examination.id, patient_id=patient.id)
        session.commit()
        return result
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
