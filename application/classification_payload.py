"""Small JSON contract shared by archives and optional AI result context."""
import math
import re

CLASSES = ['正常', '骨量减少', '骨质疏松']


def validate_classification(value, include_metadata=True):
    if not isinstance(value, dict):
        raise ValueError('分类结果应为包含类别和三类得分的对象。')
    if set(value) - {'label', 'class_name', 'probabilities', 'model_epoch', 'model_sha256', 'input_spec'}:
        raise ValueError('分类结果包含未知字段。')
    label = value.get('label')
    if isinstance(label, bool) or not isinstance(label, int) or label not in range(3):
        raise ValueError('分类编码应为 0、1 或 2。')
    if value.get('class_name') != CLASSES[label]:
        raise ValueError('分类编码与类别名称不一致。')
    scores = value.get('probabilities')
    if not isinstance(scores, dict) or set(scores) != set(CLASSES):
        raise ValueError('分类得分必须包含正常、骨量减少、骨质疏松三项。')
    normalized = {}
    for name in CLASSES:
        score = scores[name]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('分类得分应为 0 至 1 之间的有限数值。')
        normalized[name] = float(score)
    if not math.isclose(sum(normalized.values()), 1., rel_tol=0., abs_tol=1e-5):
        raise ValueError('三类得分之和应为 1。')
    if max(range(3), key=lambda i: normalized[CLASSES[i]]) != label:
        raise ValueError('分类名称应与最高得分类别一致。')
    result = {'label': label, 'class_name': CLASSES[label], 'probabilities': normalized}
    if include_metadata:
        if 'model_epoch' in value:
            epoch = value['model_epoch']
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
                raise ValueError('分类模型轮次无效。')
            result['model_epoch'] = epoch
        if 'model_sha256' in value:
            digest = value['model_sha256']
            if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise ValueError('分类模型校验值无效。')
            result['model_sha256'] = digest
        if 'input_spec' in value:
            if not isinstance(value['input_spec'], dict):
                raise ValueError('分类输入配置无效。')
            result['input_spec'] = value['input_spec']
    return result
