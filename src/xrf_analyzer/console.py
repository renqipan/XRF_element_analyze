"""Human-readable terminal results shared by single and directory analysis."""
from pathlib import Path
import math
from .element_prior import supported_for_reporting
from .quantification import CONDITIONAL_AREA_STATUS, VALID_DENSITY_STATUSES


def print_run_summary(result, stream=None):
    summary = result['summary']
    filename = Path(summary['input_files']['sample_spectrum']['path']).name
    candidates = result['identification'].candidates
    supported = candidates.loc[supported_for_reporting(candidates), 'Element'].tolist()
    possible = summary.get('elements_need_confirmation', [])
    print('\n样品：' + filename, file=stream, flush=True)
    print('确定存在（证据支持）：' + (', '.join(supported) or '无'), file=stream)
    print('相对面密度比值（表观值）：', file=stream)
    measured=summary.get('measured_background',{})
    if measured.get('enabled'):
        print('  实测背景全谱scale：%.6g' % measured['scale'],file=stream)
    if summary.get('quantification_method')=='local-peaks':
        print('  定量依据：局部净峰面积 / 相对灵敏度',file=stream)
    if result['density'].empty:
        print('  无可报告的元素', file=stream)
    for row in result['density'].itertuples(index=False):
        identity = '（待定）' if row.Element in possible else ''
        if row.Quantification_Status == CONDITIONAL_AREA_STATUS:
            identity = '（待定，弱峰）'
        element = row.Element + identity
        ratio = row.Relative_to_Reference
        if ratio is not None and math.isfinite(float(ratio)):
            print('  %s / %s = %.6g' % (element, row.Reference_Element, ratio), file=stream)
        else:
            reason = row.Quantification_Status
            if reason == 'local_area_not_estimable':
                reason = row.Measurement_Failure_Reason or reason
            if reason in VALID_DENSITY_STATUSES:
                reason = '参考元素暂不可估计'
            print('  %s：暂不可估计（%s）' % (element, reason), file=stream)
    print('可能存在（待定）：' + (', '.join(possible) or '无'), file=stream, flush=True)


def print_failed_summary(spectrum, error, stream=None):
    print('\n样品：' + Path(spectrum).name, file=stream)
    print('分析失败：' + str(error), file=stream)
    print('确定存在：无法判定；相对面密度比值：不可估计；可能存在：无法判定', file=stream, flush=True)
