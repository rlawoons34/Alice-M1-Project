"""모든 특징 쌍을 페이지 단위로 묶어 저장합니다."""
from itertools import combinations, islice
import math
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

METADATA_COLUMNS = {'path', 'label', 'prediction', 'fold', 'episode_id', 'point_id', 'misclassified'}


def feature_columns(columns, snapshot=None, group=None):
    recorded = snapshot.get('feature_groups', {}).get(group) if snapshot else None
    if recorded is not None and tuple(recorded) != ('statistics',):
        names = list(recorded)
    else:
        names = [name for name in columns if name not in METADATA_COLUMNS]
    if len(names) != len(set(names)) or any(name not in columns for name in names):
        raise ValueError('저장된 그룹 특징과 CSV 컬럼이 일치하지 않습니다.')
    return names


def choose_features(available, selected=None):
    names = list(available) if selected is None else list(selected)
    if len(names) < 2:
        raise ValueError('특징 간 산점도에는 서로 다른 특징이 2개 이상 필요합니다. 다른 그룹을 선택하세요.')
    if len(names) != len(set(names)):
        raise ValueError('비교할 특징에 중복이 있습니다.')
    unknown = set(names) - set(available)
    if unknown:
        raise ValueError(f'선택한 그룹에 없는 특징입니다: {sorted(unknown)}')
    return names


def axis_label(name, config):
    unit = config.get('position_unit')
    suffix = ''
    if name.startswith('opening_mean_finger_progress_rate__') or name in {
        'opening_mean_four_finger_progress_rate', 'opening_thumb_minus_four_finger_progress_rate',
    }:
        suffix = ' (1/s)'
    elif name.endswith('_linear_speed_m_s'):
        suffix = ' (m/s)'
    elif name.endswith(('_height_m', '_height_change_m')):
        suffix = ' (m)'
    elif name.endswith('_s') or name.startswith('stage_duration_s__'):
        suffix = ' (s)'
    elif unit:
        if 'acceleration' in name:
            suffix = f' ({unit}/s²)'
        elif 'speed' in name or name == 'opening_joint_velocity_std':
            suffix = f' ({unit}/s)'
        elif name.startswith(('mean__', 'std__', 'min__', 'max__', 'pre_opening_mean_finger_position__')) or 'travel' in name or 'tracking_error' in name:
            suffix = f' ({unit})'
    return '\n'.join(textwrap.wrap(name.replace('_', ' ') + suffix, width=38))


def draw_pair(ax, df, x, y, config, annotate, highlight_errors, compact=False):
    size = 28 if compact else 80
    for label, color, marker, name in [(0, '#c44938', 'X', 'Failure (0)'),
                                       (1, '#1976b8', 'o', 'Success (1)')]:
        points = df[df.label == label]
        ax.scatter(points[x], points[y], c=color, marker=marker, s=size,
                   alpha=.8, label=f'{name}: {len(points)}', zorder=3)
    wrong = df[df.misclassified]
    if highlight_errors and not wrong.empty:
        ax.scatter(wrong[x], wrong[y], facecolors='none', edgecolors='#202020',
                   linewidths=1.1, s=size * 2.7, label=f'OOF errors: {len(wrong)}', zorder=4)
    if compact:
        # Compact pages use short IDs; the full episode paths remain in scatter_points.csv.
        for idx, row in df.iterrows():
            if annotate == 'none' or (annotate == 'errors' and not row.misclassified):
                continue
            ax.annotate(row.point_id, (row[x], row[y]), xytext=(3, 4 if idx % 2 else -8),
                        textcoords='offset points', fontsize=4.5, alpha=.85)
    ax.set_xlabel(axis_label(x, config), fontsize=8 if compact else 10)
    ax.set_ylabel(axis_label(y, config), fontsize=8 if compact else 10)
    ax.tick_params(labelsize=7 if compact else 9)
    ax.grid(alpha=.2)
    ax.margins(.14)
    ax.legend(loc='best', fontsize=6 if compact else 9)


def save_pairwise_reports(df, features, output, title, config, annotate='none', pairs_per_page=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    count = len(features) * (len(features) - 1) // 2
    page_count = math.ceil(count / pairs_per_page)
    columns = 1 if pairs_per_page == 1 else 2 if pairs_per_page <= 6 else 3
    index = []
    # One PDF for labels and one for errors; no per-pair image files.
    for highlight, stem in [(False, 'pairwise_labels'), (True, 'pairwise_oof_errors')]:
        pairs = iter(combinations(features, 2))
        with PdfPages(output / f'{stem}.pdf') as pdf:
            pdf.infodict()['Title'] = title
            for page in range(1, page_count + 1):
                batch = list(islice(pairs, pairs_per_page))
                page_columns = min(columns, len(batch))
                page_rows = math.ceil(len(batch) / page_columns)
                fig, axes = plt.subplots(page_rows, page_columns, figsize=(page_columns * 6.2, page_rows * 4.5),
                                         layout='constrained', squeeze=False)
                for panel, ((x, y), ax) in enumerate(zip(batch, axes.flat), start=1):
                    draw_pair(ax, df, x, y, config, annotate, highlight, compact=True)
                    pair_id = (page - 1) * pairs_per_page + panel
                    ax.set_title(f'Pair {pair_id}', fontsize=9)
                    if not highlight:
                        index.append({'pair': pair_id, 'x_feature': x, 'y_feature': y,
                                      'pdf_page': page, 'panel': panel})
                for ax in list(axes.flat)[len(batch):]:
                    ax.set_visible(False)
                kind = 'OOF errors highlighted' if highlight else 'Actual labels'
                fig.suptitle(f'{title}\n{kind} | {len(features)} features, {count} pairs | page {page}/{page_count}', fontsize=11)
                fig.supxlabel('Original feature values; no projection, jitter, refitting, or decision boundaries.', fontsize=8)
                pdf.savefig(fig, dpi=150)
                if page == 1:
                    fig.savefig(output / f'{stem}_preview.png', dpi=150)
                plt.close(fig)
                if page == 1 or page % 10 == 0 or page == page_count:
                    print(f'{stem}: {page}/{page_count}페이지', flush=True)
    pd.DataFrame(index).to_csv(output / 'pair_index.csv', index=False)
    return {'pair_count': count, 'page_count_per_pdf': page_count}
