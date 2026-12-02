'''
fig_power_law_breakdown_variants.py - four variants of Figure 2 (an exact power law in the effective
drive after normalization; closed form), one per test-stimulus size and contrast:

  large test stimulus (covers all 6 RFs; unadapted RFs stay in the normalization pool), c = 80% and 5%
  test stimulus the same size as the adaptor (only adapted RFs in the pool),            c = 80% and 5%

Adaptation and test use the same contrast. The five curves are fixed adaptor sizes (in receptive
fields, the same in all four figures), chosen to give 20/40/60/80/95% of the pool with a large test
at c = 80%, so that variant equals Figure 2. Legends give each size's resulting adapted share of the
normalization pool. Panels as in Figure 2, except that panel c is plotted against adaptor size and
panel a's legend sits below the panels.

Input:  results/power_law/breakdown_variants.npz (analysis/power_law.py --variants)
Output: results/power_law/figures/fig_power_law_breakdown_{large,same_size}_test_c{80,05}.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_breakdown_variants.py
'''

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from _style import REPO_ROOT, MM, save
from fig_power_law_circuit import FONT_RC, FIG_HEIGHT
from fig_power_law_breakdown import draw_breakdown

TEST_NAME = {'large': ('large_test', 'Large test stimulus (all 6 RFs)'),
             'same': ('same_size_test', 'Test stimulus the same size as the adaptor')}
SCATTER = (0, 2, 4)   # low / medium / high adaptor size in panel b


def main(results_dir=os.path.join(REPO_ROOT, 'results', 'power_law')):
    d = np.load(os.path.join(results_dir, 'breakdown_variants.npz'))
    n_sets = int(d['n_sets'])
    paths = []
    for key in d['keys']:
        key = str(key)
        test, cpart = key.split('_c')
        v = {k.split('__')[1]: d[k] for k in d.files if k.startswith(key + '__')}
        labels = [f'{k:.1f} RFs ({s:.0%} of pool)' for k, s in zip(v['sizes'], v['shares'])]
        stem, title = TEST_NAME[test]
        with plt.rc_context(FONT_RC):
            fig = draw_breakdown(v['p'], v['no_norm'], v['curves'], v['x'], v['y'], float(v['beta']), labels, SCATTER,
                                 v['summary'], 'Adaptor size\n(receptive fields)', (0, n_sets), [0, n_sets // 2, n_sets],
                                 suptitle=f'{title}, contrast {int(cpart)}%', legend_below=True,
                                 height=FIG_HEIGHT + 22 * MM)
        paths += save(fig, os.path.join(results_dir, 'figures'), f'fig_power_law_breakdown_{stem}_c{cpart}')
    return paths


if __name__ == '__main__':
    print('\n'.join(main(*sys.argv[1:2])))
