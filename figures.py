"""Regenerate Figures 2, 3 and 5--9 and the raw/QC/S1--S5 performance table."""
import matplotlib
matplotlib.use('Agg')

import anisotropy
import figure2
import figure3
import figure5
import figure9
import scenarios
import spectra


if __name__ == '__main__':
    figure2.main()
    figure3.main()
    figure5.main()
    anisotropy.main()
    spectra.main()
    figure9.make()
    scenarios.main()
