"""
Dante Johnson
CSE 163
Section AE

Runs the statistical tests for RQ1 and RQ2 on the data cleaned by
cev_atus_eda.py: two-proportion z-tests comparing Washington's
volunteering rates across years (RQ1), and a chi-square test of start
time vs. employment and z-tests of weekday vs. weekend volunteering
(RQ2).
"""
import math

import pandas as pd
from scipy.stats import chi2_contingency, norm

from cev_atus_eda import (CEV_PATH, ACTIVITY_PATH, RESPONDENT_PATH,
                          load_data, clean_cev, clean_volunteering,
                          load_cev_micro, clean_diary_days)


def weighted_rate(people: pd.DataFrame, weight: str) -> float:
    """
    This function returns the weighted percentage of people who
    volunteered.
    """
    weights = people[weight]
    return float((weights * people['volunteered']).sum() / weights.sum()
                 * 100)


def two_proportion_z_test(p1: float, n1: int,
                          p2: float, n2: int) -> tuple[float, float]:
    """
    This function runs a two-proportion z-test and returns z and the
    p-value.
    """
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / standard_error
    return float(z), float(2 * norm.sf(abs(z)))


def compare_groups(micro: dict[str, pd.DataFrame], years: list[str],
                   alpha: float) -> pd.DataFrame:
    """
    This function z-tests each later year against the first year for
    all respondents and each employment group.
    """
    rows = []
    for group in ['All', 'Employed', 'Not employed']:
        samples = []
        for year in years:
            df = micro[year]
            if group != 'All':
                df = df[df['group'] == group]
            samples.append((weighted_rate(df, 'supwgt') / 100, len(df)))
        base_rate, base_n = samples[0]
        for year, (rate, n) in zip(years[1:], samples[1:]):
            z, p_value = two_proportion_z_test(base_rate, base_n, rate, n)
            expected = [base_n * base_rate, base_n * (1 - base_rate),
                        n * rate, n * (1 - rate)]
            rows.append({'group': group, 'comparison': years[0] + ' vs '
                         + year, 'base_rate': base_rate * 100,
                         'rate': rate * 100,
                         'change': (rate - base_rate) * 100,
                         'base_n': base_n, 'n': n, 'z': z,
                         'p_value': p_value,
                         'significant': p_value < alpha,
                         'conditions_met': min(expected) >= 10})
    return pd.DataFrame(rows)


def compare_days(diary: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """
    This function z-tests weekday vs. weekend volunteering for all
    respondents and each employment group.
    """
    rows = []
    for group in ['All', 'Employed', 'Not employed']:
        df = diary
        if group != 'All':
            df = df[df['group'] == group]
        weekday = df[~df['weekend']]
        weekend = df[df['weekend']]
        p1 = weighted_rate(weekday, 'TUFINLWGT') / 100
        p2 = weighted_rate(weekend, 'TUFINLWGT') / 100
        z, p_value = two_proportion_z_test(p1, len(weekday), p2,
                                           len(weekend))
        rows.append({'group': group, 'weekday_rate': p1 * 100,
                     'weekend_rate': p2 * 100, 'weekday_n': len(weekday),
                     'weekend_n': len(weekend), 'z': z,
                     'p_value': p_value, 'significant': p_value < alpha})
    return pd.DataFrame(rows)


def period_table(volunteering: pd.DataFrame) -> pd.DataFrame:
    """This function counts volunteers in each group and time period."""
    table = pd.crosstab(volunteering['group'], volunteering['period'])
    return table.reindex(columns=['Morning', 'Noon', 'Night'],
                         fill_value=0)


def period_chi_square(table: pd.DataFrame) -> tuple[float, float, int,
                                                    pd.DataFrame]:
    """
    This function runs a chi-square test of independence on a table
    of counts.
    """
    statistic, p_value, dof, expected = chi2_contingency(table)
    expected = pd.DataFrame(expected, index=table.index,
                            columns=table.columns)
    return float(statistic), float(p_value), int(dof), expected


def main():
    state = 'WA'
    years = ['2019', '2021', '2023']
    alpha = 0.05

    # RQ1: z-tests on Washington's CEV microdata, checking first that
    # the weighted rates match the published state-level rates
    cev = clean_cev(load_data(CEV_PATH))
    one_state = cev[cev['State'] == state]
    print('RQ1: published rates\n', one_state.loc[:, years])
    micro = {}
    for year in years:
        micro[year] = load_cev_micro('data/CEV_' + year + '.csv', state)
        rate = weighted_rate(micro[year], 'supwgt')
        print('RQ1:', year, micro[year]['group'].value_counts().to_dict(),
              'weighted rate', round(rate, 1))
    results = compare_groups(micro, years, alpha)
    print(results.round(4).to_string(index=False))

    # RQ2: chi-square test of start period vs. employment group
    volunteering = clean_volunteering(load_data(ACTIVITY_PATH),
                                      load_data(RESPONDENT_PATH))
    table = period_table(volunteering)
    statistic, p_value, dof, expected = period_chi_square(table)
    print('\nRQ2: observed counts\n', table)
    print('Smallest expected count:', round(expected.min().min(), 1))
    print('chi-square =', round(statistic, 3), 'dof =', dof,
          'p =', round(p_value, 6))

    # RQ2: weekday vs. weekend volunteering within each group
    diary = clean_diary_days(load_data(ACTIVITY_PATH),
                             load_data(RESPONDENT_PATH))
    print('\nRQ2: weekday vs. weekend')
    print(compare_days(diary, alpha).round(4).to_string(index=False))


if __name__ == '__main__':
    main()