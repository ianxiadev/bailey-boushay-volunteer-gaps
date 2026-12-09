"""
Dante Johnson
CSE 163
Section AE

Tests the statistical functions in cev_atus_analysis.py with assert
statements on small, made-up data.
"""
import pandas as pd

from cev_atus_eda import load_cev_micro
from cev_atus_analysis import (weighted_rate, two_proportion_z_test,
                               compare_groups, compare_days, period_table,
                               period_chi_square)


def test_weighted_rate() -> None:
    #This function tests that weighted_rate uses the survey weights.
    micro = load_cev_micro('test_data/small_cev_micro.csv', 'WA')
    employed = micro[micro['group'] == 'Employed']
    not_employed = micro[micro['group'] == 'Not employed']
    assert weighted_rate(employed, 'supwgt') == 25
    assert weighted_rate(not_employed, 'supwgt') == 50
    assert weighted_rate(micro, 'supwgt') == 37.5


def test_two_proportion_z_test() -> None:
    #This function tests two_proportion_z_test.
    z, p_value = two_proportion_z_test(0.5, 100, 0.3, 100)
    assert round(z, 3) == -2.887
    assert round(p_value, 3) == 0.004
    z, p_value = two_proportion_z_test(0.4, 50, 0.4, 200)
    assert z == 0


def test_compare_groups() -> None:
    #This function tests compare_groups and the success-failure check.
    groups = ['Employed'] * 50 + ['Not employed'] * 50
    same = pd.DataFrame({'group': groups, 'supwgt': 1,
                         'volunteered': ([True] * 25 + [False] * 25) * 2})
    drop = pd.DataFrame({'group': groups, 'supwgt': 1,
                         'volunteered': [True] * 10 + [False] * 40 +
                         [True] * 5 + [False] * 45})
    micro = {'2019': same, '2021': drop, '2023': same}
    results = compare_groups(micro, ['2019', '2021', '2023'], 0.05)
    # rows are All, Employed, Not employed, each 2021 then 2023
    assert round(results.loc[2, 'z'], 3) == -3.145
    assert results['conditions_met'].sum() == 5
    assert results.loc[3, 'z'] == 0


def test_compare_days() -> None:
    #This function tests compare_days for weekday vs. weekend.
    diary = pd.DataFrame({
        'group': ['Employed'] * 200 + ['Not employed'] * 200,
        'weekend': ([False] * 100 + [True] * 100) * 2,
        'volunteered': [True] * 10 + [False] * 90 +
        ([True] * 20 + [False] * 80) * 3,
        'TUFINLWGT': 1})
    results = compare_days(diary, 0.05)
    assert round(results.loc[1, 'z'], 3) == 1.980
    assert results.loc[1, 'significant']
    assert results.loc[2, 'z'] == 0


def test_period_tests() -> None:
    #This function tests period_table and period_chi_square.
    volunteers = pd.DataFrame({
        'group': ['Employed'] * 8 + ['Not employed'] * 8,
        'period': ['Morning'] * 4 + ['Noon'] * 2 + ['Night'] * 2 +
        ['Morning'] * 2 + ['Noon'] * 4 + ['Night'] * 2})
    table = period_table(volunteers)
    assert table.loc['Employed', 'Morning'] == 4
    statistic, p_value, dof, expected = period_chi_square(table)
    assert round(statistic, 3) == 1.333
    no_night = volunteers[volunteers['period'] != 'Night']  # empty period
    assert period_table(no_night)['Night'].sum() == 0


def main():
    test_weighted_rate()
    test_two_proportion_z_test()
    test_compare_groups()
    test_compare_days()
    test_period_tests()
    print('All tests passed')


if __name__ == '__main__':
    main()