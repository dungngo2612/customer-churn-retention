"""Independent small-case optimality oracle and failure boundary for production ILP."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from churn_retention.modules.retention import budget as module
from churn_retention.modules.retention.use_cases import ActionConfig, evaluate_actions, recommend


def inputs(seed=1, size=5):
    rng = np.random.default_rng(seed)
    customers = pd.DataFrame([dict(customerID=f'C{i}', Churn='No', tenure=12,
        MonthlyCharges=float(rng.uniform(20, 120)), Contract='Month-to-month',
        InternetService='DSL', TechSupport='No', OnlineSecurity='No',
        PaymentMethod='Electronic check') for i in range(size)])
    predictions = pd.DataFrame({'customer_id':customers.customerID,
                                'churn_prob':rng.uniform(.03, .95, size)})
    return customers, predictions


@pytest.mark.parametrize('seed', range(8))
def test_matches_exhaustive_oracle(seed):
    c, p = inputs(seed)
    limit = [0, 7.99, 9, 18.25, 27.5, 38, 60, 999][seed]
    actual = module.select_actions_under_budget(c, p, limit)
    _, optimal = module.solve_optimal_budget_brute_force(c, p, limit)
    assert actual.net_value.sum() == pytest.approx(optimal, abs=1e-4)
    assert actual.cost.sum() <= limit + 1e-7
    assert len(actual) == len(c) and actual.customerID.is_unique
    assert actual.attrs['optimization']['status'] == 'optimal'
    legal = evaluate_actions(c, p).set_index(['customerID','action_code'])
    for r in actual.itertuples():
        assert (r.customerID, r.action_code) in legal.index
        assert r.action_code == 'A0' or r.net_value > 0


def test_sufficient_budget_selects_highest_net_value_not_highest_ratio():
    c, p = inputs(size=1)
    c['MonthlyCharges'], p['churn_prob'] = 90., .8
    result = module.select_actions_under_budget(c, p, 100)
    assert result.iloc[0].action_code == 'A3'
    assert result.iloc[0].net_value == pytest.approx(67.4)
    assert result.net_value.sum() == pytest.approx(recommend(c,p).net_value.sum())


def test_zero_cost_fractional_cost_and_empty_cohort():
    c, p = inputs()
    actions = (ActionConfig('A0','None',0,0,0,0,is_no_action=True),
               ActionConfig('FREE','Free',0,0,1,.01),
               ActionConfig('PAID','Paid',.003,.02,.333,.3))
    result = module.select_actions_under_budget(c,p,.00966,actions)
    assert result.cost.sum() <= .00966 + 1e-9
    _, value = module.solve_optimal_budget_brute_force(c,p,.00966,actions)
    assert result.net_value.sum() == pytest.approx(value,abs=1e-4)
    free = module.select_actions_under_budget(c,p,0,actions)
    assert set(free.action_code) == {'FREE'}
    c['Churn'] = 'Yes'
    empty = module.select_actions_under_budget(c,p,10)
    assert empty.empty and list(empty.columns) == module.BUDGET_COLUMNS


@pytest.mark.parametrize('budget', [-1, float('nan'), float('inf')])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        module.select_actions_under_budget(*inputs(),budget)


@pytest.mark.parametrize('status,x,success', [(1,[1],False),(2,None,False),(0,[.4],True),(0,[1],True)])
def test_never_publish_unproven_or_invalid_solver_result(monkeypatch,status,x,success):
    c,p = inputs(size=1)
    # Even success=True must not bypass integrality/budget/objective validation.
    monkeypatch.setattr(module,'milp',lambda **kwargs: OptimizeResult(
        status=status,success=success,x=x,fun=-999.,mip_gap=0))
    with pytest.raises(ValueError):
        module.select_actions_under_budget(c,p,1)
