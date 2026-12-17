"""Two ILP objectives checked against independent enumeration, plus operational flow."""
import itertools
import uuid

import pandas as pd
import pytest

from churn_retention.modules.retention.budget import select_actions_under_budget
from churn_retention.modules.retention.use_cases import ActionConfig, evaluate_actions
from churn_retention.entrypoints.tabler.app import create_app
from churn_retention.entrypoints.tabler.service import Workbench, Scenario
from churn_retention.modules.campaigns import use_cases as campaigns
from fastapi.testclient import TestClient


def sample():
    c = pd.DataFrame([dict(customerID=str(i),Churn='No',tenure=12,MonthlyCharges=charge,
        Contract='Month-to-month',PaymentMethod='Electronic check',InternetService='DSL',
        TechSupport='No',OnlineSecurity='No') for i,charge in enumerate([100,5,20,60])])
    p = pd.DataFrame({'customer_id':c.customerID,'churn_prob':[.8,.5,.3,.6]})
    return c,p


@pytest.mark.parametrize('mode',['profit','retention'])
@pytest.mark.parametrize('limit',[0,9,20,37.5,1000])
def test_both_objectives_match_exhaustive_enumeration(mode,limit):
    c,p = sample()
    options = evaluate_actions(c,p)
    choices = [part.to_dict('records') for _,part in options.groupby('customerID')]
    best = 0
    for combination in itertools.product(*choices):
        cost = sum(row['cost'] for row in combination)
        net = sum(row['net_value'] for row in combination)
        if cost <= limit+1e-9 and net >= -1e-9:
            value = net if mode=='profit' else sum(row['churn_prob']-row['churn_prob_after'] for row in combination)
            best = max(best,value)
    result = select_actions_under_budget(c,p,limit,objective=mode)
    value = result.net_value.sum() if mode=='profit' else (result.churn_prob-result.churn_prob_after).sum()
    assert value == pytest.approx(best,abs=1e-7)
    assert result.cost.sum() <= limit+1e-7
    assert result.net_value.sum() >= -1e-7
    assert len(result)==len(c) and result.customerID.is_unique
    assert result.attrs['optimization']['objective_mode']==mode


def test_retention_can_fund_negative_customer_without_losing_total_value():
    c,p = sample()
    c,p=c.iloc[:2],p.iloc[:2]
    actions=(ActionConfig('A0','None',0,0,0,0,is_no_action=True),
             ActionConfig('A1','Care',10,0,1,.2))
    profit=select_actions_under_budget(c,p,20,actions,objective='profit')
    retention=select_actions_under_budget(c,p,20,actions,objective='retention')
    assert list(profit.action_code)==['A1','A0']
    assert list(retention.action_code)==['A1','A1']
    assert profit.net_value.sum()==pytest.approx(86)
    assert retention.net_value.sum()==pytest.approx(79)
    assert (retention.churn_prob-retention.churn_prob_after).sum()==pytest.approx(.26)
    assert retention.net_value.min()<0


def test_cannot_fund_all_negative_and_reject_unknown_objective():
    c,p=sample();c['MonthlyCharges']=.01
    result=select_actions_under_budget(c,p,1000,objective='retention')
    assert set(result.action_code)=={'A0'}
    with pytest.raises(ValueError):
        select_actions_under_budget(c,p,1000,objective='unknown')


def test_small_solver_gap_is_disclosed_not_claimed_exact(monkeypatch):
    from churn_retention.modules.retention import budget
    original = budget.milp
    def solver(**kwargs):
        result = original(**kwargs)
        result.mip_gap = .0005
        return result
    monkeypatch.setattr(budget,'milp',solver)
    c,p=sample()
    result=select_actions_under_budget(c,p,1000,objective='retention')
    assert result.attrs['optimization']['status']=='within_gap'
    assert result.attrs['optimization']['mip_gap']==.0005
    with pytest.raises(ValueError):
        select_actions_under_budget(c,p,1000,objective='profit')


def test_mode_persists_comparison_is_pure_and_plan_export_snapshot_match(tmp_path):
    c,p=sample()
    bench=Workbench(root=tmp_path,customers=c,predictions=p)
    client=TestClient(create_app(bench))
    before=client.get('/api/overview').json()
    comparison=client.get('/api/objectives/compare').json()
    assert comparison['active']=='profit'
    assert not bench.state_file.exists()
    assert client.get('/api/campaigns').json()==[]
    profit,retention=comparison['items']
    assert retention['expected_retained']>=profit['expected_retained']-1e-8
    assert profit['net']>=retention['net']-1e-8
    after=client.post('/api/scenario',json=Scenario(objective='retention').model_dump()).json()
    assert after['version']!=before['version']
    assert Workbench(root=tmp_path).scenario.objective=='retention'
    page=client.get('/api/customers?action=all').json()
    negative=next(row for row in page['items'] if row['net_value']<0)
    detail=client.get('/api/customers/'+negative['customerID']).json()
    assert detail['plan']['objective']=='retention'
    assert detail['recommendation']['action_code']==negative['action_code']
    assert 'riêng khách' in detail['advisory']['recommendation_summary']
    assert client.post('/api/customers/'+negative['customerID']+'/approve',json={
        'version':before['version'],'action_code':negative['action_code']}).status_code==422
    exported=client.get('/api/customers/export').text
    assert 'optimization_objective' in exported and 'retention' in exported
    reference=client.get('/api/customers/export?scope=unrestricted').text
    assert 'profit' in reference and 'retention' not in reference
    report=client.get('/api/report').text
    assert 'Tối đa khách giữ thêm kỳ vọng' in report
    saved=bench.save_campaign('Dual objective',str(uuid.uuid4()),after['version'])
    snapshot=campaigns.get_campaign(saved['id'],bench.repo())
    assert snapshot.assumptions['objective']=='retention'
    assert snapshot.results['summary']['expected_retained']==pytest.approx(after['budgeted']['expected_retained'])
    assert client.post('/api/scenario',json={**Scenario().model_dump(),'objective':'bad'}).status_code==422
