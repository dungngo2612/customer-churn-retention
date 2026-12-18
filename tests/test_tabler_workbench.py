"""Exercise the new presentation boundary with isolated data and databases."""
import io
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from churn_retention.entrypoints.tabler.app import create_app
from churn_retention.entrypoints.tabler.service import Scenario, Workbench
from churn_retention.modules.campaigns import use_cases as campaigns


@pytest.fixture
def bench(tmp_path):
    rows = [dict(customerID=f'C[{i:02}]', gender='Female', SeniorCitizen=0,
                 Partner='No', Dependents='No', tenure=12, PhoneService='Yes',
                 MultipleLines='No', InternetService='DSL', OnlineSecurity='No',
                 OnlineBackup='No', DeviceProtection='No', TechSupport='No',
                 StreamingTV='No', StreamingMovies='No', Contract='Month-to-month',
                 PaperlessBilling='Yes', PaymentMethod='Electronic check',
                 MonthlyCharges=70., TotalCharges=840., Churn='No') for i in range(23)]
    customers = pd.DataFrame(rows)
    predictions = pd.DataFrame({'customer_id': customers.customerID, 'churn_prob': .8})
    return Workbench(root=tmp_path, customers=customers, predictions=predictions)


@pytest.fixture
def client(bench):
    return TestClient(create_app(bench))


def test_gmail_only_sends_to_selected_address(bench, client, monkeypatch):
    from unittest.mock import MagicMock
    from churn_retention.entrypoints.tabler import demo_email
    smtp = MagicMock()
    monkeypatch.setattr(demo_email.smtplib, "SMTP_SSL", smtp)
    monkeypatch.setenv("GMAIL_SENDER", "demo@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setenv("DEMO_EMAIL_TO", "first@example.invalid, second@example.invalid")
    config = client.get('/api/demo-email').json()
    assert config['provider'] == 'Gmail'
    assert len(config['recipients']) == 2
    url = '/api/customers/C%5B00%5D/demo-email'
    body = dict(version=bench.overview()['version'], action_code='A3',
                recipient='outside@example.invalid', subject='Hỗ trợ', text='Xin chào')
    assert client.post(url, json=body).status_code == 403
    smtp.assert_not_called()
    body['recipient'] = config['recipients'][1]
    assert client.post(url, json=body).status_code == 200
    assert client.post(url, json=body).status_code == 409
    sent = smtp.return_value.__enter__.return_value.send_message
    sent.assert_called_once()
    assert str(sent.call_args.args[0]['To']) == 'second@example.invalid'
    local = TestClient(client.app, base_url="http://localhost:8508", client=("127.0.0.1", 45678))
    assert local.get('/api/demo-email').json()['custom']
    headers = {'Origin': 'http://localhost:8508'}
    body['recipient'] = 'another@example.invalid'
    assert local.post(url, json=body).status_code == 403
    assert local.post(url, json=body, headers={**headers, 'X-Forwarded-For':'192.0.2.5'}).status_code == 403
    assert local.post(url, json=dict(body, recipient='a@b.com,c@d.com'), headers=headers).is_error
    assert local.post(url, json=body, headers=headers).status_code == 200
    assert sent.call_count == 2
    assert str(sent.call_args.args[0]['To']) == body['recipient']


def test_direct_mail(bench, client, monkeypatch):
    monkeypatch.delenv('GMAIL_SENDER', raising=False)
    monkeypatch.delenv('GMAIL_APP_PASSWORD', raising=False)
    from churn_retention.entrypoints.tabler import demo_email
    monkeypatch.setenv("RESEND_API_KEY", "")
    monkeypatch.setenv("DEMO_EMAIL_TO", "")
    url = '/api/customers/C%5B00%5D/demo-email'
    address = 'demo@example.invalid'
    body = dict(version=bench.overview()['version'], action_code='A3', recipient=address,
                subject='Tư vấn', text='Chào bạn')
    calls = []
    receipt = uuid.uuid4()

    def mock_delivery(key, payload, token):
        calls.append((payload, token))
        return receipt

    monkeypatch.setattr(demo_email, 'deliver', mock_delivery)
    assert client.post(url, json=body).status_code == 403
    (bench.root / '.env').write_text(f'RESEND_API_KEY=re_test\nDEMO_EMAIL_TO={address}\n')
    assert client.get('/api/demo-email').json() == {'recipient': address}
    for fields in [dict(recipient='other@example.invalid'), dict(action_code='A1'),
                   dict(version='old'), dict(subject='a\nb'), dict(text='  ')]:
        assert client.post(url, json={**body, **fields}).is_error
    assert not calls
    for _ in range(2):
        rows = client.post(url, json=body).json()
        assert len(rows) == 1 and rows[0]['status'] == 'waiting'
    assert calls[0] == calls[1]
    assert calls[0][0]['to'] == [address]


def test_classroom_mail(bench, monkeypatch, tmp_path):
    import hashlib
    from churn_retention.entrypoints.tabler import google_mail
    from churn_retention.entrypoints.tabler.public_demo import create_demo
    monkeypatch.setenv('RAILWAY_VOLUME_MOUNT_PATH', str(tmp_path))
    monkeypatch.setenv('MAIL_PIN_DIGEST', hashlib.sha256(b'1234567890').hexdigest())
    monkeypatch.setattr(google_mail, 'today', lambda: '2026-12-18')
    calls = []
    def fake(token, mail):
        calls.append(mail.subject)
        return 200 if mail.subject != 'invalid' else 401
    monkeypatch.setattr(google_mail, 'transmit', fake)
    app = create_demo(bench)
    headers = {'origin':'http://testserver', 'authorization':'Bearer fake-for-testing'}
    with TestClient(app, headers=headers) as a, TestClient(app, headers=headers) as b:
        version = a.get('/api/overview').json()['version']
        path = '/api/customers/C%5B00%5D/gmail'
        body = dict(version=version, action_code='A3', recipient='demo@example.invalid',
                    subject='check', text='Chào bạn')
        credentials = dict(pin='1234567890', client_id='sample.apps.googleusercontent.com')
        unlock = '/api/mail/unlock'
        assert a.post(unlock, json={'pin':'0'}).status_code == 403
        assert a.post(unlock, json=credentials).json()['remaining'] == 10
        assert b.post(path, json=body).status_code == 403
        assert a.post(path, json=dict(body,subject='invalid')).status_code == 502
        assert a.post(path, json=body).json()['remaining'] == 9
        assert a.post(path, json=body).status_code == 409
        assert b.post(unlock, json={'pin':credentials['pin']}).json()['remaining'] == 9
        for i in range(9):
            assert b.post(path, json=dict(body,subject=str(i))).json()['remaining'] == 8-i
        assert a.post(path, json=dict(body,subject='11')).status_code == 429
        assert len(calls) == 11
        monkeypatch.setattr(google_mail, 'today', lambda: '2026-12-19')
        assert a.post(path, json=body).json()['remaining'] == 9
        assert a.post('/api/mail/lock',json={}).is_success
        assert a.post(path, json=body).status_code == 403
        for _ in range(5):
            assert a.post(unlock, json={'pin':'0'}).status_code == 403
        assert a.post(unlock, json=credentials).status_code == 429


def test_public_demo_isolated(bench, monkeypatch):
    from churn_retention.entrypoints.tabler.public_demo import create_demo
    monkeypatch.setenv('GMAIL_SENDER', 'local@example.invalid')
    app = create_demo(bench)
    with TestClient(app) as first, TestClient(app) as second:
        a = first.get('/api/overview').json()
        assert a['public_demo']
        assert first.get('/api/demo-email').json() == {'recipient': '', 'disabled': True}
        for target in ('/api/jobs', '/api/customers/C%5B00%5D/demo-email'):
            assert first.post(target).status_code == 403
        scenario = dict(a['scenario'], budget=100)
        changed = first.post('/api/scenario', json=scenario).json()
        assert changed['scenario']['budget'] == 100
        assert second.get('/api/overview').json()['scenario']['budget'] == 15000
        assert first.get('/api/overview').json()['scenario']['budget'] == 100
        record = dict(version=changed['version'], request_id=str(uuid.uuid4()), name='Session A')
        assert first.post('/api/campaigns', json=record).is_success
        assert len(first.get('/api/campaigns').json()) == 1
        assert second.get('/api/campaigns').json() == []


def test_contact_journal(bench, client):
    version = bench.overview()['version']
    url = '/api/customers/C%5B00%5D/contacts'
    event = dict(request_id=str(uuid.uuid4()), version=version, action_code='A3',
                 channel='phone', status='waiting', note='Chờ phản hồi')
    for _ in range(2):
        response = client.post(url, json=event)
        assert response.status_code == 200, response.text
        assert len(response.json()) == 1
    assert client.post(url, json=dict(event, status='callback')).is_error
    assert client.post(url, json=dict(event, action_code='A2')).is_error
    assert client.post(url, json=dict(event, version='old')).is_error
    params = {'version': version}
    assert client.get(url.replace('00', '01'), params=params).json() == []
    assert client.get(url, params=params).json()[0]['note'] == 'Chờ phản hồi'
    followup = dict(event, request_id=str(uuid.uuid4()), status='callback',
                    callback='2099-10-20T08:30:00+07:00')
    assert client.post(url, json=followup).status_code == 200
    reopened = TestClient(create_app(bench)).get(url, params=params).json()
    assert [item['status'] for item in reopened] == ['callback', 'waiting']
    assert reopened[0]['callback'] == followup['callback']


def test_financial_identities_and_scope(bench):
    overview = bench.overview()
    t = overview['unrestricted']
    # Independent hand calculation, rather than calling the production formula again.
    assert t['eligible'] == 23 and t['selected'] == 23
    assert t['cost'] == pytest.approx(23 * (3 + .4 * 40))
    assert t['benefit'] == pytest.approx(23 * (.8 * .4 * .5 * 70 * 12 * .5))
    assert t['net'] == pytest.approx(t['benefit'] - t['cost'])
    assert t['roi'] == pytest.approx(t['net'] / t['cost'])
    flow = overview['cashflow']
    assert flow['contact'] + flow['offers'] == pytest.approx(t['cost'])
    s = Scenario(budget=9)
    b = bench.update_scenario(s)['budgeted']
    assert b['cost'] <= 9 and b['selected'] == 1
    assert bench.overview()['unrestricted'] == t


def test_pagination_search_and_export_full_filter(client):
    one = client.get('/api/customers').json()
    two = client.get('/api/customers?page=2').json()
    last = client.get('/api/customers?page=999').json()
    assert len(one['items']) == 10 and len(two['items']) == 10
    assert one['total'] == 23 and last['page'] == 3 and len(last['items']) == 3
    assert {r['customerID'] for r in one['items']}.isdisjoint(r['customerID'] for r in two['items'])
    assert client.get('/api/customers?search=%5B').json()['total'] == 23  # literal [, not regex
    assert client.get('/api/customers?search=missing').json()['total'] == 0
    csv = client.get('/api/customers/export')
    assert csv.content.startswith(b'\xef\xbb\xbf')
    assert len(pd.read_csv(io.BytesIO(csv.content))) == 23


def test_eligibility_and_zero_budget(client, bench):
    bench.customers.loc[0, 'Churn'] = 'Yes'
    bench.customers.loc[1, 'tenure'] = 0
    assert client.get('/api/overview').json()['unrestricted']['eligible'] == 21
    body = Scenario(budget=0).model_dump()
    d = client.post('/api/scenario', json=body).json()['budgeted']
    assert d['selected'] == 0 and d['cost'] == 0 and d['roi'] is None


def test_empty_eligible_cohort(client, bench):
    bench.customers['Churn'] = 'Yes'
    r = client.get('/api/overview')
    assert r.status_code == 200 and r.json()['budgeted']['selected'] == 0
    assert client.get('/api/customers').json()['items'] == []


def test_free_action_roi_is_undefined(client):
    scenario = Scenario(budget=0).model_dump()
    scenario['actions'][2].update(contact_cost=0, offer_cost=0)
    d = client.post('/api/scenario', json=scenario).json()['budgeted']
    assert d['cost'] == 0 and d['net'] > 0 and d['roi'] is None


def test_campaign_reads_are_pure_and_save_is_idempotent(client):
    o = client.get('/api/overview').json()
    request = {'name':'', 'request_id':str(uuid.uuid4()), 'version':o['version']}
    a = client.post('/api/campaigns', json=request)
    assert a.status_code == 200
    campaign = a.json()
    assert '15.000 USD' in campaign['name']
    assert client.post('/api/campaigns', json=request).json()['id'] == campaign['id']
    assert len(client.get('/api/campaigns').json()) == 1
    assert client.get('/api/campaigns/' + campaign['id']).json()['status'] == 'SIMULATED'
    assert client.get('/api/campaigns').json()[0]['status'] == 'SIMULATED'
    download = client.post('/api/campaigns/' + campaign['id'] + '/export')
    assert download.status_code == 200 and len(pd.read_csv(io.BytesIO(download.content))) == 23
    assert client.get('/api/campaigns').json()[0]['status'] == 'EXPORTED'


def test_stale_save_rejected_and_snapshot_preserved(client):
    before = client.get('/api/overview').json()
    request = {'name':'Bản cũ','request_id':str(uuid.uuid4()),'version':before['version']}
    saved = client.post('/api/campaigns', json=request).json()
    changed = Scenario(budget=9).model_dump()
    new = client.post('/api/scenario', json=changed).json()
    assert new['version'] != before['version']
    assert client.post('/api/campaigns', json={**request,'request_id':str(uuid.uuid4())}).status_code == 422
    original = client.get('/api/campaigns/' + saved['id']).json()
    assert original['budget'] == 15000 and original['total'] == 23


@pytest.mark.parametrize('field,value', [('budget',-1),('margin',0),('margin',2),('margin','NaN'),('horizon_months',1.5)])
def test_invalid_scenario_leaves_current_state(client,field,value):
    original = client.get('/api/overview').json()
    body = Scenario().model_dump()
    body[field] = value
    assert client.post('/api/scenario', json=body).status_code == 422
    assert client.get('/api/overview').json()['version'] == original['version']


def test_invalid_action_codes_rejected_before_mutation(client):
    body = Scenario().model_dump()
    body['actions'][1]['code'] = 'A1'
    assert client.post('/api/scenario', json=body).status_code == 422
    assert client.get('/api/overview').json()['scenario'] == Scenario().model_dump()


def test_public_csv_session(bench):
    from churn_retention.entrypoints.tabler.public_demo import create_demo
    class Predictor:
        def predict_batch(self, features, customer_ids):
            return [.7] * len(customer_ids)
    bench.predictor = Predictor()
    app = create_demo(bench)
    with TestClient(app) as a, TestClient(app) as b:
        def send(content):
            return a.post('/api/dataset', files={'file': ('demo.csv', content, 'text/csv')})
        sample = a.get('/api/dataset/sample').content
        assert send(sample).is_success
        result = send(bench.customers.head(3).to_csv(index=False)).json()
        assert result['public_demo'] and result['rows'] == 3 and not result['is_test_data']
        assert b.get('/api/overview').json()['rows'] == 23
        assert send(b'x' * (1024**2 + 1)).status_code == 413
        assert send(b'bad').status_code == 422
        assert '1.000' in send(pd.concat([bench.customers]*44).to_csv(index=False)).json()['detail']
        assert a.get('/api/overview').json()['rows'] == 3
        restored = a.post('/api/dataset/reset').json()
        assert restored['rows'] == 23 and restored['is_test_data'] and restored['public_demo']


def test_bad_upload_does_not_replace_data(client):
    before = client.get('/api/overview').json()
    r = client.post('/api/dataset', files={'file':('bad.csv', b'customerID,tenure\nABC,12\n','text/csv')})
    assert r.status_code == 422
    assert client.get('/api/overview').json()['version'] == before['version']


def test_valid_upload_persists_and_recomputes(client, bench):
    class Predictor:
        def predict_batch(self, features, customer_ids):
            return [.1] * len(customer_ids)
    bench.predictor = Predictor()
    before = bench.overview()
    frame = bench.customers.iloc[:2].copy()
    response = client.post('/api/dataset', files={'file':('mới.csv', frame.to_csv(index=False).encode(), 'text/csv')})
    assert response.status_code == 200
    after = response.json()
    assert after['rows'] == 2 and after['version'] != before['version']
    assert after['dataset'] == 'mới.csv' and after['unrestricted']['eligible'] == 2
    assert Workbench(root=bench.root).dataset_name == 'mới.csv'


def test_report_is_scoped_and_does_not_approve(client):
    client.post('/api/scenario', json=Scenario(budget=0).model_dump())
    response = client.get('/api/report?scope=budgeted')
    assert response.status_code == 200
    text = response.content.decode('utf-8-sig')
    assert 'Trong ngân sách' in text and 'Không xác định' in text
    assert 'Được đề xuất giữ chân: 0 khách' in text
    assert client.get('/api/campaigns').json() == []


def test_malformed_charges_not_silently_zeroed(bench):
    frame = bench.customers.iloc[:1].copy()
    frame['TotalCharges'] = 'sai số'
    with pytest.raises(ValueError):
        bench.read_csv(frame.to_csv(index=False).encode())
    frame['TotalCharges'] = ' '
    with pytest.raises(ValueError):
        bench.read_csv(frame.to_csv(index=False).encode())
    frame['tenure'] = 0
    assert bench.read_csv(frame.to_csv(index=False).encode()).TotalCharges.iloc[0] == 0


def test_detail_action_options_and_approval_version(client):
    d = client.get('/api/customers/C%5B00%5D').json()
    assert d['recommendation']['action_code'] == 'A3'
    assert d['individual_recommendation']['action_code'] == 'A3'
    assert len(d['options']) == 4 and d['advisory']['call_script']
    assert client.post('/api/customers/C%5B00%5D/approve', json={'version':'old','action_code':'A3'}).status_code == 422
    assert client.post('/api/customers/C%5B00%5D/approve', json={'version':d['version'],'action_code':'A3'}).status_code == 200


def test_scenario_persists_and_prepared_csv_does_not_export(bench):
    o = bench.update_scenario(Scenario(budget=16000, horizon_months=24))
    restored = Workbench(root=bench.root)
    assert restored.scenario.budget == 16000 and restored.scenario.horizon_months == 24
    saved = bench.save_campaign('',str(uuid.uuid4()),o['version'])
    assert '16.000 USD' in saved['name']
    campaigns.export_campaign_csv(saved['id'], repository=bench.repo(), mark_exported=False)
    assert campaigns.get_campaign(saved['id'],bench.repo()).status.value == 'SIMULATED'


def test_api_boundaries_and_local_assets(client):
    assert client.get('/').status_code == 200
    assert client.get('/api/customers?action=garbage').status_code == 422
    assert client.get('/api/campaigns/missing').status_code == 404
    assert client.post('/api/scenario', json=Scenario().model_dump(),headers={'Origin':'https://outside.invalid'}).status_code == 403
    html = client.get('/').text
    assert 'lang="vi"' in html and 'https://' not in html
    for path in ('app.js','views.js','profile.js','ocean.css','fonts/Inter.ttf','vendor/tabler/dist/css/tabler.min.css','vendor/plotly/plotly.min.js'):
        assert client.get('/assets/'+path).status_code == 200


def test_list_detail_approval_and_export_use_one_plan(client, bench):
    o = client.post('/api/scenario', json=Scenario(budget=9).model_dump()).json()
    page = client.get('/api/customers').json()
    assert page['total'] == 1
    selected = page['items'][0]
    identifier = selected['customerID']
    detail = client.get('/api/customers/' + identifier).json()
    assert selected['action_code'] == detail['recommendation']['action_code'] == 'A2'
    assert detail['individual_recommendation']['action_code'] == 'A3'
    for key in ('cost','benefit','net_value','churn_prob_after'):
        assert selected[key] == pytest.approx(detail['recommendation'][key])
    # The cheaper chosen A2 must drive the advice and script as well as the card.
    assert 'A2' in detail['advisory']['recommendation_summary']
    assert 'thanh toán' in detail['advisory']['call_script']
    body = {'version':o['version'],'action_code':'A2'}
    assert client.post('/api/customers/' + identifier + '/approve', json={**body,'action_code':'A3'}).status_code == 422
    assert client.post('/api/customers/' + identifier + '/approve', json=body).json()['action_code'] == 'A2'
    exported = pd.read_csv(io.BytesIO(client.get('/api/customers/export').content))
    assert len(exported) == 1 and exported.iloc[0]['action_code'] == 'A2'
    saved = bench.save_campaign('Kế hoạch kiểm thử',str(uuid.uuid4()),o['version'])
    snapshot = campaigns.get_campaign(saved['id'],bench.repo())
    assert snapshot.assumptions['approved_customer_ids'] == [identifier]
    assert client.get('/api/campaigns/' + saved['id']).json()['items'][0]['action_code'] == 'A2'


def test_unallocated_customer_cannot_approve_individual_recommendation(client):
    o = client.post('/api/scenario', json=Scenario(budget=0).model_dump()).json()
    d = client.get('/api/customers/C%5B00%5D').json()
    assert d['recommendation']['action_code'] == 'A0'
    assert d['individual_recommendation']['action_code'] == 'A3'
    assert 'chưa được phân bổ' in d['advisory']['recommendation_summary']
    assert d['advisory']['service_channel'] != ''
    assert client.post('/api/customers/C%5B00%5D/approve',json={'version':o['version'],'action_code':'A3'}).status_code == 422
    assert client.get('/api/customers').json()['total'] == 0
    assert client.get('/api/customers?action=all').json()['total'] == 23


def test_sensitivity_keeps_budget_and_current_plan(client):
    scenario = Scenario(budget=9,margin=.55)
    before = client.post('/api/scenario',json=scenario.model_dump()).json()
    response = client.get('/api/sensitivity').json()
    assert response['scope'] == 'budgeted' and response['budget'] == 9
    assert all(row['total_cost'] <= 9 for row in response['items'])
    current = next(row for row in response['items'] if row['margin'] == .55)
    assert current['total_net_value'] == pytest.approx(before['budgeted']['net'])
    assert client.get('/api/overview').json()['version'] == before['version']
    assert client.get('/api/sensitivity?scope=unrestricted').json()['items'][-1]['total_cost'] > 9
    assert client.get('/api/sensitivity?scope=bad').status_code == 422


def test_solver_failure_preserves_scenario_and_saved_state(client, bench, monkeypatch):
    from scipy.optimize import OptimizeResult
    from churn_retention.modules.retention import budget
    before = client.get('/api/overview').json()
    with monkeypatch.context() as patch:
        patch.setattr(budget, 'milp', lambda **kwargs: OptimizeResult(status=1, success=False, x=None))
        response = client.post('/api/scenario', json=Scenario(budget=9).model_dump())
        assert response.status_code == 422
    after = client.get('/api/overview').json()
    assert after['version'] == before['version']
    assert after['budgeted'] == before['budgeted']
    assert after['optimization']['status'] == 'optimal'
    assert not bench.state_file.exists()


def test_segment_filters_sorting_and_approval_visibility(client, bench):
    bench.customers.loc[0, 'InternetService'] = 'Fiber optic'
    bench.customers.loc[0, 'TechSupport'] = 'Yes'
    bench.customers.loc[0, 'PaymentMethod'] = 'Credit card (automatic)'
    bench.customers.loc[0, 'MonthlyCharges'] = 120.0
    bench.customers.loc[1, 'tenure'] = 2
    bench.predictions.loc[1, 'churn_prob'] = 0.95
    bench._cache_key = None

    overview = client.get('/api/overview').json()
    risk_counts = {r['key']: r['count'] for r in overview['risk_distribution']}
    assert risk_counts == {'high': 23, 'medium': 0, 'low': 0}
    assert overview['approved_count'] == 0

    assert client.get('/api/customers?internet=Fiber%20optic').json()['total'] == 1
    assert client.get('/api/customers?tech_support=Yes').json()['total'] == 1
    assert client.get('/api/customers?payment=Credit%20card%20(automatic)').json()['total'] == 1
    assert client.get('/api/customers?sort=charges_desc').json()['items'][0]['customerID'] == 'C[00]'
    assert client.get('/api/customers?sort=risk_desc').json()['items'][0]['customerID'] == 'C[01]'
    assert client.get('/api/customers?sort=tenure_asc').json()['items'][0]['customerID'] == 'C[01]'
    assert client.get('/api/customers?sort=bad').status_code == 422

    assert client.post('/api/customers/C%5B00%5D/approve', json={'version': overview['version'], 'action_code': 'A3'}).status_code == 200
    approved_page = client.get('/api/customers?approval=approved').json()
    assert approved_page['total'] == 1 and approved_page['approval_count'] == 1
    assert approved_page['items'][0]['customerID'] == 'C[00]' and approved_page['items'][0]['approved'] is True
    assert client.get('/api/customers?approval=pending').json()['total'] == 22

    saved = client.post('/api/campaigns', json={'name': 'Test v7', 'request_id': str(uuid.uuid4()), 'version': overview['version']}).json()
    detail = client.get('/api/campaigns/' + saved['id']).json()
    assert detail['assumptions']['approved_count'] == 1
    assert detail['assumptions']['margin'] == 0.5 and detail['assumptions']['horizon_months'] == 12
    assert detail['package_counts']['A3'] == 23

    assert client.delete('/api/customers/C%5B00%5D/approve').json()['approved'] is False
    assert client.get('/api/customers?approval=approved').json()['total'] == 0
    assert 'bao-cao-tham-khao-khong-gioi-han.md' in client.get('/api/report?scope=unrestricted').headers['content-disposition']
