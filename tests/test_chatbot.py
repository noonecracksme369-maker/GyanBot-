from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    r = client.get('/api/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

def test_home_serves_interface():
    r = client.get('/')
    assert r.status_code == 200
    assert 'GyanBot' in r.text

def test_english_intent():
    r = client.post('/api/chat', json={'message':'What programmes are available at UIT?'})
    assert r.status_code == 200
    assert r.json()['intent'] == 'course_info'
    assert r.json()['matched'] is True

def test_hindi_and_gujarati():
    hi = client.post('/api/chat', json={'message':'मुझे पढ़ाई में मदद चाहिए'}).json()
    gu = client.post('/api/chat', json={'message':'મને અભ્યાસમાં મદદ જોઈએ'}).json()
    assert hi['language'] == 'hi' and hi['intent'] == 'learning_support'
    assert gu['language'] == 'gu' and gu['intent'] == 'learning_support'

def test_unknown_topic_fallback():
    r = client.post('/api/chat', json={'message':'Tell me about the weather'})
    assert r.status_code == 200
    assert r.json()['matched'] is False

def test_metrics():
    r = client.get('/api/metrics')
    assert r.status_code == 200
    assert r.json()['dataset_size'] >= 300
