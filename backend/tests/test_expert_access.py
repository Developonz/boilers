"""Expert review access is role-independent; no external auth or PostgreSQL needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from dashboard.review_routes import review_router


class ExpertAccessTests(unittest.TestCase):
    def test_authenticated_reader_can_review_despite_legacy_role_configuration(self):
        identity = {"sub": "reader", "roles": []}
        calls = []
        def save(*args):
            calls.append(args)
            return dict(id=1, equipment_id=2, observation_id=3, decision="rejected")
        store = SimpleNamespace(initialize=lambda: None, review=save)
        fleet = SimpleNamespace(select=lambda *args: SimpleNamespace(key=("t", "1")))
        def authenticate():
            if not identity:
                raise HTTPException(401)
            return identity
        app = FastAPI()
        app.include_router(review_router(store, fleet, authenticate))
        with patch.dict("os.environ", EXPERT_REVIEW_ROLES="expert,admin"), TestClient(app) as client:
            response = client.get('/api/expert-review-capabilities')
            self.assertTrue(response.json()['canReview'])
            self.assertEqual(response.headers['cache-control'], 'no-store')
            response = client.post('/api/expert-reviews', json=dict(
                tpp_id='t', boiler_id='1', equipment_id=2, observation_id=3,
                decision='rejected', problem_type='false_alarm'))
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(calls), 1)
            identity.clear()
            self.assertEqual(client.get('/api/expert-review-capabilities').status_code, 401)


if __name__ == '__main__':
    unittest.main()
