"""First-admin setup, login waits and the login cookie, as seen from a port-forward and from the network."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('PROJECTS_DIR', tempfile.mkdtemp(prefix='vsl_test_'))
os.environ['SAM_BACKEND'] = 'mock'

from fastapi.testclient import TestClient

from app import main
from app.api import auth
from app.services.account_store import AccountStore
from app.services.login_guard import SETUP_CODE, LoginThrottle, is_local

ADMIN = {'username': 'admin', 'password': 'admin-password'}


class LoginGuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = AccountStore(Path(temp.name) / 'accounts.sqlite3')
        self.now = 0.0
        for patcher in (patch.object(auth, 'account_store', store), patch.object(main, 'account_store', store),
                        patch.object(auth, 'throttle', LoginThrottle(lambda: self.now))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def client(self, host, scheme='http'):
        client = TestClient(main.app, client=(host, 50000), base_url=f'{scheme}://testserver')
        self.addCleanup(client.close)
        return client

    def test_setup_through_a_port_forward_needs_no_code(self):
        client = self.client('127.0.0.1')
        self.assertEqual(client.get('/api/auth/status').json(), {'initialized': False, 'setup_code_needed': False})
        self.assertEqual(client.post('/api/auth/setup', json=ADMIN).status_code, 200)
        self.assertEqual(self.client('10.0.0.9').get('/api/auth/status').json(), {'initialized': True, 'setup_code_needed': False})

    def test_setup_from_the_network_needs_the_code_from_the_log(self):
        client = self.client('10.0.0.9')
        self.assertTrue(client.get('/api/auth/status').json()['setup_code_needed'])
        for code in ({}, {'code': 'guess'}, {'code': 'é'}):
            self.assertEqual(client.post('/api/auth/setup', json={**ADMIN, **code}).status_code, 403)
        self.assertEqual(client.post('/api/auth/setup', json={**ADMIN, 'code': f' {SETUP_CODE.upper()} '}).status_code, 200)

    def test_what_counts_as_local(self):
        self.assertEqual([is_local(h) for h in ('127.0.0.1', '::1', '::ffff:127.0.0.1', '10.0.0.9', '::ffff:10.0.0.9', '', None, 'localhost')],
                         [True, True, True, False, False, False, False, False])

    def test_wrong_passwords_wait_longer_each_time(self):
        client = self.client('127.0.0.1')
        client.post('/api/auth/setup', json=ADMIN)

        def login(password='wrong-password', client=client):
            return client.post('/api/auth/login', json={'username': 'admin', 'password': password})
        self.assertEqual([login().status_code for _ in range(5)], [401] * 5)
        refused = login('admin-password')  # even the right one: otherwise guessing could go on
        self.assertEqual((refused.status_code, refused.headers['retry-after']), (429, '1'))
        self.assertEqual(login('admin-password', self.client('10.0.0.9')).status_code, 200)  # others are not locked out
        self.now += 1
        self.assertEqual(login().status_code, 401)
        self.assertEqual(login().headers['retry-after'], '2')
        self.now += 2
        self.assertEqual(login('admin-password').status_code, 200)
        self.assertEqual([login().status_code for _ in range(5)], [401] * 5)  # counted afresh

    def test_the_wait_is_bounded_and_forgotten(self):
        throttle = LoginThrottle(lambda: self.now)
        for _ in range(60):  # waits, then tries again
            self.now += throttle.attempt('a', 'h')
        self.assertEqual(max(throttle.attempt('a', 'h') for _ in range(2)), LoginThrottle.LONGEST)
        self.now += LoginThrottle.FORGET + 1
        self.assertEqual([throttle.attempt('a', 'h') for _ in range(5)], [0] * 5)
        with patch.object(LoginThrottle, 'KEPT', 10):
            for index in range(30):
                throttle.attempt(f'user{index}', 'h')
        self.assertEqual(len(throttle._tries), 10)

    def test_the_cookie_is_secure_over_https(self):
        self.client('127.0.0.1').post('/api/auth/setup', json=ADMIN)
        for scheme, setting, secure in (('http', None, False), ('https', None, True), ('https', 'false', False), ('http', 'true', True)):
            with self.subTest(scheme=scheme, setting=setting), patch.dict(os.environ):
                os.environ.pop('AUTH_COOKIE_SECURE', None)
                if setting:
                    os.environ['AUTH_COOKIE_SECURE'] = setting
                cookie = self.client('127.0.0.1', scheme).post('/api/auth/login', json=ADMIN).headers['set-cookie']
                self.assertEqual('secure' in cookie.lower(), secure)


if __name__ == '__main__':
    unittest.main()
