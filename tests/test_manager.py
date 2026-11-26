import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from server import MANAGER_REQUEST_LIMIT, create_app


class ManagerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.app = create_app(self.directory)
        self.client = self.app.test_client()
        self.account = {"email": "planner@example.test", "password": "test-manager-account"}
        self.client.post("/api/register", json=self.account)
        self.state = {"goal": "三视图试穿", "tasks": {"shirt": "done"}}

    def test_persistence_and_account_isolation(self):
        self.assertEqual(self.client.get("/api/manager").json, {"version": 0, "state": None})
        self.assertEqual(self.client.put("/api/manager", json={"version": 0, "state": self.state}).json,
                         {"version": 1})
        second_device = create_app(self.directory).test_client()
        second_device.post("/api/login", json=self.account)
        self.assertEqual(second_device.get("/api/manager").json, {"version": 1, "state": self.state})
        second_device.post("/api/logout")
        self.assertEqual(second_device.get("/api/manager").status_code, 401)
        self.assertEqual(second_device.put("/api/manager", json={"version": 1, "state": {}}).status_code, 401)
        second_device.post("/api/register", json={**self.account, "email": "other@example.test"})
        self.assertEqual(second_device.get("/api/manager").json, {"version": 0, "state": None})
        self.assertEqual(second_device.put("/api/manager", json={"version": 1, "state": {}}).status_code, 409)
        self.assertEqual(self.client.get("/api/manager").json["state"], self.state)

    def test_two_writers_keep_the_successful_save(self):
        clients = [self.client, self.app.test_client()]
        clients[1].post("/api/login", json=self.account)
        for version in (0, 1):
            barrier = Barrier(2)
            def save(index):
                barrier.wait(timeout=5)
                return clients[index].put("/api/manager", json={"version": version, "state": {"winner": index}})
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(save, [0, 1]))
            codes = [r.status_code for r in results]
            self.assertCountEqual(codes, [200, 409])
            self.assertEqual(self.client.get("/api/manager").json,
                             {"version": version + 1, "state": {"winner": codes.index(200)}})

    def test_origin_size_and_invalid_state(self):
        for headers in ({"Origin": "https://different.test"}, {"Origin": "https://localhost"},
                        {"Sec-Fetch-Site": "same-site"}):
            for method in ("GET", "PUT"):
                with self.subTest(headers=headers, method=method):
                    response = self.client.open("/api/manager", method=method, headers=headers)
                    self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get("/api/manager", headers={"Origin": "http://localhost"}).status_code, 200)
        for data in ({"version": True, "state": {}}, {"version": -1, "state": {}},
                     {"version": 0, "state": []}, {"version": 0, "state": {"score": float("nan")}}):
            self.assertEqual(self.client.put("/api/manager", json=data).status_code, 400)
        self.assertEqual(self.client.put("/api/manager",
                         json={"version": 0, "state": {"goal": "x" * MANAGER_REQUEST_LIMIT}}).status_code, 413)
        self.assertEqual(self.client.get("/api/manager").json, {"version": 0, "state": None})
