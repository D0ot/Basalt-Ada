"""POST /v1/trim: between requests the engine is told to TRIM and its free-RAM figures come back; while a request
decodes the reply is 409 busy and the engine is not told (it trims itself when RAM runs low)."""
import http.client
import json
import unittest

from serve.engine.errors import EngineBusy
from serve.tests.test_concurrency import Slots


class Trim(Slots):
    N = 2

    def setUp(self):
        self.trims = 0
        self.start({"slow": "x" * 60}, delay=0.02)

        def trim():
            self.trims += 1
            return {"before_mib": 1900, "after_mib": 3100}
        self.engine.trim = trim

    def trim(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            c.request("POST", "/v1/trim", body=b"{}", headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_idle_trims(self):
        status, body = self.trim()
        self.assertEqual((status, body["status"], body["after_mib"]), (200, "ok", 3100))
        self.assertEqual(self.trims, 1)

    def test_busy_is_refused(self):
        ts, _ = self.run_all([lambda: self.chat("slow")])
        self.wait_for(lambda: self.engine.busy == 1, "a request decodes")
        status, body = self.trim()
        self.assertEqual((status, body["status"]), (409, "busy"))
        self.assertEqual(self.trims, 0)
        ts[0].join(15)

    def test_draining_slot_busy_is_refused_with_409(self):
        self.engine.slot_busy = [False, True]
        try:
            status, body = self.trim()
            self.assertEqual((status, body["status"]), (409, "busy"))
            self.assertEqual(self.trims, 0)
        finally:
            self.engine.slot_busy = [False, False]

    def test_engine_batch_decoding_race_returns_409_not_400(self):
        def race_trim():
            self.trims += 1
            raise ValueError("TRIM: not while batch slots are decoding")
        self.engine.trim = race_trim
        status, body = self.trim()
        self.assertEqual((status, body["status"]), (409, "busy"))
        self.assertEqual(self.trims, 1)

    def test_typed_engine_busy_returns_409(self):
        def busy_trim():
            self.trims += 1
            raise EngineBusy("TRIM: not while batch slots are decoding")
        self.engine.trim = busy_trim
        status, body = self.trim()
        self.assertEqual((status, body["status"]), (409, "busy"))
        self.assertEqual(self.trims, 1)


if __name__ == "__main__":
    unittest.main()
