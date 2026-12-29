"""Launch a signed loopback API for the integration suites."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import opentanuki as ot
from tools import local_site


class LocalAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = local_site.build()
        cls.server = local_site.site(cls.built)
        cls.addClassCleanup(cls.server.server_close)
        worker = Thread(target=cls.server.serve_forever, daemon=True)
        worker.start()
        cls.addClassCleanup(worker.join)
        cls.addClassCleanup(cls.server.shutdown)
        cls.sha = local_site.digest(cls.built[2])
        cls.descriptor = f"artifacts/{cls.sha}.json"
        cls.binary = f"binaries/{cls.sha}.so"
        cls.candidates = "maps/M000001/kernels.json"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name)/"config.json"
        self.config.write_bytes(local_site.encode(self.server.config))
        self.cache = Path(tmp.name)/"cache"
        self.client = ot.Client(self.config, cache_dir=self.cache)
        self.server.requests.clear()

    def get(self, **kw):
        return ot.algorithm.get(map="quaternion-multiplication", client=self.client, **kw)

    def alter(self, path, change):
        data = json.loads(self.server.files[path])
        change(data)
        return patch.dict(self.server.files, {path: local_site.encode(data)})
