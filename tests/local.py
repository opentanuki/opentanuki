"""Launch a signed loopback API for the integration suites."""
from contextlib import contextmanager
import copy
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
        cls.board = "maps/M000001/leaders.json"
        cls.signed_board = "maps/M000001/leaders.signed.json"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)/"cache"
        self.state = Path(tmp.name)/"state"
        self.client = self.new_client()
        self.server.requests.clear()

    def new_client(self, **kw):
        options = dict(trusted_keys=self.server.keys, cache_dir=self.cache, state_dir=self.state)
        return ot.Client(self.server.url, **dict(options, **kw))

    def get(self, **kw):
        return ot.algorithm.get(map="quaternion-multiplication", client=self.client, **kw)

    def document(self, path):
        return json.loads(self.server.files[path])

    @contextmanager
    def alter(self, path, change):
        """Serve a changed document. Signed documents are re-signed with a new counter."""
        if path == "manifest.json" or path.endswith("/leaders.json"):
            original = self.document(path)
            data = copy.deepcopy(original)
            change(data)
            self.server.publish(path, data)
            try:
                yield
            finally:
                self.server.publish(path, original)
        else:
            data = self.document(path)
            change(data)
            with patch.dict(self.server.files, {path: local_site.encode(data)}):
                yield
