"""coli chat keeps a /file or --file attachment when its turn is dropped (#3374).

A rejected request (HTTP 429/503) or a turn with no reply (Ctrl-C, empty stream) is
taken out of the history; the attached document used to go with it, so the retyped
question reached the model without the file and nothing said so.
"""
import contextlib
import io
import json
import urllib.error
from types import SimpleNamespace
import unittest
from unittest import mock
from tests.test_coli_chat_documents import coli


class QuietSpinner:
    def __init__(self, *_args): pass
    def start(self): pass
    def stop(self): pass


DONE = ('data: ' + json.dumps({'choices': [{'delta': {'content': 'ok'}, 'finish_reason': 'stop'}]})
        + '\n\ndata: [DONE]\n\n').encode()


class ChatFileKept(unittest.TestCase):
    def run_chat(self, first):
        """Two questions with a --file attachment; `first` is what the first request meets."""
        prompts = iter(['question one', 'question two', ':q'])
        bodies = []

        def urlopen(req, *_a, **_k):
            bodies.append(json.loads(req.data)['messages'])
            if len(bodies) == 1 and first is not None:
                raise first
            return io.BytesIO(DONE)

        output = io.StringIO()
        args = SimpleNamespace(api_key=None, ngen=8, think=None, stats='off', file=None)
        with mock.patch.object(coli, 'TTY', False), \
             mock.patch.object(coli, 'Spinner', QuietSpinner), \
             mock.patch.object(coli, 'install_chat_completer'), \
             mock.patch.object(coli, 'server_arch', return_value='glm'), \
             mock.patch.object(coli, 'chat_preload', return_value='DOCUMENT TEXT'), \
             mock.patch('builtins.input', side_effect=lambda: next(prompts)), \
             mock.patch('urllib.request.urlopen', side_effect=urlopen), \
             contextlib.redirect_stdout(output):
            coli.chat_attached(args, 'http://localhost:8000', 'fixture')
        return bodies, output.getvalue()

    def test_rejected_turn_keeps_the_file_for_the_next_message(self):
        busy = urllib.error.HTTPError('http://localhost:8000', 429, 'busy', {}, io.BytesIO(b'{}'))
        bodies, output = self.run_chat(busy)
        self.assertEqual(len(bodies), 2)
        self.assertEqual(len(bodies[1]), 1)             # the rejected turn left the history
        self.assertIn('DOCUMENT TEXT', bodies[1][0]['content'])
        self.assertIn('question two', bodies[1][0]['content'])
        self.assertIn('kept for your next message', output)

    def test_interrupted_turn_keeps_the_file_for_the_next_message(self):
        bodies, output = self.run_chat(KeyboardInterrupt())
        self.assertEqual(len(bodies[1]), 1)
        self.assertIn('DOCUMENT TEXT', bodies[1][0]['content'])
        self.assertIn('kept for your next message', output)

    def test_an_answered_turn_sends_the_file_once(self):
        bodies, output = self.run_chat(None)
        self.assertIn('DOCUMENT TEXT', bodies[0][0]['content'])
        self.assertNotIn('DOCUMENT TEXT', bodies[1][2]['content'])
        self.assertNotIn('kept for your next message', output)


if __name__ == '__main__': unittest.main()
