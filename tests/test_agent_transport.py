"""Agent transport: explicit Codex model/effort and an isolated Claude CLI path."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework import agent_transport as transport
from cadre.framework import temporal_evidence as temporal
from cadre.framework.feedback_errors import FeedbackUnavailableError

SCHEMA = {'type': 'object', 'properties': {'ready': {'type': 'boolean'}}, 'required': ['ready'],
          'additionalProperties': False}
CODEX_EVENTS = '\n'.join(json.dumps(e) for e in (
    {'type': 'thread.started'}, {'type': 'item.completed', 'item': {'type': 'agent_message'}},
    {'type': 'turn.completed', 'usage': {'input_tokens': 11, 'cached_input_tokens': 3, 'output_tokens': 5}})) + '\n'
PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==')

# Stands in for `claude -p`: records its invocation, then emits stream-json events.
FAKE_CLAUDE = r'''
import json, os, sys
argv = sys.argv[1:]
stdin = sys.stdin.read()
json.dump({'argv': argv, 'stdin': stdin, 'cwd': os.getcwd(), 'env': dict(os.environ)},
          open(os.environ['FAKE_LOG'], 'w'))
mode = os.environ.get('FAKE_MODE', 'ok')
model = argv[argv.index('--model') + 1]
tools = ['StructuredOutput', 'Bash'] if mode == 'init_tools' else ['StructuredOutput']
served = 'claude-other' if mode == 'wrong_model' else model
answer = json.loads(os.environ.get('FAKE_ANSWER', '{"ready": true}'))
blocks = [{'type': 'tool_use', 'name': 'StructuredOutput', 'input': answer}]
if mode == 'extra_tool':
    blocks.insert(0, {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': '/etc/passwd'}})
result = {'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 2, 'total_cost_usd': 0.01,
          'usage': {'input_tokens': 4, 'cache_creation_input_tokens': 100, 'cache_read_input_tokens': 20,
                    'output_tokens': 9}, 'modelUsage': {served: {'outputTokens': 9}}, 'permission_denials': []}
if mode == 'text_only':
    result['result'] = os.environ['FAKE_TEXT']
else:
    result.update(result=json.dumps(answer), structured_output=answer)
for event in ({'type': 'system', 'subtype': 'init', 'tools': tools, 'mcp_servers': [], 'model': served},
              {'type': 'assistant', 'message': {'model': served, 'content': blocks}}, result):
    print(json.dumps(event))
'''


def codex_options(**extra):
    return {'provider': 'codex_cli', 'cli_path': '/opt/codex', 'model': 'gpt-fixture', 'timeout_seconds': 7,
            'max_proposal_attempts': 1, **extra}


def returned(stdout, returncode=0):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr='')


class CodexInvocationTests(unittest.TestCase):
    """Codex explicitly pins reasoning effort while retaining evidence isolation."""

    def test_codex_defaults_are_astra_high_and_keep_stdin_last(self):
        argv = transport.command({'cli_path': '/opt/codex'}, schema='schema.json',
                                 response='response.json', workdir='work')
        self.assertEqual(argv[argv.index('--model') + 1], 'gpt-6-astra')
        self.assertEqual(argv[argv.index('-c') + 1], 'model_reasoning_effort="high"')
        self.assertEqual(argv[-1], '-')

    def test_configured_effort_reaches_codex_without_changing_provider(self):
        options = codex_options(model='gpt-6-astra', effort='low')
        transport.validate(options, agent_runtime=True)
        argv = transport.command(options, schema='schema.json', response='response.json', workdir='work')
        self.assertEqual(argv[argv.index('-c') + 1], 'model_reasoning_effort="low"')
        self.assertNotIn('--effort', argv)
        with self.assertRaisesRegex(ValueError, 'reasoning effort'):
            transport.validate(codex_options(effort='invalid'), agent_runtime=True)

    def test_direct_constraint_feedback_also_defaults_to_astra_high(self):
        from cadre.feedback import workflow
        calls = []
        answer = {'decision': 'no_change', 'diagnosis': 'fixture', 'uncertainty': 'fixture', 'patches': []}
        def run(argv, **kwargs):
            calls.append(argv)
            Path(argv[argv.index('--output-last-message') + 1]).write_text(json.dumps(answer))
            return returned(CODEX_EVENTS)
        with tempfile.TemporaryDirectory() as tmp:
            cli = Path(tmp) / 'codex'; cli.write_text('fixture')
            with patch.object(workflow.subprocess, 'run', side_effect=run):
                response, metadata = workflow.invoke_provider('codex_cli', {'cli_path': str(cli)},
                                                                {'findings': []}, Path(tmp) / 'call')
        self.assertEqual(response, answer)
        argv = calls[0]
        self.assertEqual(argv[argv.index('--model') + 1], 'gpt-6-astra')
        self.assertEqual(argv[argv.index('-c') + 1], 'model_reasoning_effort="high"')
        self.assertEqual(metadata['requested_effort'], 'high')

    def test_call_agent(self):
        calls = []
        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            Path(argv[argv.index('--output-last-message') + 1]).write_text('{"ready": true}')
            return returned(CODEX_EVENTS)
        with tempfile.TemporaryDirectory() as tmp, patch.object(temporal.subprocess, 'run', side_effect=run):
            folder = Path(tmp)/'call'; image = Path(tmp)/'sheet.png'; image.write_bytes(PNG)
            response = temporal.call_agent({'feedback': codex_options()}, folder, 'TASK', {}, SCHEMA, [image],
                                           lambda value: None)
            self.assertEqual(response, {'ready': True})
            target = folder/'attempt_00'
            argv, kwargs = calls[0]
            self.assertEqual(argv, ['/opt/codex', 'exec', '--sandbox', 'read-only', '--ephemeral', '--json',
                '--model', 'gpt-fixture', '-c', 'model_reasoning_effort="high"', '--output-schema', str(folder/'response.schema.json'),
                '--output-last-message', str(target/'response.json'), '-C', str(target),
                '--skip-git-repo-check', '--image', str(image), '-'])
            self.assertEqual(kwargs, {'input': (target/'prompt.txt').read_text(), 'text': True,
                                      'capture_output': True, 'timeout': 7})
            timing = json.loads((target/'timing.json').read_text())
            self.assertEqual(timing['provider_usage'], [{'input_tokens': 11, 'cached_input_tokens': 3, 'output_tokens': 5}])

    def test_call_agent_rejects_codex_tool_use(self):
        events = json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution'}}) + '\n'
        def run(argv, **kwargs):
            Path(argv[argv.index('--output-last-message') + 1]).write_text('{"ready": true}')
            return returned(events)
        with tempfile.TemporaryDirectory() as tmp, patch.object(temporal.subprocess, 'run', side_effect=run):
            with self.assertRaisesRegex(FeedbackUnavailableError, 'only supplied temporal evidence'):
                temporal.call_agent({'feedback': codex_options()}, Path(tmp), 'TASK', {}, SCHEMA, [], lambda v: None)

    def test_repair_call(self):
        import auto_repair
        calls = []
        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            Path(argv[argv.index('--output-last-message') + 1]).write_text('{}')
            return returned('', returncode=1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(auto_repair.subprocess, 'run', side_effect=run):
            folder = Path(tmp)/'repair'
            cfg = {'feedback': {'cli_path': '/opt/codex', 'model': 'gpt-fixture'}}
            with self.assertRaisesRegex(RuntimeError, 'did not return a response'):
                auto_repair.model_call(cfg, folder, {'incident': 'synthetic'},
                                       {'text_token_budget': 64000, 'agent_timeout_seconds': 3})
            argv, kwargs = calls[0]
            self.assertEqual(argv, ['/opt/codex', 'exec', '--sandbox', 'read-only', '--ephemeral', '--json',
                '--model', 'gpt-fixture', '-c', 'model_reasoning_effort="high"', '--output-schema', str(folder/'schema.json'),
                '--output-last-message', str(folder/'response.json'), '-C', str(folder), '--skip-git-repo-check', '-'])
            self.assertEqual(set(kwargs), {'input', 'text', 'stdout', 'stderr', 'timeout'})
            self.assertEqual(kwargs['input'], (folder/'prompt.txt').read_text())
            self.assertEqual(kwargs['timeout'], 3)

    def test_provider_preflight(self):
        import check_provider
        calls = []
        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            Path(argv[argv.index('--output-last-message') + 1]).write_text('{"ready": true}')
            return returned(CODEX_EVENTS)
        with tempfile.TemporaryDirectory() as tmp, patch.object(check_provider.subprocess, 'run', side_effect=run):
            cli = Path(tmp)/'codex'; cli.write_text('fixture')
            config = Path(tmp)/'config.json'; config.write_text(json.dumps({'feedback': codex_options(cli_path=str(cli))}))
            folder = Path(tmp)/'preflight'
            with patch.object(sys, 'argv', ['check_provider', '--config', str(config), '--output', str(folder)]), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as done:
                check_provider.main()
            self.assertEqual(done.exception.code, 0)
            argv, kwargs = calls[0]
            self.assertEqual(argv, [str(cli), 'exec', '--sandbox', 'read-only', '--ephemeral', '--json',
                '--model', 'gpt-fixture', '-c', 'model_reasoning_effort="high"', '--output-schema', str(folder/'response.schema.json'),
                '--output-last-message', str(folder/'response.json'), '-C', str(folder), '--skip-git-repo-check', '-'])
            self.assertEqual(kwargs, {'input': (folder/'prompt.txt').read_text(), 'text': True,
                                      'capture_output': True, 'timeout': 120})
            receipt = json.loads((folder/'receipt.json').read_text())
            self.assertTrue(receipt['passed'])
            self.assertIsNone(receipt['resolved_model'])
            self.assertEqual(receipt['usage'], [{'input_tokens': 11, 'cached_input_tokens': 3, 'output_tokens': 5}])


class ClaudeTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.cli = self.root/'claude'
        self.cli.write_text('#!' + sys.executable + '\n' + FAKE_CLAUDE)
        self.cli.chmod(self.cli.stat().st_mode | stat.S_IEXEC)
        self.log = self.root/'invocation.json'
        self.environment = patch.dict(os.environ, {'FAKE_LOG': str(self.log), 'CLAUDECODE': '1',
            'CLAUDE_EFFORT': 'low', 'CLAUDE_CODE_SESSION_ID': 'parent', 'CLAUDE_CODE_OAUTH_TOKEN': 'kept',
            'ANTHROPIC_API_KEY': 'kept'})
        self.environment.start()

    def tearDown(self):
        self.environment.stop(); self.tmp.cleanup()

    def options(self, **extra):
        return {'provider': 'claude_cli', 'cli_path': str(self.cli), 'model': 'claude-opus-5-5', 'effort': 'xhigh',
                'timeout_seconds': 30, 'max_proposal_attempts': 1, **extra}

    def call(self, images=()):
        return temporal.call_agent({'feedback': self.options()}, self.root/'call', 'TASK', {}, SCHEMA,
                                   list(images), lambda value: None)

    def test_isolated_invocation_returns_structured_output(self):
        image = self.root/'sheet.png'; image.write_bytes(PNG)
        self.assertEqual(self.call([image]), {'ready': True})
        target = self.root/'call/attempt_00'
        seen = json.loads(self.log.read_text())
        argv = seen['argv']
        for flag, value in (('--model', 'claude-opus-5-5'), ('--effort', 'xhigh'), ('--tools', ''),
                            ('--setting-sources', ''), ('--input-format', 'stream-json'),
                            ('--output-format', 'stream-json'), ('--json-schema', (self.root/'call/response.schema.json').read_text())):
            self.assertEqual(argv[argv.index(flag) + 1], value, flag)
        for flag in ('-p', '--verbose', '--no-session-persistence', '--strict-mcp-config', '--disable-slash-commands'):
            self.assertIn(flag, argv)
        self.assertEqual(Path(seen['cwd']).resolve(), target.resolve())
        for name in ('CLAUDECODE', 'CLAUDE_EFFORT', 'CLAUDE_CODE_SESSION_ID'):
            self.assertNotIn(name, seen['env'])
        self.assertEqual(seen['env']['CLAUDE_CODE_OAUTH_TOKEN'], 'kept')
        self.assertEqual(seen['env']['ANTHROPIC_API_KEY'], 'kept')
        message = json.loads(seen['stdin'])['message']['content']
        self.assertEqual(message[0]['source'], {'type': 'base64', 'media_type': 'image/png',
                                                'data': base64.b64encode(PNG).decode()})
        self.assertEqual(message[1], {'type': 'text', 'text': (target/'prompt.txt').read_text()})
        usage = json.loads((target/'timing.json').read_text())['provider_usage'][0]
        self.assertEqual((usage['input_tokens'], usage['cached_input_tokens'], usage['output_tokens']), (124, 20, 9))

    def test_tool_access_is_rejected(self):
        for mode in ('extra_tool', 'init_tools'):
            with self.subTest(mode=mode), patch.dict(os.environ, {'FAKE_MODE': mode}):
                with self.assertRaisesRegex(FeedbackUnavailableError, 'only supplied temporal evidence'):
                    temporal.call_agent({'feedback': self.options()}, self.root/mode, 'TASK', {}, SCHEMA, [],
                                        lambda value: None)

    def test_text_result_goes_through_validation(self):
        with patch.dict(os.environ, {'FAKE_MODE': 'text_only', 'FAKE_TEXT': '{"ready": true}'}):
            self.assertEqual(self.call(), {'ready': True})
        with patch.dict(os.environ, {'FAKE_MODE': 'text_only', 'FAKE_TEXT': 'not json'}):
            with self.assertRaises(FeedbackUnavailableError):
                temporal.call_agent({'feedback': self.options()}, self.root/'invalid', 'TASK', {}, SCHEMA, [],
                                    lambda value: None)
            self.assertTrue((self.root/'invalid/attempt_00/rejected.json').exists())

    def test_preflight_requires_the_requested_model(self):
        import check_provider
        for mode, passed in (('ok', True), ('wrong_model', False)):
            with self.subTest(mode=mode), patch.dict(os.environ, {'FAKE_MODE': mode}):
                config = self.root/(mode+'.json')
                config.write_text(json.dumps({'agent_runtime': {'context_budget': {}}, 'feedback': self.options()}))
                folder = self.root/('preflight_'+mode)
                with patch.object(sys, 'argv', ['check_provider', '--config', str(config), '--output', str(folder)]), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    check_provider.main()
                receipt = json.loads((folder/'receipt.json').read_text())
                self.assertEqual(receipt['passed'], passed)
                self.assertEqual(receipt['resolved_model'], 'claude-opus-5-5' if passed else 'claude-other')

    def test_oversized_schema_is_refused_before_launch(self):
        schema = self.root/'schema.json'
        schema.write_text(json.dumps({'description': 'x'*transport.SCHEMA_ARGUMENT_LIMIT}))
        with self.assertRaisesRegex(ValueError, 'argument limit'):
            transport.command(self.options(), schema=schema, response=self.root/'r.json', workdir=self.root)


class ValidationTests(unittest.TestCase):
    def test_provider_options(self):
        transport.validate({'provider': 'codex_cli'}, agent_runtime=False)
        transport.validate({}, agent_runtime=False)
        good = {'provider': 'claude_cli', 'model': 'claude-opus-5-5', 'effort': 'high'}
        transport.validate(good, agent_runtime=True)
        for options, agent, message in ((good, False, 'agent model-call path'),
                                          ({**good, 'effort': None}, True, 'explicit effort'),
                                          ({**good, 'model': ''}, True, 'explicit model'),
                                          ({'provider': 'other'}, True, 'Unsupported')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                transport.validate(options, agent_runtime=agent)


if __name__ == '__main__':
    unittest.main()


class UsageLimitTests(unittest.TestCase):
    REFUSED = [{'type': 'system', 'subtype': 'init'},
               {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'rejected', 'resetsAt': 2000, 'rateLimitType': 'five_hour'}},
               {'type': 'result', 'api_error_status': 429, 'api_error': 'usage_limit_reached', 'is_error': True}]

    def test_refused_window_is_recognised(self):
        from cadre.framework import agent_transport
        self.assertEqual(agent_transport.usage_limit(self.REFUSED)['resets_at'], 2000)
        self.assertIsNone(agent_transport.usage_limit(self.REFUSED[:1] + [{'type': 'result', 'is_error': True}]))

    def test_wait_is_recorded_and_capped(self):
        import tempfile
        from unittest import mock
        from cadre.framework import temporal_evidence
        from cadre.framework.feedback_errors import FeedbackUnavailableError
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(temporal_evidence.time, 'sleep') as sleep, \
                mock.patch.object(temporal_evidence.time, 'time', return_value=1000.):
            cfg = {'feedback': {'max_usage_limit_wait_seconds': 2000}}
            temporal_evidence.wait_for_usage_window(cfg, tmp, {'resets_at': 2000, 'window': 'five_hour'}, 0)
            sleep.assert_called_once_with(1060.)
            log = json.loads((Path(tmp)/'usage_limit_waits.json').read_text())
            self.assertEqual([w['waited_seconds'] for w in log], [1060.])
            with self.assertRaisesRegex(FeedbackUnavailableError, 'stays closed'):
                temporal_evidence.wait_for_usage_window(cfg, tmp, {'resets_at': 2000, 'window': 'five_hour'}, 1)


class RequestContinuationTests(unittest.TestCase):
    """Later evidence-read rounds append to the exact earlier request."""
    def test_segments_put_each_part_s_images_before_its_text(self):
        options = {'provider': 'claude_cli', 'cli_path': 'claude', 'model': 'm', 'effort': 'high'}
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp)/'a.png', Path(temp)/'b.png'
            first.write_bytes(PNG); second.write_bytes(PNG)
            base = json.loads(transport.stdin(options, 'BASE', [first]))['message']['content']
            continued = json.loads(transport.stdin(options, 'BASE+UPDATE', [first, second],
                [[[first], 'BASE'], [[second], '+UPDATE']]))['message']['content']
            self.assertEqual(continued[:len(base)], base)
            self.assertEqual([b['type'] for b in continued], ['image', 'text', 'image', 'text'])
            with self.assertRaisesRegex(ValueError, 'join'):
                transport.stdin(options, 'OTHER', [first], [[[first], 'BASE']])
            # Codex receives the joined text unchanged.
            self.assertEqual(transport.stdin({'provider': 'codex_cli'}, 'BASE+UPDATE', [], [[[], 'BASE'], [[], '+UPDATE']]),
                             'BASE+UPDATE')

    def test_read_schema_does_not_change_when_windows_are_added(self):
        from cadre.framework.bounded_evidence import response_schema
        options = {'max_windows_per_round': 3, 'max_detail_reads_per_round': 4}
        self.assertEqual(response_schema(['w1_1_7'], [], 2, options), response_schema(['w1_1_7', 'w2_3_9'], [], 2, options))
