"""Release examples are the same inputs the running plugin understands."""
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dotenv import dotenv_values
import yaml

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core import config_templates, feedback_rules, rate_bucket, user_lists
from nonebot_plugin_harness_acp.core.config_templates import render_env_output

ROOT = Path(__file__).resolve().parents[1]


class PublicConfigTests(unittest.TestCase):
    def test_unknown_backend_cannot_start_nb(self):
        with self.assertRaisesRegex(ValueError, 'agent_acp_backend'):
            Config(agent_acp_backend='unsupported', agent_acp_url='ws://127.0.0.1:1/acp',
                   agent_acp_bearer='fixture-bearer')

    def test_env_template_equals_generator_and_runtime_defaults(self):
        text = (ROOT / '.env.example').read_text(encoding='utf-8')
        self.assertEqual(text, render_env_output({}))
        values = dotenv_values(stream=StringIO(text), interpolate=False)
        self.assertEqual(set(key.lower() for key in values), {f.alias for f in Config.model_fields.values()})
        self.assertEqual(values['AGENT_ACP_BACKEND'], '')
        self.assertEqual(values['AGENT_ACP_URL'], '')
        self.assertEqual(values['AGENT_ACP_BEARER'], '')
        self.assertEqual(values['AGENT_API_KEY'], '')
        with self.assertRaisesRegex(ValueError, 'agent_acp_backend'):
            Config.model_validate({key.lower(): v for key, v in values.items()})
        values.update(AGENT_ACP_BACKEND='standard', AGENT_ACP_URL='ws://127.0.0.1:1/acp')
        for key in ('AGENT_ACP_ARGV', 'AGENT_ACP_ENV', 'AGENT_ACP_COMPAT_INCLUDE'):
            values[key] = json.loads(values[key])
        config = Config.model_validate({key.lower(): v for key, v in values.items()})
        defaults = Config(agent_acp_backend='standard', agent_acp_url='ws://127.0.0.1:1/acp')
        self.assertEqual(config, defaults)
        self.assertEqual(config.agent_acp_argv, [])
        self.assertEqual(config.agent_acp_env, {})
        self.assertFalse(config.agent_acp_elicitation_form)

    def test_generated_compat_include_round_trips_as_json(self):
        for include in ([], ['recentReferences', 'taskNotes']):
            with self.subTest(include=include):
                text = render_env_output({'AGENT_ACP_COMPAT_INCLUDE': include})
                values = dotenv_values(stream=StringIO(text), interpolate=False)
                self.assertEqual(json.loads(values['AGENT_ACP_COMPAT_INCLUDE']), include)

    def test_generated_acp_environment_round_trips_as_json(self):
        env = {'HOME': '/fixture with spaces', 'LABEL': '中文 "引号" \\ 路径'}
        text = render_env_output({'AGENT_ACP_ENV': env})
        values = dotenv_values(stream=StringIO(text), interpolate=False)
        self.assertEqual(json.loads(values['AGENT_ACP_ENV']), env)

    def test_yaml_examples_equal_runtime_templates_and_optional_meaning(self):
        for name, template in config_templates.TEMPLATES.items():
            with self.subTest(name=name):
                actual = ROOT / name.replace('.yaml', '.example.yaml')
                self.assertEqual(actual.read_bytes(), template.encode('utf-8'))
                self.assertIsInstance(yaml.safe_load(template), dict)
        doc = yaml.safe_load((ROOT / 'user_lists.example.yaml').read_text(encoding='utf-8'))
        self.assertEqual(doc['admin_users'], [])
        self.assertNotIn('master_users', doc)
        self.assertNotIn('private_allow', doc)
        self.assertIsNone(user_lists.parse_user_lists(doc).master_users)
        self.assertEqual(user_lists.parse_user_lists(dict(doc, master_users=[])).master_users, set())

    def test_wake_and_feedback_examples_match_effective_fallbacks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key in ('wake_limits', 'feedback_rules'):
                (root / (key + '.yaml')).write_bytes((ROOT / (key + '.example.yaml')).read_bytes())
            with patch.object(rate_bucket, 'resolve_custom_dir', return_value=root):
                real = rate_bucket.load_wake_limits()
                self.assertEqual(asdict(real), {'capacity': 3, 'refill_seconds': 300})
                (root / 'wake_limits.yaml').unlink()
                self.assertEqual(real, rate_bucket.load_wake_limits())
            doc = yaml.safe_load((root / 'feedback_rules.yaml').read_bytes())
            self.assertEqual(doc['version'], 2)
            self.assertEqual(len(doc['rules']), 1)
            example = feedback_rules._parse_rule(doc['rules'][0])
            builtin = feedback_rules._parse_rule(feedback_rules._BUILTIN_RULES[0])
            self.assertIsNotNone(example)
            self.assertIsNotNone(builtin)
            self.assertEqual(example.cooldown_sec, 86400)
            self.assertEqual(builtin.cooldown_sec or 86400, example.cooldown_sec)
            expected = asdict(example)
        # The preserved sample illustrates the marks; the live notice needn't repeat them.
        expected['note'] = expected['note'].replace('「」', '')
        expected['cooldown_sec'] = 0
        self.assertEqual(expected, asdict(builtin))
