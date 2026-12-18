import json
import unittest
from unittest.mock import Mock

from hackflow import dialogue


class SemanticRouting(unittest.TestCase):
    def test_context_includes_current_request_and_prior_focus(self):
        memory = dialogue.Conversation()
        memory.items = ["东鹏特饮", "农夫山泉"]
        memory.remember("我困了", "推荐东鹏特饮", "东鹏特饮")
        model = Mock(return_value='{"intent":"action"}')
        text = "劳驾送到我手边"
        self.assertEqual(dialogue.classify(model, text, memory), "action")
        system, payload, image = model.call_args.args
        self.assertIsNone(image)
        self.assertEqual(json.loads(payload), dict(items=memory.items, current=text,
                         focus=memory.focus, history=list(memory.turns)))

    def test_invalid_output_cannot_authorize_planning(self):
        for raw in ['action', '{}', 'null', '{"intent":"action","steps":[]}',
                    '{"intent":"move"}', '{"intent":["action"]}']:
            with self.subTest(raw=raw):
                self.assertEqual(dialogue.classify(Mock(return_value=raw), "拿水",
                                 dialogue.Conversation()), "clarify")

    def test_local_override_only_for_control(self):
        for phrase in ("帮我送过来", "把水递给我好吗？", "你刚才为什么拿水", "聊聊天"):
            self.assertIsNone(dialogue.local_control(phrase))
        self.assertEqual(dialogue.local_control("先别动"), "cancel")
        self.assertEqual(dialogue.local_control("急停"), "stop")
