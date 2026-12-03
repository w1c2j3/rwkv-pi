import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inference'))
from xml_protocol import call_start, parse_xml_calls, strict_json

TOOLS = {'write': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}}, 'required': ['path', 'content'], 'additionalProperties': False}}
CALL = {'name': 'write', 'arguments': {'path': 'x.txt', 'content': '中文\n</tool_call> \\ " & < >'}}
TEXT = '<tool_call>\n' + json.dumps(CALL, ensure_ascii=False) + '\n</tool_call>'

class XMLProtocolTests(unittest.TestCase):
    def test_exact_strings_and_all_chunk_boundaries(self):
        for end in range(len(TEXT)):
            calls, _ = parse_xml_calls(TEXT[:end], TOOLS, partial=True)
            self.assertEqual(calls, [])
        self.assertEqual(parse_xml_calls(TEXT, TOOLS)[0], [CALL])
        self.assertEqual(parse_xml_calls(TEXT + '\n' + TEXT, TOOLS)[0], [CALL, CALL])

    def test_observed_plural_and_nested_function(self):
        wrapped = {'type': 'function', 'function': CALL}
        text = '<tool_calls>' + json.dumps([wrapped, wrapped]) + '</tool_calls>'
        self.assertEqual(parse_xml_calls(text, TOOLS)[0], [CALL, CALL])
        string_args = {'name': 'write', 'arguments': json.dumps(CALL['arguments'])}
        self.assertEqual(parse_xml_calls('<tool_call>' + json.dumps(string_args) + '</tool_call>', TOOLS)[0], [CALL])

    def test_invalid_whole_responses_cannot_execute(self):
        invalid = [TEXT[:-1], TEXT + ' explanation', 'Example: ' + TEXT, json.dumps(CALL),
                   '<tool_call>{"name":"write","name":"write","arguments":{}}</tool_call>',
                   TEXT.replace('"write"', '"unknown"'), TEXT.replace('"x.txt"', '12'),
                   '<tool_call>{"name":"write","arguments":{"path":"x","path":"y","content":"z"}}</tool_call>',
                   '<tool_call>{"name":"write","arguments":{"path":"x","content":NaN}}</tool_call>']
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(Exception): parse_xml_calls(text, TOOLS)
        with self.assertRaises(ValueError): parse_xml_calls(TEXT, TOOLS, 'none')
        with self.assertRaises(ValueError): parse_xml_calls(TEXT, TOOLS, {'function': {'name': 'read'}})
        with self.assertRaises(ValueError): parse_xml_calls(TEXT, {})
        with self.assertRaises(ValueError): parse_xml_calls(TEXT * 17, TOOLS)
        with self.assertRaises(ValueError): strict_json('{"x":1,"x":2}')

    def test_plural_frame_is_atomic(self):
        wrapped = '<tool_calls>' + json.dumps([CALL, {'name':'missing', 'arguments':{}}]) + '</tool_calls>'
        with self.assertRaises(ValueError): parse_xml_calls(wrapped, TOOLS, partial=True)

    def test_overflow_depth_partial_malformed_and_line_breaks(self):
        num_tools = {'t': {'type': 'object', 'properties': {'x': {'type': 'number'}}, 'required': ['x']}}
        with self.assertRaises(ValueError):
            parse_xml_calls('<tool_call>{"name":"t","arguments":{"x":1e999}}</tool_call>', num_tools)
        with self.assertRaises(ValueError):
            strict_json('{"x": 1e999}')
        deep = '<tool_call>' + '[' * 150 + ']' * 150 + '</tool_call>'
        with self.assertRaises(ValueError):
            parse_xml_calls(deep, TOOLS)
        with self.assertRaises(ValueError):
            strict_json('[' * 2000 + ']' * 2000)
        # Complete malformed JSON must raise even in partial=True mode.
        with self.assertRaises(ValueError):
            parse_xml_calls('<tool_call>{not json}</tool_call>', TOOLS, partial=True)
        with self.assertRaises(ValueError):
            parse_xml_calls('<tool_call>broken</tool_call>', TOOLS, partial=True)
        # Genuine truncated JSON prefixes (booleans, numbers, escapes) still withhold in partial mode.
        rich = '<tool_call>{"name":"write","arguments":{"path":"a\\u0041","content":"ok"},"ok":true,"n":false,"z":null,"v":-1.5e+2}</tool_call>'
        rich_tools = {'write': {'type': 'object'}}
        for end in range(len(rich)):
            if end < len('<tool_call>{'):
                calls, _ = parse_xml_calls(rich[:end], rich_tools, partial=True)
                self.assertEqual(calls, [])
        for prefix in ('<tool_call>{"a":tr', '<tool_call>{"a":fal', '<tool_call>{"a":nul',
                       '<tool_call>{"a":-1.', '<tool_call>{"a":1e+', '<tool_call>{"a":"hi\\u00'):
            calls, consumed = parse_xml_calls(prefix, rich_tools, partial=True)
            self.assertEqual((calls, consumed), ([], 0))
        # call_start splits strictly on \n (matching src/xml.ts), not \r or \u2028.
        self.assertIsNone(call_start('hello\r<tool_call>{}</tool_call>'))
        self.assertIsNone(call_start('hello\u2028<tool_call>{}</tool_call>'))
        self.assertEqual(call_start('hello\n<tool_call>{}</tool_call>'), 6)

if __name__ == '__main__': unittest.main()
