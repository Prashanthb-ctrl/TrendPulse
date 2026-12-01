import os
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

from modules.chatbot import answer


class GeneralChatTests(unittest.TestCase):
    def test_answers_general_question_without_articles_and_keeps_history(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Photosynthesis converts light into chemical energy."}}]}
        history = [{"role": "user", "content": "I am studying biology."}]

        with patch.dict(os.environ, {"LLM_API_KEY": "test-key"}), \
                patch("modules.chatbot.requests.post", return_value=response) as post:
            result = answer("Explain photosynthesis", [], pd.DataFrame(), history=history)

        self.assertIn("Photosynthesis converts", result["text"])
        self.assertEqual(result["sources"], [])
        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages[1], history[0])
        self.assertIn("(No matching articles.)", messages[-1]["content"])

    def test_without_key_explains_general_ai_requirement(self):
        with patch.dict(os.environ, {"LLM_API_KEY": ""}):
            result = answer("Explain photosynthesis", [], pd.DataFrame())

        self.assertIn("Configure LLM_API_KEY", result["text"])

    def test_provider_http_error_is_returned_to_chat(self):
        response = Mock()
        response.status_code = 401
        error = requests.HTTPError(response=response)

        with patch.dict(os.environ, {"LLM_API_KEY": "test-key"}), \
                patch("modules.chatbot.requests.post", side_effect=error):
            result = answer("Explain photosynthesis", [], pd.DataFrame())

        self.assertIn("HTTP 401", result["text"])


if __name__ == "__main__":
    unittest.main()
