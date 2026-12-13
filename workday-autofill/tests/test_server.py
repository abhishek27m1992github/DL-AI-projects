import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import server
from fastapi.testclient import TestClient
from pydantic import ValidationError


class FakePart:
    def __init__(self, text):
        self.text = text

    @classmethod
    def from_text(cls, text):
        return cls(text)

    @classmethod
    def from_bytes(cls, data, mime_type):
        return cls("")


class ResumeSchemaTests(unittest.TestCase):
    def test_schema_rejects_missing_fields_and_wrong_types(self):
        with self.assertRaises(ValidationError):
            server.ResumeProfile.model_validate({"firstName": "Ada"})

        payload = self.valid_profile()
        payload["experience"] = [{
            "title": "", "company": "", "location": "", "startMonth": "", "startYear": "",
            "endMonth": "", "endYear": "", "current": "false", "description": "",
        }]
        with self.assertRaises(ValidationError):
            server.ResumeProfile.model_validate(payload)

    def test_schema_rejects_invalid_resume_values(self):
        payload = self.valid_profile()
        payload["phone"] = "+1 555 0100"
        with self.assertRaises(ValidationError):
            server.ResumeProfile.model_validate(payload)

        payload = self.valid_profile()
        payload["experience"] = [{
            "title": "", "company": "", "location": "", "startMonth": "13", "startYear": "",
            "endMonth": "", "endYear": "", "current": True, "description": "",
        }]
        with self.assertRaises(ValidationError):
            server.ResumeProfile.model_validate(payload)

        payload = self.valid_profile()
        payload["extra"] = "not allowed"
        with self.assertRaises(ValidationError):
            server.ResumeProfile.model_validate(payload)

    def test_invalid_stream_retries_once_with_validation_error(self):
        valid = self.valid_profile()
        prompts = []

        class FakeModels:
            def generate_content_stream(self, model, contents, config):
                prompts.append(contents[0].text)
                response = "not json" if len(prompts) == 1 else json.dumps(valid)
                return iter([SimpleNamespace(text=response)])

        class FakeClient:
            models = FakeModels()

            def close(self):
                pass

        class FakeTypes:
            Part = FakePart

        with patch.object(server.genai, "Client", return_value=FakeClient()), \
                patch.object(server, "types", FakeTypes), \
                patch.object(server, "response_schema", return_value=None):
            events = [
                json.loads(line[6:])
                for line in server.stream_profile("resume prompt", None, "test-model", "test-key")
                if line.startswith("data: ")
            ]

        self.assertEqual(len(prompts), 2)
        self.assertIn("Validation error:", prompts[1])
        retry = next(event for event in events if event["type"] == "retry")
        self.assertIn(retry["error"], prompts[1])
        complete = next(event for event in events if event["type"] == "complete")
        self.assertEqual(complete["data"], valid)

    def test_parse_streams_for_extension_and_rejects_untrusted_origins(self):
        headers = {
            "Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
            "X-Extension-Request": "workday-autofill",
            "X-Gemini-Api-Key": "test-key",
            "X-Gemini-Model": "test-model",
        }
        streamed_chunk = server.event({"type": "chunk", "text": "{}"})
        with patch.object(server, "stream_profile", return_value=iter([streamed_chunk])) as stream:
            with TestClient(server.app) as client:
                response = client.post("/parse", data={"text": "resume text"}, headers=headers)
                rejected = client.post(
                    "/parse",
                    data={"text": "resume text"},
                    headers={"Origin": "https://example.com"},
                )
                missing_key = client.post(
                    "/parse",
                    data={"text": "resume text"},
                    headers={
                        "Origin": headers["Origin"],
                        "X-Extension-Request": headers["X-Extension-Request"],
                    },
                )
                oversized_key_headers = headers.copy()
                oversized_key_headers["X-Gemini-Api-Key"] = "x" * 1025
                oversized_key = client.post(
                    "/parse",
                    data={"text": "resume text"},
                    headers=oversized_key_headers,
                )
                preflight = client.options(
                    "/parse",
                    headers={
                        "Origin": headers["Origin"],
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": (
                            "content-type,x-extension-request,x-gemini-api-key,x-gemini-model"
                        ),
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "chunk"', response.text)
        self.assertEqual(rejected.status_code, 403)
        self.assertEqual(missing_key.status_code, 401)
        self.assertEqual(oversized_key.status_code, 400)
        self.assertEqual(preflight.status_code, 200)
        self.assertIn("x-gemini-api-key", preflight.headers["access-control-allow-headers"])
        stream.assert_called_once_with(
            server.PROMPT + "\n\nRESUME TEXT:\nresume text",
            None,
            "test-model",
            "test-key",
        )

    @staticmethod
    def valid_profile():
        return {
            "firstName": "Ada", "middleName": "", "lastName": "Lovelace", "email": "",
            "phone": "", "phoneCode": "", "country": "", "city": "", "state": "",
            "postalCode": "", "addressLine1": "", "linkedin": "", "github": "",
            "portfolio": "", "skills": "", "experience": [], "education": [],
        }


if __name__ == "__main__":
    unittest.main()
