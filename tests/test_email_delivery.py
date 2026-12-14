import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_script_module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EmailDeliveryTests(unittest.TestCase):
    def test_report_sender_returns_false_without_credentials(self):
        module = load_script_module("email_report")
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(module._send_email("subject", "body"))

    def test_live_sender_returns_false_without_credentials(self):
        module = load_script_module("live_results_poll")
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(module._send_email("subject", "body"))

    def test_report_sender_returns_true_after_smtp_send(self):
        module = load_script_module("email_report")
        with patch.dict(os.environ, {
            "GMAIL_ADDRESS": "from@example.com",
            "GMAIL_APP_PASSWORD": "app-password",
            "REPORT_EMAIL_TO": "to@example.com",
        }, clear=True), patch.object(module.smtplib, "SMTP") as smtp:
            self.assertTrue(module._send_email("subject", "body"))
            smtp.return_value.__enter__.return_value.send_message.assert_called_once()


if __name__ == "__main__":
    unittest.main()
