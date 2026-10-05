import csv
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import httpx
import numpy as np
from openai import AuthenticationError
import docai


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / 'document.png'
        image = np.full((300, 1200, 3), 255, dtype=np.uint8)
        cv2.putText(image, 'Invoice total 125 dollars', (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        cv2.imwrite(str(self.image), image)
        self.client = Mock()
        self.client.responses.create.return_value = SimpleNamespace(status='completed', output_text='Invoice total: 125 dollars.')

    def test_csv_round_trip_and_api_request(self):
        text = 'Invoice, "sample"\nTotal: 125 dollars'
        output = self.root / 'nested' / 'result.csv'
        with patch.object(docai, 'extract_text', return_value=text):
            docai.run(self.image, output, client=self.client)
        with output.open(newline='', encoding='utf-8') as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['Extracted_Text'], text)
        self.assertEqual(row['Summary'], 'Invoice total: 125 dollars.')
        self.assertEqual(self.client.responses.create.call_args.kwargs['input'], text)
        self.assertFalse(self.client.responses.create.call_args.kwargs['store'])

    def test_missing_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(docai.WorkflowError, 'OPENAI_API_KEY'):
                docai.summarize('some text', 'gpt-4.1-mini')

    def test_api_failure_does_not_export_or_expose_response(self):
        response = httpx.Response(401, request=httpx.Request('POST', 'https://api.openai.com/v1/responses'))
        self.client.responses.create.side_effect = AuthenticationError('sensitive response', response=response, body=None)
        output = self.root / 'failure.csv'
        with patch.object(docai, 'extract_text', return_value='Invoice'):
            with self.assertRaisesRegex(docai.WorkflowError, 'authentication failed') as error:
                docai.run(self.image, output, client=self.client)
        self.assertNotIn('sensitive', str(error.exception))
        self.assertFalse(output.exists())

    def test_empty_or_incomplete_summary(self):
        for status, text in [('completed', ''), ('incomplete', 'partial')]:
            self.client.responses.create.return_value = SimpleNamespace(status=status, output_text=text)
            with self.assertRaises(docai.WorkflowError):
                docai.summarize('Invoice', 'gpt-4.1-mini', self.client)

    def test_bad_input(self):
        with self.assertRaisesRegex(docai.WorkflowError, 'not found'):
            docai.extract_text(self.root / 'missing.png')
        broken = self.root / 'broken.png'
        broken.write_text('not an image')
        with self.assertRaisesRegex(docai.WorkflowError, 'Cannot read'):
            docai.extract_text(broken)

    def test_empty_ocr(self):
        with patch.object(docai.pytesseract, 'image_to_string', return_value='  '):
            with self.assertRaisesRegex(docai.WorkflowError, 'No text'):
                docai.extract_text(self.image)

    def test_missing_tesseract(self):
        with patch.object(docai.pytesseract, 'image_to_string', side_effect=docai.pytesseract.TesseractNotFoundError()):
            with self.assertRaisesRegex(docai.WorkflowError, 'Install Tesseract'):
                docai.extract_text(self.image)

    def test_existing_output_preserved(self):
        output = self.root / 'result.csv'
        output.write_text('original')
        self.assertEqual(docai.main([str(self.image), '-o', str(output)]), 1)
        self.assertEqual(output.read_text(), 'original')

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract is not installed')
    def test_real_ocr_to_mocked_summary_csv(self):
        output = self.root / 'real-ocr.csv'
        docai.run(self.image, output, client=self.client)
        with output.open(newline='') as stream:
            row = next(csv.DictReader(stream))
        self.assertIn('125', row['Extracted_Text'])
        self.assertIn('Invoice', row['Extracted_Text'])
        self.assertEqual(row['Summary'], 'Invoice total: 125 dollars.')


if __name__ == '__main__':
    unittest.main()
