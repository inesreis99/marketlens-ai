from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import rag

SAMPLE = Path(__file__).parent / 'samples' / 'aurora_campaign_report.pdf'

class RetrievalTests(unittest.TestCase):
    def test_pdf_pages(self):
        with SAMPLE.open('rb') as file:
            pages = rag.read_pages(file)
        self.assertEqual(len(pages), 3)
        self.assertIn('60,000', pages[0][1])

    def test_ranking(self):
        chunks = [{'page':1,'text':'Budget'}, {'page':2,'text':'Audience'}]
        results = rag.rank_passages(chunks, np.eye(2), np.array([0.,1.]))
        self.assertEqual(results[0]['page'], 2)
        self.assertEqual(results[0]['score'], 1.0)

    def test_low_relevance(self):
        with patch('rag.embed', return_value=np.array([[0.,1.]])):
            result = rag.answer_question('question', [{'page':1,'text':'Budget'}], np.array([[1.,0.]]))
        self.assertEqual(result['mode'], 'Low retrieval match')

class ApiTests(unittest.TestCase):
    def setUp(self):
        import server
        self.server = server
        server.state.clear()
        self.client = server.app.test_client()

    def test_requires_pdf(self):
        self.assertEqual(self.client.post('/api/ask',json={'question':'Budget?'}).status_code,400)

    def test_mocked_flow(self):
        with patch('rag.split_pages', return_value=[{'page':1,'text':'Budget: 60,000'}]), patch('rag.embed', return_value=np.array([[1.,0.]])), patch('rag.answer_question', return_value={'answer':'60,000','sources':[],'mode':'AI-generated answer'}):
            self.assertEqual(self.client.post('/api/document',data={'sample':'true'}).status_code,200)
            self.assertEqual(self.client.post('/api/ask',json={'question':'Budget?'}).json['answer'],'60,000')
            self.assertEqual(self.client.post('/api/clear').status_code,200)
            self.assertEqual(self.client.post('/api/ask',json={'question':'Budget?'}).status_code,400)

if __name__ == '__main__':
    unittest.main()
