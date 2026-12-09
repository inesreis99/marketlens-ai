"""Local PDF retrieval and generation, with page-level provenance."""
from functools import lru_cache
from threading import RLock
import numpy as np
from pypdf import PdfReader

EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
GEN_MODEL = 'google/flan-t5-small'
MODEL_LOCK = RLock()


def read_pages(file):
    reader = PdfReader(file)
    if reader.is_encrypted:
        raise ValueError('Password-protected PDFs are not supported.')
    if len(reader.pages) > 100:
        raise ValueError('Please use a PDF of 100 pages or fewer.')
    pages = [(i, ' '.join((page.extract_text() or '').split()))
             for i, page in enumerate(reader.pages, 1)]
    if not any(text for _, text in pages):
        raise ValueError('No readable text found. Use a text-based PDF, not a scan.')
    return pages


def split_pages(pages):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=650, chunk_overlap=90)
    chunks = [{'page': page, 'text': chunk} for page, text in pages
              for chunk in splitter.split_text(text) if chunk.strip()]
    if len(chunks) > 1800:
        raise ValueError('This document contains too much text. Try a shorter report.')
    return chunks


@lru_cache(maxsize=1)
def embedding_model():
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).eval()
    return tokenizer, model


def embed(texts):
    import torch
    import torch.nn.functional as F
    with MODEL_LOCK, torch.inference_mode():
        tokenizer, model = embedding_model()
        rows = []
        for start in range(0, len(texts), 24):
            tokens = tokenizer(texts[start:start + 24], padding=True, truncation=True,
                               max_length=256, return_tensors='pt')
            hidden = model(**tokens).last_hidden_state
            mask = tokens['attention_mask'].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            rows.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(rows)


def rank_passages(chunks, matrix, query_vector, k=3):
    # Both embeddings are normalized, so the dot product is cosine similarity.
    scores = matrix @ query_vector
    order = np.argsort(-scores)[:k]
    return [{**chunks[i], 'score': float(scores[i])} for i in order]


@lru_cache(maxsize=1)
def generation_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL).eval()
    return tokenizer, model


def answer_question(question, chunks, matrix):
    sources = rank_passages(chunks, matrix, embed([question])[0])
    if not sources or sources[0]['score'] < 0.22:
        return {'answer': 'I could not find a sufficiently relevant passage in this document. Try a more specific question.', 'sources': sources, 'mode': 'Low retrieval match'}
    import torch
    with MODEL_LOCK, torch.inference_mode():
        tokenizer, model = generation_model()
        # Add only passages that fit, preserving the question and instruction.
        prefix = 'Answer the question using only the document context. If the answer is not in the context, say not found. Give a concise answer.\nQuestion: ' + question + '\nContext:\n'
        context = ''
        used = []
        for source in sources:
            piece = f"[Page {source['page']}] {source['text']}\n"
            if len(tokenizer(prefix + context + piece + '\nAnswer:')['input_ids']) <= 512:
                context += piece
                used.append(source)
        if not used:
            return {'answer': 'The question and passages exceed the model context. Please shorten your question.', 'sources': sources, 'mode': 'Context limit'}
        inputs = tokenizer(prefix + context + '\nAnswer:', return_tensors='pt', truncation=True, max_length=512)
        output = model.generate(**inputs, max_new_tokens=110, num_beams=3, do_sample=False)
        answer = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    return {'answer': answer or 'No answer was generated. Review the retrieved passages.', 'sources': used, 'mode': 'AI-generated answer'}
