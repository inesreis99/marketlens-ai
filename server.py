"""MarketLens AI: single-user, local document intelligence workspace."""
from pathlib import Path
from threading import Lock
from flask import Flask, jsonify, render_template, request, send_from_directory
from pypdf.errors import PdfReadError
import rag

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024
SAMPLE = Path(__file__).parent / 'samples' / 'aurora_campaign_report.pdf'
state = {}
state_lock = Lock()


@app.get('/')
def index():
    return render_template('index.html')


@app.get('/sample.pdf')
def sample_pdf():
    return send_from_directory(SAMPLE.parent, SAMPLE.name, as_attachment=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error='File is too large. Maximum upload size is 15 MB.'), 413


@app.post('/api/document')
def document():
    file = request.files.get('pdf')
    sample = request.form.get('sample') == 'true'
    if not sample and (not file or not file.filename.lower().endswith('.pdf')):
        return jsonify(error='Please select a PDF file.'), 400
    try:
        if sample:
            with SAMPLE.open('rb') as stream:
                pages = rag.read_pages(stream)
        else:
            pages = rag.read_pages(file.stream)
        chunks = rag.split_pages(pages)
        matrix = rag.embed([c['text'] for c in chunks])
        name = SAMPLE.name if sample else Path(file.filename).name
        with state_lock:
            state.clear()
            state.update(name=name, chunks=chunks, matrix=matrix)
        return jsonify(name=name, pages=len(pages), chunks=len(chunks), sample=sample)
    except (ValueError, PdfReadError) as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception('Document indexing failed')
        return jsonify(error='Could not index the document. Check your internet connection on the first run and the Terminal logs.'), 500


@app.post('/api/ask')
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get('question', '') if isinstance(data, dict) else ''
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        return jsonify(error='Enter a question of 1–500 characters.'), 400
    with state_lock:
        if not state:
            return jsonify(error='Upload or load a PDF first.'), 400
        chunks, matrix = state['chunks'], state['matrix']
    try:
        return jsonify(rag.answer_question(question.strip(), chunks, matrix))
    except Exception:
        app.logger.exception('Answer generation failed')
        return jsonify(error='Could not generate an answer. Check the Terminal logs; first-run model downloads require internet.'), 500


@app.post('/api/clear')
def clear():
    with state_lock:
        state.clear()
    return jsonify(ok=True)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5002, debug=False)
