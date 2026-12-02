"""포켓몬 문서 RAG 함수 모음."""

import os
import unicodedata

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


def load_pdfs(folder):
    """폴더의 PDF 파일을 이름순으로 읽어 쪽별 텍스트 목록을 반환한다."""
    files = []
    for name in os.listdir(folder):
        norm_name = unicodedata.normalize('NFC', name)
        if norm_name.lower().endswith('.pdf'):
            files.append((norm_name, os.path.join(folder, name)))
    files.sort(key=lambda item: item[0])

    pages = []
    for norm_name, path in files:
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ''
            text = ' '.join(raw_text.split())
            pages.append({
                'file': norm_name,
                'page': page_num,
                'text': text,
            })
    return pages


def make_chunks(pages, size=300, overlap=50):
    """쪽 목록을 쪽 안에서 size 글자씩 overlap 글자 겹치게 청크로 나눈다."""
    step = size - overlap
    chunks = []
    for p in pages:
        text = p['text']
        if not text:
            continue
        stem = os.path.splitext(p['file'])[0]
        seq = 1
        start = 0
        length = len(text)
        while start < length:
            end = min(start + size, length)
            chunks.append({
                'id': f'{stem}-p{p["page"]}-{seq}',
                'file': p['file'],
                'page': p['page'],
                'text': text[start:end],
            })
            if end >= length:
                break
            start += step
            seq += 1
    return chunks


def build_index(chunks):
    """청크 글 목록으로 글자 2-gram TF-IDF 색인을 만든다."""
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 2))
    texts = [c['text'] for c in chunks]
    matrix = vectorizer.fit_transform(texts)
    return {
        'vectorizer': vectorizer,
        'matrix': matrix,
        'chunks': chunks,
    }


def search(index, question, k=3):
    """질문과 코사인 유사도가 높은 상위 k개 청크를 반환한다."""
    q_vec = index['vectorizer'].transform([question])
    scores = (index['matrix'] @ q_vec.T).toarray().ravel()
    order = np.argsort(-scores, kind='stable')[:k]
    chunks = index['chunks']
    return [
        {
            'chunk': chunks[idx],
            'score': round(float(scores[idx]), 4),
        }
        for idx in order
    ]


def build_prompt(question, results):
    """검색 결과 청크를 근거 자료로 포함한 RAG 프롬프트 문자열을 생성한다."""
    sources = '\n'.join(
        f"[{i}] ({item['chunk']['file']} p.{item['chunk']['page']}) {item['chunk']['text']}"
        for i, item in enumerate(results, start=1)
    )
    return (
        '[시스템] 너는 포켓몬 정보 도우미다.\n'
        '아래 <자료>에 있는 내용만 근거로 답하라.\n'
        '자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다"라고 말하라.\n'
        '각 문장 끝에 근거 자료 번호를 [1]처럼 붙여라.\n'
        '\n'
        '<자료>\n'
        f'{sources}\n'
        '</자료>\n'
        '\n'
        f'[질문] {question}'
    )
