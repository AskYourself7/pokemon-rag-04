"""포켓몬 문서 RAG Streamlit 대시보드."""

import os
import sys
import tempfile
import unicodedata

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis
import rag

ROOT = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(ROOT, 'docs', 'pdf')
CSV_PATH = os.path.join(ROOT, 'data', 'pokemon.csv')
TESTS_DIR = os.path.join(ROOT, 'tests')
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from check import run_cases  # noqa: E402

BASE_STATS = analysis.STATS[:6]
SINGLE_CHAR_TYPES = {'물', '풀', '독', '땅', '악'}
TEAM_LABEL = '4조'


@st.cache_resource
def _load_rag_data(uploaded_items):
    pages = list(rag.load_pdfs(PDF_DIR))
    if uploaded_items:
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, raw_bytes in uploaded_items:
                safe_name = unicodedata.normalize('NFC', os.path.basename(name))
                with open(os.path.join(tmp_dir, safe_name), 'wb') as f:
                    f.write(raw_bytes)
            extra_pages = rag.load_pdfs(tmp_dir)
        extra_files = {p['file'] for p in extra_pages}
        pages = [p for p in pages if p['file'] not in extra_files] + extra_pages
    chunks = rag.make_chunks(pages)
    index = rag.build_index(chunks)
    return pages, chunks, index


@st.cache_data
def _load_pokemon_df():
    return analysis.load_data(CSV_PATH)


def _detect_stat(question):
    q = str(question)
    q_upper = q.upper()
    if '특수공격' in q:
        return '특수공격'
    if '특수방어' in q:
        return '특수방어'
    if 'HP' in q_upper or '체력' in q:
        return 'HP'
    if '공격' in q:
        return '공격'
    if '방어' in q:
        return '방어'
    if '스피드' in q or '빠르' in q or '빨라' in q or '속도' in q:
        return '스피드'
    if '총합' in q:
        return '총합'
    return '총합'


def _detect_type(question):
    q = str(question)
    for t in analysis.TYPES:
        if t in SINGLE_CHAR_TYPES:
            if f'{t}타입' in q or f'{t} 타입' in q:
                return t
        elif t in q:
            return t
    return None


def _make_radar_fig(series_list, title=None):
    theta = BASE_STATS + [BASE_STATS[0]]
    fig = go.Figure()
    for name, values in series_list:
        r = list(values) + [values[0]]
        fig.add_trace(go.Scatterpolar(r=r, theta=theta, fill='toself', name=name))
    fig.update_layout(
        title=title,
        polar=dict(radialaxis=dict(visible=True)),
        margin=dict(t=50 if title else 25, b=25, l=40, r=40),
    )
    return fig


def _render_answer_check(df, question):
    st.subheader('③ 정답 확인 (CSV)')
    stat = _detect_stat(question)
    st.caption(f'기준 능력치: {stat}')

    found = analysis.find_pokemon(df, question)
    if found:
        rows = []
        radar_series = []
        for name in found:
            row = df[df['이름'] == name].iloc[0]
            rank_info = analysis.stat_rank(df, name, stat)
            rows.append({
                '이름': name,
                stat: int(row[stat]),
                '순위': f"{rank_info['순위']}위",
                '상위%': f"{rank_info['상위%']}%",
            })
            radar_series.append((name, [int(row[s]) for s in BASE_STATS]))

        if len(rows) == 1:
            r0 = rows[0]
            c1, c2, c3 = st.columns(3)
            c1.metric(f"{r0['이름']} {stat}", r0[stat])
            c2.metric('순위', r0['순위'])
            c3.metric('상위%', r0['상위%'])
        else:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

        fig = _make_radar_fig(radar_series, title='여섯 능력치')
        st.plotly_chart(fig, width='stretch', key='chat_pokemon_radar')
        return

    ptype = _detect_type(question)
    if ptype:
        type_count = int(analysis.type_counts(df)[ptype])
        type_mean = analysis.type_stat_mean(df, stat)[ptype]
        overall_mean = analysis.stat_stats(df, stat)['평균']

        c1, c2, c3 = st.columns(3)
        c1.metric(f'{ptype} 타입 수', f'{type_count}종')
        c2.metric(f'{ptype} {stat} 평균', type_mean)
        c3.metric(f'전체 {stat} 평균', overall_mean)

        type_means = [analysis.type_stat_mean(df, s)[ptype] for s in BASE_STATS]
        overall_means = [analysis.stat_stats(df, s)['평균'] for s in BASE_STATS]
        fig = _make_radar_fig(
            [(f'{ptype} 타입 평균', type_means), ('전체 평균', overall_means)],
            title=f'{ptype} 타입 평균 vs 전체 평균',
        )
        st.plotly_chart(fig, width='stretch', key='chat_type_radar')

        st.markdown(f'**{ptype} 타입 {stat} 상위 5**')
        sub = df[(df['타입1'] == ptype) | (df['타입2'] == ptype)]
        top5 = sub.sort_values(by=[stat, '번호'], ascending=[False, True]).head(5)
        top5_table = top5[['이름', '구분', stat]].rename(columns={stat: '값'})
        st.dataframe(top5_table, hide_index=True, width='stretch')
        return

    st.info('질문에서 포켓몬 이름이나 타입을 찾지 못해 CSV 정답 확인을 표시하지 않았습니다.')


def _build_doc_summary(pages, chunks):
    page_counts = {}
    for p in pages:
        page_counts[p['file']] = page_counts.get(p['file'], 0) + 1
    chunk_counts = {}
    for c in chunks:
        chunk_counts[c['file']] = chunk_counts.get(c['file'], 0) + 1
    rows = [
        {'문서': name, '쪽 수': count, '청크 수': chunk_counts.get(name, 0)}
        for name, count in page_counts.items()
    ]
    rows.append({'문서': '전체', '쪽 수': len(pages), '청크 수': len(chunks)})
    return pd.DataFrame(rows)


def _render_chat_tab(index, df):
    prompt_input = st.chat_input('포켓몬에 대해 질문하세요.')
    if prompt_input:
        st.session_state['chat_question'] = prompt_input

    question = st.session_state.get('chat_question')
    if not question:
        return

    with st.chat_message('user'):
        st.write(question)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        results = rag.search(index, question, k=3)
        st.subheader('① 검색한 청크 3개')
        result_table = pd.DataFrame([
            {
                '순위': rank,
                '출처': f"{item['chunk']['file']} · p.{item['chunk']['page']}",
                '청크 id': item['chunk']['id'],
                '점수': item['score'],
                '내용': item['chunk']['text'],
            }
            for rank, item in enumerate(results, start=1)
        ])
        st.dataframe(result_table, hide_index=True, width='stretch')

        st.subheader('② RAG 프롬프트')
        rag_prompt = rag.build_prompt(question, results)
        st.text_area('RAG 프롬프트 (복사해서 사용)', value=rag_prompt, height=300, disabled=True)

    with col_right:
        _render_answer_check(df, question)


def _render_docs_tab(pages, chunks, index):
    st.subheader('PDF 별 쪽 수 · 청크 수')
    summary_df = _build_doc_summary(pages, chunks)
    st.dataframe(summary_df, hide_index=True, width='stretch')

    st.subheader('쪽별 추출 글')
    doc_names = list(dict.fromkeys(p['file'] for p in pages))
    if not doc_names:
        st.info('불러온 PDF 문서가 없습니다.')
        return

    col1, col2 = st.columns(2)
    with col1:
        selected_doc = st.selectbox('문서', doc_names)
    doc_pages = [p for p in pages if p['file'] == selected_doc]
    page_numbers = [p['page'] for p in doc_pages]
    with col2:
        selected_page = st.selectbox('쪽', page_numbers)

    selected_text = next(
        (p['text'] for p in doc_pages if p['page'] == selected_page), ''
    )
    with st.container(border=True):
        st.write(selected_text)

    st.subheader('고른 쪽의 청크')
    page_chunks = [
        c for c in chunks
        if c['file'] == selected_doc and c['page'] == selected_page
    ]
    chunk_table = pd.DataFrame([
        {
            '청크 id': c['id'],
            '글자 수': len(c['text']),
            '내용': c['text'],
        }
        for c in page_chunks
    ])
    st.dataframe(chunk_table, hide_index=True, width='stretch')

    n_chunks, n_features = index['matrix'].shape
    st.info(f'색인: 청크 {n_chunks}개 × 글자 조각 {n_features}종')


def _render_stats_tab(df):
    single_type_count = int(df['타입2'].isna().sum())
    total_mean = analysis.stat_stats(df, '총합')['평균']
    atk_def_corr = analysis.stat_corr(df, '공격', '방어')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('포켓몬 수', f'{len(df):,}')
    m2.metric('타입이 하나인 포켓몬 수', f'{single_type_count:,}')
    m3.metric('총합 평균', total_mean)
    m4.metric('공격과 방어의 상관계수', atk_def_corr)

    c1, c2 = st.columns(2)
    with c1:
        fig_donut = px.pie(df, names='구분', hole=0.4, title='구분 비율')
        st.plotly_chart(fig_donut, width='stretch', key='stats_category_donut')

    with c2:
        counts = analysis.type_counts(df)
        treemap_df = pd.DataFrame({'타입': counts.index, '포켓몬 수': counts.values})
        fig_treemap = px.treemap(
            treemap_df, path=['타입'], values='포켓몬 수', title='타입별 포켓몬 수'
        )
        st.plotly_chart(fig_treemap, width='stretch', key='stats_type_treemap')

    c3, c4 = st.columns(2)
    with c3:
        selected_type = st.selectbox('레이더 비교 타입', analysis.TYPES, key='stats_radar_type')
        type_means = [analysis.type_stat_mean(df, s)[selected_type] for s in BASE_STATS]
        overall_means = [analysis.stat_stats(df, s)['평균'] for s in BASE_STATS]
        fig_radar = _make_radar_fig(
            [(f'{selected_type} 타입 평균', type_means), ('전체 평균', overall_means)],
            title=f'{selected_type} 타입 평균 대 전체 평균',
        )
        st.plotly_chart(fig_radar, width='stretch', key='stats_type_radar')

    with c4:
        fig_scatter = px.scatter(
            df,
            x='공격',
            y='방어',
            color='구분',
            hover_data=['이름', '타입1', '타입2', '총합'],
            title='공격 · 방어 분포',
        )
        st.plotly_chart(fig_scatter, width='stretch', key='stats_atk_def_scatter')


def _render_tests_tab():
    if st.button('자체 테스트 실행'):
        rows = run_cases(rag, analysis, ROOT)
        passed = sum(1 for r in rows if r['ok'])
        st.write(f'**{passed}/{len(rows)} 통과**')
        table = pd.DataFrame([
            {
                '번호': r['no'],
                '단계': r['stage'],
                '확인하는 것': r['what'],
                '실제 결과': r['got'],
                '판정': '통과' if r['ok'] else '실패',
            }
            for r in rows
        ])
        st.dataframe(table, hide_index=True, width='stretch')


def main():
    st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
    st.title('포켓몬 문서 RAG')

    with st.sidebar:
        uploaded_files = st.file_uploader(
            'PDF 올리기', type=['pdf'], accept_multiple_files=True
        )

    uploaded_items = tuple(
        (uf.name, uf.getvalue()) for uf in (uploaded_files or [])
    )
    pages, chunks, index = _load_rag_data(uploaded_items)
    n_pdfs = len({p['file'] for p in pages})
    st.sidebar.info(
        f'검색 대상: PDF {n_pdfs}개 · {len(pages)}쪽 · 청크 {len(chunks)}개'
    )

    df = _load_pokemon_df()

    tab_chat, tab_docs, tab_stats, tab_tests = st.tabs(
        ['채팅 RAG', '문서와 청크', '전체 통계', '자체 테스트']
    )
    with tab_chat:
        _render_chat_tab(index, df)
    with tab_docs:
        _render_docs_tab(pages, chunks, index)
    with tab_stats:
        _render_stats_tab(df)
    with tab_tests:
        _render_tests_tab()

    st.divider()
    st.caption(TEAM_LABEL)


if __name__ == '__main__':
    main()
