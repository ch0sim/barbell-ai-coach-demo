"""AI 코치 페이지 — 로컬 LLM(Ollama) 에이전트로 운동 기록·루틴을 관리하고 영상 분석 결과를 다음 운동에 반영한다.

LLM 이 없으면 규칙 기반 코치로 같은 기능이 동작한다. 화면의 모든 숫자는 core/coach 의 계산 결과다.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.coach import program as P
from core.coach.agent import CoachAgent
from core.coach.agent import _system_prompt
from core.coach.llm import OllamaChat, list_models, pick_model, warm_up
from core.coach.tools import TOOL_SPECS
from core.coach.store import CoachStore
from core.coach.tools import CoachTools, format_ko
from core.reporting.history import load_workout_history, save_workout_record

ROOT = Path(__file__).resolve().parents[1]
CSS_PATH = ROOT / "assets" / "style.css"
EX_COLOR = {"squat": "#1D4ED8", "deadlift": "#EA580C", "bench": "#0F766E", "ohp": "#7C3AED", "row": "#D97706"}

st.set_page_config(page_title="AI 코치 · 바벨 로드 가이드", layout="wide")
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown(
    """<style>
    .eng-chip{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.78rem;font-weight:600;border:1px solid}
    .eng-llm{background:#EEF2FF;color:#3730A3;border-color:#C7D2FE}
    .eng-rule{background:#F4F4F5;color:#3F3F46;border-color:#E4E4E7}
    .msg-meta{font-size:.74rem;color:#71717A;margin-top:2px}
    .plan-row{display:flex;justify-content:space-between;gap:8px;padding:7px 0;border-bottom:1px solid #F4F4F5;font-size:.9rem}
    .plan-row:last-child{border-bottom:none}
    .plan-act{font-size:.74rem;font-weight:700;padding:1px 8px;border-radius:999px;white-space:nowrap}
    .act-increase{background:#ECFDF5;color:#065F46}.act-hold,.act-start{background:#F4F4F5;color:#3F3F46}
    .act-deload{background:#FEF2F2;color:#991B1B}.act-hold_form{background:#FFFBEB;color:#92400E}
    .mini-kpi{display:flex;gap:18px;margin:2px 0 4px}
    .mini-kpi div{font-size:.78rem;color:#71717A}.mini-kpi b{display:block;font-size:1.25rem;color:#18181B}
    </style>""",
    unsafe_allow_html=True,
)

store = CoachStore()
tools = CoachTools(store, video_loader=load_workout_history)


@st.cache_data(ttl=20, show_spinner=False)
def _models() -> list[str]:
    return list_models()


# --------------------------------------------------------------------------- 사이드바
models = _models()
auto_model = pick_model(models)
st.sidebar.markdown("### AI 엔진")
if auto_model:
    model = st.sidebar.selectbox("로컬 모델 (Ollama)", models, index=models.index(auto_model))
    use_llm = st.sidebar.toggle("로컬 AI 사용", value=True,
                                help="끄면 규칙 기반 코치로 답합니다. 기능은 같고 말투만 단순해집니다.")
else:
    model, use_llm = None, False
    st.sidebar.info("Ollama 가 꺼져 있거나 모델이 없어 **규칙 기반 코치**로 동작합니다.\n\n"
                    "로컬 AI 켜기: Ollama 실행 후 `ollama pull qwen3.5:4b`")
    if st.sidebar.button("다시 확인", use_container_width=True):
        _models.clear()
        st.rerun()


@st.cache_resource(show_spinner=False)
def _warm(model_name: str, system: str) -> bool:
    warm_up(model_name, system, TOOL_SPECS)
    return True


fast_mode = False
if use_llm and model:
    _warm(model, _system_prompt(tools))
    fast_mode = st.sidebar.radio(
        "답변 방식", ["빠르게", "자연스럽게"], index=0, horizontal=True,
        help="빠르게: AI는 말을 알아듣고 도구를 고르기만 하고, 답은 계산 결과로 바로 보여 줘요 (CPU에서 약 10초).\n\n"
             "자연스럽게: AI가 계산 결과를 보고 코치 말투로 답을 써요 (CPU에서 30~50초, GPU면 몇 초).",
    ) == "빠르게"
    if OllamaChat.cpu_only:
        st.sidebar.caption("GPU 드라이버가 맞지 않아 CPU로 실행 중이에요. 드라이버를 업데이트하면 자동으로 GPU를 씁니다.")

st.sidebar.divider()
st.sidebar.markdown("### 내 프로필")
prof = store.get_profile()
with st.sidebar.form("profile"):
    h = st.number_input("키 (cm)", 120.0, 230.0, float(prof["height_cm"]), 0.5)
    m = st.number_input("체중 (kg)", 30.0, 250.0, float(prof["body_mass_kg"]), 0.5)
    lv = st.selectbox("수준", list(P.LEVEL_KO), index=list(P.LEVEL_KO).index(prof["level"]), format_func=P.LEVEL_KO.get)
    gl = st.selectbox("목표", list(P.GOAL_KO), index=list(P.GOAL_KO).index(prof["goal"]), format_func=P.GOAL_KO.get)
    if st.form_submit_button("저장", use_container_width=True):
        store.update_profile(height_cm=h, body_mass_kg=m, level=lv, goal=gl)
        st.rerun()

st.sidebar.divider()
st.sidebar.markdown("### 시연용")
if st.sidebar.button("데모 데이터 채우기 (3주 기록 + 영상 1건)", use_container_width=True):
    from core.coach.demo import seed_demo_logs, seed_demo_video
    with st.spinner("3주치 기록을 만들고 합성 스쿼트 영상을 분석하는 중…"):
        n = seed_demo_logs(store)
        try:
            seed_demo_video(ROOT / "samples")
            vid_ok = True
        except Exception as e:                         # 영상 분석 실패해도 기록 데모는 진행
            vid_ok = False
            st.sidebar.warning(f"영상 데모 생성 실패: {e}")
    st.session_state.coach_msgs = [{
        "role": "assistant",
        "content": f"데모 데이터를 채웠어요: 초급자 3주 기록 {n}건" + (" + 합성 스쿼트 영상 분석 1건" if vid_ok else "")
                   + ".\n\n'오늘 뭐 해?' 라고 물어보세요. 스쿼트가 두 번 막힌 기록과 영상 분석 결과를 같이 보고 중량을 정해요.",
        "mode": "rule", "tools": [], "note": "",
    }]
    st.rerun()
wipe_ok = st.sidebar.checkbox("기록을 모두 지우는 데 동의", value=False)
if st.sidebar.button("코치 기록 모두 지우기", use_container_width=True, disabled=not wipe_ok):
    store.reset()
    st.session_state.coach_msgs = []
    st.rerun()
with st.sidebar.expander("증량 규칙 보기"):
    for r in P.RULES:
        st.markdown(f"- {r}")

# --------------------------------------------------------------------------- 헤더
chip = (f'<span class="eng-chip eng-llm">로컬 AI · {html.escape(model)}</span>' if use_llm and model
        else '<span class="eng-chip eng-rule">규칙 기반 코치</span>')
st.markdown(
    f"""<div class="brand-wrap"><div>
        <span class="brand-title">AI 코치</span> <span class="brand-pill">기록 · 루틴 · 영상 분석 연결</span> {chip}
        <p class="brand-sub">말로 기록하고, 루틴을 받고, 영상에서 본 자세를 다음 중량에 반영합니다.
        AI는 이 PC 안에서만 돌아가고 기록·영상은 밖으로 나가지 않아요.</p>
    </div></div>""",
    unsafe_allow_html=True,
)

if "coach_msgs" not in st.session_state:
    st.session_state.coach_msgs = []
msgs: list[dict] = st.session_state.coach_msgs

# 분석 화면에서 방금 분석한 영상 → 코치에게 보내기
S = st.session_state.get("va")
if S and st.session_state.get("coach_sent_video") != S.get("video"):
    ex_name = P.EXERCISE_KO.get(S.get("exercise", ""), S.get("exercise", ""))
    c1, c2 = st.columns([5, 2])
    c1.markdown(f'<div class="note-strip accent">분석 화면에서 방금 분석한 <strong>{html.escape(ex_name)}</strong> 영상이 있어요. '
                '코치에게 보내면 자세 체크 결과가 다음 중량 판단에 들어갑니다.</div>', unsafe_allow_html=True)
    if c2.button("코치에게 보내기", type="primary", use_container_width=True):
        save_workout_record(S["va"].result, S["exercise"], memo="AI 코치로 보냄")
        st.session_state.coach_sent_video = S.get("video")
        res = tools.call("get_video_feedback", {"exercise": S["exercise"]})
        nxt = tools.call("suggest_next_weight", {"exercise": S["exercise"]})
        msgs.append({"role": "assistant", "content": format_ko("get_video_feedback", res) + "\n\n" + format_ko("suggest_next_weight", nxt),
                     "mode": "rule", "note": "",
                     "tools": [{"name": "get_video_feedback", "args": {"exercise": S["exercise"]}, "result": res},
                               {"name": "suggest_next_weight", "args": {"exercise": S["exercise"]}, "result": nxt}]})
        st.rerun()

col_chat, col_side = st.columns([7, 5], gap="medium")

# --------------------------------------------------------------------------- 대화
EXAMPLES = ["주 3회 근력 루틴 짜줘", "오늘 뭐 해?", "스쿼트 85kg 5회 3세트 했어",
            "최근 영상 자세 어땠어?", "벤치 다음엔 몇 kg?", "이번 주 정리해줘"]

with col_chat:
    chat_box = st.container(height=560, border=True)
    with chat_box:
        if not msgs:
            with st.chat_message("assistant"):
                st.markdown("안녕하세요! 운동 기록과 루틴을 관리하고, 영상 분석 결과를 다음 운동에 반영해 드리는 AI 코치예요.\n\n"
                            "아래 예시를 누르거나 편하게 말해 보세요. 처음이면 왼쪽 **데모 데이터 채우기**로 시작해도 좋아요.")
        for mm in msgs:
            with st.chat_message(mm["role"]):
                st.markdown(mm["content"])
                if mm["role"] == "assistant":
                    meta = {"llm": "로컬 AI 답변", "llm-fast": "로컬 AI가 의도 파악 → 계산 결과", "rule": "규칙 기반 답변",
                            "llm+rule": "로컬 AI + 계산 결과"}.get(mm.get("mode", ""), "")
                    if mm.get("note"):
                        meta += f" · {mm['note']}"
                    if meta:
                        st.markdown(f'<div class="msg-meta">{html.escape(meta)}</div>', unsafe_allow_html=True)
                    if mm.get("tools"):
                        with st.expander(f"사용한 도구 {len(mm['tools'])}개 (숫자의 근거)"):
                            for t in mm["tools"]:
                                st.markdown(f"**`{t['name']}`** `{json.dumps(t['args'], ensure_ascii=False)}`")
                                st.json(t["result"], expanded=False)

    ex_cols = st.columns(3)
    for i, ex_text in enumerate(EXAMPLES):
        if ex_cols[i % 3].button(ex_text, key=f"ex_{i}", use_container_width=True):
            st.session_state.coach_pending = ex_text
            st.rerun()

    prompt = st.chat_input("예: 스쿼트 100kg 5x5 했어 · 오늘 뭐 해? · 벤치 다음엔 몇 kg?")
    prompt = prompt or st.session_state.pop("coach_pending", None)
    if prompt:
        history = [{"role": x["role"], "content": x["content"]} for x in msgs]
        msgs.append({"role": "user", "content": prompt})
        llm = OllamaChat(model) if (use_llm and model) else None
        agent = CoachAgent(tools, llm, fast=fast_mode)
        with st.spinner("로컬 AI가 기록을 보고 답을 만드는 중…" if llm else "계산 중…"):
            r = agent.run(prompt, history)
        msgs.append({"role": "assistant", "content": r.reply, "mode": r.mode, "tools": r.tool_calls, "note": r.note})
        st.rerun()

# --------------------------------------------------------------------------- 오른쪽: 오늘 / 이번 주 / 추이 / 기록
with col_side:
    with st.container(border=True):
        st.markdown('<div class="sec-title">다음 운동</div>', unsafe_allow_html=True)
        plan = tools.t_get_today_plan()
        if plan.get("ok"):
            st.markdown(f'<div class="sec-desc">{html.escape(plan["session_title"])} · {html.escape(plan["routine_title"])}'
                        + (" · 오늘 운동 완료 ✓" if plan["done_today"] else "") + "</div>", unsafe_allow_html=True)
            act_ko = {"start": "시작", "increase": "증량", "hold": "유지", "deload": "디로드", "hold_form": "자세 우선"}
            rows = "".join(
                f'<div class="plan-row"><span><b>{html.escape(it["name"])}</b> {it["weight_kg"]:g} kg × {it["reps"]}회 × {it["sets"]}세트</span>'
                + ('<span class="plan-act act-increase">✓ 오늘 완료</span>' if it.get("done_today")
                   else f'<span class="plan-act act-{it["action"]}">{html.escape(act_ko[it["action"]])}</span>')
                + "</div>"
                for it in plan["items"])
            st.markdown(rows, unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="sec-desc">{html.escape(plan["error"])}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="sec-title">이번 주</div>', unsafe_allow_html=True)
        wk = tools.t_get_weekly_summary()
        planned = wk["sessions_planned"] or "-"
        total_sets = sum(e["sets"] for e in wk["by_exercise"])
        st.markdown(f'<div class="mini-kpi"><div>운동<b>{wk["sessions_done"]} / {planned}회</b></div>'
                    f'<div>세트<b>{total_sets}</b></div><div>볼륨<b>{wk["total_volume_kg"]:,} kg</b></div></div>',
                    unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="sec-title">추정 1RM 추이</div>', unsafe_allow_html=True)
        all_sets = store.list_sets(limit=2000)
        fig = go.Figure()
        for ex in P.EXERCISE_KO:
            pr = P.progress_summary(ex, all_sets)
            if pr["trend"]:
                fig.add_scatter(x=[p["date"] for p in pr["trend"]], y=[p["e1rm_kg"] for p in pr["trend"]],
                                mode="lines+markers", name=P.EXERCISE_KO[ex], line=dict(color=EX_COLOR[ex], width=2.2),
                                marker=dict(size=6), hovertemplate="%{x} · %{y:.1f} kg<extra>" + P.EXERCISE_KO[ex] + "</extra>")
        if fig.data:
            fig.update_layout(height=290, margin=dict(l=4, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)",
                              legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(size=11)),
                              font=dict(family="Pretendard, -apple-system, Malgun Gothic, sans-serif", size=11),
                              yaxis=dict(title="kg", gridcolor="rgba(24,24,27,0.08)"), xaxis=dict(gridcolor="rgba(24,24,27,0.05)"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption("추정 1RM = 중량 × (1 + 반복/30). 실제로 들어 본 최대 중량이 아닙니다.")
        else:
            st.markdown('<div class="sec-desc">기록이 쌓이면 종목별 성장 그래프가 나와요.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="sec-title">최근 기록</div>', unsafe_allow_html=True)
        recent = store.list_sets(limit=10)
        if recent:
            st.dataframe(pd.DataFrame([{
                "날짜": r["date"], "종목": P.EXERCISE_KO.get(r["exercise"], r["exercise"]),
                "kg": r["weight_kg"], "회": r["reps"], "세트": r["sets"],
                "RPE": r["rpe"] if r["rpe"] is not None else "",
            } for r in recent]), hide_index=True, use_container_width=True, height=230)
        else:
            st.markdown('<div class="sec-desc">아직 기록이 없어요.</div>', unsafe_allow_html=True)
