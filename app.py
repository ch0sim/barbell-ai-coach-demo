"""Streamlit UI — 바벨 로드 가이드 (단일 카메라 측면 운동 근육 분배 분석).

실행:  .venv\\Scripts\\streamlit run app.py
화면의 모든 숫자는 core/ 의 결정론적 역학 계산 결과이며, 실제 근전도(EMG)가 아닌 모델 추정치다.
"""

from __future__ import annotations

import html
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.biomechanics.calibration import load_json
from core.exercises import get_exercise, list_exercises
from core.pipeline import AnalysisOptions
from core.reporting.analyzer import GROUP_KO, JOINT_KO, ROLE_KO
from core.reporting.export import result_to_json
from core.reporting.form_check import CRITERIA as FORM_CRITERIA, STATUS_LABEL, build_form_check
from core.reporting.history import (compare_with_record, delete_workout_record, load_workout_history,
                                    save_workout_record)
from core.reporting.posture_compare import PosturePreset, compare_posture, get_posture_presets
from core.reporting.simple_summary import (GROUP_EASY, ROLE_EASY, build_phase_comparison, build_rep_breakdown,
                                           build_simple_summary, snapshot_at_frame)
from core.schemas import ACCURACY_TIER_LABEL

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
CSS_PATH = ROOT / "assets" / "style.css"

# 절제된 애슬레틱 팔레트 (역할/관절 고정 배정)
SERIES = ["#1D4ED8", "#EA580C", "#0F766E", "#D97706", "#7C3AED", "#0284C7", "#BE185D", "#475569"]
ROLE_COLOR = {
    "target": "#1D4ED8",       # 주동근: 코발트
    "synergist": "#EA580C",    # 보조근: 테라코타
    "compensator": "#0F766E",  # 안정근: 딥틸
    "antagonist": "#7C3AED",   # 길항근: 바이올렛 (앰버는 경고 상태색과 겹쳐 피함)
    "other": "#94A3B8",        # 기타: 슬레이트
}
ROLE_ORDER = ["target", "synergist", "compensator", "antagonist", "other"]
JOINT_ORDER = ["ankle", "knee", "hip", "l5s1", "shoulder", "elbow"]
JOINT_COLOR = {j: SERIES[i] for i, j in enumerate(JOINT_ORDER)}
INK_MUTED = "#71717A"
GRID_LINE = "rgba(24, 24, 27, 0.08)"

st.set_page_config(page_title="바벨 로드 가이드", layout="wide", initial_sidebar_state="auto")   # 모바일은 접힘

if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _md_inline_to_html(text: str) -> str:
    """**bold** 마크다운만 안전하게 HTML <strong> 으로 변환."""
    esc = html.escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)


def _render_insights(items: list[str]) -> None:
    if not items:
        return
    lis = "".join(f"<li>{_md_inline_to_html(item)}</li>" for item in items)
    st.markdown(f'<ul class="insight-list">{lis}</ul>', unsafe_allow_html=True)


def _layout(fig: go.Figure, title: str = "", height: int = 330, yaxis: str = "", xaxis: str = "",
            show_legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#18181B"), x=0, xanchor="left", y=0.97) if title else None,
        height=height,
        margin=dict(l=8, r=16, t=64 if (title and show_legend) else (44 if title else 24), b=44),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Pretendard, -apple-system, Malgun Gothic, sans-serif", size=12, color="#3F3F46"),
        hovermode="x unified",
        showlegend=show_legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
            font=dict(size=11.5, color="#52525B"), traceorder="normal",
        ),
        bargap=0.28,
        bargroupgap=0.08,
    )
    fig.update_yaxes(
        title_text=yaxis, title_font=dict(size=11.5, color="#71717A"),
        gridcolor=GRID_LINE, zerolinecolor="rgba(24,24,27,0.18)",
        tickfont=dict(size=11.5, color="#3F3F46"),
    )
    fig.update_xaxes(
        title_text=xaxis, title_font=dict(size=11.5, color="#71717A"),
        gridcolor=GRID_LINE, zerolinecolor="rgba(24,24,27,0.15)",
        tickfont=dict(size=11.5, color="#52525B"),
    )
    return fig


# --------------------------------------------------------------------------- 사이드바
st.sidebar.markdown("### 운동 조건")
st.sidebar.caption("측면 영상과 중량 정보를 입력하면 근육별 부담 분배 추정치를 계산합니다.")

_pref = ["squat", "deadlift", "bench", "ohp", "row"]
ex_ids = sorted(list_exercises(), key=lambda e: _pref.index(e) if e in _pref else len(_pref))
ex_names = {e: get_exercise(e).display_name for e in ex_ids}
exercise = st.sidebar.selectbox("운동 종목", ex_ids, format_func=lambda e: ex_names[e])
ex = get_exercise(exercise)

load_kg = st.sidebar.number_input(
    "바벨 중량 (kg, 빈 봉 포함)", 0.0, 500.0,
    {"squat": 100.0, "deadlift": 140.0, "bench": 60.0, "ohp": 50.0, "row": 60.0}.get(exercise, 60.0), 2.5,
)
height_cm = st.sidebar.number_input("키 (cm)", 120.0, 230.0, 175.0, 0.5, format="%.1f")
mass_kg = st.sidebar.number_input("체중 (kg)", 30.0, 250.0, 80.0, 0.5, format="%.1f")

bar_position = "hands"
if exercise == "squat":
    bar_position = st.sidebar.selectbox(
        "바 위치", ["high_bar", "low_bar"],
        format_func=lambda b: {"high_bar": "하이바 (승모근 위)", "low_bar": "로우바 (후면삼각근)"}[b],
    )

flare = None
if exercise == "bench":
    flare = st.sidebar.slider(
        "팔꿈치 벌림 각도 (°)", 15, 85, int(ex.default_shoulder_flare_deg),
        help="측면 영상에서는 팔꿈치 벌림 각도가 보이지 않으므로 그립 폭에 맞춰 지정합니다.",
    )

with st.sidebar.expander("세부 계산 설정"):
    plate_d = st.number_input("원판 지름 (m)", 0.20, 0.50, 0.45, 0.005)
    cutoff = st.number_input("필터 차단 주파수 (Hz)", 1.0, 12.0, 4.0, 0.5)
    disc = st.number_input("허리 디스크 각도 보정 (°)", -20.0, 20.0, 0.0, 1.0)
    dist_method = st.radio(
        "분배 비율 기준", ["torque_impulse", "mechanical_work"],
        format_func=lambda m: {"torque_impulse": "토크 충격량 (기본)", "mechanical_work": "기계적 일"}[m],
    )

opts = AnalysisOptions(cutoff_hz=cutoff, disc_angle_deg=disc, shoulder_flare_deg=flare)

saved_history = load_workout_history()
st.sidebar.divider()
st.sidebar.caption(f"저장된 운동 기록 · **{len(saved_history)}건**")

# --------------------------------------------------------------------------- 상단 브랜드 헤더
st.markdown(
    """
    <div class="brand-wrap">
        <div>
            <span class="brand-title">바벨 로드 가이드</span>
            <span class="brand-pill">단일 카메라 측면 분석</span>
            <p class="brand-sub">옆에서 찍은 운동 영상 하나로 어떤 근육이 일했는지, 자세는 괜찮았는지, 자세를 바꾸면 무엇이 달라지는지 확인합니다.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "va" not in st.session_state:
    st.session_state.va = None


def _render_upload_panel() -> None:
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="sec-title">측면 운동 영상 업로드</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-desc">MP4, MOV 파일을 올리면 포즈 추적부터 근육 분배 계산까지 자동으로 진행됩니다.</div>', unsafe_allow_html=True)
            up = st.file_uploader("운동 영상 파일", type=["mp4", "mov", "m4v", "avi"], label_visibility="collapsed")
            run_up = st.button("영상 분석 시작", type="primary", disabled=up is None, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="sec-title">영상 없이 먼저 체험하기</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-desc">선택한 종목과 중량으로 합성 측면 영상을 만들어 모든 기능을 미리 볼 수 있습니다.</div>', unsafe_allow_html=True)
            from core.synthetic.generator import EXERCISE_DEFAULTS
            if exercise in EXERCISE_DEFAULTS:
                demo_yaw = st.select_slider("촬영 각도 편차 (°)", [0, 10, 20, 30], value=0)
                demo_drift = st.checkbox("후반부 피로로 상체가 숙여지는 패턴 포함", value=True)
                run_demo = st.button(f"{ex.display_name} 데모 실행", type="secondary", use_container_width=True)
            else:
                demo_yaw, demo_drift, run_demo = 0, False, False
                st.markdown(f'<div class="note-strip">{html.escape(ex.display_name)}는 아직 합성 데모가 없어요. '
                            '측면 영상을 올려 분석해 보세요.</div>', unsafe_allow_html=True)

    if run_demo or run_up:
        from core.run import analyze_video
        from core.synthetic.render_video import make_demo_video
        with st.spinner("영상에서 자세를 읽고 근육별 부담 분배를 계산하는 중입니다 …"):
            try:
                if run_demo:
                    SAMPLES.mkdir(exist_ok=True)
                    path = make_demo_video(
                        exercise, SAMPLES, height_m=height_cm / 100, yaw_deg=demo_yaw,
                        lean_drift_per_rep_deg=4.0 if (demo_drift and exercise != "bench") else 0.0,
                        load_kg=load_kg,
                    )
                    backend, bkw = "ground_truth", {"noise_px": 1.0}
                else:
                    tmp = Path(tempfile.mkdtemp()) / up.name
                    tmp.write_bytes(up.getvalue())
                    path, backend, bkw = tmp, "mediapipe", {}
                va = analyze_video(
                    path, exercise, height_cm / 100, mass_kg, load_kg,
                    bar_position, plate_d, backend, bkw, opts,
                )
                st.session_state.va = {
                    "va": va,
                    "video": str(path),
                    "demo": bool(run_demo),
                    "overlay": None,
                    "exercise": exercise,
                    "opts": opts,
                }
                st.rerun()
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.exception(e)


# 분석 전: 깔끔한 촬영 가이드 + 업로드 화면
if not st.session_state.va:
    st.markdown(
        """
        <div class="guide-grid">
            <div class="guide-card">
                <div class="guide-num">STEP 01</div>
                <div class="guide-title">정측면 90° 촬영</div>
                <div class="guide-desc">어깨와 골반이 겹쳐 보이도록 바로 옆에서 촬영하면 오차가 가장 작습니다.</div>
            </div>
            <div class="guide-card">
                <div class="guide-num">STEP 02</div>
                <div class="guide-title">카메라 높이 고정</div>
                <div class="guide-desc">삼각대나 거치대에 두고 엉덩이 높이로 고정하면 바벨 경로가 안정적으로 잡힙니다.</div>
            </div>
            <div class="guide-card">
                <div class="guide-num">STEP 03</div>
                <div class="guide-title">전신과 바벨 포함</div>
                <div class="guide-desc">머리부터 발끝, 바벨 움직임 전체가 화면 안에 들어오게 거리를 맞춰 주세요.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_upload_panel()

    if saved_history:
        st.markdown("#### 최근 저장한 운동 기록")
        st.dataframe(
            pd.DataFrame([
                {
                    "날짜": r.get("date_label", ""),
                    "종목": r.get("exercise_name", r.get("exercise", "")),
                    "중량 (kg)": r.get("load_kg", 0),
                    "반복": f"{r.get('reps', 0)}회",
                    "주동근 (%)": r.get("by_role_pct", {}).get("target", 0.0),
                    "보조근 (%)": r.get("by_role_pct", {}).get("synergist", 0.0),
                    "안정근 (%)": r.get("by_role_pct", {}).get("compensator", 0.0),
                    "메모": r.get("memo", ""),
                }
                for r in saved_history[:12]
            ]),
            hide_index=True,
            use_container_width=True,
        )
    st.stop()

# 분석 후: 업로드 영역은 깔끔하게 접고 결과 대시보드를 최상단에 배치
with st.expander("다른 영상 올리기 / 데모 다시 실행", expanded=False):
    _render_upload_panel()

S = st.session_state.va
motion, result = S["va"].motion, S["va"].result
res_ex_id = S.get("exercise", str(motion.exercise))
res_ex = get_exercise(res_ex_id)
res_opts: AnalysisOptions = S.get("opts", opts)
q = result.quality
t = result.time_s

# =========================================================================== 상단 요약 (초·중급자 관점)
summary = build_simple_summary(result, res_ex_id, dist_method)
form_items = build_form_check(result, res_ex_id)

QUALITY_STYLE = {"ok": ("q-ok", "✓"), "caution": ("q-caution", "!"), "poor": ("q-poor", "×")}
q_cls, q_icon = QUALITY_STYLE.get(summary.quality_level, ("q-caution", "!"))
st.markdown(
    f"""
    <div class="result-head">
        <div class="result-meta">{html.escape(res_ex.display_name)} · {float(result.inputs.get("external_mass_kg", 0)):g} kg · 반복 {len(result.reps)}회</div>
        <span class="q-chip {q_cls}" title="{html.escape(summary.quality_note)}"><b>{q_icon}</b> {html.escape(summary.quality_badge)}</span>
    </div>
    <div class="hero-headline">{_md_inline_to_html(summary.headline)}</div>
    """,
    unsafe_allow_html=True,
)

if summary.quality_level == "poor":
    st.markdown(
        f'<div class="poor-banner"><div class="pb-title">× 이 영상으로는 근육 비율을 믿기 어려워요</div>'
        f'<div class="pb-body">{html.escape(summary.quality_note)}</div>'
        '<div class="pb-tips">다시 찍을 때: ① 몸 바로 옆(90°)에서 ② 카메라를 엉덩이 높이에 고정하고 '
        '③ 머리부터 발끝, 바벨 원판이 모두 보이게 찍어 주세요. 자세 체크(바 경로·반동·속도)는 참고할 수 있어요.</div></div>',
        unsafe_allow_html=True,
    )

col_mv, col_form = st.columns([6, 5], gap="medium")
with col_mv:
    with st.container(border=True):
        st.markdown('<div class="sec-title">힘을 낸 근육</div>', unsafe_allow_html=True)
        mv_desc = ("바벨을 내리고 올리는 동안 근육이 한 일(늘어나며 버틴 일 + 줄어들며 들어 올린 일)의 비율입니다."
                   if summary.movers_method == "mechanical_work"
                   else "정지 자세라 근육이 버틴 힘 × 시간 비율로 보여 줍니다.")
        if summary.quality_level == "poor":
            mv_desc = "아래 비율은 신뢰도가 낮아 흐리게 표시했어요. " + mv_desc
        st.markdown(f'<div class="sec-desc">{mv_desc}</div>', unsafe_allow_html=True)
        mv = summary.movers[:6]
        if mv:
            fig_mv = go.Figure()
            for g, lab, v in reversed(mv):
                role = res_ex.group_roles.get(g, "other")
                fig_mv.add_bar(
                    y=[lab], x=[v], orientation="h", showlegend=False,
                    opacity=0.35 if summary.quality_level == "poor" else 1.0,
                    marker=dict(color=ROLE_COLOR.get(role, ROLE_COLOR["other"]), cornerradius=4),
                    text=[f"{v:.0f}%"], textposition="outside", cliponaxis=False,
                    hovertemplate=f"{lab} ({ROLE_EASY.get(role, role)}): {v:.1f}%<extra></extra>",
                )
            fig_mv.update_layout(
                height=56 + 40 * len(mv), margin=dict(l=4, r=36, t=4, b=8),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.35,
                font=dict(family="Pretendard, -apple-system, Malgun Gothic, sans-serif", size=13, color="#27272A"),
                xaxis=dict(visible=False, range=[0, max(v for _, _, v in mv) * 1.25]),
                yaxis=dict(tickfont=dict(size=13, color="#27272A")), hovermode="closest",
            )
            st.plotly_chart(fig_mv, use_container_width=True, config={"displayModeBar": False})
            used_roles = [r for r in ROLE_ORDER if any(res_ex.group_roles.get(g, "other") == r for g, _, _ in mv)]
            st.markdown(
                '<div class="role-legend">' + "".join(
                    f'<span><i style="background:{ROLE_COLOR[r]}"></i>{ROLE_EASY[r]}</span>' for r in used_roles) + "</div>",
                unsafe_allow_html=True,
            )
        if summary.stabilizers:
            st_txt = " · ".join(f"{lab} {v:.0f}%" for _, lab, v in summary.stabilizers[:3])
            st.markdown(
                f'<div class="stab-strip"><span class="stab-label">자세를 버틴 근육</span>{html.escape(st_txt)}'
                '<span class="stab-sub">움직이지 않고 버틴 부담의 비율 (힘 × 시간)</span></div>',
                unsafe_allow_html=True,
            )

with col_form:
    with st.container(border=True):
        st.markdown('<div class="sec-title">자세 체크</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-desc">영상에서 측정한 값으로 본 일반적인 체크 포인트입니다.</div>', unsafe_allow_html=True)
        if form_items:
            icon = {"good": "✓", "check": "!", "info": "i"}
            st.markdown(
                "".join(
                    f'<div class="form-item fi-{it.status}"><div class="fi-head"><span class="fi-pill">'
                    f'{icon[it.status]} {STATUS_LABEL[it.status]}</span><span class="fi-title">{html.escape(it.title)}</span></div>'
                    f'<div class="fi-value">{html.escape(it.value)}</div><div class="fi-tip">{html.escape(it.tip)}</div></div>'
                    for it in form_items
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="note-strip">반복 구간이 잡히지 않아 자세 체크를 만들 수 없습니다.</div>', unsafe_allow_html=True)
        with st.expander("판정 기준 보기"):
            for c in FORM_CRITERIA:
                st.markdown(f"- {c}")

col_sum_l, col_sum_r = st.columns([7, 4], gap="medium")
with col_sum_l:
    _render_insights(summary.bullets)
    if res_ex_id == "bench":
        st.markdown(
            '<div class="note-strip">벤치프레스는 측면 영상에서 그립 폭 방향이 보이지 않아, 사이드바의 <strong>팔꿈치 벌림 각도</strong>로 '
            '가슴이 하는 수평 모으기 힘을 계산합니다. 전완이 수직이면 팔꿈치를 펴는 힘이 거의 필요 없어 삼두근 비율은 실제보다 작게 나올 수 있어요.</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="note-strip"><strong>{html.escape(summary.quality_badge)}</strong> · {html.escape(summary.quality_note)}</div>',
        unsafe_allow_html=True,
    )
with col_sum_r:
    with st.container(border=True):
        st.markdown('<div class="sec-title" style="font-size:0.92rem;">내 운동 기록에 남기기</div>', unsafe_allow_html=True)
        memo_in = st.text_input(
            "세트 메모",
            placeholder="예: 와이드 그립, 로우바 100kg, 3세트",
            label_visibility="collapsed",
            key="save_memo_input",
        )
        if st.button("현재 분석 결과 저장", type="primary", use_container_width=True):
            rec = save_workout_record(result, res_ex_id, memo=memo_in, dist_method=dist_method)
            st.success(f"저장되었습니다 ({rec['date_label']} · {rec['load_kg']:g}kg)")
            saved_history = load_workout_history()
    with st.expander("용어가 어렵다면"):
        st.markdown(
            "- **주동근**: 이 운동에서 주로 쓰려는 근육 (예: 스쿼트의 앞허벅지)\n"
            "- **보조근**: 주동근을 도와 함께 힘을 내는 근육\n"
            "- **안정근**: 움직이지 않고 자세를 버티는 근육 (예: 스쿼트의 허리). 많이 쓰였다고 자세가 나쁘다는 뜻은 아니에요.\n"
            "- **길항근**: 반대 방향으로 힘을 내며 관절을 잡아 주는 근육\n"
            "- **내릴 때 / 올릴 때**: 내릴 때도 근육은 쉬지 않고 늘어나면서 무게를 버팁니다(신장성).\n"
            "- **N(뉴턴)**: 힘의 단위. 약 9.8 N = 1 kg 무게를 드는 힘.\n"
            "- **근육 사용률**: 그 근육이 낼 수 있는 최대 힘 중 몇 %를 썼는지 (모델 추정)\n"
            "- 모든 수치는 영상과 역학 계산으로 만든 **추정치**이며 근전도(EMG) 측정값이 아닙니다."
        )

if q.warnings:
    with st.expander(f"촬영·추적 참고 알림 ({len(q.warnings)}건)", expanded=False):
        for w in q.warnings:
            st.warning(w)

# =========================================================================== 5개 메인 탭
tab_phase, tab_time, tab_posture, tab_reps, tab_hist = st.tabs([
    "내릴 때 vs 올릴 때",
    "순간별 보기",
    "자세를 바꾸면?",
    "반복별 변화",
    "내 운동 기록",
])

# --------------------------------------------------------------------------- TAB 1: 내릴 때 vs 올릴 때
with tab_phase:
    st.markdown('<div class="sec-title">내릴 때와 올릴 때 비교</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">내릴 때(근육이 늘어나며 버팀)와 올릴 때(근육이 줄어들며 들어 올림) 근육별 힘이 어떻게 다른지 봅니다.</div>', unsafe_allow_html=True)

    phase = build_phase_comparison(result, res_ex_id)
    if not phase.available:
        st.markdown(f'<div class="note-strip">{html.escape(phase.note)}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
                <div class="kpi-card">
                    <div class="kpi-label"><span class="kpi-dot" style="background:{SERIES[0]};"></span>{html.escape(phase.ecc_label)}</div>
                    <div class="kpi-value">{phase.ecc_duration_s:.2f}초</div>
                    <div class="kpi-sub">1회 평균 내리는 시간</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label"><span class="kpi-dot" style="background:{SERIES[1]};"></span>{html.escape(phase.con_label)}</div>
                    <div class="kpi-value">{phase.con_duration_s:.2f}초</div>
                    <div class="kpi-sub">1회 평균 올리는 시간</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_insights(phase.bullets)

        pcol1, pcol2 = st.columns(2, gap="medium")
        with pcol1:
            with st.container(border=True):
                top_pm = phase.muscles[:7]
                if top_pm:
                    fig_pm = go.Figure()
                    fig_pm.add_bar(
                        y=[r["근육"] for r in reversed(top_pm)],
                        x=[r["내릴 때 평균 힘 (N)"] for r in reversed(top_pm)],
                        orientation="h", name="내릴 때",
                        marker=dict(color=SERIES[0], cornerradius=5),
                        hovertemplate="%{y} · 내릴 때 평균 %{x:,} N<extra></extra>",
                    )
                    fig_pm.add_bar(
                        y=[r["근육"] for r in reversed(top_pm)],
                        x=[r["올릴 때 평균 힘 (N)"] for r in reversed(top_pm)],
                        orientation="h", name="올릴 때",
                        marker=dict(color=SERIES[1], cornerradius=5),
                        hovertemplate="%{y} · 올릴 때 평균 %{x:,} N<extra></extra>",
                    )
                    _layout(fig_pm, "근육별 평균 힘 추정치 (N)", height=340, xaxis="평균 당기는 힘 (N)")
                    fig_pm.update_layout(barmode="group", hovermode="closest")
                    st.plotly_chart(fig_pm, use_container_width=True, config={"displayModeBar": False})

        with pcol2:
            with st.container(border=True):
                top_pg = phase.groups[:7]
                if top_pg:
                    fig_pg = go.Figure()
                    fig_pg.add_bar(
                        y=[r["근육 부위"] for r in reversed(top_pg)],
                        x=[r["내릴 때 (%)"] for r in reversed(top_pg)],
                        orientation="h", name="내릴 때 (%)",
                        marker=dict(color=SERIES[0], cornerradius=5),
                        hovertemplate="%{y} · 내릴 때 %{x:.1f}%<extra></extra>",
                    )
                    fig_pg.add_bar(
                        y=[r["근육 부위"] for r in reversed(top_pg)],
                        x=[r["올릴 때 (%)"] for r in reversed(top_pg)],
                        orientation="h", name="올릴 때 (%)",
                        marker=dict(color=SERIES[1], cornerradius=5),
                        hovertemplate="%{y} · 올릴 때 %{x:.1f}%<extra></extra>",
                    )
                    _layout(fig_pg, "구간 내 부위별 근력 분배 (%)", height=340, xaxis="구간 내 비율 (%)")
                    fig_pg.update_layout(barmode="group", hovermode="closest")
                    st.plotly_chart(fig_pg, use_container_width=True, config={"displayModeBar": False})

        with st.expander("구간별 근육·관절 상세 수치 보기", expanded=False):
            st.markdown("**근육별 내릴 때 vs 올릴 때 추정치**")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in phase.muscles]),
                hide_index=True, use_container_width=True,
            )
            if phase.joints:
                st.markdown("**핵심 관절별 내릴 때 vs 올릴 때 최대 힘**")
                st.dataframe(pd.DataFrame(phase.joints), hide_index=True, use_container_width=True)
        st.caption(phase.note)

# --------------------------------------------------------------------------- TAB 2: 시점별 힘 탐색
with tab_time:
    st.markdown('<div class="sec-title">영상 시점별 작용 힘 살펴보기</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">슬라이더를 움직이면 그 순간의 자세, 근육별 당기는 힘, 관절에 걸리는 하중을 바로 확인할 수 있습니다.</div>', unsafe_allow_html=True)

    n_frames = len(t)
    default_frame = int(result.reps[0].bottom_idx) if result.reps else n_frames // 2
    sel_idx = st.slider(
        "영상 시점 선택",
        min_value=0,
        max_value=max(0, n_frames - 1),
        value=min(default_frame, max(0, n_frames - 1)),
        format="프레임 %d",
        key="time_explorer_idx",
    )
    snap = snapshot_at_frame(result, sel_idx)
    rep_txt = f" · {snap.rep_index}회차" if snap.rep_index else ""
    bar_txt = f" · 순간 바벨 하중 약 {snap.bar_force_n:,.0f} N ({snap.bar_force_n / 9.80665:.1f} kgf)" if snap.bar_force_n else ""
    st.markdown(
        f'<div class="note-strip accent"><strong>{snap.time_s:.2f}초 / {t[-1]:.2f}초</strong> ({html.escape(snap.phase_ko)}{rep_txt}{bar_txt})<br/>{_md_inline_to_html(snap.summary_line)}</div>',
        unsafe_allow_html=True,
    )

    col_vis, col_force = st.columns([5, 6], gap="medium")
    with col_vis:
        with st.container(border=True):
            from core.vision.overlay import render_frame_at
            rgb = render_frame_at(S["video"], sel_idx, result, S["va"].transform, show_hud=False)
            if rgb is not None:
                st.image(rgb, caption=f"{snap.time_s:.2f}초 자세 추적 · 관절 원이 클수록 해당 관절 하중이 큼", use_container_width=True)

    with col_force:
        with st.container(border=True):
            top_m = snap.muscles[:6]
            if top_m:
                fig_m = go.Figure()
                for row in reversed(top_m):
                    fig_m.add_bar(
                        y=[row["근육"]], x=[row["당기는 힘 (N)"]], orientation="h",
                        marker=dict(color=ROLE_COLOR.get(row["_role"], "#94A3B8"), cornerradius=5),
                        text=[f"{row['당기는 힘 (N)']:,} N ({row['근육 사용률 (%)']:.0f}%)"],
                        textposition="outside",
                        showlegend=False,
                        hovertemplate=f"{row['근육']} ({row['역할']}): {row['당기는 힘 (N)']:,} N · 사용률 {row['근육 사용률 (%)']:.1f}%<extra></extra>",
                    )
                max_f = max(r["당기는 힘 (N)"] for r in top_m)
                _layout(fig_m, f"{snap.time_s:.2f}초 주요 근육 힘 (N / 최대근력 대비 %)", height=265, xaxis="당기는 힘 (N)", show_legend=False)
                fig_m.update_xaxes(range=[0, max(100.0, max_f * 1.42)])
                fig_m.update_layout(hovermode="closest")
                st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})

            st.markdown(f"**{snap.time_s:.2f}초 관절별 작용 힘**")
            st.dataframe(pd.DataFrame(snap.joints), hide_index=True, use_container_width=True)

    # 시간에 따른 전체 시계열 (선택 시점 세로선 연동)
    with st.container(border=True):
        st.markdown('<div class="sec-title" style="font-size:0.95rem;">시간 흐름에 따른 힘 변화</div>', unsafe_allow_html=True)
        limits = load_json("anatomy_params.json")["reference_limits"]
        ts_tabs = st.tabs(["근육 당기는 힘 (N)", "관절 누르는 힘 (N)", "관절 돌리는 힘 (Nm)", "관절 밀리는 힘 (N)"])

        with ts_tabs[0]:
            fig = go.Figure()
            top_mus = sorted([m for m in result.muscles if m.peak_force_n >= 20.0], key=lambda m: -m.peak_force_n)[:7]
            for idx_m, m in enumerate(top_mus):
                fig.add_scatter(
                    x=t, y=m.force_n, name=f"{m.muscle} ({ROLE_EASY.get(m.role, m.role)})",
                    line=dict(color=SERIES[idx_m % len(SERIES)], width=2),
                    hovertemplate="%{y:,.0f} N",
                )
            for r in result.reps:
                fig.add_vrect(x0=t[r.start_idx], x1=t[r.end_idx], fillcolor="rgba(24,24,27,0.04)", line_width=0)
            fig.add_vline(
                x=snap.time_s, line=dict(color="#DC2626", width=1.8, dash="dash"),
                annotation_text=f"{snap.time_s:.2f}s", annotation_font_color="#DC2626",
            )
            _layout(fig, "", height=320, yaxis="N", xaxis="시간 (초)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        for tab_i, (attr, unit) in zip(
            ts_tabs[1:],
            [("contact_compression_n", "N"), ("net_moment_nm", "Nm"), ("contact_shear_n", "N")],
        ):
            with tab_i:
                fig = go.Figure()
                for j in sorted(result.joints, key=lambda j: (JOINT_ORDER.index(j.joint), j.side)):
                    side_lbl = " (한쪽)" if j.side == "per_limb" else ""
                    fig.add_scatter(
                        x=t, y=getattr(j, attr), name=JOINT_KO[j.joint] + side_lbl,
                        line=dict(color=JOINT_COLOR[j.joint], width=2),
                        hovertemplate="%{y:,.0f} " + unit,
                    )
                for r in result.reps:
                    fig.add_vrect(x0=t[r.start_idx], x1=t[r.end_idx], fillcolor="rgba(24,24,27,0.04)", line_width=0)
                fig.add_vline(
                    x=snap.time_s, line=dict(color="#DC2626", width=1.8, dash="dash"),
                    annotation_text=f"{snap.time_s:.2f}s", annotation_font_color="#DC2626",
                )
                if attr == "contact_compression_n" and any(j.joint == "l5s1" for j in result.joints):
                    for key, lab in (("l5s1_compression_action_limit_n", "NIOSH AL 3,400 N"),
                                     ("l5s1_compression_max_permissible_n", "NIOSH MPL 6,400 N")):
                        fig.add_hline(
                            y=limits[key]["value"], line=dict(color=INK_MUTED, dash="dot", width=1),
                            annotation_text=lab, annotation_font_color=INK_MUTED,
                        )
                if attr == "contact_shear_n" and any(j.joint == "l5s1" for j in result.joints):
                    fig.add_hline(
                        y=limits["l5s1_shear_occasional_n"]["value"], line=dict(color=INK_MUTED, dash="dot", width=1),
                        annotation_text="L5/S1 전단 1,000 N", annotation_font_color=INK_MUTED,
                    )
                _layout(fig, "", height=320, yaxis=unit, xaxis="시간 (초)")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with st.expander("전체 영상 재생 · 스켈레톤 오버레이 영상 만들기", expanded=False):
        if S["overlay"] is None and st.button("오버레이 영상 생성"):
            from core.vision.overlay import render_overlay
            with st.spinner("오버레이 영상을 만드는 중입니다 …"):
                out = Path(S["video"]).with_name(Path(S["video"]).stem + "_overlay.mp4")
                S["overlay"] = str(render_overlay(S["video"], out, result, S["va"].transform))
        if S["overlay"]:
            st.video(Path(S["overlay"]).read_bytes())
        else:
            st.video(Path(S["video"]).read_bytes())

# --------------------------------------------------------------------------- TAB 3: 자세 변화 비교
with tab_posture:
    st.markdown('<div class="sec-title">동일 중량에서 자세를 바꿨을 때 비교</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">지금 분석한 중량은 그대로 두고, 그립 각도·상체 숙임·바 경로 조건만 바꿨을 때의 모델 추정 변화를 비교합니다.</div>', unsafe_allow_html=True)

    presets = get_posture_presets(res_ex_id, res_opts.shoulder_flare_deg)
    preset_labels = [p.label for p in presets] + ["직접 수치 조절하기"]
    chosen_label = st.selectbox("비교할 자세 조건", preset_labels, key=f"posture_preset_{res_ex_id}")

    if chosen_label == "직접 수치 조절하기":
        if res_ex_id == "bench":
            cur_f = int(res_opts.shoulder_flare_deg if res_opts.shoulder_flare_deg is not None else res_ex.default_shoulder_flare_deg)
            alt_f = st.slider("비교할 팔꿈치 벌림 각도 (°)", 15, 85, min(85, cur_f + 25), key="custom_flare")
            active_preset = PosturePreset(
                key="custom_bench", label=f"팔꿈치 벌림각 {alt_f}°",
                description="사용자 지정 팔꿈치 벌림 각도", shoulder_flare_deg=float(alt_f),
            )
        else:
            cc1, cc2 = st.columns(2)
            alt_lean = cc1.slider("상체 숙임 변화 (°, + 더 숙임 / - 더 세움)", -15, 15, 8, key="custom_lean")
            alt_bar = cc2.slider("바벨 앞뒤 이동 (cm, + 앞쪽 / - 뒤쪽)", -8, 8, 0, key="custom_bar_shift")
            active_preset = PosturePreset(
                key="custom_posture",
                label=f"상체 {alt_lean:+d}° · 바 위치 {alt_bar:+d} cm",
                description="사용자 지정 자세 변화",
                trunk_lean_delta_deg=float(alt_lean),
                bar_x_shift_m=float(alt_bar) / 100.0,
            )
    else:
        active_preset = next(p for p in presets if p.label == chosen_label)

    base_tag = (
        f"현재 ({int(res_opts.shoulder_flare_deg or res_ex.default_shoulder_flare_deg)}°)"
        if res_ex_id == "bench" else "현재 자세"
    )
    posture_cmp = compare_posture(motion, result, res_opts, active_preset, base_label=base_tag, dist_method=dist_method)

    st.markdown(f'<div class="note-strip">{html.escape(posture_cmp.disclaimer)}</div>', unsafe_allow_html=True)
    _render_insights(posture_cmp.bullets)

    cc_chart, cc_tbl = st.columns([6, 5], gap="medium")
    with cc_chart:
        with st.container(border=True):
            top_cg = posture_cmp.group_rows[:7]
            if top_cg:
                fig_cmp = go.Figure()
                fig_cmp.add_bar(
                    y=[r["근육 부위"] for r in reversed(top_cg)],
                    x=[r[f"{base_tag} (%)"] for r in reversed(top_cg)],
                    orientation="h", name=base_tag,
                    marker=dict(color=SERIES[0], cornerradius=5),
                    hovertemplate="%{y} (" + base_tag + "): %{x:.1f}%<extra></extra>",
                )
                fig_cmp.add_bar(
                    y=[r["근육 부위"] for r in reversed(top_cg)],
                    x=[r["비교 자세 (%)"] for r in reversed(top_cg)],
                    orientation="h", name="비교 자세",
                    marker=dict(color=SERIES[2], cornerradius=5),
                    hovertemplate="%{y} (비교 자세): %{x:.1f}%<extra></extra>",
                )
                _layout(fig_cmp, "자세별 근육 부위 분배 추정치 (%)", height=340, xaxis="분배 비율 (%)")
                fig_cmp.update_layout(barmode="group", hovermode="closest")
                st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})

    with cc_tbl:
        with st.container(border=True):
            st.markdown('<div class="sec-title" style="font-size:0.95rem;">부위별 추정 비율 변화 (%p)</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "역할"} for r in posture_cmp.group_rows]),
                hide_index=True, use_container_width=True,
            )

    with st.expander("근육 최대 힘(N) · 관절 부담 추정 변화 상세", expanded=False):
        if posture_cmp.muscle_rows:
            st.markdown("**근육별 최대 힘 추정치 변화**")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in posture_cmp.muscle_rows]),
                hide_index=True, use_container_width=True,
            )
        if posture_cmp.joint_rows:
            st.markdown("**핵심 관절 부담 추정치 변화**")
            st.dataframe(pd.DataFrame(posture_cmp.joint_rows), hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- TAB 4: 반복별 변화
with tab_reps:
    st.markdown('<div class="sec-title">반복 횟수별 패턴과 근육 부위 상세</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">세트가 진행되면서 주동근·안정근 비율이나 템포, 상체 각도가 달라지는지 확인합니다.</div>', unsafe_allow_html=True)

    dset = result.distribution(dist_method, "set")
    rep_info = build_rep_breakdown(result, res_ex_id, dist_method)
    _render_insights(rep_info["bullets"])

    if not dset.defined:
        st.markdown('<div class="note-strip">기계적 일 기준 비율이 정의되지 않는 정지 자세입니다. 사이드바 세부 설정에서 토크 충격량 기준을 선택하세요.</div>', unsafe_allow_html=True)
    else:
        rc1, rc2 = st.columns(2, gap="medium")
        with rc1:
            with st.container(border=True):
                groups = sorted(dset.by_group_pct.items(), key=lambda kv: kv[1])
                groups = [(g, v) for g, v in groups if v >= 0.3]
                fig_g = go.Figure()
                for role in ROLE_ORDER:
                    sel = [(g, v) for g, v in groups if res_ex.group_roles.get(g, "other") == role]
                    if sel:
                        fig_g.add_bar(
                            y=[GROUP_EASY.get(g, GROUP_KO.get(g, g)) for g, _ in sel],
                            x=[v for _, v in sel],
                            orientation="h", name=ROLE_EASY[role],
                            marker=dict(color=ROLE_COLOR[role], cornerradius=5),
                            text=[f"{v:.1f}%" for _, v in sel], textposition="outside",
                            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                        )
                _layout(fig_g, "세트 전체 부위별 분배 비율 (%)", height=350, xaxis="비율 (%)")
                fig_g.update_xaxes(range=[0, max(v for _, v in groups) * 1.28])
                fig_g.update_layout(hovermode="closest", barmode="overlay")
                st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})

        with rc2:
            with st.container(border=True):
                reps_dist = [d for d in result.distributions if d.method == dist_method and d.scope == "rep" and d.defined]
                if reps_dist:
                    fig_rep = go.Figure()
                    for role in ROLE_ORDER:
                        vals = [d.by_role_pct.get(role, 0.0) for d in reps_dist]
                        if max(vals) > 0.05:
                            fig_rep.add_bar(
                                x=[f"{d.rep_index}회" for d in reps_dist], y=vals, name=ROLE_EASY[role],
                                marker=dict(color=ROLE_COLOR[role], line=dict(color="#FFFFFF", width=1.5), cornerradius=4),
                                hovertemplate=ROLE_EASY[role] + ": %{y:.1f}%<extra></extra>",
                            )
                    _layout(fig_rep, "반복별 주동근·보조근·안정근 비율 변화", height=350, yaxis="비율 (%)")
                    fig_rep.update_layout(barmode="stack")
                    st.plotly_chart(fig_rep, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.markdown('<div class="note-strip">반복 구간이 1회 미만이라 반복별 차트를 표시할 수 없습니다.</div>', unsafe_allow_html=True)

    if rep_info["rows"]:
        with st.container(border=True):
            st.markdown('<div class="sec-title" style="font-size:0.95rem;">반복 횟수별 상세 표</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rep_info["rows"]), hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- TAB 5: 내 운동 기록
with tab_hist:
    st.markdown('<div class="sec-title">과거 기록과 현재 분석 비교</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">저장해 둔 이전 세트와 지금 분석한 세트의 중량·근육 분배 변화를 나란히 비교합니다.</div>', unsafe_allow_html=True)

    saved_history = load_workout_history()
    same_ex_hist = [r for r in saved_history if r.get("exercise") == res_ex_id]

    if not same_ex_hist:
        st.markdown(
            f'<div class="note-strip">아직 저장된 <strong>{html.escape(res_ex.display_name)}</strong> 기록이 없습니다. '
            '상단 오른쪽의 <strong>현재 분석 결과 저장</strong> 버튼을 눌러두면 다음 운동과 바로 비교할 수 있습니다.</div>',
            unsafe_allow_html=True,
        )
    else:
        rec_options = {
            r["id"]: f"{r.get('date_label', '')}  ·  {r.get('load_kg', 0):g} kg  ·  {r.get('reps', 0)}회"
                     + (f"  ·  {r['memo']}" if r.get("memo") else "")
            for r in same_ex_hist
        }
        sel_rec_id = st.selectbox(
            f"비교할 과거 {res_ex.display_name} 기록",
            list(rec_options.keys()),
            format_func=lambda rid: rec_options[rid],
        )
        past_rec = next(r for r in same_ex_hist if r["id"] == sel_rec_id)
        h_cmp = compare_with_record(result, res_ex_id, past_rec, dist_method)
        _render_insights(h_cmp["bullets"])

        hc1, hc2 = st.columns([6, 5], gap="medium")
        with hc1:
            with st.container(border=True):
                top_hg = h_cmp["group_rows"][:7]
                if top_hg:
                    fig_h = go.Figure()
                    fig_h.add_bar(
                        y=[r["근육 부위"] for r in reversed(top_hg)],
                        x=[r["과거 기록 (%)"] for r in reversed(top_hg)],
                        orientation="h", name="과거 기록",
                        marker=dict(color="#94A3B8", cornerradius=5),
                        hovertemplate="%{y} · 과거 %{x:.1f}%<extra></extra>",
                    )
                    fig_h.add_bar(
                        y=[r["근육 부위"] for r in reversed(top_hg)],
                        x=[r["현재 분석 (%)"] for r in reversed(top_hg)],
                        orientation="h", name="현재 분석",
                        marker=dict(color=SERIES[0], cornerradius=5),
                        hovertemplate="%{y} · 현재 %{x:.1f}%<extra></extra>",
                    )
                    _layout(fig_h, f"과거 기록 vs 현재 분석 ({res_ex.display_name})", height=320, xaxis="분배 비율 (%)")
                    fig_h.update_layout(barmode="group", hovermode="closest")
                    st.plotly_chart(fig_h, use_container_width=True, config={"displayModeBar": False})
        with hc2:
            with st.container(border=True):
                st.dataframe(
                    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "역할"} for r in h_cmp["group_rows"]]),
                    hide_index=True, use_container_width=True,
                )
                if st.button("선택한 과거 기록 삭제", type="secondary", use_container_width=True):
                    delete_workout_record(sel_rec_id)
                    st.rerun()

# =========================================================================== 하단 접힘: 분석 기준·공학 데이터·내보내기
st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
with st.expander("분석 기준 · 상세 공학 데이터 및 내보내기", expanded=False):
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("정확도 등급", f"{q.accuracy_tier}", ACCURACY_TIER_LABEL[q.accuracy_tier], delta_color="off")
    if q.side_view_score is not None:
        m2.metric("정측면 적합도", f"{q.side_view_score:.0f} / 100", f"yaw 약 {q.yaw_deviation_deg:.1f}°", delta_color="off")
    else:
        m2.metric("정측면 적합도", "—")
    m3.metric(
        "스케일 보정",
        {"plate": "원판", "height": "신장", "plate+height": "원판+신장", "synthetic": "합성"}.get(q.calibration_method, q.calibration_method),
        f"신뢰도 {q.calibration_confidence:.2f}", delta_color="off",
    )
    m4.metric("반복 횟수", f"{len(result.reps)} 회")
    worst_res = max(result.reserve_usage.values()) if result.reserve_usage else 0.0
    m5.metric("근육 모델 초과(reserve)", f"{100 * worst_res:.1f}%", "5% 이하 안정", delta_color="off")

    st.markdown("**역할별 부담 분배 (토크 충격량: 힘 × 시간, 버틴 시간 포함)**")
    st.caption(f"주동근 {summary.target_pct:.1f}% ({summary.target_label}) · 보조근 {summary.synergist_pct:.1f}% ({summary.synergist_label})"
               f" · 안정근 {summary.compensator_pct:.1f}% ({summary.compensator_label}) · 기타 {summary.other_pct:.1f}%")
    if summary.joint_peaks:
        st.markdown("**핵심 관절 최대 누르는 힘 (모델 추정)**")
        st.caption("근육이 당기는 힘까지 더한 관절 압축력입니다. 측정값이 아닌 추정치이며, 같은 사람의 세트끼리 비교할 때 가장 의미가 있습니다.")
        st.dataframe(pd.DataFrame(summary.joint_peaks), hide_index=True, use_container_width=True)

    st.markdown("**규칙 기반 공학 리포트**")
    for f in result.report.findings:
        st.markdown(f"- {f}")

    st.markdown("**근육별 피크 인장력·응력**")
    rows = []
    for m in sorted(result.muscles, key=lambda m: -m.torque_impulse_nms):
        if m.peak_force_n < 1:
            continue
        rows.append({
            "근육": m.muscle, "근육군": GROUP_KO.get(m.group, m.group), "역할": ROLE_KO.get(m.role, m.role),
            "피크 인장력 (N)": round(m.peak_force_n), "피크 응력 (kPa)": round(m.peak_stress_kpa),
            "피크 활성도": round(float(np.max(m.activation)), 2), "PCSA (cm²)": m.pcsa_cm2, "Fmax (N)": round(m.f_max_n),
            "토크 충격량 (N·m·s)": round(m.torque_impulse_nms, 1), "양의 일 (J)": round(m.work_positive_j, 1),
            "음의 일 (J)": round(m.work_negative_j, 1),
            "기준": "좌우 합" if m.muscle in ("erector_spinae", "rectus_abdominis") else "한쪽",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.markdown("**모델 가정과 한계**")
    st.caption(
        "근육 파라미터(20개 근육)는 OpenSim 50백분위 성인 평균 모델(`LaiUhlrich2022`, `Model_Pose2Sim_muscles_flex`, `MOBL_ARMS_41`)에서 "
        "추출한 값입니다. 모든 결과는 역동역학·정적 최적화 기반 추정치이며 의학적 판단 근거가 아닙니다."
    )
    for lim in result.limitations:
        st.markdown(f"- {lim}")

    c_dl1, c_dl2 = st.columns(2)
    c_dl1.download_button(
        "JSON 리포트 다운로드 (시계열 포함)", result_to_json(result).encode("utf-8"),
        file_name=f"biomech_{res_ex_id}.json", mime="application/json", use_container_width=True,
    )
    c_dl2.download_button(
        "JSON 요약 다운로드 (시계열 제외)", result_to_json(result, include_series=False).encode("utf-8"),
        file_name=f"biomech_{res_ex_id}_summary.json", mime="application/json", use_container_width=True,
    )
