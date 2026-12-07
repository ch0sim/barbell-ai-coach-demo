"""원본 영상 위에 스켈레톤 + 외부하중·관절력 벡터 + 관절 압축/전단 수치 + 타깃 % 게이지 오버레이 (DESIGN §10).

모든 표시 숫자는 BiomechanicsResult 에서 읽는다. 출력은 브라우저 재생용 H.264(MP4).
세로(스마트폰) 영상에서도 HUD 가 겹치지 않도록 반응형으로 배치하고, 고해상도(1080p 60fps 등)는
x264 메모리 오류를 막기 위해 출력 장변을 최대 960 px 로 축소한다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.schemas import BiomechanicsResult
from core.vision.pose_extractor import PixelTransform
from core.vision.video_io import iter_frames

BONES = [("ear", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "knuckle"), ("shoulder", "l5s1"),
         ("l5s1", "hip"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("heel", "toe"), ("ankle", "toe")]


def _bgr(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# app.py 차트와 같은 검증된 팔레트 (역할에 고정 배정)
ROLE_COLOR = {"target": _bgr("#2a78d6"), "synergist": _bgr("#eb6834"), "compensator": _bgr("#1baf7a"),
              "antagonist": _bgr("#eda100"), "other": _bgr("#898781")}
ROLE_KO = {"target": "TARGET", "synergist": "SYNERGIST", "compensator": "COMPENSATOR", "antagonist": "ANTAG", "other": "OTHER"}
JOINT_ABBR = {"ankle": "ANK", "knee": "KNE", "hip": "HIP", "l5s1": "L5S1", "shoulder": "SHO", "elbow": "ELB"}
PHASE_LABEL = {"eccentric": "DOWN", "bottom": "BOTTOM", "concentric": "UP", "lockout": "LOCKOUT", "top": "TOP"}


def _rep_and_phase_at(result: BiomechanicsResult, i: int) -> tuple[int | None, str]:
    for r in result.reps:
        if r.start_idx <= i <= r.end_idx:
            for ph in r.phases:
                if ph.start_idx <= i <= ph.end_idx:
                    return r.index, PHASE_LABEL.get(ph.name, ph.name.upper())
            return r.index, ""
    return None, ""


def _prepare_overlay_arrays(result: BiomechanicsResult, tf: PixelTransform):
    lm = result.report.metrics.get("landmarks_filtered", {})
    bar = result.report.metrics.get("bar_filtered")
    lm_px = {k: tf.to_px(v) for k, v in lm.items()}
    bar_px = tf.to_px(bar) if bar is not None else None
    n = len(result.time_s)
    dt = float(result.time_s[1] - result.time_s[0]) if n > 1 else 1.0 / 30.0
    load = float(result.inputs.get("external_mass_kg", 0.0))
    a_bar_y = np.gradient(np.gradient(bar[:, 1], dt), dt) if (bar is not None and n >= 3) else np.zeros(n)
    peaks = {j.joint: max(1.0, float(np.nanmax(np.abs(j.net_moment_nm)))) for j in result.joints}
    return lm_px, bar_px, a_bar_y, peaks, load, dt


def draw_frame_overlay(frame: np.ndarray, i: int, result: BiomechanicsResult, lm_px: dict[str, np.ndarray],
                       bar_px: np.ndarray | None, a_bar_y: np.ndarray, peaks: dict[str, float],
                       load: float, g: float = 9.80665, show_hud: bool = True) -> np.ndarray:
    """단일 프레임(BGR)에 스켈레톤·관절 모멘트 원·바벨 하중 화살표·수치 HUD 를 그린다."""
    img = frame.copy()
    h, w = img.shape[:2]
    i = max(0, min(i, len(result.time_s) - 1))

    # 스켈레톤
    thick = max(2, int(round(min(w, h) / 240)))
    for a, b in BONES:
        if a in lm_px and b in lm_px:
            pa, pb = lm_px[a][i], lm_px[b][i]
            if np.all(np.isfinite([*pa, *pb])):
                cv2.line(img, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)),
                         (0, 220, 255), thick, cv2.LINE_AA)

    # 관절: 모멘트 크기 원 (빨강 = 피크 대비 큼)
    r_scale = max(0.7, min(1.3, min(w, h) / 600.0))
    for j in result.joints:
        if j.joint not in lm_px:
            continue
        p = lm_px[j.joint][i]
        if not np.all(np.isfinite(p)):
            continue
        frac = float(min(1.0, abs(j.net_moment_nm[i]) / peaks[j.joint]))
        col = (int(255 * (1 - frac)), int(120 * (1 - frac)), int(80 + 175 * frac))
        rad = int((6 + 14 * frac) * r_scale)
        cv2.circle(img, tuple(np.round(p).astype(int)), rad, col, max(2, thick), cv2.LINE_AA)

    # 외부 하중 벡터 (바벨 → 아래, 길이 ∝ m(g + a_y))
    if bar_px is not None and load > 0 and np.all(np.isfinite(bar_px[i])):
        f = load * (g + a_bar_y[i])
        p0 = bar_px[i]
        arrow_len = float(np.clip(f / 12.0, -220.0, 220.0))
        p1 = p0 + np.array([0.0, arrow_len])
        cv2.arrowedLine(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)),
                        (30, 30, 230), max(3, thick), cv2.LINE_AA, tipLength=0.18)
        lp = tuple(np.round(p1 + [8, 0]).astype(int))
        lx = min(max(4, lp[0]), max(4, w - 95))
        ly = min(max(20, lp[1]), max(20, h - 10))
        cv2.rectangle(img, (lx - 3, ly - 16), (lx + 84, ly + 5), (255, 255, 255), -1)
        cv2.putText(img, f"{f:,.0f} N", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 230), 2, cv2.LINE_AA)

    if not show_hud:
        return img

    rep, phase = _rep_and_phase_at(result, i)
    try:
        d = result.distribution("torque_impulse", "rep" if rep else "set", rep)
    except KeyError:
        d = result.distribution("torque_impulse", "set")
    t_str = f"t={result.time_s[i]:.2f}s" + (f" | Rep {rep} {phase}" if rep else "")

    if w >= 720:
        # 가로(와이드) 영상: 좌상단 관절 표, 우상단 부하 비율 게이지
        x0, y0 = 12, 22
        cv2.rectangle(img, (5, 5), (345, 52 + 22 * (len(result.joints) + 1)), (255, 255, 255), -1)
        cv2.putText(img, t_str, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(img, "joint   M[Nm]   C[N]   S[N]", (x0, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for k, j in enumerate(result.joints):
            txt = f"{JOINT_ABBR[j.joint]:5s} {j.net_moment_nm[i]:7.0f} {j.contact_compression_n[i]:7.0f} {j.contact_shear_n[i]:6.0f}"
            cv2.putText(img, txt, (x0, y0 + 22 * (k + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        gx, gy = w - 330, 22
        cv2.rectangle(img, (gx - 8, 5), (w - 5, gy + 26 * 4), (255, 255, 255), -1)
        cv2.putText(img, f"load share ({'rep ' + str(rep) if rep else 'set'})", (gx, gy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for k, role in enumerate(("target", "synergist", "compensator")):
            v = d.by_role_pct.get(role, 0.0)
            y = gy + 22 + 26 * k
            cv2.putText(img, f"{ROLE_KO[role]:11s}", (gx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            bx = gx + 110
            cv2.rectangle(img, (bx, y - 12), (bx + max(2, int(1.4 * v)), y + 2), ROLE_COLOR[role], -1)
            cv2.putText(img, f"{v:4.1f}%", (bx + int(1.4 * v) + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    else:
        # 세로(스마트폰) 영상: 상단 1줄 요약 바 + 하단 관절 수치 (절대 겹치지 않음)
        cv2.rectangle(img, (4, 4), (w - 4, 88), (255, 255, 255), -1)
        cv2.putText(img, t_str, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (30, 30, 30), 1, cv2.LINE_AA)
        for k, role in enumerate(("target", "synergist", "compensator")):
            v = d.by_role_pct.get(role, 0.0)
            y = 42 + 18 * k
            cv2.putText(img, f"{ROLE_KO[role]:11s}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            bx = 108
            bw_max = max(60, w - 185)
            bar_w = max(2, int(bw_max * min(100.0, v) / 100.0))
            cv2.rectangle(img, (bx, y - 10), (bx + bar_w, y + 1), ROLE_COLOR[role], -1)
            cv2.putText(img, f"{v:4.1f}%", (bx + bar_w + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        box_h = 22 + 18 * len(result.joints)
        y_top = max(92, h - box_h - 6)
        cv2.rectangle(img, (4, y_top), (min(w - 4, 300), h - 4), (255, 255, 255), -1)
        cv2.putText(img, "joint  M[Nm]  C[N]   S[N]", (10, y_top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        for k, j in enumerate(result.joints):
            txt = f"{JOINT_ABBR[j.joint]:5s} {j.net_moment_nm[i]:6.0f} {j.contact_compression_n[i]:6.0f} {j.contact_shear_n[i]:6.0f}"
            cv2.putText(img, txt, (10, y_top + 16 + 18 * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def render_frame_at(video_path: str | Path, frame_idx: int, result: BiomechanicsResult, tf: PixelTransform,
                    show_hud: bool = False) -> np.ndarray | None:
    """UI 시간별 탐색기용: 지정 프레임만 읽어 스켈레톤·힘 벡터를 그려 RGB 이미지로 반환한다."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # 영상 프레임 수와 리샘플된 시계열 길이가 다를 수 있으므로 시간 비율로 매핑
    if len(result.time_s) > 1 and n_vid > 1:
        vid_i = int(round(frame_idx / (len(result.time_s) - 1) * (n_vid - 1)))
    else:
        vid_i = frame_idx
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(vid_i, max(0, n_vid - 1))))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    lm_px, bar_px, a_bar_y, peaks, load, _ = _prepare_overlay_arrays(result, tf)
    bgr = draw_frame_overlay(frame, frame_idx, result, lm_px, bar_px, a_bar_y, peaks, load, show_hud=show_hud)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_overlay(video_path: str | Path, out_path: str | Path, result: BiomechanicsResult, tf: PixelTransform,
                   g: float = 9.80665, max_side: int = 960) -> Path:
    import imageio_ffmpeg

    out_path = Path(out_path)
    lm_px, bar_px, a_bar_y, peaks, load, dt = _prepare_overlay_arrays(result, tf)
    n = len(result.time_s)

    writer = None
    out_size = None
    for i, _, frame in iter_frames(video_path, n):
        img = draw_frame_overlay(frame, i, result, lm_px, bar_px, a_bar_y, peaks, load, g=g, show_hud=True)
        h, w = img.shape[:2]
        if out_size is None:
            if max(w, h) > max_side:
                sc = max_side / max(w, h)
                ow = max(16, int(round(w * sc / 8)) * 8)
                oh = max(16, int(round(h * sc / 8)) * 8)
            else:
                ow = max(16, (w // 8) * 8)
                oh = max(16, (h // 8) * 8)
            out_size = (ow, oh)
            writer = imageio_ffmpeg.write_frames(
                str(out_path), out_size, fps=1.0 / dt, codec="libx264", pix_fmt_out="yuv420p",
                quality=6, macro_block_size=8, output_params=["-preset", "veryfast", "-threads", "2"],
            )
            writer.send(None)
        if (w, h) != out_size:
            img = cv2.resize(img, out_size, interpolation=cv2.INTER_AREA)
        writer.send(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes())
    if writer is not None:
        writer.close()
    return out_path
