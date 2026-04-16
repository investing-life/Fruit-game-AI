"""
Streamlit 학습 대시보드 (Web Training Dashboard)

실행:
    streamlit run monitor/app.py

탭 구성:
  [학습 현황] - 실시간 학습 진행률, 버퍼, SAC 메트릭, 에피소드 차트
  [데이터 뷰어] - 저장된 JSON 원천 데이터 확인 (누락 여부, 상세 내용)
  [버퍼 뷰어] - replay_buffer.pkl 내부: 관측/행동/보상 분포 및 과일 인식률
"""
import json
import os
import sys
import time

# 프로젝트 루트를 경로에 추가 (monitor/ 하위에서 실행 시에도 config 임포트 가능)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from config.settings import CONFIG

STATE_FILE                = "logs/tensorboard/training_state.json"
HISTORY_FILE              = "logs/tensorboard/episode_history.json"
BUFFER_FILE               = "models/sac_fruit/replay_buffer.pkl"
RECENT_TRANSITIONS_FILE   = "logs/recent_transitions.json"
REFRESH_SEC  = 2


# ── 파일 읽기 유틸 ────────────────────────────────────────────────

def _load_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def _file_info(path: str) -> dict:
    """파일 존재 여부, 크기, 최종 수정 시각 반환."""
    if not os.path.exists(path):
        return {"exists": False, "size": 0, "mtime": None}
    stat = os.stat(path)
    return {
        "exists": True,
        "size": stat.st_size,
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
    }


# ── 포맷 헬퍼 ─────────────────────────────────────────────────────

def _pct(a, b) -> float:
    return min(a / max(b, 1), 1.0)

def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

def _eta(session_steps: int, total_steps: int, total_timesteps: int, elapsed: float) -> str:
    sps = session_steps / max(elapsed, 1)
    remaining = max(total_timesteps - total_steps, 0)
    return _fmt_time(remaining / max(sps, 1e-9))

def _opt(val, fmt=".4f") -> str:
    return f"{val:{fmt}}" if val is not None else "—"


# ── 탭1: 학습 현황 ────────────────────────────────────────────────

def tab_training(state: dict, history: list):
    elapsed = time.time() - state.get("start_time", time.time())
    total_steps          = state.get("total_steps", 0)
    total_timesteps      = state.get("total_timesteps", 500_000)
    session_start_steps  = state.get("session_start_steps", 0)
    session_steps        = max(total_steps - session_start_steps, 0)
    buffer_size     = state.get("buffer_size", 0)
    buffer_capacity = state.get("buffer_capacity", 100_000)
    learning_starts = state.get("learning_starts", 1_000)
    phase           = state.get("phase", "exploring")
    episode_count   = state.get("episode_count", 0)

    phase_badge = "🟡 Exploring" if phase == "exploring" else "🟢 Training"
    st.markdown(f"## 🍉 Fruit Game AI &nbsp;&nbsp; {phase_badge}")
    st.caption(
        f"Elapsed: {_fmt_time(elapsed)}  │  "
        f"ETA: {_eta(session_steps, total_steps, total_timesteps, elapsed)}  │  "
        f"{session_steps / max(elapsed, 1):.2f} steps/s"
    )
    st.divider()

    # 진행률 / 버퍼
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Training Progress")
        prog = _pct(total_steps, total_timesteps)
        st.progress(prog, text=f"{total_steps:,} / {total_timesteps:,} steps  ({prog*100:.1f}%)")
    with col2:
        st.subheader("Replay Buffer")
        buf = _pct(buffer_size, buffer_capacity)
        suffix = f"  ← need {learning_starts:,} to start training" if phase == "exploring" else ""
        st.progress(buf, text=f"{buffer_size:,} / {buffer_capacity:,}  ({buf*100:.1f}%){suffix}")

    st.divider()

    # 현재 에피소드 / SAC 메트릭
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Current Episode")
        m1, m2, m3 = st.columns(3)
        m1.metric("Episodes",      episode_count)
        m2.metric("Current Steps", state.get("current_ep_steps", 0))
        m3.metric("Current Score", int(state.get("current_ep_score", 0)))
    with col4:
        st.subheader("SAC Metrics")
        c1, c2, c3 = st.columns(3)
        c1.metric("Actor Loss",  _opt(state.get("actor_loss")))
        c2.metric("Critic Loss", _opt(state.get("critic_loss")))
        c3.metric("Ent. Coef",   _opt(state.get("ent_coef")))

    st.divider()

    # 에피소드 점수 차트
    st.subheader("Episode Score History")
    if not history:
        st.info("아직 완료된 에피소드가 없습니다.")
        return

    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Best Score",    int(df["score"].max()))
    s2.metric("Avg Score",     int(df["score"].mean()))
    s3.metric("Avg (last 10)", int(df["score"].tail(10).mean()))
    s4.metric("Avg Steps/Ep",  int(df["steps"].mean()))

    st.line_chart(df[["episode", "score"]].set_index("episode"), height=260)

    st.subheader("Recent Episodes")
    recent = df.tail(20)[["episode", "score", "steps", "timestamp"]].copy()
    recent["timestamp"] = recent["timestamp"].dt.strftime("%H:%M:%S")
    st.dataframe(
        recent.sort_values("episode", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={
            "episode":   st.column_config.NumberColumn("Ep",    width="small"),
            "score":     st.column_config.NumberColumn("Score", format="%d"),
            "steps":     st.column_config.NumberColumn("Steps", width="small"),
            "timestamp": st.column_config.TextColumn("Time"),
        },
    )


# ── 탭2: 데이터 뷰어 ─────────────────────────────────────────────

def tab_data(state, history: list):
    st.subheader("저장 파일 상태")

    files = {
        "학습 상태 (training_state.json)":   STATE_FILE,
        "에피소드 히스토리 (episode_history.json)": HISTORY_FILE,
        "리플레이 버퍼 (replay_buffer.pkl)":  BUFFER_FILE,
    }

    rows = []
    for label, path in files.items():
        info = _file_info(path)
        rows.append({
            "파일": label,
            "경로": path,
            "존재": "✅" if info["exists"] else "❌ 없음",
            "크기": f"{info['size'] / 1024:.1f} KB" if info["exists"] else "—",
            "최종 수정": info["mtime"] or "—",
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()

    # 학습 상태 원본
    st.subheader("training_state.json 원본")
    if state:
        # 보기 좋게 정렬해서 표시 — 값은 모두 str로 통일 (Arrow 직렬화 오류 방지)
        display = {
            "⏱ 경과 시간":      _fmt_time(time.time() - state.get("start_time", time.time())),
            "📶 총 스텝":        f"{state.get('total_steps', 0):,}",
            "🎯 목표 스텝":      f"{state.get('total_timesteps', 0):,}",
            "💾 버퍼 크기":      f"{state.get('buffer_size', 0):,} / {state.get('buffer_capacity', 0):,}",
            "🔄 페이즈":         str(state.get("phase", "—")),
            "🎮 에피소드 수":    str(state.get("episode_count", 0)),
            "👟 현재 Ep 스텝":   str(state.get("current_ep_steps", 0)),
            "🏆 현재 Ep 점수":   str(state.get("current_ep_score", 0)),
            "📉 Actor Loss":     _opt(state.get("actor_loss")),
            "📉 Critic Loss":    _opt(state.get("critic_loss")),
            "🌡 Ent. Coef":      _opt(state.get("ent_coef")),
            "🌡 Ent. Coef Loss": _opt(state.get("ent_coef_loss")),
            "🕐 마지막 갱신":    time.strftime(
                "%H:%M:%S", time.localtime(state.get("last_update", 0))
            ),
        }
        st.table(pd.DataFrame(display.items(), columns=["항목", "값"]))

        with st.expander("JSON 원문 보기"):
            st.json(state)
    else:
        st.warning("training_state.json 없음")

    st.divider()

    # 에피소드 히스토리 전체
    st.subheader(f"episode_history.json — 전체 {len(history)}개 에피소드")
    if history:
        df = pd.DataFrame(history)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")

        # 누락 검사: episode 번호가 연속적인지 확인
        eps = sorted(df["episode"].tolist())
        expected = list(range(1, len(eps) + 1))
        missing = sorted(set(expected) - set(eps))

        if missing:
            st.error(f"⚠️ 에피소드 번호 누락 감지: {missing}")
        else:
            st.success(f"✅ 에피소드 번호 연속 확인 (1 ~ {eps[-1]})")

        col_a, col_b = st.columns(2)
        col_a.metric("총 에피소드", len(df))
        col_b.metric("총 누적 스텝", f"{df['steps'].sum():,}")

        st.dataframe(
            df.sort_values("episode", ascending=False),
            width="stretch",
            hide_index=True,
            column_config={
                "episode":   st.column_config.NumberColumn("Ep"),
                "score":     st.column_config.NumberColumn("Score", format="%d"),
                "steps":     st.column_config.NumberColumn("Steps"),
                "timestamp": st.column_config.TextColumn("시각"),
            },
        )

        with st.expander("JSON 원문 보기 (최근 10개)"):
            st.json(history[-10:])
    else:
        st.info("에피소드 히스토리 없음 (학습 중이거나 아직 에피소드 미완료)")


# ── 탭3: 버퍼 뷰어 ───────────────────────────────────────────────

# 영문 과일명 → 한국어 매핑
_EN_TO_KO: dict[str, str] = {
    "blueberry":  "블루베리",
    "strawberry": "딸기",
    "lemon":      "레몬",
    "persimmon":  "감",
    "peach":      "복숭아",
    "apple":      "사과",
    "pear":       "배",
    "coconut":    "코코넛",
    "pineapple":  "파인애플",
    "melon":      "멜론",
    "watermelon": "수박",
}

# 영문 과일명 → 게임 크기 순서 (1=가장 작음)
_EN_TO_ORDER: dict[str, int] = {
    "blueberry":  1,
    "strawberry": 2,
    "lemon":      3,
    "persimmon":  4,
    "peach":      5,
    "apple":      6,
    "pear":       7,
    "coconut":    8,
    "pineapple":  9,
    "melon":      10,
    "watermelon": 11,
}

# settings.py의 fruit_names(영문)를 한국어 및 순서로 변환해 사용
FRUIT_NAMES: dict[int, str] = {
    cid: _EN_TO_KO.get(en, en)
    for cid, en in CONFIG.vision.fruit_names.items()
}
FRUIT_ORDER: dict[int, int] = {
    cid: _EN_TO_ORDER.get(en, 99)
    for cid, en in CONFIG.vision.fruit_names.items()
}
NUM_CLASSES = CONFIG.vision.num_fruit_classes



def tab_obs(state: dict):
    """현재 관측 벡터를 과일 이름/좌표로 파싱해 표시."""
    st.subheader("현재 관측 벡터 (실시간)")

    obs = state.get("last_obs", [])
    if not obs:
        st.info("아직 obs 데이터가 없습니다. 학습이 시작되면 표시됩니다.")
        return

    num_classes = NUM_CLASSES
    max_fruits  = CONFIG.env.max_fruits_on_board  # 32
    feat_dim    = CONFIG.env.fruit_feature_dim    # 4
    obs = list(obs)

    # current / next 과일
    curr_id = int(round(obs[0] * (num_classes - 1)))
    next_id = int(round(obs[1] * (num_classes - 1)))
    curr_name = FRUIT_NAMES.get(curr_id, f"class_{curr_id}") if obs[0] > 0 else "❌ 미인식"
    next_name = FRUIT_NAMES.get(next_id, f"class_{next_id}") if obs[1] > 0 else "❌ 미인식"

    c1, c2 = st.columns(2)
    c1.metric("현재 과일 (Current)", curr_name)
    c2.metric("다음 과일 (Next)",    next_name)

    st.divider()

    # 통 안 과일 파싱
    fruits = []
    for i in range(max_fruits):
        base = 2 + i * feat_dim
        if base + feat_dim > len(obs):
            break
        cls_norm, x, y = obs[base], obs[base+1], obs[base+2]
        if cls_norm == 0.0 and x == 0.0 and y == 0.0:
            continue  # 빈 패딩 슬롯
        cls_id = int(round(cls_norm * (num_classes - 1)))
        fruits.append({
            "슬롯": i,
            "과일": FRUIT_NAMES.get(cls_id, f"class_{cls_id}"),
            "class_id": cls_id,
            "x": round(x, 3),
            "y": round(y, 3),
        })

    detected = len(fruits)
    padding  = max_fruits - detected

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("감지된 과일 수",  detected)
    col_b.metric("빈 슬롯(패딩)",   padding)
    col_c.metric("obs 총 차원",     len(obs))

    st.divider()

    if not fruits:
        st.info("통 안 과일 없음 (게임 시작 직후이거나 감지 실패)")
        return

    # 중복 과일 집계
    st.subheader("과일 종류별 현황")
    df_fruits = pd.DataFrame(fruits)
    dup_df = (
        df_fruits.groupby("과일")
        .agg(개수=("과일", "count"), avg_x=("x", "mean"), avg_y=("y", "mean"))
        .reset_index()
        .sort_values("avg_y")  # y 오름차순 = 위쪽(위험) 먼저
        .rename(columns={"avg_x": "평균X", "avg_y": "평균Y"})
    )
    dup_df["평균X"] = dup_df["평균X"].round(3)
    dup_df["평균Y"] = dup_df["평균Y"].round(3)

    st.dataframe(
        dup_df,
        width="stretch",
        hide_index=True,
        column_config={
            "개수": st.column_config.ProgressColumn("개수", min_value=0, max_value=10),
        },
    )

    st.divider()

    # 전체 과일 목록 (y 오름차순 = 위에서 아래)
    st.subheader("통 안 과일 상세 (위→아래 순)")
    st.dataframe(
        df_fruits[["슬롯", "과일", "x", "y"]],
        width="stretch",
        hide_index=True,
    )


# class_id → 한국어 이름, 작은 순서
_FRUIT_COLS: list[tuple[str, str]] = [
    ("1", "블루베리"),
    ("8", "딸기"),
    ("3", "레몬"),
    ("6", "감"),
    ("4", "복숭아"),
    ("0", "사과"),
    ("5", "배"),
    ("2", "코코넛"),
    ("7", "파인애플"),
]


def tab_perception():
    st.subheader("Buffer Transition 로그 (최근 20개)")

    records = _load_json(RECENT_TRANSITIONS_FILE)
    if not records:
        st.info("아직 데이터가 없습니다. 게임 학습을 시작하면 표시됩니다.")
        return

    records = list(reversed(records))  # 최신이 위로

    total = len(records)
    removed = sum(1 for r in records if not r.get("perception_ok", True))
    c1, c2, c3 = st.columns(3)
    c1.metric("표시 중", total)
    c2.metric("✅ 버퍼 유지", total - removed)
    c3.metric("❌ 제거됨", removed)

    st.divider()

    rows = []
    for r in records:
        counts = r.get("detected_fruits", {})
        row = {
            "버퍼": "✅" if r.get("perception_ok", True) else "❌",
            "step": r.get("step"),
            "score": r.get("game_score"),
            "dropped": r.get("total_dropped_value"),
            "detected": r.get("detected_value"),
            "diff": r.get("diff"),
        }
        for cid, name in _FRUIT_COLS:
            row[name] = counts.get(cid, 0)
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "버퍼":     st.column_config.TextColumn("버퍼", width="small"),
            "step":     st.column_config.NumberColumn("Step",     width="small"),
            "score":    st.column_config.NumberColumn("Score",    width="small"),
            "dropped":  st.column_config.NumberColumn("Dropped",  width="small"),
            "detected": st.column_config.NumberColumn("Detected", width="small"),
            "diff":     st.column_config.NumberColumn("Diff",     width="small"),
        },
    )


# ── 앱 진입점 ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fruit Game AI Dashboard",
    page_icon="🍉",
    layout="wide",
)

placeholder = st.empty()

while True:
    state   = _load_json(STATE_FILE)
    history = _load_json(HISTORY_FILE) or []

    with placeholder.container():
        if state is None:
            st.title("🍉 Fruit Game AI - Training Dashboard")
            st.warning(
                f"`{STATE_FILE}` 파일을 찾을 수 없습니다.  \n"
                "학습을 먼저 시작하세요:  \n"
                "```\npython main.py --mode train\n```"
            )
        else:
            tab1, tab2, tab3, tab4 = st.tabs(["📈 학습 현황", "🍎 관측 뷰어", "🗂 데이터 뷰어", "🔍 인식 필터"])
            with tab1:
                tab_training(state, history)
            with tab2:
                tab_obs(state)
            with tab3:
                tab_data(state, history)
            with tab4:
                tab_perception()

        st.caption(
            f"Last refresh: {time.strftime('%H:%M:%S')}  │  "
            f"Auto-refresh every {REFRESH_SEC}s"
        )

    time.sleep(REFRESH_SEC)
