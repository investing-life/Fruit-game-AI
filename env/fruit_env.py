"""
후르츠 블라스트 Gymnasium 환경 (Fruit Blast Custom Environment)
실제 안드로이드 디바이스를 제어하는 강화학습 환경.

파이프라인:
    화면 캡처 → YOLO 추론 → State 분류 → PPO Action → ADB 터치 → 대기 → 반복

보상 설계:
    - 매 스텝: score_delta (게임 점수 증가분) → 빠른 수렴을 위한 shape signal
    - 게임오버 시: -DEATH_PENALTY 추가
    - Σ(score_delta) = 최종 점수 이므로 episode return이 최종 점수를 직접 반영

게임오버 감지:
    - tmpl_gameover.jpg  (메론 얼굴): 게임오버 전환 중 → 대기
    - tmpl_gameover2.jpg ("Game Over" 텍스트): 최종 상태 → 점수 읽기 + 재시작
"""
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config.settings import CONFIG
from controller.adb_controller import ADBController
from vision.capture import ScreenCapture
from vision.detector import FruitDetector
from vision.score_reader import ScoreReader
from vision.state_parser import StateParser, ParsedState


# 게임오버 감지 템플릿 경로
TMPL_GAMEOVER1_PATH = "data/auto_collected/tmpl_gameover.jpg"
TMPL_GAMEOVER2_PATH = "data/auto_collected/tmpl_gameover2.jpg"

# 보상 설계 상수
REWARD_SCALE = 1000.0          # 보상 정규화 스케일 (score_delta / REWARD_SCALE → 0~1 범위)
DEATH_PENALTY = 0.1            # 게임오버 패널티 (스케일 적용 후 = 원래 100 / 1000)
GAMEOVER_MATCH_THRESH = 0.75   # 템플릿 매칭 임계값
GAMEOVER1_POLL_INTERVAL = 1.0  # gameover1 감지 후 gameover2 폴링 간격 (초)
GAMEOVER1_MAX_WAIT = 15.0      # gameover1 이후 최대 대기 시간 (초)

RECENT_TRANSITIONS_FILE = "logs/recent_transitions.json"
RECENT_TRANSITIONS_MAX = 20

HIGH_SCORE_SAVE_THRESHOLD = 1500  # 이 점수 이상이면 매 스텝 프레임 저장 (미지 과일 수집용)

# 과일별 2^(size_order-1) 가치: 두 과일이 합쳐지면 합계가 보존됨
# → 드롭 누계 vs 검출 합계를 비교해 YOLO 누락 여부를 판단
_FRUIT_VALUE: dict[int, int] = {
    1:   1,   # blueberry  (2^0)
    8:   2,   # strawberry (2^1)
    3:   4,   # lemon      (2^2)
    6:   8,   # persimmon  (2^3)
    4:  16,   # peach      (2^4)
    0:  32,   # apple      (2^5)
    5:  64,   # pear       (2^6)
    2: 128,   # coconut    (2^7)
    7: 256,   # pineapple  (2^8)
}


class FruitBlastEnv(gym.Env):
    """
    후르츠 블라스트 게임을 위한 Gymnasium 커스텀 환경.

    Observation Space:
        Box(low=0.0, high=1.0, shape=(obs_dim,))
        obs_dim = 2 + max_fruits × 4
        [current_fruit, next_fruit, fruit_0_class, x, y, radius, ...]

    Action Space:
        Box(low=0.0, high=1.0, shape=(1,))
        과일을 떨어뜨릴 X 좌표 (정규화).

    Reward:
        score_delta per step + (-DEATH_PENALTY at game over)
        episode return ≈ final_score - DEATH_PENALTY
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        device_serial: Optional[str] = None,
        yolo_model_path: Optional[str] = None,
    ):
        super().__init__()

        self.render_mode = render_mode

        # ── 모듈 초기화 ──
        self.screen = ScreenCapture(serial=device_serial)
        self.detector = FruitDetector(model_path=yolo_model_path)
        self.parser = StateParser()
        self.score_reader = ScoreReader()
        self.controller = ADBController(serial=device_serial)

        # ── 게임오버 템플릿 로드 ──
        self._tmpl_gameover1 = self._load_template(TMPL_GAMEOVER1_PATH)
        self._tmpl_gameover2 = self._load_template(TMPL_GAMEOVER2_PATH)

        # ── Observation / Action Space 정의 ──
        obs_dim = self.parser.get_observation_dim()
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # ── 에피소드 상태 ──
        self._step_count: int = 0
        self._prev_game_score: int = 0        # 이전 스텝의 게임 점수 (OCR)
        self._current_game_score: int = 0     # 현재 스텝의 게임 점수 (OCR)
        self._final_score: Optional[int] = None  # 에피소드 최종 점수
        self._last_frame: Optional[np.ndarray] = None
        self._last_parsed_state: Optional[ParsedState] = None
        # current_fruit 미인식 시 fallback으로 쓸 이전 스텝의 next_fruit class_id
        self._prev_next_fruit_class: Optional[int] = None

        # ── 미인식 스크린샷 저장 ──
        # current_fruit 미인식 시 auto_collect 동일 규격으로 저장
        self._undetected_save_dir = "data/auto_collected"
        os.makedirs(self._undetected_save_dir, exist_ok=True)
        self._last_undetected_save_time: float = 0.0
        self._undetected_cooldown_sec: float = 3.0  # 연속 미인식 시 최소 저장 간격

        # ── 고득점 프레임 저장 ──
        # 점수 >= HIGH_SCORE_SAVE_THRESHOLD 시 매 스텝 저장 (미지 과일 수집용)
        self._high_score_save_dir = "data/high_score_frames"
        os.makedirs(self._high_score_save_dir, exist_ok=True)

        # ── YOLO 누락 감지 ──
        # 드롭한 과일 가치 합계와 검출된 barrel 과일 가치 합계를 비교
        self._total_dropped_value: int = 0
        self._mismatch_save_dir = "data/detection_mismatches"
        os.makedirs(self._mismatch_save_dir, exist_ok=True)

        # ── 연속 diff 보정 ──
        # 같은 diff가 3번 연속 나오면 _total_dropped_value를 detected_value에 맞춰 1회 조정
        self._last_diff: Optional[int] = None
        self._consecutive_diff_count: int = 0

        # ── transition 로그 (streamlit 실시간 모니터링용) ──
        self._recent_transitions: list = []

    # ═══════════════════════════════════════════
    #  템플릿 로드 유틸
    # ═══════════════════════════════════════════
    @staticmethod
    def _load_template(path: str) -> Optional[np.ndarray]:
        tmpl = cv2.imread(path)
        if tmpl is None:
            print(f"[Env] 경고: 템플릿 로드 실패 - {path}")
        return tmpl

    # ═══════════════════════════════════════════
    #  게임오버 감지
    # ═══════════════════════════════════════════
    def _match_template(self, frame: np.ndarray, tmpl: Optional[np.ndarray]) -> bool:
        """템플릿 매칭으로 특정 UI 요소 존재 여부 반환."""
        if tmpl is None:
            return False
        h, w = frame.shape[:2]
        th, tw = tmpl.shape[:2]
        if th > h or tw > w:
            return False
        result = cv2.matchTemplate(frame, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return max_val >= GAMEOVER_MATCH_THRESH

    def _is_gameover1(self, frame: np.ndarray) -> bool:
        """tmpl_gameover (메론 얼굴) 감지 - 전환 중 상태."""
        return self._match_template(frame, self._tmpl_gameover1)

    def _is_gameover2(self, frame: np.ndarray) -> bool:
        """tmpl_gameover2 ("Game Over" 텍스트) 감지 - 점수 읽기 가능 상태."""
        return self._match_template(frame, self._tmpl_gameover2)

    def _wait_for_gameover2_and_read_score(self) -> int:
        """
        gameover2가 나타날 때까지 대기 후 최종 점수 반환.
        - OCR 결과가 0이거나 None이면 _current_game_score로 fallback.
        - 시간 초과 시에도 _current_game_score 반환.
        """
        start = time.time()
        while time.time() - start < GAMEOVER1_MAX_WAIT:
            time.sleep(GAMEOVER1_POLL_INTERVAL)
            frame = self.screen.capture()
            self._last_frame = frame
            if self._is_gameover2(frame):
                score = self.score_reader.read_gameover_score(frame)
                if score:  # None 또는 0이면 fallback
                    print(f"[Env] 최종 점수 읽기 성공: {score}")
                    return score
                print(f"[Env] 최종 점수 OCR 실패(값={score}) → 누적 점수 사용: {self._current_game_score}")
                return self._current_game_score
        print(f"[Env] gameover2 대기 시간 초과 → 누적 점수 사용: {self._current_game_score}")
        return self._current_game_score

    def _check_game_over(self, frame: np.ndarray) -> Tuple[bool, Optional[int]]:
        """
        게임오버 감지 및 최종 점수 반환.

        Returns:
            (is_over, final_score)
            - gameover1 또는 gameover2 감지 시: gameover2 팝업까지 대기 후 점수 반환
            - 정상 상태: (False, None)
        """
        if self._is_gameover2(frame):
            # 이미 팝업이 떠 있어도 _wait_for_gameover2_and_read_score로 통일
            # (멜론 전환 프레임에서 바로 읽으면 0이 나오는 경우 방지)
            print("[Env] Game Over 감지 (gameover2). 점수 읽기 중...")
            final = self._wait_for_gameover2_and_read_score()
            print(f"[Env] 최종 점수: {final}")
            return True, final

        if self._is_gameover1(frame):
            print("[Env] Game Over 전환 감지 (gameover1). gameover2 대기 중...")
            final = self._wait_for_gameover2_and_read_score()
            print(f"[Env] 최종 점수: {final}")
            return True, final

        return False, None

    # ═══════════════════════════════════════════
    #  Gymnasium API
    # ═══════════════════════════════════════════
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,  # noqa: ARG002
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        에피소드 초기화.
        게임을 재시작하고 초기 관측을 반환.
        """
        super().reset(seed=seed)

        # 게임 재시작
        self.controller.restart_game(self.screen)

        # 상태 초기화
        self._step_count = 0
        self._prev_game_score = 0
        self._current_game_score = 0
        self._final_score = None
        self._prev_next_fruit_class = None
        self._total_dropped_value = 0
        self._last_diff = None
        self._consecutive_diff_count = 0

        # 초기 화면 캡처 및 관측 추출
        frame = self.screen.wait_until_stable()
        self._last_frame = frame

        obs, parsed_state = self._get_obs_from_frame(frame)
        obs = self._apply_next_fallback(obs, parsed_state)
        self._last_parsed_state = parsed_state

        info = {
            "game_score": self._current_game_score,
            "step": self._step_count,
            "num_barrel_fruits": len(parsed_state.barrel_fruits),
        }

        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        한 스텝 실행: 과일 드롭 → 대기 → 관측 & 보상 계산.

        Args:
            action: shape (1,), 과일 드롭 X 좌표 (0.0~1.0).

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        self._step_count += 1
        action_x = float(np.clip(action[0], 0.0, 1.0))

        # ── 1. 드롭 예정 과일 가치 누적 (액션 전에 기록) ──
        if self._last_parsed_state is not None:
            cur = self._last_parsed_state.current_fruit
            dropped_class = cur.class_id if cur is not None else self._prev_next_fruit_class
            if dropped_class is not None:
                self._total_dropped_value += _FRUIT_VALUE.get(dropped_class, 0)

        # ── 2. 액션 실행 (ADB 터치) ──
        self.controller.drop_fruit(action_x)

        # ── 3. 물리 안정 대기 & 화면 캡처 ──
        frame = self.screen.wait_until_stable()
        self._last_frame = frame

        # ── 4. 게임오버 감지 (YOLO 전에 먼저 체크) ──
        is_over, final_score = self._check_game_over(frame)

        if is_over:
            self._final_score = final_score

            # 보상: score_delta + death_penalty
            # 게임오버 직전 프레임의 인게임 점수 vs 이전 점수 delta
            score_delta = max(0, (final_score or self._current_game_score) - self._prev_game_score)
            reward = min(float(score_delta) / REWARD_SCALE, 10.0) - DEATH_PENALTY  # OCR 오인식 이상치 방지

            # 종료 시 obs는 마지막 정상 프레임 재사용
            obs = self._make_zero_obs()

            info = {
                "game_score": final_score or self._current_game_score,
                "step": self._step_count,
                "num_barrel_fruits": 0,
                "action_x": action_x,
                "score_delta": score_delta,
                "final_score": final_score,
            }
            return obs, reward, True, False, info

        # ── 5. YOLO 추론 + State 분류 ──
        obs, parsed_state = self._get_obs_from_frame(frame)
        self._last_parsed_state = parsed_state

        # ── 5-1. current_fruit 미인식 시: 스크린샷 저장 + 이전 next_fruit fallback ──
        if parsed_state.current_fruit is None:
            self._save_undetected_frame(frame)
        obs = self._apply_next_fallback(obs, parsed_state)

        # ── 5-2. YOLO 누락/초과 검사: 드롭 누계 vs 검출 합계 ──
        detected_value = sum(_FRUIT_VALUE.get(d.class_id, 0) for d in parsed_state.barrel_fruits)
        diff = detected_value - self._total_dropped_value
        perception_ok = (diff == 0)
        if diff != 0:
            self._save_detection_mismatch(frame, parsed_state, detected_value)

            # 같은 diff가 3번 연속이면 _total_dropped_value를 detected_value에 맞춰 1회 조정
            if diff == self._last_diff:
                self._consecutive_diff_count += 1
            else:
                self._last_diff = diff
                self._consecutive_diff_count = 1

            if self._consecutive_diff_count >= 3:
                print(f"[Env] 연속 diff {diff:+d} 3회 감지 → dropped_sum을 detected({detected_value})로 보정")
                self._total_dropped_value = detected_value
                self._last_diff = None
                self._consecutive_diff_count = 0
        else:
            self._last_diff = None
            self._consecutive_diff_count = 0

        # ── 6. 인게임 점수 읽기 (최대 3회 재시도) ──
        self._prev_game_score = self._current_game_score
        self._read_score_with_retry(frame)

        # ── 6-1. 고득점 프레임 저장 ──
        if self._current_game_score >= HIGH_SCORE_SAVE_THRESHOLD:
            self._save_high_score_frame(frame)

        # ── 6-2. transition 로그 저장 (streamlit 실시간 모니터링) ──
        self._save_transition_log(parsed_state, detected_value, diff, perception_ok)

        # ── 7. 보상 계산: score_delta ──
        score_delta = max(0, self._current_game_score - self._prev_game_score)
        reward = min(float(score_delta) / REWARD_SCALE, 10.0)  # OCR 오인식 이상치 방지

        # ── 8. 종료 조건 확인 ──
        truncated = self._step_count >= CONFIG.env.max_steps_per_episode

        info = {
            "game_score": self._current_game_score,
            "step": self._step_count,
            "num_barrel_fruits": len(parsed_state.barrel_fruits),
            "action_x": action_x,
            "score_delta": score_delta,
            "final_score": None,
            "perception_ok": perception_ok,
        }

        return obs, reward, False, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """화면 렌더링 (디버깅용)."""
        if self._last_frame is None:
            return None

        if self.render_mode == "rgb_array":
            return self._last_frame
        elif self.render_mode == "human":
            cropped = self.screen.crop_game_area(self._last_frame)
            annotated, _ = self.detector.detect_with_visualization(cropped)
            cv2.imshow("Fruit Blast - RL Agent", annotated)
            cv2.waitKey(1)

        return None

    def close(self) -> None:
        """환경 정리."""
        cv2.destroyAllWindows()

    # ═══════════════════════════════════════════
    #  내부 유틸
    # ═══════════════════════════════════════════
    def _apply_next_fallback(
        self, obs: np.ndarray, parsed_state: ParsedState
    ) -> np.ndarray:
        """
        current_fruit 미인식 시 이전 스텝의 next_fruit class_id로 obs[0]을 보정.
        next_fruit가 인식됐으면 _prev_next_fruit_class를 갱신.
        """
        num_classes = self.parser.num_classes

        if parsed_state.next_fruit is not None:
            self._prev_next_fruit_class = parsed_state.next_fruit.class_id

        if parsed_state.current_fruit is None and self._prev_next_fruit_class is not None:
            obs = obs.copy()
            obs[0] = self._prev_next_fruit_class / max(num_classes - 1, 1)
            print(f"[Env] current_fruit 미인식 → fallback class {self._prev_next_fruit_class} "
                  f"(이전 next_fruit)")

        return obs

    def _get_obs_from_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, ParsedState]:
        """프레임 → 게임 영역 crop → YOLO 검출 → 분류 → obs 벡터.
        학습 데이터와 동일한 crop 규격(game_area_y_max=0.81)으로 인식."""
        cropped = self.screen.crop_game_area(frame)
        detections = self.detector.detect(cropped)
        obs, parsed_state = self.parser.parse_from_detections(detections)
        return obs, parsed_state

    def _save_undetected_frame(self, frame: np.ndarray) -> None:
        """
        current_fruit 미인식 프레임을 auto_collect 규격으로 저장.

        - 저장 경로: data/auto_collected/miss_YYYYMMDD_HHMMSS_ffffff.jpg
        - 포맷: crop_game_area 적용한 JPEG (auto_collect.py 동일 규격)
        - 쿨다운: 연속 미인식 시 _undetected_cooldown_sec 간격으로만 저장
        """
        now = time.time()
        if now - self._last_undetected_save_time < self._undetected_cooldown_sec:
            return

        cropped = self.screen.crop_game_area(frame)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"miss_{timestamp}.jpg"
        filepath = os.path.join(self._undetected_save_dir, filename)

        if cv2.imwrite(filepath, cropped):
            self._last_undetected_save_time = now
            print(f"[Env] current_fruit 미인식 → 저장: {filename}")

    def _read_score_with_retry(self, frame: np.ndarray, max_retries: int = 3) -> None:
        """
        인게임 점수를 최대 max_retries회 읽어 _current_game_score에 반영.
        - 같은 프레임에서 OCR 재시도는 의미 없으므로 재시도 시 화면 재캡처.
        - delta > 10000 이거나 None이면 재시도. 모두 실패하면 이전 점수 유지.
        """
        MAX_DELTA = 2000

        for attempt in range(max_retries):
            if attempt > 0:
                time.sleep(0.2)
                frame = self.screen.capture()

            score = self.score_reader.read_ingame_score(frame)

            if score is None:
                continue
            if score < self._current_game_score:
                continue  # 점수는 감소하지 않음
            if score - self._current_game_score <= MAX_DELTA:
                self._current_game_score = score
                return

            print(f"[Env] OCR 이상치 재시도 ({attempt+1}/{max_retries}): "
                  f"{self._current_game_score} → {score}")
            self._save_ocr_error_frame(frame, self._current_game_score, score)

        # 모든 시도 실패 → 이전 점수 유지 (delta=0)

    def _save_ocr_error_frame(self, frame: np.ndarray, prev: int, bad: int) -> None:
        """OCR 오인식 프레임 저장. 파일명에 이전 점수와 오인식 값 포함."""
        cropped = self.screen.crop_game_area(frame)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"ocr_err_{prev}to{bad}_{timestamp}.jpg"
        filepath = os.path.join(self._undetected_save_dir, filename)
        cv2.imwrite(filepath, cropped)
        print(f"[Env] OCR 오인식 프레임 저장: {filename}")

    def _save_high_score_frame(self, frame: np.ndarray) -> None:
        """
        점수 >= HIGH_SCORE_SAVE_THRESHOLD 시 매 스텝 프레임 저장.
        파일명에 현재 점수를 포함해 어느 시점인지 식별 가능.
        저장 경로: data/high_score_frames/hs_{score}_{timestamp}.jpg
        """
        cropped = self.screen.crop_game_area(frame)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"hs_{self._current_game_score}_{timestamp}.jpg"
        filepath = os.path.join(self._high_score_save_dir, filename)
        cv2.imwrite(filepath, cropped)

    def _save_detection_mismatch(
        self, frame: np.ndarray, parsed_state: "ParsedState", detected_value: int
    ) -> None:
        """
        YOLO 누락/초과 감지 시 스크린샷 + JSON 저장.

        파일명: under_{diff}_{timestamp} (누락) / over_{diff}_{timestamp} (초과)
        JSON 내용: step, 점수, 드롭 누계, 검출 합계, diff, 방향, 검출된 과일 목록
        """
        diff = self._total_dropped_value - detected_value
        direction = "under" if diff > 0 else "over"
        abs_diff = abs(diff)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base = f"{direction}_{abs_diff}_{timestamp}"

        # 스크린샷 저장
        cropped = self.screen.crop_game_area(frame)
        cv2.imwrite(os.path.join(self._mismatch_save_dir, f"{base}.jpg"), cropped)

        # JSON 저장
        detected_fruits = [
            {
                "class_id": int(d.class_id),
                "value": _FRUIT_VALUE.get(int(d.class_id), 0),
                "x": round(float(d.x_center), 4),
                "y": round(float(d.y_center), 4),
            }
            for d in parsed_state.barrel_fruits
        ]
        data = {
            "timestamp": timestamp,
            "step": self._step_count,
            "game_score": self._current_game_score,
            "total_dropped_value": self._total_dropped_value,
            "detected_value": detected_value,
            "diff": diff,
            "direction": direction,
            "detected_fruits": detected_fruits,
        }
        with open(os.path.join(self._mismatch_save_dir, f"{base}.json"), "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"[Env] YOLO {direction} 감지: dropped_sum={self._total_dropped_value} "
              f"detected_sum={detected_value} diff={diff:+d} → {base}")

    def _save_transition_log(self, parsed_state: "ParsedState", detected_value: int, diff: int, perception_ok: bool) -> None:
        """매 step의 transition 정보를 최근 N개 유지하며 파일에 저장.
        perception_ok 여부도 포함하여 streamlit에서 제거 여부를 확인할 수 있게 함.
        """
        counts: dict[str, int] = {}
        for d in parsed_state.barrel_fruits:
            cid = str(int(d.class_id))
            counts[cid] = counts.get(cid, 0) + 1

        entry = {
            "step": self._step_count,
            "game_score": self._current_game_score,
            "total_dropped_value": self._total_dropped_value,
            "detected_value": detected_value,
            "diff": diff,
            "perception_ok": perception_ok,
            "detected_fruits": counts,
        }

        self._recent_transitions.append(entry)
        if len(self._recent_transitions) > RECENT_TRANSITIONS_MAX:
            self._recent_transitions = self._recent_transitions[-RECENT_TRANSITIONS_MAX:]

        try:
            os.makedirs(os.path.dirname(RECENT_TRANSITIONS_FILE), exist_ok=True)
            with open(RECENT_TRANSITIONS_FILE, "w") as f:
                json.dump(self._recent_transitions, f, ensure_ascii=False)
        except Exception:
            pass

    def _make_zero_obs(self) -> np.ndarray:
        """게임오버 시 반환할 zero 관측 벡터."""
        return np.zeros(self.parser.get_observation_dim(), dtype=np.float32)
